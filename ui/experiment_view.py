"""Batch Experiment Manager, Results Analytics, Charts, SQLite History, and Exports."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from chatbot.chatbot_engine import ChatbotEngine
from core.config_loader import AppConfig
from core.environment import ENVIRONMENT_PRESETS, Environment
from experiments.metrics import compute_config_summaries
from experiments.trial_runner import (
    PAPER_CONFIGURATIONS,
    PRIMARY_C_CONFIGURATIONS,
    ExperimentResult,
    ExperimentSpec,
    run_batch_experiment,
)
from storage.database import ExperimentDatabase
from storage.excel_export import export_experiment_to_excel
from storage.exporters import (
    export_environment_map_image,
    export_experiment_to_csv,
    export_experiment_to_json,
    export_experiment_to_pdf,
    export_paper_ready_report,
)


class _BatchWorker(QThread):
    progress = Signal(int, int, str)
    finished_result = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        config: AppConfig,
        spec: ExperimentSpec,
        custom_env: Environment | None = None,
    ) -> None:
        super().__init__()
        self._config = config.clone()
        self._spec = spec
        self._custom_env = custom_env.clone() if custom_env is not None else None
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            res = run_batch_experiment(
                self._config,
                self._spec,
                custom_environment=self._custom_env,
                progress_cb=lambda d, t, msg: self.progress.emit(d, t, msg),
                cancel_check=lambda: self._cancelled,
            )
            self.finished_result.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


class ExperimentView(QWidget):
    """Unified Experiment Runner, Results Dashboard, Charts, SQLite History & Exports."""

    def __init__(
        self,
        config: AppConfig,
        db: ExperimentDatabase,
        chatbot: ChatbotEngine,
        data_dir: Path,
        get_current_env_fn,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.db = db
        self.chatbot = chatbot
        self.data_dir = data_dir
        self._get_current_env = get_current_env_fn

        self.current_result: ExperimentResult | None = None
        self._worker: _BatchWorker | None = None
        self._build_ui()
        self.refresh_history()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        # Top Setup & Launch Bar
        top_box = QGroupBox("Batch Experiment Configuration (Matched-Seed Comparative Trials)")
        top_lay = QHBoxLayout(top_box)
        top_lay.setSpacing(14)

        left_form = QFormLayout()
        self.edt_name = QLineEdit("Multi-Sensor Fusion Comparison Study")
        self.cmb_suite = QComboBox()
        self.cmb_suite.addItem("Paper 6 Sensor Modes (LiDAR, Ultrasonic, Depth, L+U, L+D, All)", "paper")
        self.cmb_suite.addItem("Primary Configurations (C1–C6)", "c1_c6")
        self.cmb_preset = QComboBox()
        self.cmb_preset.addItem("Current Arena (Editor)", "__current__")
        for p in ENVIRONMENT_PRESETS:
            self.cmb_preset.addItem(p.replace("_", " ").title(), p)
        self.cmb_preset.setCurrentIndex(1)  # warehouse_paper
        left_form.addRow("Experiment Name:", self.edt_name)
        left_form.addRow("Sensor Suite:", self.cmb_suite)
        left_form.addRow("Environment:", self.cmb_preset)

        mid_form = QFormLayout()
        self.cmb_target = QComboBox()
        self.cmb_target.addItem("All Targets (Cycle A, B, C, D)", "ALL_ABCD")
        for t in ("A", "B", "C", "D"):
            self.cmb_target.addItem(f"Point {t}", t)
        self.spn_trials = QSpinBox()
        self.spn_trials.setRange(1, 50)
        self.spn_trials.setValue(12)
        self.spn_seed = QSpinBox()
        self.spn_seed.setRange(0, 999999)
        self.spn_seed.setValue(1000)
        self.chk_dyn = QCheckBox("Enable Dynamic Obstacles")
        self.chk_dyn.setChecked(True)
        mid_form.addRow("Destination:", self.cmb_target)
        mid_form.addRow("Trials / Config:", self.spn_trials)
        mid_form.addRow("Base Seed:", self.spn_seed)
        mid_form.addRow(self.chk_dyn)

        right_col = QVBoxLayout()
        self.btn_run = QPushButton("Run Batch Experiment")
        self.btn_run.setObjectName("SuccessButton")
        self.btn_run.clicked.connect(self.start_batch_experiment)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setObjectName("DangerButton")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_batch)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.lbl_progress = QLabel("Ready — configure and run real simulated trials")
        self.lbl_progress.setObjectName("SubtleLabel")

        right_col.addWidget(self.btn_run)
        right_col.addWidget(self.btn_cancel)
        right_col.addWidget(self.progress)
        right_col.addWidget(self.lbl_progress)
        right_col.addStretch()

        top_lay.addLayout(left_form, stretch=2)
        top_lay.addLayout(mid_form, stretch=1)
        top_lay.addLayout(right_col, stretch=2)
        root.addWidget(top_box)

        # Export Toolbar
        exp_bar = QFrame()
        exp_bar.setObjectName("Card")
        eb = QHBoxLayout(exp_bar)
        eb.setContentsMargins(10, 7, 10, 7)
        eb.setSpacing(8)
        eb.addWidget(QLabel("Export Current Experiment:"))

        self.btn_xlsx = QPushButton("Export 10-Sheet Excel (.xlsx)")
        self.btn_xlsx.setObjectName("PrimaryButton")
        self.btn_xlsx.clicked.connect(lambda: self.export_excel("all"))

        self.btn_xlsx_fail = QPushButton("Failed Trials Excel")
        self.btn_xlsx_fail.clicked.connect(lambda: self.export_excel("failed"))

        self.btn_csv = QPushButton("Export CSV")
        self.btn_csv.clicked.connect(self.export_csv)

        self.btn_pdf = QPushButton("Export PDF Report")
        self.btn_pdf.clicked.connect(self.export_pdf)

        self.btn_json = QPushButton("Export JSON")
        self.btn_json.clicked.connect(self.export_json)

        self.btn_paper = QPushButton("Paper Report (LaTeX + MD)")
        self.btn_paper.setObjectName("SuccessButton")
        self.btn_paper.setToolTip("Export reviewer-ready Table II (Mean±SD + Min–Max), protocol, and chatbot evaluation")
        self.btn_paper.clicked.connect(self.export_paper_report)

        self.btn_map_img = QPushButton("Arena Map Image")
        self.btn_map_img.setToolTip("Export high-res arena map showing movable obstacles, motion paths, and obstacle details table")
        self.btn_map_img.clicked.connect(self.export_arena_image)

        for b in (self.btn_xlsx, self.btn_xlsx_fail, self.btn_csv, self.btn_pdf, self.btn_json, self.btn_paper, self.btn_map_img):
            eb.addWidget(b)
        eb.addStretch()
        root.addWidget(exp_bar)

        # Main Results Tabs
        self.tabs = QTabWidget()

        # Tab 1: Configuration Summary Table
        self.tbl_summary = QTableWidget(0, 11)
        self.tbl_summary.setHorizontalHeaderLabels(
            [
                "Configuration",
                "N",
                "Successes",
                "Failures",
                "Success %",
                "Collision %",
                "Travel Time (s) M±SD",
                "Path Length (m) M±SD",
                "Mean Replans",
                "Mean Collisions",
                "F1-Score",
            ]
        )
        self.tbl_summary.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_summary.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tabs.addTab(self.tbl_summary, "Configuration Summary")

        # Tab 2: Individual Trials Table with Filter
        trials_tab = QWidget()
        tt_lay = QVBoxLayout(trials_tab)
        filt_row = QHBoxLayout()
        filt_row.addWidget(QLabel("Filter Trials:"))
        self.cmb_trial_filter = QComboBox()
        for label, key in (
            ("All Trials", "all"),
            ("Successful Trials Only", "success"),
            ("Failed Trials Only", "failed"),
            ("Trials with Collisions", "collision"),
            ("Collision-Free Trials", "no_collision"),
        ):
            self.cmb_trial_filter.addItem(label, key)
        self.cmb_trial_filter.currentIndexChanged.connect(self._populate_trial_table)
        filt_row.addWidget(self.cmb_trial_filter)
        filt_row.addStretch()
        tt_lay.addLayout(filt_row)

        self.tbl_trials = QTableWidget(0, 14)
        self.tbl_trials.setHorizontalHeaderLabels(
            [
                "Trial ID",
                "Config",
                "Trial #",
                "Seed",
                "Obs (S/D)",
                "Result",
                "Failure Reason",
                "Collision",
                "Time (s)",
                "Path (m)",
                "Min Clr (m)",
                "Replans",
                "Precision",
                "F1",
            ]
        )
        self.tbl_trials.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_trials.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_trials.setSortingEnabled(True)
        tt_lay.addWidget(self.tbl_trials)
        self.tabs.addTab(trials_tab, "Individual Trials")

        # Tab 3: Interactive Comparison Charts
        charts_tab = QWidget()
        cl = QVBoxLayout(charts_tab)
        ch_bar = QHBoxLayout()
        btn_save_png = QPushButton("Save Charts (PNG / PDF / SVG)")
        btn_save_png.clicked.connect(self._save_chart_image)
        ch_bar.addWidget(btn_save_png)
        ch_bar.addStretch()
        cl.addLayout(ch_bar)

        self.fig = Figure(figsize=(10, 5.4), facecolor="#0d131c")
        self.chart_canvas = FigureCanvas(self.fig)
        cl.addWidget(self.chart_canvas, stretch=1)
        self.tabs.addTab(charts_tab, "Comparison Charts")

        # Tab 4: Saved Experiments (SQLite)
        hist_tab = QWidget()
        hl = QVBoxLayout(hist_tab)
        h_btns = QHBoxLayout()
        btn_load_exp = QPushButton("Load Selected Experiment")
        btn_load_exp.setObjectName("PrimaryButton")
        btn_load_exp.clicked.connect(self._load_selected_history)
        btn_del_exp = QPushButton("Delete Selected")
        btn_del_exp.setObjectName("DangerButton")
        btn_del_exp.clicked.connect(self._delete_selected_history)
        btn_refresh = QPushButton("Refresh")
        btn_refresh.clicked.connect(self.refresh_history)
        for b in (btn_load_exp, btn_del_exp, btn_refresh):
            h_btns.addWidget(b)
        h_btns.addStretch()
        hl.addLayout(h_btns)

        self.tbl_history = QTableWidget(0, 5)
        self.tbl_history.setHorizontalHeaderLabels(["Experiment ID", "Name", "Timestamp (UTC)", "Trials", "Successes"])
        self.tbl_history.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_history.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_history.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        hl.addWidget(self.tbl_history)
        self.tabs.addTab(hist_tab, "Saved Experiments (SQLite)")

        # Tab 5: Chatbot Evaluation Suite
        cb_tab = QWidget()
        cbl = QVBoxLayout(cb_tab)
        cb_row = QHBoxLayout()
        btn_run_cb = QPushButton("Run 18-Command Chatbot Evaluation Suite")
        btn_run_cb.setObjectName("PrimaryButton")
        btn_run_cb.clicked.connect(self._run_chatbot_tests)
        self.lbl_cb_score = QLabel("Not executed yet")
        self.lbl_cb_score.setStyleSheet("font-weight: 700; color: #38bdf8;")
        cb_row.addWidget(btn_run_cb)
        cb_row.addWidget(self.lbl_cb_score)
        cb_row.addStretch()
        cbl.addLayout(cb_row)

        self.tbl_cb = QTableWidget(0, 7)
        self.tbl_cb.setHorizontalHeaderLabels(
            ["Category", "Command", "Expected", "Actual", "Status", "Latency (ms)", "Response"]
        )
        self.tbl_cb.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_cb.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        cbl.addWidget(self.tbl_cb)
        self.tabs.addTab(cb_tab, "Chatbot Evaluation")

        root.addWidget(self.tabs, stretch=1)

    def start_batch_experiment(self, *, override_trials: int | None = None) -> str:
        if self._worker is not None and self._worker.isRunning():
            return "A batch experiment is already running."

        suite = str(self.cmb_suite.currentData())
        configs = list(PAPER_CONFIGURATIONS if suite == "paper" else PRIMARY_C_CONFIGURATIONS)
        preset_key = str(self.cmb_preset.currentData())
        custom_env = self._get_current_env() if preset_key == "__current__" else None
        preset_name = custom_env.preset_name if custom_env is not None else preset_key
        trials = int(override_trials if override_trials is not None else self.spn_trials.value())

        spec = ExperimentSpec(
            name=self.edt_name.text().strip() or "Sensor Fusion Study",
            configurations=configs,
            trials_per_config=trials,
            environment_preset=preset_name,
            destination_target=str(self.cmb_target.currentData()),
            base_seed=self.spn_seed.value(),
            enable_dynamic_obstacles=self.chk_dyn.isChecked(),
        )
        self.btn_run.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.progress.setMaximum(len(configs) * trials)
        self.progress.setValue(0)
        self.lbl_progress.setText(f"Running {len(configs) * trials} matched-seed trials...")

        self._worker = _BatchWorker(self.config, spec, custom_env=custom_env)
        self._worker.progress.connect(self._on_worker_progress)
        self._worker.finished_result.connect(self._on_worker_finished)
        self._worker.failed.connect(self._on_worker_failed)
        self._worker.start()
        return f"Started batch experiment '{spec.name}' ({len(configs)} configs × {trials} trials = {len(configs)*trials} trials)."

    def _cancel_batch(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self.lbl_progress.setText("Cancelling after current trial...")

    def _on_worker_progress(self, done: int, total: int, msg: str) -> None:
        self.progress.setMaximum(total)
        self.progress.setValue(done)
        self.lbl_progress.setText(f"[{done}/{total}] {msg}")

    def _on_worker_finished(self, result: ExperimentResult) -> None:
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.current_result = result
        self.db.save_experiment(result)
        self._display_result(result)
        self.refresh_history()
        self.lbl_progress.setText(
            f"Completed & saved {result.spec.experiment_id}: {len(result.trials)} trials recorded."
        )

    def _on_worker_failed(self, err: str) -> None:
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.lbl_progress.setText(f"Error: {err}")
        QMessageBox.critical(self, "Experiment Failed", err)

    def _display_result(self, result: ExperimentResult) -> None:
        summaries = compute_config_summaries(result.trials, order=result.spec.configurations)
        self.tbl_summary.setRowCount(len(summaries))
        for r, s in enumerate(summaries):
            vals = [
                s.configuration,
                str(s.trial_count),
                str(s.success_count),
                str(s.failure_count),
                f"{s.success_rate * 100:.1f}%",
                f"{s.collision_rate * 100:.1f}%",
                f"{s.mean_travel_time_s:.2f}±{s.std_travel_time_s:.2f} [{s.min_travel_time_s:.1f}–{s.max_travel_time_s:.1f}]",
                f"{s.mean_path_length_m:.2f}±{s.std_path_length_m:.2f} [{s.min_path_length_m:.1f}–{s.max_path_length_m:.1f}]",
                f"{s.mean_replanning:.2f}±{s.std_replanning:.2f} [{s.min_replanning}–{s.max_replanning}]",
                f"{s.mean_collisions:.2f}±{s.std_collisions:.2f} [{s.min_collisions}–{s.max_collisions}]",
                f"{s.mean_f1:.3f}",
            ]
            for c, txt in enumerate(vals):
                self.tbl_summary.setItem(r, c, QTableWidgetItem(txt))

        self._populate_trial_table()
        self._render_charts(result, summaries)

    def _populate_trial_table(self) -> None:
        if self.current_result is None:
            return
        filt = str(self.cmb_trial_filter.currentData())
        items = self.current_result.trials
        if filt == "success":
            items = [t for t in items if t.success]
        elif filt == "failed":
            items = [t for t in items if not t.success]
        elif filt == "collision":
            items = [t for t in items if t.collided]
        elif filt == "no_collision":
            items = [t for t in items if not t.collided]

        self.tbl_trials.setSortingEnabled(False)
        self.tbl_trials.setRowCount(len(items))
        for r, t in enumerate(items):
            vals = [
                t.trial_id,
                t.configuration,
                str(t.trial_number),
                str(t.seed),
                f"{t.obstacle_count} ({t.static_count}/{t.dynamic_count})",
                t.result,
                t.failure_reason or "None",
                "Yes" if t.collided else "No",
                f"{t.travel_time_s:.2f}",
                f"{t.path_length_m:.2f}",
                f"{t.min_clearance_m:.2f}",
                str(t.replanning_count),
                f"{t.precision:.3f}",
                f"{t.f1_score:.3f}",
            ]
            for c, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                if c == 5:
                    item.setForeground(Qt.GlobalColor.green if t.success else Qt.GlobalColor.red)
                elif c == 7 and t.collided:
                    item.setForeground(Qt.GlobalColor.yellow)
                self.tbl_trials.setItem(r, c, item)
        self.tbl_trials.setSortingEnabled(True)

    def _render_charts(self, result: ExperimentResult, summaries) -> None:
        self.fig.clear()
        if not summaries:
            self.chart_canvas.draw()
            return

        names = [s.configuration for s in summaries]
        x = list(range(len(names)))

        axes = self.fig.subplots(2, 2)
        for ax in axes.ravel():
            ax.set_facecolor("#111827")
            ax.tick_params(colors="#cbd5e1", labelsize=8)
            for sp in ax.spines.values():
                sp.set_color("#334155")

        # 1. Success vs Failure counts
        axes[0, 0].bar(x, [s.success_count for s in summaries], color="#10b981", label="Success")
        axes[0, 0].bar(x, [s.failure_count for s in summaries], bottom=[s.success_count for s in summaries], color="#ef4444", label="Failure")
        axes[0, 0].set_title(f"Success vs Failure Counts (N={result.spec.trials_per_config}/cfg)", color="#f8fafc", fontsize=9)
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(names, rotation=15)
        axes[0, 0].legend(fontsize=7)

        # 2. Travel Time ± SD
        axes[0, 1].bar(x, [s.mean_travel_time_s for s in summaries], yerr=[s.std_travel_time_s for s in summaries], capsize=3, color="#38bdf8", ecolor="#e2e8f0")
        axes[0, 1].set_title("Travel Time (s) — Mean ± SD", color="#f8fafc", fontsize=9)
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(names, rotation=15)

        # 3. Path Length ± SD
        axes[1, 0].bar(x, [s.mean_path_length_m for s in summaries], yerr=[s.std_path_length_m for s in summaries], capsize=3, color="#a855f7", ecolor="#e2e8f0")
        axes[1, 0].set_title("Path Length (m) — Mean ± SD", color="#f8fafc", fontsize=9)
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(names, rotation=15)

        # 4. Replans & Collisions
        axes[1, 1].bar([i - 0.18 for i in x], [s.mean_replanning for s in summaries], width=0.35, color="#f59e0b", label="Replans")
        axes[1, 1].bar([i + 0.18 for i in x], [s.mean_collisions for s in summaries], width=0.35, color="#ef4444", label="Collisions")
        axes[1, 1].set_title("Mean Replanning & Collisions", color="#f8fafc", fontsize=9)
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(names, rotation=15)
        axes[1, 1].legend(fontsize=7)

        self.fig.tight_layout()
        self.chart_canvas.draw()

    def _save_chart_image(self) -> None:
        if self.current_result is None:
            QMessageBox.information(self, "No Charts", "Run or load an experiment first.")
            return
        default_path = str(self.data_dir / "exports" / f"{self.current_result.spec.experiment_id}_charts.png")
        path, _ = QFileDialog.getSaveFileName(self, "Save Charts", default_path, "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")
        if path:
            self.fig.savefig(path, dpi=200, facecolor=self.fig.get_facecolor())

    def _require_result(self) -> ExperimentResult | None:
        if self.current_result is None:
            QMessageBox.information(self, "No Experiment Loaded", "Run a batch experiment or load a saved one first.")
            return None
        return self.current_result

    def export_excel(self, filter_mode: str = "all", *, auto_path: bool = False) -> str:
        res = self.current_result
        if res is None:
            if not auto_path:
                QMessageBox.information(self, "No Experiment", "Run or load an experiment before exporting to Excel.")
            return "No completed experiment to export yet. Run an experiment first."

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = "_failed" if filter_mode == "failed" else ""
        default_file = self.data_dir / "exports" / f"{res.spec.experiment_id}{suffix}_{ts}.xlsx"
        if auto_path:
            out_path = default_file
        else:
            selected, _ = QFileDialog.getSaveFileName(self, "Export Excel Workbook", str(default_file), "Excel Workbook (*.xlsx)")
            if not selected:
                return "Excel export cancelled."
            out_path = Path(selected)

        if not self.chatbot.last_test_results:
            self.chatbot.run_evaluation_suite()
        saved = export_experiment_to_excel(
            res, out_path, chatbot_tests=self.chatbot.last_test_results, filter_mode=filter_mode
        )
        msg = f"Exported 10-sheet Excel workbook to:\n{saved}"
        if not auto_path:
            QMessageBox.information(self, "Excel Export Complete", msg)
        return msg

    def export_csv(self) -> None:
        res = self._require_result()
        if res is None:
            return
        folder = QFileDialog.getExistingDirectory(self, "Select CSV Export Folder", str(self.data_dir / "exports"))
        if folder:
            files = export_experiment_to_csv(res, Path(folder))
            QMessageBox.information(self, "CSV Export Complete", "Exported:\n" + "\n".join(str(f) for f in files))

    def export_pdf(self) -> None:
        res = self._require_result()
        if res is None:
            return
        if not self.chatbot.last_test_results:
            self.chatbot.run_evaluation_suite()
        default = str(self.data_dir / "exports" / f"{res.spec.experiment_id}_report.pdf")
        path, _ = QFileDialog.getSaveFileName(self, "Export PDF Report", default, "PDF Files (*.pdf)")
        if path:
            saved = export_experiment_to_pdf(res, Path(path), chatbot_tests=self.chatbot.last_test_results)
            QMessageBox.information(self, "PDF Export Complete", f"Saved PDF report to:\n{saved}")

    def export_paper_report(self) -> None:
        res = self._require_result()
        if res is None:
            return
        if not self.chatbot.last_test_results:
            self.chatbot.run_evaluation_suite()
        default = str(self.data_dir / "exports" / f"{res.spec.experiment_id}_paper_report.md")
        path, _ = QFileDialog.getSaveFileName(self, "Export Paper-Ready Report", default, "Markdown (*.md)")
        if path:
            saved = export_paper_ready_report(res, Path(path), chatbot_tests=self.chatbot.last_test_results)
            QMessageBox.information(
                self,
                "Paper Report Exported",
                f"Saved reviewer-ready Markdown + LaTeX Table II report to:\n{saved}",
            )

    def export_arena_image(self) -> None:
        if self.current_result is not None and self.current_result.environment_snapshot:
            env = Environment.from_dict(self.current_result.environment_snapshot)
            prefix = self.current_result.spec.experiment_id
        else:
            env = self._get_current_env()
            prefix = env.preset_name
        default = str(self.data_dir / "exports" / f"{prefix}_arena_map.png")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Arena Map & Obstacle Details Image",
            default,
            "PNG Image (*.png);;PDF Vector (*.pdf);;SVG Vector (*.svg)",
        )
        if path:
            saved = export_environment_map_image(env, Path(path))
            QMessageBox.information(self, "Arena Map Exported", f"Saved annotated arena map & obstacle table to:\n{saved}")

    def export_json(self) -> None:
        res = self._require_result()
        if res is None:
            return
        default = str(self.data_dir / "exports" / f"{res.spec.experiment_id}_full.json")
        path, _ = QFileDialog.getSaveFileName(self, "Export JSON Snapshot", default, "JSON Files (*.json)")
        if path:
            saved = export_experiment_to_json(res, Path(path))
            QMessageBox.information(self, "JSON Export Complete", f"Saved JSON metadata to:\n{saved}")

    def refresh_history(self) -> None:
        rows = self.db.list_experiments()
        self.tbl_history.setRowCount(len(rows))
        for r, item in enumerate(rows):
            vals = [
                str(item["experiment_id"]),
                str(item["name"]),
                str(item["created_at"]),
                str(item["trial_count"]),
                str(item["successes"] or 0),
            ]
            for c, txt in enumerate(vals):
                self.tbl_history.setItem(r, c, QTableWidgetItem(txt))

    def _load_selected_history(self) -> None:
        row = self.tbl_history.currentRow()
        if row < 0:
            return
        exp_id = self.tbl_history.item(row, 0).text()
        loaded = self.db.load_experiment(exp_id)
        if loaded is not None:
            self.current_result = loaded
            self._display_result(loaded)
            self.tabs.setCurrentIndex(0)
            self.lbl_progress.setText(f"Loaded saved experiment {exp_id} ({len(loaded.trials)} trials).")

    def _delete_selected_history(self) -> None:
        row = self.tbl_history.currentRow()
        if row < 0:
            return
        exp_id = self.tbl_history.item(row, 0).text()
        ans = QMessageBox.question(self, "Confirm Delete", f"Permanently delete experiment {exp_id} from SQLite?")
        if ans == QMessageBox.StandardButton.Yes:
            self.db.delete_experiment(exp_id)
            self.refresh_history()

    def _run_chatbot_tests(self) -> None:
        records = self.chatbot.run_evaluation_suite()
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        self.db.save_chatbot_tests(ts, records)
        passed = sum(1 for r in records if r.passed)
        self.lbl_cb_score.setText(f"Passed {passed}/{len(records)} commands")
        self.tbl_cb.setRowCount(len(records))
        for r, rec in enumerate(records):
            vals = [
                rec.category,
                rec.command,
                rec.expected_action,
                rec.actual_action,
                "PASS" if rec.passed else "FAIL",
                f"{rec.latency_ms:.2f}",
                rec.response.replace("\n", " "),
            ]
            for c, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                if c == 4:
                    item.setForeground(Qt.GlobalColor.green if rec.passed else Qt.GlobalColor.red)
                self.tbl_cb.setItem(r, c, item)

    def summarize_current_comparison(self) -> str:
        if self.current_result is None or not self.current_result.trials:
            return "No completed experiment loaded yet. Run a batch experiment in the Experiments tab first."
        sums = compute_config_summaries(self.current_result.trials, order=self.current_result.spec.configurations)
        lines = [f"Comparison for {self.current_result.spec.name} ({self.current_result.spec.experiment_id}):"]
        for s in sums:
            lines.append(
                f"• {s.configuration}: {s.success_rate*100:.0f}% success ({s.success_count}/{s.trial_count}), "
                f"time {s.mean_travel_time_s:.1f}±{s.std_travel_time_s:.1f}s, path {s.mean_path_length_m:.1f}m, "
                f"replans {s.mean_replanning:.1f}"
            )
        return "\n".join(lines)

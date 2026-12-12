"""Main PySide6 dark engineering desktop window uniting 3D Sim, Chatbot, Editor & Research."""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from chatbot.chatbot_engine import ChatbotEngine
from chatbot.command_executor import CommandExecutor
from core.config_loader import AppConfig, get_bundle_dir
from core.simulation_engine import SimStatus, SimulationEngine, SimulationSnapshot
from storage.database import ExperimentDatabase
from ui.dashboard import DashboardView
from ui.environment_editor import EnvironmentEditorView
from ui.experiment_view import ExperimentView
from ui.sensor_dashboard import SensorDashboardView
from ui.simulation_view import SimulationView

logger = logging.getLogger("simulator.ui")

NAV_SECTIONS: tuple[str, ...] = (
    "3D Simulator",
    "Environment Editor",
    "Sensor Monitoring",
    "Experiments & Export",
    "Dashboard",
    "Methodology",
)

_METHODOLOGY_TEXT = """
MULTI-SENSOR FUSION-BASED AUTONOMOUS ROBOT NAVIGATION SIMULATOR
Technical Methodology & Research Integrity Reference

1. ROBOT KINEMATICS (2D Differential Drive)
   x_dot = v * cos(theta),   y_dot = v * sin(theta),   theta_dot = omega
   Integrated with 2nd-order Runge-Kutta (midpoint) under bounded velocity and acceleration limits.
   Ground-truth pose is strictly separated from noisy wheel odometry and fused state estimation.

2. SIMULATED SENSORS (Hardware Reference vs. Simulation Assumptions)
   • LiDAR (RPLIDAR A1M8-R6 reference): 360-deg planar raycasting with Gaussian noise, dropout, and invalid spikes.
   • Ultrasonic Array (HC-SR04 reference): Directional 15-deg cones returning shortest valid hit + noise/dropout.
   • Depth Camera (Intel RealSense D435 reference): EXPLICITLY modeled as a 2D planar raycast approximation
     with quadratic depth noise sigma(d) = sigma_0 + k*d^2 — NOT stereo RGB-D image processing.
   • IMU (MPU-6050 reference): 2D planar acceleration + gravity + yaw gyro with bias and random-walk drift.
     Does NOT provide absolute position.

3. MULTI-SENSOR FUSION EQUATIONS (Directional & Confidence-Gated)
   • Directional Sector Association: Valid readings are transformed into the robot frame and grouped
     into 5-degree angular sectors before clustering (association_radius = 0.35 m, Mahalanobis 3-sigma).
     Forward avoidance queries ONLY sectors within ±90°; rear obstacles are tracked separately and
     NEVER trigger forward avoidance decisions.
   • Role of Sensor Weights (w_L=1.0, w_D=0.85, w_U=0.70): Weights directly scale both inverse-variance
     range fusion:
       d_fused = sum(w_i * d_i / sigma_i^2) / sum(w_i / sigma_i^2)
     and detection confidence C in [0, 1].
   • Role of Confidence Threshold: Detections with C < C_thresh (default 0.25, tunable in Sensor Monitoring)
     are filtered before navigation, and accepted detections weight occupancy-grid updates (dL = L_hit * C).

4. OCCUPANCY GRID & AUTONOMOUS NAVIGATION
   • Log-odds 2D occupancy grid with Bresenham free-ray carving, confidence-weighted hits, and exponential
     stale-cell decay for dynamic obstacles. Planners NEVER access ground-truth obstacles.
   • Global Planner: 8-connected A* on inflated observed grid + gradient path smoothing.
   • Local Planner: NumPy-vectorized Dynamic Window Approach (DWA) with immediate safety override.
   • Replanning Monitor: Blocked route, path deviation, no-progress, and dynamic threat triggers with cooldown.

5. RESEARCH INTEGRITY & LIMITATIONS
   • All experimental metrics come from genuine matched-seed simulation trials (never fabricated).
   • Failed trials and collision reasons are always recorded and exported transparently.
   • Results reflect simulated raycast sensors and 2D planar kinematics, not physical hardware validation.
""".strip()


class MainWindow(QMainWindow):
    """Primary desktop window matching the conference-paper 3D simulator + research suite."""

    def __init__(self, config: AppConfig, data_dir: Path) -> None:
        super().__init__()
        self.config = config
        self.data_dir = data_dir

        # Default interactive session: 24x18m warehouse arena with All sensors (LiDAR+Ultrasonic+Depth+IMU)
        self.engine = SimulationEngine(self.config, config_id="C6_US")
        self.db = ExperimentDatabase(self.data_dir / "db" / "experiments.db")

        self._speed_multiplier: float = float(
            self.config.application.get("default_visualization", {}).get("simulation_speed", 1.0)
        )
        self._step_accumulator: float = 0.0
        self._timer_interval_ms: int = 25

        self.setWindowTitle(
            f"{self.config.application['name']} v{self.config.application['version']}"
        )
        self.resize(
            int(self.config.application.get("window_width", 1480)),
            int(self.config.application.get("window_height", 920)),
        )

        # Build Chatbot + Executor wired to engine and experiment callbacks
        self.executor = CommandExecutor(
            self.engine,
            on_speed_change=self._on_speed_changed,
            on_export_excel=self._chatbot_export_excel,
            on_export_map_image=self._chatbot_export_map_image,
            on_run_batch=self._chatbot_run_batch,
            on_compare=self._chatbot_compare,
            on_state_mutated=self._on_external_state_mutation,
        )
        self.chatbot = ChatbotEngine(self.executor)

        self._nav_buttons: dict[str, QPushButton] = {}
        self._page_indices: dict[str, int] = {}
        self._build_ui()
        self._setup_timer()
        self._broadcast_snapshot(self.engine.get_snapshot())

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Clean Top Navigation & Status Bar (matching paper screenshot header!)
        header = QFrame()
        header.setObjectName("HeaderBar")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(14, 8, 14, 8)
        hl.setSpacing(10)

        brand_col = QVBoxLayout()
        brand_col.setSpacing(0)
        title_lbl = QLabel("Multi-Sensor Fusion Simulator")
        title_lbl.setStyleSheet("font-size: 15px; font-weight: 700; color: #38bdf8;")
        sub_lbl = QLabel("Research • 3D Autonomous Navigation & Chatbot")
        sub_lbl.setStyleSheet("font-size: 10px; color: #64748b;")
        brand_col.addWidget(title_lbl)
        brand_col.addWidget(sub_lbl)
        hl.addLayout(brand_col)

        hl.addSpacing(14)
        for name in NAV_SECTIONS:
            btn = QPushButton(name)
            btn.setCheckable(True)
            btn.setStyleSheet("padding: 6px 12px; font-size: 12px;")
            btn.clicked.connect(lambda _=False, n=name: self.navigate_to(n))
            self._nav_buttons[name] = btn
            hl.addWidget(btn)

        hl.addStretch()

        self.hdr_status = QLabel("IDLE")
        self.hdr_status.setObjectName("StatusBadgeIdle")
        self.hdr_time = QLabel("t = 0.00 s")
        self.hdr_time.setStyleSheet("font-family: Consolas; color: #34d399; font-weight: 700;")
        hl.addWidget(self.hdr_status)
        hl.addWidget(self.hdr_time)

        outer.addWidget(header)

        # Main Stacked Workspace
        self.stack = QStackedWidget()

        self.simulation_view = SimulationView(self.chatbot)
        self.simulation_view.start_requested.connect(self._on_start)
        self.simulation_view.pause_requested.connect(self._on_pause)
        self.simulation_view.resume_requested.connect(self._on_resume)
        self.simulation_view.stop_requested.connect(self._on_stop)
        self.simulation_view.reset_requested.connect(self._on_reset)
        self.simulation_view.emergency_stop_requested.connect(self._on_estop)
        self.simulation_view.speed_changed.connect(self._on_speed_changed)
        self.simulation_view.sensor_toggled.connect(self._on_sensor_toggled)
        self.simulation_view.paper_mode_selected.connect(self._on_paper_mode_selected)
        self.simulation_view.destination_selected.connect(self._on_destination_selected)
        self.simulation_view.chatbot_mutated.connect(self._on_external_state_mutation)

        self.editor_view = EnvironmentEditorView(self.engine.environment, self.data_dir)
        self.editor_view.environment_changed.connect(self._on_environment_edited)

        self.sensor_view = SensorDashboardView()
        self.sensor_view.sensor_toggled.connect(self._on_sensor_toggled)
        self.sensor_view.parameter_changed.connect(self._on_parameter_changed)

        self.experiment_view = ExperimentView(
            self.config,
            self.db,
            self.chatbot,
            self.data_dir,
            get_current_env_fn=lambda: self.engine.environment,
        )

        self.dashboard_view = DashboardView()
        self.dashboard_view.navigate_requested.connect(
            lambda target: self.navigate_to("3D Simulator" if target == "Simulation" else target)
        )
        self.dashboard_view.start_sim_requested.connect(self._start_and_show_sim)

        meth_widget = QWidget()
        ml = QVBoxLayout(meth_widget)
        ml.setContentsMargins(18, 18, 18, 18)
        meth_edit = QTextEdit()
        meth_edit.setReadOnly(True)
        meth_edit.setPlainText(_METHODOLOGY_TEXT)
        meth_edit.setStyleSheet("font-family: Consolas; font-size: 13px; padding: 12px;")
        ml.addWidget(meth_edit)

        pages: list[tuple[str, QWidget]] = [
            ("3D Simulator", self.simulation_view),
            ("Environment Editor", self.editor_view),
            ("Sensor Monitoring", self.sensor_view),
            ("Experiments & Export", self.experiment_view),
            ("Dashboard", self.dashboard_view),
            ("Methodology", meth_widget),
        ]
        for name, w in pages:
            self._page_indices[name] = self.stack.addWidget(w)

        outer.addWidget(self.stack, stretch=1)
        self.navigate_to("3D Simulator")

    def _setup_timer(self) -> None:
        self._timer = QTimer(self)
        self._timer.setInterval(self._timer_interval_ms)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

    def navigate_to(self, section_name: str) -> None:
        if section_name not in self._page_indices:
            return
        self.stack.setCurrentIndex(self._page_indices[section_name])
        for name, btn in self._nav_buttons.items():
            active = name == section_name
            btn.setChecked(active)
            btn.setObjectName("PrimaryButton" if active else "")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _start_and_show_sim(self) -> None:
        self.navigate_to("3D Simulator")
        self._on_start()

    def _on_sensor_toggled(self, sensor_name: str, enabled: bool) -> None:
        self.engine.set_sensor_enabled(sensor_name, enabled)
        self._broadcast_snapshot(self.engine.get_snapshot())

    def _on_parameter_changed(self, param_name: str, value: float) -> None:
        if param_name == "min_confidence_threshold":
            self.engine.fusion.min_confidence_threshold = value
            self.config.fusion["min_confidence_threshold"] = value
        elif param_name == "replan_cooldown_s":
            self.engine.replan_monitor.cooldown_s = value
            self.config.navigation["replanning"]["cooldown_s"] = value
        elif param_name == "occ_decay_rate":
            self.engine.occupancy_grid.decay_rate_per_sec = value
            self.config.fusion["occupancy_grid"]["decay_rate_per_sec"] = value
        elif param_name == "depth_ray_count":
            self.engine.depth_camera.ray_count = int(value)
            self.config.sensors["depth_camera"]["ray_count"] = int(value)
        elif param_name == "lidar_noise_std":
            self.engine.lidar.range_noise_std_m = value
            self.config.sensors["lidar"]["range_noise_std_m"] = value
        self._broadcast_snapshot(self.engine.get_snapshot())

    def _on_paper_mode_selected(self, mode: str) -> None:
        self.engine.set_paper_fusion_mode(mode)
        self._broadcast_snapshot(self.engine.get_snapshot())

    def _on_destination_selected(self, target_name: str) -> None:
        self.engine.set_destination_target(target_name, auto_start=True)
        self._broadcast_snapshot(self.engine.get_snapshot())

    def _on_external_state_mutation(self) -> None:
        self._broadcast_snapshot(self.engine.get_snapshot())

    def _chatbot_export_excel(self) -> str:
        return self.experiment_view.export_excel("all", auto_path=True)

    def _chatbot_export_map_image(self) -> str:
        return self.editor_view.export_map_image(auto_path=True)

    def _chatbot_run_batch(self, trials: int) -> str:
        self.navigate_to("Experiments & Export")
        return self.experiment_view.start_batch_experiment(override_trials=trials)

    def _chatbot_compare(self) -> str:
        return self.experiment_view.summarize_current_comparison()

    def _on_start(self) -> None:
        self.engine.start()
        self._broadcast_snapshot(self.engine.get_snapshot())

    def _on_pause(self) -> None:
        self.engine.pause()
        self._broadcast_snapshot(self.engine.get_snapshot())

    def _on_resume(self) -> None:
        self.engine.resume()
        self._broadcast_snapshot(self.engine.get_snapshot())

    def _on_stop(self) -> None:
        self.engine.stop()
        self._broadcast_snapshot(self.engine.get_snapshot())

    def _on_reset(self) -> None:
        self._step_accumulator = 0.0
        self.engine.reset()
        self._broadcast_snapshot(self.engine.get_snapshot())

    def _on_estop(self) -> None:
        self.engine.emergency_stop()
        self._broadcast_snapshot(self.engine.get_snapshot())

    def _on_speed_changed(self, multiplier: float) -> None:
        self._speed_multiplier = max(0.1, float(multiplier))

    def _on_environment_edited(self) -> None:
        if self.engine.status == SimStatus.IDLE:
            self.engine.robot.reset(
                self.engine.environment.start_pose.x,
                self.engine.environment.start_pose.y,
                self.engine.environment.start_pose.theta,
            )
            self.engine.fusion.reset(self.engine.robot.true_pose)
            self.engine.occupancy_grid.reset()
        self._broadcast_snapshot(self.engine.get_snapshot())

    def _on_tick(self) -> None:
        if self.engine.status != SimStatus.RUNNING:
            return
        real_dt = self._timer_interval_ms / 1000.0
        self._step_accumulator += real_dt * self._speed_multiplier
        max_steps_per_frame = 6
        steps_run = 0
        snap: SimulationSnapshot | None = None
        while self._step_accumulator >= self.engine.dt_s and steps_run < max_steps_per_frame:
            self._step_accumulator -= self.engine.dt_s
            snap = self.engine.step()
            steps_run += 1
            if snap.status != SimStatus.RUNNING:
                self._step_accumulator = 0.0
                break
        if snap is not None:
            self._broadcast_snapshot(snap)

    def _broadcast_snapshot(self, snap: SimulationSnapshot) -> None:
        self.simulation_view.update_snapshot(snap)
        self.editor_view.update_snapshot(snap)
        self.sensor_view.update_snapshot(snap)
        self.dashboard_view.update_snapshot(snap)

        self.hdr_time.setText(f"t = {snap.sim_time_s:.2f} s")
        self.hdr_status.setText(snap.status.value)
        if snap.status == SimStatus.RUNNING or snap.status == SimStatus.COMPLETED:
            self.hdr_status.setObjectName("StatusBadgeRunning")
        elif snap.status == SimStatus.PAUSED:
            self.hdr_status.setObjectName("StatusBadgePaused")
        elif snap.status in (SimStatus.COLLISION, SimStatus.EMERGENCY_STOP, SimStatus.TIMEOUT):
            self.hdr_status.setObjectName("StatusBadgeError")
        else:
            self.hdr_status.setObjectName("StatusBadgeIdle")
        self.hdr_status.style().unpolish(self.hdr_status)
        self.hdr_status.style().polish(self.hdr_status)


def _load_stylesheet() -> str:
    qss_path = get_bundle_dir() / "assets" / "styles" / "dark_engineering.qss"
    if qss_path.is_file():
        return qss_path.read_text(encoding="utf-8")
    return ""


def launch_gui(config: AppConfig, data_dir: Path) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    qss = _load_stylesheet()
    if qss:
        app.setStyleSheet(qss)
    window = MainWindow(config, data_dir)
    window.show()
    logger.info("Launched Multi-Sensor Fusion 3D Simulator MainWindow")
    return int(app.exec())

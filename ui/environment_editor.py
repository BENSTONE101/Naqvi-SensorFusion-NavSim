"""Interactive visual Environment Editor for static/dynamic obstacles and randomization."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.environment import (
    ENVIRONMENT_PRESETS,
    Environment,
    RandomizerSettings,
    create_preset_environment,
)
from core.obstacles import VALID_MOVEMENT_MODES, VALID_SHAPES, Obstacle
from core.simulation_engine import SimulationSnapshot
from storage.exporters import export_environment_map_image
from ui.simulation_canvas import SimulationCanvas


class EnvironmentEditorView(QWidget):
    """Visual arena editor: add, drag, resize, toggle dynamics, randomize, save/load."""

    environment_changed = Signal()

    def __init__(self, environment: Environment, data_dir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._env = environment
        self._data_dir = data_dir
        self._selected_id: str | None = None
        self._updating_fields = False
        self._build_ui()

    def set_environment_ref(self, environment: Environment) -> None:
        self._env = environment
        self._selected_id = None
        self.chk_global_dyn.blockSignals(True)
        self.chk_global_dyn.setChecked(self._env.dynamic_obstacles_enabled)
        self.chk_global_dyn.blockSignals(False)
        self._populate_inspector(None)

    def update_snapshot(self, snap: SimulationSnapshot) -> None:
        self.canvas.set_snapshot(snap)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # Top two-row compact toolbar (fits cleanly on 1366px+ laptop screens with zero clipping)
        bar = QFrame()
        bar.setObjectName("Card")
        bar_outer = QVBoxLayout(bar)
        bar_outer.setContentsMargins(10, 7, 10, 7)
        bar_outer.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(6)
        row1.addWidget(QLabel("Preset:"))
        self.preset_combo = QComboBox()
        for name in ENVIRONMENT_PRESETS:
            self.preset_combo.addItem(name.replace("_", " ").title(), name)
        cur_idx = self.preset_combo.findData(self._env.preset_name)
        self.preset_combo.setCurrentIndex(cur_idx if cur_idx >= 0 else 0)
        btn_load_preset = QPushButton("Load Preset")
        btn_load_preset.setObjectName("PrimaryButton")
        btn_load_preset.clicked.connect(self._on_load_preset)

        btn_add_circle = QPushButton("+ Circle")
        btn_add_circle.clicked.connect(lambda: self._add_obstacle("circle"))
        btn_add_rect = QPushButton("+ Rectangle")
        btn_add_rect.clicked.connect(lambda: self._add_obstacle("rectangle"))
        btn_add_poly = QPushButton("+ Polygon")
        btn_add_poly.clicked.connect(lambda: self._add_obstacle("polygon"))

        self.btn_set_start = QPushButton("Set Start")
        self.btn_set_start.setCheckable(True)
        self.btn_set_start.clicked.connect(lambda chk: self._toggle_point_tool("set_start", chk))

        self.btn_set_goal = QPushButton("Set Goal")
        self.btn_set_goal.setCheckable(True)
        self.btn_set_goal.clicked.connect(lambda chk: self._toggle_point_tool("set_goal", chk))

        for w in (
            self.preset_combo,
            btn_load_preset,
            btn_add_circle,
            btn_add_rect,
            btn_add_poly,
            self.btn_set_start,
            self.btn_set_goal,
        ):
            row1.addWidget(w)
        row1.addStretch()

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        self.chk_global_dyn = QCheckBox("Enable Dynamic Obstacles")
        self.chk_global_dyn.setChecked(self._env.dynamic_obstacles_enabled)
        self.chk_global_dyn.toggled.connect(self._on_global_dynamic_toggle)

        btn_export_img = QPushButton("Export Map Image (PNG / PDF / SVG)")
        btn_export_img.setObjectName("SuccessButton")
        btn_export_img.setToolTip(
            "Export high-resolution annotated arena schematic showing movable obstacle paths and full obstacle details table"
        )
        btn_export_img.clicked.connect(self.export_map_image)

        btn_save = QPushButton("Save JSON")
        btn_save.clicked.connect(self._on_save_json)
        btn_load = QPushButton("Load JSON")
        btn_load.clicked.connect(self._on_load_json)
        btn_clear = QPushButton("Clear")
        btn_clear.setObjectName("DangerButton")
        btn_clear.clicked.connect(self._on_clear_obstacles)

        row2.addWidget(self.chk_global_dyn)
        row2.addStretch()
        for w in (btn_export_img, btn_save, btn_load, btn_clear):
            row2.addWidget(w)

        bar_outer.addLayout(row1)
        bar_outer.addLayout(row2)
        root.addWidget(bar)

        # Main split: Canvas + Right Inspector/Randomizer
        body = QHBoxLayout()
        body.setSpacing(10)

        self.canvas = SimulationCanvas(editor_mode=True)
        self.canvas.setMinimumSize(420, 360)
        self.canvas.obstacle_selected.connect(self._on_canvas_select)
        self.canvas.obstacle_moved.connect(self._on_canvas_move)
        self.canvas.point_clicked.connect(self._on_canvas_point_clicked)
        body.addWidget(self.canvas, stretch=3)

        # Scrollable right side panel
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(310)
        panel = QWidget()
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(0, 0, 6, 0)
        pl.setSpacing(10)

        # Selected Obstacle Properties
        self.inspector_box = QGroupBox("Selected Obstacle Properties")
        form = QFormLayout(self.inspector_box)

        self.lbl_obs_id = QLabel("None (click an obstacle on canvas)")
        self.lbl_obs_id.setStyleSheet("color: #38bdf8; font-weight: 700;")

        self.cmb_shape = QComboBox()
        for s in VALID_SHAPES:
            self.cmb_shape.addItem(s.title(), s)
        self.cmb_shape.currentIndexChanged.connect(self._apply_inspector_changes)

        self.spn_x = self._dspin(0.2, 50.0, 0.1, 2.0)
        self.spn_y = self._dspin(0.2, 50.0, 0.1, 2.0)
        self.spn_angle = self._dspin(-180.0, 180.0, 5.0, 0.0)
        self.spn_radius = self._dspin(0.10, 4.0, 0.05, 0.45)
        self.spn_width = self._dspin(0.15, 8.0, 0.1, 0.90)
        self.spn_height = self._dspin(0.15, 8.0, 0.1, 0.60)

        self.cmb_mode = QComboBox()
        for m in VALID_MOVEMENT_MODES:
            self.cmb_mode.addItem(m.title(), m)
        self.cmb_mode.currentIndexChanged.connect(self._apply_inspector_changes)

        self.chk_dyn_item = QCheckBox("Obstacle Movement Enabled")
        self.chk_dyn_item.toggled.connect(self._apply_inspector_changes)

        self.spn_speed = self._dspin(0.0, 2.5, 0.05, 0.30)
        self.spn_dir = self._dspin(-180.0, 180.0, 10.0, 0.0)
        self.chk_loop = QCheckBox("Loop / Bounce Movement")
        self.chk_loop.toggled.connect(self._apply_inspector_changes)

        for spn in (
            self.spn_x,
            self.spn_y,
            self.spn_angle,
            self.spn_radius,
            self.spn_width,
            self.spn_height,
            self.spn_speed,
            self.spn_dir,
        ):
            spn.valueChanged.connect(self._apply_inspector_changes)

        form.addRow("ID:", self.lbl_obs_id)
        form.addRow("Shape:", self.cmb_shape)
        form.addRow("X (m):", self.spn_x)
        form.addRow("Y (m):", self.spn_y)
        form.addRow("Orientation (deg):", self.spn_angle)
        form.addRow("Radius (m):", self.spn_radius)
        form.addRow("Width (m):", self.spn_width)
        form.addRow("Height (m):", self.spn_height)
        form.addRow("Movement Mode:", self.cmb_mode)
        form.addRow(self.chk_dyn_item)
        form.addRow("Speed (m/s):", self.spn_speed)
        form.addRow("Direction (deg):", self.spn_dir)
        form.addRow(self.chk_loop)

        btn_row = QHBoxLayout()
        self.btn_dup = QPushButton("Duplicate")
        self.btn_dup.clicked.connect(self._on_duplicate_selected)
        self.btn_del = QPushButton("Delete")
        self.btn_del.setObjectName("DangerButton")
        self.btn_del.clicked.connect(self._on_delete_selected)
        btn_row.addWidget(self.btn_dup)
        btn_row.addWidget(self.btn_del)
        form.addRow(btn_row)
        pl.addWidget(self.inspector_box)

        # Randomizer Panel
        rand_box = QGroupBox("Randomize Environment")
        rf = QFormLayout(rand_box)
        self.spn_min_obs = QSpinBox()
        self.spn_min_obs.setRange(0, 60)
        self.spn_min_obs.setValue(6)
        self.spn_max_obs = QSpinBox()
        self.spn_max_obs.setRange(0, 60)
        self.spn_max_obs.setValue(14)
        self.spn_min_r = self._dspin(0.15, 2.0, 0.05, 0.25)
        self.spn_max_r = self._dspin(0.20, 2.5, 0.05, 0.65)
        self.spn_spacing = self._dspin(0.10, 3.0, 0.05, 0.55)
        self.spn_dyn_ratio = self._dspin(0.0, 1.0, 0.05, 0.25)
        self.spn_seed = QSpinBox()
        self.spn_seed.setRange(0, 999999)
        self.spn_seed.setValue(self._env.environment_seed)

        rf.addRow("Min Obstacles:", self.spn_min_obs)
        rf.addRow("Max Obstacles:", self.spn_max_obs)
        rf.addRow("Min Radius (m):", self.spn_min_r)
        rf.addRow("Max Radius (m):", self.spn_max_r)
        rf.addRow("Min Spacing (m):", self.spn_spacing)
        rf.addRow("Dynamic Ratio:", self.spn_dyn_ratio)
        rf.addRow("Random Seed:", self.spn_seed)

        btn_randomize = QPushButton("Randomize Environment")
        btn_randomize.setObjectName("PrimaryButton")
        btn_randomize.clicked.connect(self._on_randomize)
        rf.addRow(btn_randomize)
        pl.addWidget(rand_box)

        pl.addStretch()
        scroll.setWidget(panel)
        body.addWidget(scroll)
        root.addLayout(body, stretch=1)

        self._populate_inspector(None)

    @staticmethod
    def _dspin(low: float, high: float, step: float, val: float) -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setRange(low, high)
        sp.setSingleStep(step)
        sp.setDecimals(2)
        sp.setValue(val)
        return sp

    def _toggle_point_tool(self, tool: str, checked: bool) -> None:
        if tool == "set_start":
            self.btn_set_goal.setChecked(False)
        else:
            self.btn_set_start.setChecked(False)
        self.canvas.set_click_tool(tool if checked else "select")

    def _on_canvas_point_clicked(self, wx: float, wy: float) -> None:
        wx = max(0.4, min(self._env.width_m - 0.4, wx))
        wy = max(0.4, min(self._env.height_m - 0.4, wy))
        if self.btn_set_start.isChecked():
            self._env.start_pose.x = wx
            self._env.start_pose.y = wy
            self.btn_set_start.setChecked(False)
        elif self.btn_set_goal.isChecked():
            self._env.goal_xy = (wx, wy)
            self.btn_set_goal.setChecked(False)
        self.canvas.set_click_tool("select")
        self.environment_changed.emit()

    def _on_canvas_select(self, obs_id: str) -> None:
        self._selected_id = obs_id or None
        obs = self._env.get_obstacle(self._selected_id) if self._selected_id else None
        self._populate_inspector(obs)

    def _on_canvas_move(self, obs_id: str, nx: float, ny: float) -> None:
        obs = self._env.get_obstacle(obs_id)
        if obs is None:
            return
        obs.set_position(nx, ny, update_initial=True)
        self._populate_inspector(obs)
        self.environment_changed.emit()

    def _populate_inspector(self, obs: Obstacle | None) -> None:
        self._updating_fields = True
        enabled = obs is not None
        for w in (
            self.cmb_shape,
            self.spn_x,
            self.spn_y,
            self.spn_angle,
            self.spn_radius,
            self.spn_width,
            self.spn_height,
            self.cmb_mode,
            self.chk_dyn_item,
            self.spn_speed,
            self.spn_dir,
            self.chk_loop,
            self.btn_dup,
            self.btn_del,
        ):
            w.setEnabled(enabled)

        if obs is None:
            self.lbl_obs_id.setText("None (click an obstacle)")
        else:
            self.lbl_obs_id.setText(obs.obstacle_id)
            self.cmb_shape.setCurrentIndex(VALID_SHAPES.index(obs.shape))
            self.spn_x.setValue(obs.x)
            self.spn_y.setValue(obs.y)
            self.spn_angle.setValue(math.degrees(obs.angle_rad))
            self.spn_radius.setValue(obs.radius_m)
            self.spn_width.setValue(obs.width_m)
            self.spn_height.setValue(obs.height_m)
            self.cmb_mode.setCurrentIndex(VALID_MOVEMENT_MODES.index(obs.movement_mode))
            self.chk_dyn_item.setChecked(obs.dynamic_enabled)
            self.spn_speed.setValue(obs.speed_mps)
            self.spn_dir.setValue(math.degrees(obs.direction_rad))
            self.chk_loop.setChecked(obs.loop)
        self._updating_fields = False

    def _apply_inspector_changes(self) -> None:
        if self._updating_fields or not self._selected_id:
            return
        obs = self._env.get_obstacle(self._selected_id)
        if obs is None:
            return
        obs.shape = str(self.cmb_shape.currentData())
        obs.set_position(self.spn_x.value(), self.spn_y.value(), update_initial=True)
        obs.angle_rad = math.radians(self.spn_angle.value())
        obs.radius_m = self.spn_radius.value()
        obs.width_m = self.spn_width.value()
        obs.height_m = self.spn_height.value()
        obs.movement_mode = str(self.cmb_mode.currentData())
        obs.dynamic_enabled = self.chk_dyn_item.isChecked()
        obs.speed_mps = self.spn_speed.value()
        obs.direction_rad = math.radians(self.spn_dir.value())
        obs.loop = self.chk_loop.isChecked()
        if obs.shape == "polygon" and len(obs.local_vertices) < 3:
            r = obs.radius_m
            obs.local_vertices = [
                (r * math.cos(2 * math.pi * k / 5), r * math.sin(2 * math.pi * k / 5))
                for k in range(5)
            ]
        if obs.movement_mode == "circular" and obs.orbit_center is None:
            obs.orbit_center = (max(1.0, obs.x - obs.orbit_radius_m), obs.y)
        if obs.movement_mode == "waypoint" and len(obs.waypoints) < 2:
            obs.waypoints = [
                (obs.x, obs.y),
                (min(self._env.width_m - 0.8, obs.x + 1.8), obs.y),
            ]
        self.environment_changed.emit()

    def _add_obstacle(self, shape: str) -> None:
        obs_id = self._env.next_obstacle_id()
        cx = 0.5 * self._env.width_m
        cy = 0.5 * self._env.height_m
        obs = Obstacle(obstacle_id=obs_id, shape=shape, x=cx, y=cy, radius_m=0.45, width_m=0.95, height_m=0.60)
        self._env.add_obstacle(obs)
        self._selected_id = obs_id
        self.canvas.set_selected_obstacle(obs_id)
        self._populate_inspector(obs)
        self.environment_changed.emit()

    def _on_duplicate_selected(self) -> None:
        if not self._selected_id:
            return
        dup = self._env.duplicate_obstacle(self._selected_id)
        if dup is not None:
            self._selected_id = dup.obstacle_id
            self.canvas.set_selected_obstacle(dup.obstacle_id)
            self._populate_inspector(dup)
            self.environment_changed.emit()

    def _on_delete_selected(self) -> None:
        if not self._selected_id:
            return
        self._env.remove_obstacle(self._selected_id)
        self._selected_id = None
        self.canvas.set_selected_obstacle(None)
        self._populate_inspector(None)
        self.environment_changed.emit()

    def _on_global_dynamic_toggle(self, enabled: bool) -> None:
        self._env.dynamic_obstacles_enabled = enabled
        self.environment_changed.emit()

    def _on_load_preset(self) -> None:
        preset = str(self.preset_combo.currentData())
        new_env = create_preset_environment(
            preset,
            width_m=self._env.width_m,
            height_m=self._env.height_m,
            seed=self.spn_seed.value(),
        )
        self._env.start_pose = new_env.start_pose
        self._env.goal_xy = new_env.goal_xy
        self._env.obstacles = new_env.obstacles
        self._env.preset_name = new_env.preset_name
        self._env.environment_seed = new_env.environment_seed
        self._selected_id = None
        self.canvas.set_selected_obstacle(None)
        self._populate_inspector(None)
        self.environment_changed.emit()

    def _on_randomize(self) -> None:
        min_c = min(self.spn_min_obs.value(), self.spn_max_obs.value())
        max_c = max(self.spn_min_obs.value(), self.spn_max_obs.value())
        min_r = min(self.spn_min_r.value(), self.spn_max_r.value())
        max_r = max(self.spn_min_r.value(), self.spn_max_r.value())
        settings = RandomizerSettings(
            min_obstacles=min_c,
            max_obstacles=max_c,
            min_radius_m=min_r,
            max_radius_m=max_r,
            min_spacing_m=self.spn_spacing.value(),
            dynamic_ratio=self.spn_dyn_ratio.value(),
            seed=self.spn_seed.value(),
        )
        self._env.randomize_obstacles(settings)
        self._selected_id = None
        self.canvas.set_selected_obstacle(None)
        self._populate_inspector(None)
        self.environment_changed.emit()

    def _on_clear_obstacles(self) -> None:
        self._env.obstacles.clear()
        self._selected_id = None
        self.canvas.set_selected_obstacle(None)
        self._populate_inspector(None)
        self.environment_changed.emit()

    def export_map_image(self, *, auto_path: bool = False) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_file = self._data_dir / "exports" / f"arena_map_{self._env.preset_name}_{ts}.png"
        if auto_path:
            out_path = default_file
        else:
            selected, _ = QFileDialog.getSaveFileName(
                self,
                "Export Arena Map & Obstacle Details Image",
                str(default_file),
                "PNG Image (*.png);;PDF Vector (*.pdf);;SVG Vector (*.svg)",
            )
            if not selected:
                return "Map image export cancelled."
            out_path = Path(selected)
        saved = export_environment_map_image(self._env, out_path)
        msg = f"Exported arena map & obstacle details image to:\n{saved}"
        if not auto_path:
            QMessageBox.information(self, "Map Image Exported", msg)
        return msg

    def _on_save_json(self) -> None:
        default_dir = str(self._data_dir / "environments")
        path, _ = QFileDialog.getSaveFileName(self, "Save Environment", default_dir, "JSON Files (*.json)")
        if path:
            self._env.save_json(Path(path))

    def _on_load_json(self) -> None:
        default_dir = str(self._data_dir / "environments")
        path, _ = QFileDialog.getOpenFileName(self, "Load Environment", default_dir, "JSON Files (*.json)")
        if not path:
            return
        try:
            loaded = Environment.load_json(Path(path))
        except Exception as exc:
            QMessageBox.warning(self, "Load Failed", f"Could not load environment:\n{exc}")
            return
        self._env.width_m = loaded.width_m
        self._env.height_m = loaded.height_m
        self._env.start_pose = loaded.start_pose
        self._env.goal_xy = loaded.goal_xy
        self._env.obstacles = loaded.obstacles
        self._env.dynamic_obstacles_enabled = loaded.dynamic_obstacles_enabled
        self._env.preset_name = loaded.preset_name
        self._env.environment_seed = loaded.environment_seed
        self._selected_id = None
        self._populate_inspector(None)
        self.environment_changed.emit()

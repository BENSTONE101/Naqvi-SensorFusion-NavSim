"""Main 3D Simulation Workspace styled after the conference paper interface.

Left panel: Robot Status + Battery, 6 Sensor Fusion Mode buttons + individual
sensor enable/disable toggles, 4 Live Sensor metric cards, Navigation stats,
and Quick Goals (Point A–D, Base, Stop).
Center: Interactive 3D Warehouse Viewport with Follow / Top-down / Free / Orbit
camera bar and playback controls.
Right panel: Integrated offline Robot Assistant Chatbot.
"""

from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from chatbot.chatbot_engine import ChatbotEngine
from core.simulation_engine import SimStatus, SimulationSnapshot
from ui.chatbot_panel import ChatbotPanel
from ui.simulation_canvas_3d import SimulationCanvas3D

SPEED_OPTIONS: list[tuple[str, float]] = [
    ("0.25x", 0.25),
    ("0.5x", 0.5),
    ("1x", 1.0),
    ("2x", 2.0),
    ("5x", 5.0),
]

PAPER_MODES: tuple[str, ...] = ("LiDAR", "Ultrasonic", "Depth", "L+U", "L+D", "All")


class SimulationView(QWidget):
    """Paper-faithful 3D autonomous navigation simulator with integrated chatbot."""

    start_requested = Signal()
    pause_requested = Signal()
    resume_requested = Signal()
    stop_requested = Signal()
    reset_requested = Signal()
    emergency_stop_requested = Signal()
    speed_changed = Signal(float)
    sensor_toggled = Signal(str, bool)
    paper_mode_selected = Signal(str)
    destination_selected = Signal(str)
    chatbot_mutated = Signal()

    def __init__(self, chatbot: ChatbotEngine, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.chatbot = chatbot
        self._syncing = False
        self._mode_buttons: dict[str, QPushButton] = {}
        self._cam_buttons: dict[str, QPushButton] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # ================= LEFT SIDEBAR (Status, Fusion Modes, Live Sensors, Quick Goals) =================
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left_scroll.setFixedWidth(296)
        left_widget = QWidget()
        left = QVBoxLayout(left_widget)
        left.setContentsMargins(4, 2, 8, 2)
        left.setSpacing(9)

        # 1. ROBOT STATUS
        left.addWidget(self._section_header("ROBOT STATUS"))
        status_card = QFrame()
        status_card.setObjectName("Card")
        sc = QGridLayout(status_card)
        sc.setContentsMargins(10, 8, 10, 8)
        sc.setVerticalSpacing(5)

        self.lbl_state = QLabel("IDLE")
        self.lbl_state.setStyleSheet("font-family: Consolas; font-weight: 700; color: #38bdf8;")
        self.lbl_pos = QLabel("12.0, 9.0")
        self.lbl_heading = QLabel("0°")
        self.lbl_speed = QLabel("0.00 m/s")
        self.lbl_dest = QLabel("A")
        self.lbl_battery = QLabel("100%")
        for lbl in (self.lbl_pos, self.lbl_heading, self.lbl_speed, self.lbl_dest, self.lbl_battery):
            lbl.setStyleSheet("font-family: Consolas; font-weight: 600; color: #e2e8f0;")
            lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.lbl_state.setAlignment(Qt.AlignmentFlag.AlignRight)

        rows = [
            ("State", self.lbl_state),
            ("Position", self.lbl_pos),
            ("Heading", self.lbl_heading),
            ("Speed", self.lbl_speed),
            ("Destination", self.lbl_dest),
            ("Battery", self.lbl_battery),
        ]
        for r_i, (k, v_lbl) in enumerate(rows):
            kl = QLabel(k)
            kl.setObjectName("SubtleLabel")
            sc.addWidget(kl, r_i, 0)
            sc.addWidget(v_lbl, r_i, 1)

        self.battery_bar = QProgressBar()
        self.battery_bar.setRange(0, 100)
        self.battery_bar.setValue(100)
        self.battery_bar.setTextVisible(False)
        self.battery_bar.setFixedHeight(6)
        self.battery_bar.setStyleSheet(
            "QProgressBar { background: #1e293b; border-radius: 3px; border: none; }"
            "QProgressBar::chunk { background: #10b981; border-radius: 3px; }"
        )
        sc.addWidget(self.battery_bar, len(rows), 0, 1, 2)
        left.addWidget(status_card)

        # 2. SENSOR FUSION MODE (6 paper buttons + individual disable toggles)
        left.addWidget(self._section_header("SENSOR FUSION MODE"))
        mode_grid = QGridLayout()
        mode_grid.setSpacing(5)
        for idx, mode in enumerate(PAPER_MODES):
            btn = QPushButton(mode)
            btn.setCheckable(True)
            btn.setStyleSheet("padding: 5px 4px; font-size: 11px;")
            btn.clicked.connect(lambda _=False, m=mode: self.paper_mode_selected.emit(m))
            self._mode_buttons[mode] = btn
            mode_grid.addWidget(btn, idx // 3, idx % 3)
        left.addLayout(mode_grid)

        # Individual sensor checkboxes (allows disabling ANY sensor directly!)
        toggles_card = QFrame()
        toggles_card.setObjectName("Card")
        tg = QGridLayout(toggles_card)
        tg.setContentsMargins(8, 6, 8, 6)
        self.chk_lidar = QCheckBox("LiDAR")
        self.chk_ultrasonic = QCheckBox("Ultrasonic")
        self.chk_depth = QCheckBox("Depth")
        self.chk_imu = QCheckBox("IMU")
        self._sensor_checks = {
            "lidar": self.chk_lidar,
            "ultrasonic": self.chk_ultrasonic,
            "depth_camera": self.chk_depth,
            "imu": self.chk_imu,
        }
        for i, (k, chk) in enumerate(self._sensor_checks.items()):
            chk.toggled.connect(lambda checked, key=k: self._on_sensor_checkbox(key, checked))
            tg.addWidget(chk, i // 2, i % 2)
        btn_disable_all = QPushButton("Disable All Sensors")
        btn_disable_all.setStyleSheet("font-size: 11px; padding: 4px;")
        btn_disable_all.clicked.connect(self._disable_all_sensors)
        tg.addWidget(btn_disable_all, 2, 0, 1, 2)
        left.addWidget(toggles_card)

        # 3. LIVE SENSORS (4 sleek metric cards matching paper screenshot)
        left.addWidget(self._section_header("LIVE SENSORS"))
        live_grid = QGridLayout()
        live_grid.setSpacing(6)
        c_l, self.val_lidar, self.sub_lidar = self._sensor_tile("LiDAR 360°")
        c_u, self.val_us, self.sub_us = self._sensor_tile("Ultrasonic")
        c_d, self.val_depth, self.sub_depth = self._sensor_tile("Depth Cam")
        c_f, self.val_fusion, self.sub_fusion = self._sensor_tile("Fusion")
        live_grid.addWidget(c_l, 0, 0)
        live_grid.addWidget(c_u, 0, 1)
        live_grid.addWidget(c_d, 1, 0)
        live_grid.addWidget(c_f, 1, 1)
        left.addLayout(live_grid)

        # 4. NAVIGATION STATS
        left.addWidget(self._section_header("NAVIGATION"))
        nav_card = QFrame()
        nav_card.setObjectName("Card")
        ng = QGridLayout(nav_card)
        ng.setContentsMargins(10, 8, 10, 8)
        ng.setVerticalSpacing(4)
        self.lbl_path_len = QLabel("0.0 m")
        self.lbl_remaining = QLabel("0.0 m")
        self.lbl_detections = QLabel("0")
        self.lbl_replans = QLabel("0")
        self.lbl_collisions = QLabel("0")
        self.lbl_elapsed = QLabel("0.00 s")
        for lbl in (
            self.lbl_path_len,
            self.lbl_remaining,
            self.lbl_detections,
            self.lbl_replans,
            self.lbl_collisions,
            self.lbl_elapsed,
        ):
            lbl.setStyleSheet("font-family: Consolas; font-weight: 600; color: #e2e8f0;")
            lbl.setAlignment(Qt.AlignmentFlag.AlignRight)

        for r_i, (k, v) in enumerate(
            (
                ("Path length", self.lbl_path_len),
                ("Remaining", self.lbl_remaining),
                ("Detections", self.lbl_detections),
                ("Replans", self.lbl_replans),
                ("Collisions", self.lbl_collisions),
                ("Sim time", self.lbl_elapsed),
            )
        ):
            kl = QLabel(k)
            kl.setObjectName("SubtleLabel")
            ng.addWidget(kl, r_i, 0)
            ng.addWidget(v, r_i, 1)
        left.addWidget(nav_card)

        # 5. QUICK GOALS (Point A, B, C, D, Base, Stop — matching paper screenshot!)
        left.addWidget(self._section_header("QUICK GOALS"))
        goals_grid = QGridLayout()
        goals_grid.setSpacing(5)
        for i, pt in enumerate(("A", "B", "C", "D")):
            b = QPushButton(f"Point {pt}")
            b.setStyleSheet("padding: 5px; font-size: 11px;")
            b.clicked.connect(lambda _=False, p=pt: self.destination_selected.emit(p))
            goals_grid.addWidget(b, 0, i)
        btn_base = QPushButton("Base")
        btn_base.clicked.connect(lambda: self.destination_selected.emit("Base"))
        btn_stop_goal = QPushButton("Stop")
        btn_stop_goal.setObjectName("DangerButton")
        btn_stop_goal.clicked.connect(self.stop_requested)
        goals_grid.addWidget(btn_base, 1, 0, 1, 2)
        goals_grid.addWidget(btn_stop_goal, 1, 2, 1, 2)
        left.addLayout(goals_grid)

        left.addStretch()
        left_scroll.setWidget(left_widget)
        root.addWidget(left_scroll)

        # ================= CENTER: 3D CAMERA BAR + INTERACTIVE 3D VIEWPORT =================
        center = QVBoxLayout()
        center.setSpacing(6)

        cam_bar = QFrame()
        cam_bar.setObjectName("Card")
        cb = QHBoxLayout(cam_bar)
        cb.setContentsMargins(8, 6, 8, 6)
        cb.setSpacing(6)

        for label, mode_key in (
            ("Follow", "follow"),
            ("Top-down", "topdown"),
            ("Free", "free"),
            ("Orbit", "orbit"),
        ):
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setStyleSheet("padding: 4px 10px; font-size: 12px;")
            btn.clicked.connect(lambda _=False, mk=mode_key: self.set_camera_mode(mk))
            self._cam_buttons[mode_key] = btn
            cb.addWidget(btn)
        self._cam_buttons["free"].setChecked(True)

        cb.addSpacing(8)
        self.btn_start = QPushButton("Start")
        self.btn_start.setObjectName("SuccessButton")
        self.btn_start.clicked.connect(self.start_requested)
        self.btn_pause = QPushButton("Pause")
        self.btn_pause.clicked.connect(self.pause_requested)
        self.btn_resume = QPushButton("Resume")
        self.btn_resume.setObjectName("PrimaryButton")
        self.btn_resume.clicked.connect(self.resume_requested)
        self.btn_reset = QPushButton("Reset")
        self.btn_reset.clicked.connect(self.reset_requested)

        self.speed_combo = QComboBox()
        for txt, mult in SPEED_OPTIONS:
            self.speed_combo.addItem(txt, mult)
        self.speed_combo.setCurrentIndex(2)
        self.speed_combo.currentIndexChanged.connect(self._on_speed_combo)

        for w in (self.btn_start, self.btn_pause, self.btn_resume, self.btn_reset, self.speed_combo):
            cb.addWidget(w)
        cb.addStretch()

        self.chk_rays = QCheckBox("Rays")
        self.chk_rays.setChecked(True)
        self.chk_path = QCheckBox("Path")
        self.chk_path.setChecked(True)
        self.chk_occ = QCheckBox("Occ Grid")
        self.chk_occ.setChecked(False)
        self.chk_labels = QCheckBox("Labels")
        self.chk_labels.setChecked(False)
        for chk in (self.chk_rays, self.chk_path, self.chk_occ, self.chk_labels):
            chk.toggled.connect(self._sync_layer_toggles)
            cb.addWidget(chk)

        center.addWidget(cam_bar)

        self.canvas_3d = SimulationCanvas3D()
        center.addWidget(self.canvas_3d, stretch=1)
        root.addLayout(center, stretch=1)

        # ================= RIGHT PANEL: INTEGRATED ROBOT ASSISTANT CHATBOT =================
        self.chatbot_panel = ChatbotPanel(self.chatbot)
        self.chatbot_panel.setFixedWidth(310)
        self.chatbot_panel.command_executed.connect(self.chatbot_mutated)
        root.addWidget(self.chatbot_panel)

    @property
    def canvas(self) -> SimulationCanvas3D:
        return self.canvas_3d

    def _section_header(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet("font-size: 10px; font-weight: 700; color: #64748b; letter-spacing: 0.8px;")
        return lbl

    def _sensor_tile(self, title: str) -> tuple[QFrame, QLabel, QLabel]:
        f = QFrame()
        f.setObjectName("Card")
        fl = QVBoxLayout(f)
        fl.setContentsMargins(8, 6, 8, 6)
        fl.setSpacing(2)
        t = QLabel(title)
        t.setStyleSheet("font-size: 10px; color: #94a3b8; font-weight: 600;")
        v = QLabel("—")
        v.setStyleSheet("font-family: Consolas; font-size: 13px; font-weight: 700; color: #f8fafc;")
        s = QLabel("OFF")
        s.setStyleSheet("font-size: 9px; color: #64748b;")
        fl.addWidget(t)
        fl.addWidget(v)
        fl.addWidget(s)
        return f, v, s

    def set_camera_mode(self, mode_key: str) -> None:
        self.canvas_3d.set_camera_mode(mode_key)
        for k, b in self._cam_buttons.items():
            b.setChecked(k == mode_key)

    def _on_speed_combo(self, idx: int) -> None:
        mult = float(self.speed_combo.itemData(idx))
        self.canvas_3d.speed_label = self.speed_combo.itemText(idx)
        self.speed_changed.emit(mult)

    def _on_sensor_checkbox(self, key: str, checked: bool) -> None:
        if not self._syncing:
            self.sensor_toggled.emit(key, checked)

    def _disable_all_sensors(self) -> None:
        for key in ("lidar", "depth_camera", "ultrasonic", "imu"):
            self.sensor_toggled.emit(key, False)

    def _sync_layer_toggles(self) -> None:
        self.canvas_3d.show_sensor_rays = self.chk_rays.isChecked()
        self.canvas_3d.show_planned_path = self.chk_path.isChecked()
        self.canvas_3d.show_occupancy_grid = self.chk_occ.isChecked()
        self.canvas_3d.show_obstacle_labels = self.chk_labels.isChecked()
        self.canvas_3d.update()

    def update_snapshot(self, snap: SimulationSnapshot) -> None:
        self.canvas_3d.set_snapshot(snap)

        # Robot status
        state_txt = "NAVIGATING" if snap.status == SimStatus.RUNNING else snap.status.value
        self.lbl_state.setText(state_txt)
        if snap.status == SimStatus.RUNNING or snap.status == SimStatus.COMPLETED:
            self.lbl_state.setStyleSheet("font-family: Consolas; font-weight: 700; color: #10b981;")
        elif snap.status in (SimStatus.COLLISION, SimStatus.EMERGENCY_STOP, SimStatus.TIMEOUT):
            self.lbl_state.setStyleSheet("font-family: Consolas; font-weight: 700; color: #ef4444;")
        else:
            self.lbl_state.setStyleSheet("font-family: Consolas; font-weight: 700; color: #38bdf8;")

        self.lbl_pos.setText(f"{snap.true_pose.x:.1f}, {snap.true_pose.y:.1f}")
        self.lbl_heading.setText(f"{(math.degrees(snap.true_pose.theta) % 360):.0f}°")
        self.lbl_speed.setText(f"{snap.v_mps:.2f} m/s")
        self.lbl_dest.setText(snap.destination_name)
        bat = int(round(snap.battery_pct))
        self.lbl_battery.setText(f"{bat}%")
        self.battery_bar.setValue(bat)

        # Sync sensor fusion mode buttons & individual checkboxes
        self._syncing = True
        for mode, btn in self._mode_buttons.items():
            active = mode == snap.paper_fusion_mode
            btn.setChecked(active)
            btn.setObjectName("PrimaryButton" if active else "")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        flags = dict(snap.sensor_flags)
        for key, chk in self._sensor_checks.items():
            chk.setChecked(flags.get(key, False))
        self._syncing = False

        # Live sensor cards (forward-hemisphere nearest ranges; rear isolated)
        fmt = lambda d: f"{d:.2f} m" if math.isfinite(d) else "Clear"
        self.val_lidar.setText(fmt(snap.nearest_lidar_m) if flags.get("lidar") else "OFF")
        self.sub_lidar.setText(f"OK • {snap.lidar_ray_count} rays" if flags.get("lidar") else "Disabled")
        self.val_us.setText(fmt(snap.nearest_ultrasonic_m) if flags.get("ultrasonic") else "OFF")
        self.sub_us.setText("Sensors OK" if flags.get("ultrasonic") else "Disabled")
        self.val_depth.setText(fmt(snap.nearest_depth_m) if flags.get("depth_camera") else "OFF")
        self.sub_depth.setText(f"OK • {snap.depth_ray_count}-ray 2D" if flags.get("depth_camera") else "Disabled")
        self.val_fusion.setText(fmt(snap.decision_fused_m))
        self.sub_fusion.setText(f"Conf: {snap.decision_confidence * 100:.0f}% • {snap.paper_fusion_mode}")

        # Navigation stats
        self.lbl_path_len.setText(f"{snap.planned_path_length_m:.1f} m")
        self.lbl_remaining.setText(f"{snap.goal_distance_m:.1f} m")
        self.lbl_detections.setText(str(snap.total_detections))
        self.lbl_replans.setText(str(snap.replanning_count))
        self.lbl_collisions.setText(str(snap.collision_count))
        self.lbl_elapsed.setText(f"{snap.sim_time_s:.2f} s")

        self.btn_pause.setEnabled(snap.status == SimStatus.RUNNING)
        self.btn_resume.setEnabled(snap.status == SimStatus.PAUSED)

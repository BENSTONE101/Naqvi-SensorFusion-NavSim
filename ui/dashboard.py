"""Dashboard overview view displaying live simulator status and quick actions."""

from __future__ import annotations

import math

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.simulation_engine import SimulationSnapshot


class DashboardView(QWidget):
    """Engineering summary cards with quick navigation shortcuts."""

    navigate_requested = Signal(str)
    start_sim_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _make_card(self, title: str, initial: str, subtitle: str) -> tuple[QFrame, QLabel, QLabel]:
        card = QFrame()
        card.setObjectName("Card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 12)
        t = QLabel(title)
        t.setObjectName("SubtleLabel")
        v = QLabel(initial)
        v.setObjectName("MetricValue")
        s = QLabel(subtitle)
        s.setObjectName("SubtleLabel")
        s.setWordWrap(True)
        lay.addWidget(t)
        lay.addWidget(v)
        lay.addWidget(s)
        return card, v, s

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(14)

        title = QLabel("Engineering Dashboard")
        title.setObjectName("SectionTitle")
        sub = QLabel(
            "Real-time multi-sensor autonomous mobile robot simulator — "
            "Phases 1–4 active (Kinematics, Dynamic Obstacles, Visual Editor & Live Simulation)."
        )
        sub.setObjectName("SubtleLabel")
        root.addWidget(title)
        root.addWidget(sub)

        grid = QGridLayout()
        grid.setSpacing(12)

        c1, self.val_status, self.sub_status = self._make_card("Simulation Status", "IDLE", "Navigation state: READY")
        c2, self.val_config, self.sub_config = self._make_card("Sensor Configuration", "C6", "Active sensors")
        c3, self.val_pose, self.sub_pose = self._make_card("Robot Pose", "(1.00, 1.00) m", "Heading: 0.0 deg")
        c4, self.val_goal, self.sub_goal = self._make_card("Destination & Distance", "0.00 m", "Goal: (10.5, 8.5)")
        c5, self.val_obs, self.sub_obs = self._make_card("Arena Obstacles", "0", "0 static / 0 dynamic")
        c6, self.val_time, self.sub_time = self._make_card("Simulation Time", "0.00 s", "Path length: 0.00 m")

        grid.addWidget(c1, 0, 0)
        grid.addWidget(c2, 0, 1)
        grid.addWidget(c3, 0, 2)
        grid.addWidget(c4, 1, 0)
        grid.addWidget(c5, 1, 1)
        grid.addWidget(c6, 1, 2)
        root.addLayout(grid)

        actions = QFrame()
        actions.setObjectName("Card")
        al = QHBoxLayout(actions)
        al.setContentsMargins(14, 12, 14, 12)
        al.setSpacing(10)

        btn_open_sim = QPushButton("Open Live Simulation")
        btn_open_sim.setObjectName("PrimaryButton")
        btn_open_sim.clicked.connect(lambda: self.navigate_requested.emit("Simulation"))

        btn_start_now = QPushButton("Start Simulation Now")
        btn_start_now.setObjectName("SuccessButton")
        btn_start_now.clicked.connect(self.start_sim_requested)

        btn_editor = QPushButton("Open Environment Editor")
        btn_editor.clicked.connect(lambda: self.navigate_requested.emit("Environment Editor"))

        al.addWidget(btn_open_sim)
        al.addWidget(btn_start_now)
        al.addWidget(btn_editor)
        al.addStretch()
        root.addWidget(actions)

        root.addStretch()

    def update_snapshot(self, snap: SimulationSnapshot) -> None:
        self.val_status.setText(snap.status.value)
        self.sub_status.setText(f"Navigation state: {snap.nav_state}")
        self.val_config.setText(snap.config_id)
        self.sub_config.setText(", ".join(snap.active_sensors))
        self.val_pose.setText(f"({snap.true_pose.x:.2f}, {snap.true_pose.y:.2f}) m")
        self.sub_pose.setText(
            f"Heading: {math.degrees(snap.true_pose.theta):.1f} deg | v={snap.v_mps:.2f} m/s"
        )
        self.val_goal.setText(f"{snap.goal_distance_m:.2f} m")
        self.sub_goal.setText(f"Goal: ({snap.goal_xy[0]:.2f}, {snap.goal_xy[1]:.2f}) m")
        self.val_obs.setText(str(len(snap.obstacles)))
        self.sub_obs.setText(f"{snap.static_obstacle_count} static / {snap.dynamic_obstacle_count} dynamic")
        self.val_time.setText(f"{snap.sim_time_s:.2f} s")
        self.sub_time.setText(f"Path length: {snap.path_length_m:.2f} m | Min clr: {snap.min_clearance_m:.2f} m")

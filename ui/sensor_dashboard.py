"""Sensor Monitoring Dashboard displaying raw vs. fused telemetry and live toggles."""

from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.simulation_engine import SimulationSnapshot


class SensorDashboardView(QWidget):
    """Real-time sensor status, raw vs. fused telemetry, live parameter tuning & replan log."""

    sensor_toggled = Signal(str, bool)
    parameter_changed = Signal(str, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._syncing = False
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        title = QLabel("Sensor Monitoring & Live Controls")
        title.setObjectName("SectionTitle")
        sub = QLabel(
            "Enable or disable any sensor in real time. Measurements shown are simulated sensor outputs "
            "with calibrated noise, bias/drift, and dropout — clearly separated from ground truth."
        )
        sub.setObjectName("SubtleLabel")
        sub.setWordWrap(True)
        root.addWidget(title)
        root.addWidget(sub)

        # Live Individual Sensor Enable/Disable bar
        toggle_box = QGroupBox("Individual Sensor Enable / Disable Controls")
        tl = QHBoxLayout(toggle_box)
        self.chk_lidar = QCheckBox("LiDAR (RPLIDAR A1 — 360°)")
        self.chk_depth = QCheckBox("Depth Camera (RealSense D435 — 2D Raycast)")
        self.chk_us = QCheckBox("Ultrasonic Array (HC-SR04 — 6 Cones)")
        self.chk_imu = QCheckBox("IMU (MPU-6050 — Gyro + Accel)")

        self._sensor_checks = {
            "lidar": self.chk_lidar,
            "depth_camera": self.chk_depth,
            "ultrasonic": self.chk_us,
            "imu": self.chk_imu,
        }
        for key, chk in self._sensor_checks.items():
            chk.toggled.connect(lambda checked, k=key: self._on_toggle(k, checked))
            tl.addWidget(chk)
        tl.addStretch()
        root.addWidget(toggle_box)

        # Sensor health & statistics table
        self.table = QTableWidget(4, 7)
        self.table.setHorizontalHeaderLabels(
            ["Sensor", "Status", "Valid", "Invalid", "Dropouts", "Availability", "Mean Abs Error"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setMaximumHeight(195)
        root.addWidget(self.table)

        # Bottom split: Fusion Summary + IMU Live Telemetry
        bottom = QHBoxLayout()
        bottom.setSpacing(12)

        fusion_box = QGroupBox("Multi-Sensor Fusion Output (Inverse-Variance + Sector Gating)")
        ff = QFormLayout(fusion_box)
        self.lbl_cfg = QLabel("C6")
        self.lbl_raw = QLabel("0")
        self.lbl_fused = QLabel("0")
        self.lbl_fwd = QLabel("0")
        self.lbl_min_fwd = QLabel("inf")
        self.lbl_min_rear = QLabel("inf")
        self.lbl_conf = QLabel("0.00")
        self.lbl_outliers = QLabel("0")
        self.lbl_low_conf = QLabel("0")
        self.lbl_est_pose = QLabel("(0.00, 0.00, 0.0°)")
        for lbl in (
            self.lbl_cfg,
            self.lbl_raw,
            self.lbl_fused,
            self.lbl_fwd,
            self.lbl_min_fwd,
            self.lbl_min_rear,
            self.lbl_conf,
            self.lbl_outliers,
            self.lbl_low_conf,
            self.lbl_est_pose,
        ):
            lbl.setStyleSheet("font-family: Consolas; font-weight: 600; color: #38bdf8;")

        ff.addRow("Active Configuration:", self.lbl_cfg)
        ff.addRow("Raw Valid Range Hits:", self.lbl_raw)
        ff.addRow("Fused Obstacle Sectors:", self.lbl_fused)
        ff.addRow("Forward Avoidance Detections:", self.lbl_fwd)
        ff.addRow("Nearest Forward (Used for Nav):", self.lbl_min_fwd)
        ff.addRow("Nearest Rear (Isolated):", self.lbl_min_rear)
        ff.addRow("Mean Fusion Confidence:", self.lbl_conf)
        ff.addRow("Mahalanobis Outliers Rejected:", self.lbl_outliers)
        ff.addRow("Low-Confidence Filtered (C < Thresh):", self.lbl_low_conf)
        ff.addRow("Fused Pose Estimate:", self.lbl_est_pose)
        bottom.addWidget(fusion_box)

        imu_box = QGroupBox("MPU-6050 IMU & Live Replanning Log")
        imf = QFormLayout(imu_box)
        self.lbl_imu_state = QLabel("OFF")
        self.lbl_imu_ax = QLabel("—")
        self.lbl_imu_ay = QLabel("—")
        self.lbl_imu_az = QLabel("—")
        self.lbl_imu_wz = QLabel("—")
        self.lbl_imu_bias = QLabel("—")
        for lbl in (
            self.lbl_imu_state,
            self.lbl_imu_ax,
            self.lbl_imu_ay,
            self.lbl_imu_az,
            self.lbl_imu_wz,
            self.lbl_imu_bias,
        ):
            lbl.setStyleSheet("font-family: Consolas; font-weight: 600; color: #34d399;")

        imf.addRow("IMU Status:", self.lbl_imu_state)
        imf.addRow("Accel X / Y / Z:", self.lbl_imu_ax)
        imf.addRow("Gyro Yaw Rate (rad/s):", self.lbl_imu_wz)
        imf.addRow("Current Gyro Bias:", self.lbl_imu_bias)
        self.replan_list = QListWidget()
        self.replan_list.setMaximumHeight(110)
        imf.addRow("Recent Replans:", self.replan_list)
        bottom.addWidget(imu_box)

        # Live Fusion & Navigation Tuning Box (no source code edits required!)
        tune_box = QGroupBox("Live Fusion, Sensor & Replanning Parameters")
        tf = QFormLayout(tune_box)

        self.spn_conf_thresh = QDoubleSpinBox()
        self.spn_conf_thresh.setRange(0.0, 0.95)
        self.spn_conf_thresh.setSingleStep(0.05)
        self.spn_conf_thresh.setValue(0.25)
        self.spn_conf_thresh.setToolTip("Detections with C < threshold are rejected before navigation")
        self.spn_conf_thresh.valueChanged.connect(lambda v: self.parameter_changed.emit("min_confidence_threshold", float(v)))

        self.spn_cooldown = QDoubleSpinBox()
        self.spn_cooldown.setRange(0.10, 5.0)
        self.spn_cooldown.setSingleStep(0.10)
        self.spn_cooldown.setValue(0.60)
        self.spn_cooldown.setToolTip("Minimum seconds between non-emergency A* replans")
        self.spn_cooldown.valueChanged.connect(lambda v: self.parameter_changed.emit("replan_cooldown_s", float(v)))

        self.spn_decay = QDoubleSpinBox()
        self.spn_decay.setRange(0.0, 2.0)
        self.spn_decay.setSingleStep(0.05)
        self.spn_decay.setValue(0.15)
        self.spn_decay.setToolTip("Exponential log-odds decay rate (1/s) clearing stale dynamic obstacles")
        self.spn_decay.valueChanged.connect(lambda v: self.parameter_changed.emit("occ_decay_rate", float(v)))

        self.spn_depth_rays = QSpinBox()
        self.spn_depth_rays.setRange(5, 91)
        self.spn_depth_rays.setSingleStep(2)
        self.spn_depth_rays.setValue(15)
        self.spn_depth_rays.setToolTip("Number of 2D planar raycasts approximating the depth camera (e.g. 15 or 31)")
        self.spn_depth_rays.valueChanged.connect(lambda v: self.parameter_changed.emit("depth_ray_count", float(v)))

        self.spn_lidar_noise = QDoubleSpinBox()
        self.spn_lidar_noise.setRange(0.0, 0.25)
        self.spn_lidar_noise.setDecimals(3)
        self.spn_lidar_noise.setSingleStep(0.005)
        self.spn_lidar_noise.setValue(0.015)
        self.spn_lidar_noise.setToolTip("Gaussian range noise std dev (m) for LiDAR")
        self.spn_lidar_noise.valueChanged.connect(lambda v: self.parameter_changed.emit("lidar_noise_std", float(v)))

        tf.addRow("Confidence Threshold (C):", self.spn_conf_thresh)
        tf.addRow("Replan Cooldown (s):", self.spn_cooldown)
        tf.addRow("Occ Grid Decay (1/s):", self.spn_decay)
        tf.addRow("Depth 2D Ray Count:", self.spn_depth_rays)
        tf.addRow("LiDAR Noise Std (m):", self.spn_lidar_noise)
        bottom.addWidget(tune_box)

        root.addLayout(bottom)
        root.addStretch()

    def _on_toggle(self, key: str, checked: bool) -> None:
        if not self._syncing:
            self.sensor_toggled.emit(key, checked)

    def update_snapshot(self, snap: SimulationSnapshot) -> None:
        self._syncing = True
        for key, enabled in snap.sensor_flags:
            if key in self._sensor_checks:
                self._sensor_checks[key].setChecked(enabled)
        self._syncing = False

        for row, s in enumerate(snap.sensor_summaries):
            unit = "rad/s" if "IMU" in s.name else "m"
            vals = [
                s.name,
                "ENABLED" if s.enabled else "DISABLED",
                str(s.valid_count),
                str(s.invalid_count),
                str(s.dropout_count),
                f"{s.availability * 100.0:.1f}%",
                f"{s.mean_abs_error_m:.4f} {unit}",
            ]
            for col, text in enumerate(vals):
                item = QTableWidgetItem(text)
                if col == 1:
                    item.setForeground(Qt.GlobalColor.green if s.enabled else Qt.GlobalColor.red)
                self.table.setItem(row, col, item)

        self.lbl_cfg.setText(snap.config_id)
        self.lbl_raw.setText(str(snap.fusion_raw_hits))
        self.lbl_fused.setText(str(snap.fusion_fused_count))
        self.lbl_fwd.setText(str(snap.fusion_forward_count))
        self.lbl_min_fwd.setText(
            f"{snap.fusion_min_forward_m:.2f} m" if math.isfinite(snap.fusion_min_forward_m) else "Clear"
        )
        self.lbl_min_rear.setText(
            f"{snap.nearest_rear_m:.2f} m" if math.isfinite(snap.nearest_rear_m) else "Clear"
        )
        self.lbl_conf.setText(f"{snap.fusion_mean_confidence:.2f}")
        self.lbl_outliers.setText(str(snap.fusion_rejected_outliers))
        self.lbl_low_conf.setText(str(snap.fusion_filtered_low_conf))
        self.lbl_est_pose.setText(
            f"({snap.estimated_pose.x:.2f}, {snap.estimated_pose.y:.2f}, "
            f"{math.degrees(snap.estimated_pose.theta):.1f}°)"
        )

        imu = snap.imu_reading
        if imu is None:
            self.lbl_imu_state.setText("DISABLED")
            for lbl in (self.lbl_imu_ax, self.lbl_imu_wz, self.lbl_imu_bias):
                lbl.setText("—")
        elif imu.dropped or not imu.valid:
            self.lbl_imu_state.setText("DROPPED")
        else:
            self.lbl_imu_state.setText("ACTIVE")
            self.lbl_imu_ax.setText(f"{imu.accel_x_mps2:+.2f} / {imu.accel_y_mps2:+.2f} / {imu.accel_z_mps2:+.2f} m/s²")
            self.lbl_imu_wz.setText(f"{imu.gyro_z_radps:+.4f}")
            self.lbl_imu_bias.setText(f"{imu.gyro_bias_radps:+.5f}")

        replan_lines = [f"t={e.timestamp_s:.1f}s | {e.reason}" for e in reversed(snap.recent_replans)]
        cur_lines = [self.replan_list.item(i).text() for i in range(self.replan_list.count())]
        if cur_lines != replan_lines:
            self.replan_list.clear()
            for line in replan_lines:
                self.replan_list.addItem(line)

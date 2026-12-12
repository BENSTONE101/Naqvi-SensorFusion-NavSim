"""Multi-sensor fusion pipeline and complementary IMU/odometry state estimator.

Pipeline stages:
1. Preprocessing & measurement validity checks.
2. Sensor-to-robot and robot-to-world coordinate transforms (using estimated pose).
3. Directional angular sector bucketing (rear never merges with forward).
4. Intra-sector obstacle association + Mahalanobis outlier rejection.
5. Inverse-variance weighted range fusion across associated readings.
6. Explicit confidence calculation feeding occupancy mapping and navigation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from core.physics import integrate_unicycle_rk2, normalize_angle
from core.robot import Pose2D
from sensors.base_sensor import IMUMeasurement, RangeMeasurement, SensorSuiteFrame


@dataclass(frozen=True)
class FusedObstacleDetection:
    """Single directionally fused obstacle observation."""

    sector_index: int
    bearing_robot_rad: float
    range_m: float
    variance_m2: float
    world_x: float
    world_y: float
    confidence: float
    contributing_sensors: tuple[str, ...]
    measurement_count: int
    is_forward: bool


@dataclass
class FusionOutput:
    """Complete fusion output for one simulation step."""

    estimated_pose: Pose2D
    detections: list[FusedObstacleDetection] = field(default_factory=list)
    forward_detections: list[FusedObstacleDetection] = field(default_factory=list)
    min_forward_range_m: float = math.inf
    mean_confidence: float = 0.0
    rejected_outliers: int = 0
    filtered_low_confidence: int = 0
    raw_valid_hits: int = 0
    # Forward-hemisphere directional summary (rear readings strictly excluded from forward avoidance)
    nearest_lidar_m: float = math.inf
    nearest_ultrasonic_m: float = math.inf
    nearest_depth_m: float = math.inf
    nearest_rear_m: float = math.inf
    decision_fused_m: float = math.inf
    decision_confidence: float = 0.0


class SensorFusionEngine:
    """Direction-aware inverse-variance sensor fusion + IMU complementary filter."""

    def __init__(self, fusion_cfg: dict[str, Any], sensor_cfg: dict[str, Any]) -> None:
        self.angular_sector_rad: float = math.radians(float(fusion_cfg.get("angular_sector_deg", 5.0)))
        self.association_radius_m: float = float(fusion_cfg.get("association_radius_m", 0.35))
        self.mahalanobis_gate_sigma: float = float(fusion_cfg.get("mahalanobis_gate_sigma", 3.0))
        self.min_confidence_threshold: float = float(fusion_cfg.get("min_confidence_threshold", 0.25))
        self.forward_half_angle_rad: float = math.radians(
            float(fusion_cfg.get("forward_avoidance_half_angle_deg", 90.0))
        )
        self.imu_alpha: float = float(fusion_cfg.get("imu_complementary_alpha", 0.96))
        self.sensor_weights: dict[str, float] = {
            k: float(v) for k, v in fusion_cfg.get("sensor_weights", {}).items()
        }
        self.confidence_affects_occupancy: bool = bool(fusion_cfg.get("confidence_affects_occupancy", True))
        self.confidence_affects_navigation: bool = bool(fusion_cfg.get("confidence_affects_navigation", True))

        self._sensor_dropouts: dict[str, float] = {
            "lidar": float(sensor_cfg.get("lidar", {}).get("dropout_probability", 0.02)),
            "depth_camera": float(sensor_cfg.get("depth_camera", {}).get("dropout_probability", 0.03)),
            "ultrasonic": float(sensor_cfg.get("ultrasonic", {}).get("dropout_probability", 0.03)),
        }

        self._est_pose: Pose2D | None = None
        self._prev_odom: Pose2D | None = None

    def reset(self, start_pose: Pose2D) -> None:
        self._est_pose = start_pose.copy()
        self._prev_odom = start_pose.copy()

    def update_pose_estimate(
        self,
        odom_pose: Pose2D,
        imu_reading: IMUMeasurement | None,
        dt: float,
    ) -> Pose2D:
        """Fuse wheel odometry displacement with MPU-6050 IMU yaw rate via complementary filter."""
        if self._est_pose is None or self._prev_odom is None:
            self._est_pose = odom_pose.copy()
            self._prev_odom = odom_pose.copy()
            return self._est_pose.copy()

        # Odometry incremental motion
        dx_o = odom_pose.x - self._prev_odom.x
        dy_o = odom_pose.y - self._prev_odom.y
        dtheta_o = normalize_angle(odom_pose.theta - self._prev_odom.theta)
        ds = math.hypot(dx_o, dy_o)
        # Preserve forward vs reverse sign
        heading_vec_dot = dx_o * math.cos(self._prev_odom.theta) + dy_o * math.sin(self._prev_odom.theta)
        if heading_vec_dot < 0.0:
            ds = -ds
        self._prev_odom = odom_pose.copy()

        if imu_reading is not None and imu_reading.valid and not imu_reading.dropped and dt > 0.0:
            # Subtract estimated turn-on gyro bias before integrating yaw rate
            omega_est = imu_reading.gyro_z_radps - imu_reading.gyro_bias_radps * 0.85
            theta_gyro = normalize_angle(self._est_pose.theta + omega_est * dt)
            theta_odom_pred = normalize_angle(self._est_pose.theta + dtheta_o)
            err = normalize_angle(theta_odom_pred - theta_gyro)
            fused_theta = normalize_angle(theta_gyro + (1.0 - self.imu_alpha) * err)
            v_est = ds / dt
            w_est = normalize_angle(fused_theta - self._est_pose.theta) / dt
            nx, ny, _ = integrate_unicycle_rk2(
                self._est_pose.x, self._est_pose.y, self._est_pose.theta, v_est, w_est, dt
            )
            self._est_pose = Pose2D(nx, ny, fused_theta)
        else:
            # Pure wheel odometry when IMU is disabled or dropped
            self._est_pose = odom_pose.copy()

        return self._est_pose.copy()

    def fuse(
        self,
        frame: SensorSuiteFrame,
        odom_pose: Pose2D,
        dt: float,
    ) -> FusionOutput:
        """Execute full multi-sensor fusion on a single time-step sensor frame."""
        est_pose = self.update_pose_estimate(odom_pose, frame.imu_reading, dt)

        # 1 & 2. Preprocess, validate, and transform to robot-center polar coordinates
        # Bucket strictly by angular sector so distinct directions never mix
        sectors: dict[int, list[tuple[float, float, float, float, str]]] = {}
        raw_hits = 0
        for m in frame.all_range_readings():
            if not m.valid or m.dropped or not m.hit or not math.isfinite(m.measured_range_m):
                continue
            if m.measured_range_m <= 0.0:
                continue
            raw_hits += 1
            # Sensor mount -> robot body frame
            rx = m.origin_robot_x + m.measured_range_m * math.cos(m.angle_robot_rad)
            ry = m.origin_robot_y + m.measured_range_m * math.sin(m.angle_robot_rad)
            r_robot = math.hypot(rx, ry)
            bearing_robot = normalize_angle(math.atan2(ry, rx))
            sector_idx = int(math.floor((bearing_robot + math.pi) / self.angular_sector_rad))
            sigma = max(m.noise_std_m, 1e-3)
            weight = self.sensor_weights.get(m.sensor_name, 0.5)
            sectors.setdefault(sector_idx, []).append((r_robot, bearing_robot, sigma, weight, m.sensor_name))

        detections: list[FusedObstacleDetection] = []
        rejected_outliers = 0
        filtered_low_confidence = 0
        c_pose = math.cos(est_pose.theta)
        s_pose = math.sin(est_pose.theta)

        for sec_idx, items in sectors.items():
            # Sort nearest-first so foreground obstacle forms primary cluster
            items.sort(key=lambda t: t[0])
            clusters: list[list[tuple[float, float, float, float, str]]] = []
            for item in items:
                placed = False
                for cl in clusters:
                    ref_r = cl[0][0]
                    if abs(item[0] - ref_r) <= self.association_radius_m:
                        cl.append(item)
                        placed = True
                        break
                if not placed:
                    clusters.append([item])

            # Fuse nearest physical cluster in this angular sector
            cluster = clusters[0]
            if len(cluster) >= 3:
                # Mahalanobis / median consistency gating to reject single-beam invalid spikes
                ranges_sorted = sorted(x[0] for x in cluster)
                med = ranges_sorted[len(ranges_sorted) // 2]
                gated: list[tuple[float, float, float, float, str]] = []
                for entry in cluster:
                    if abs(entry[0] - med) <= max(self.mahalanobis_gate_sigma * entry[2], 0.12):
                        gated.append(entry)
                    else:
                        rejected_outliers += 1
                if gated:
                    cluster = gated

            # Inverse-variance weighted fusion:
            # d_fused = sum(w_i * d_i / sigma_i^2) / sum(w_i / sigma_i^2)
            num_d = 0.0
            den_inv_var = 0.0
            sin_sum = 0.0
            cos_sum = 0.0
            for r_i, b_i, sig_i, w_i, _sname in cluster:
                inv_v = w_i / (sig_i * sig_i)
                num_d += inv_v * r_i
                den_inv_var += inv_v
                sin_sum += inv_v * math.sin(b_i)
                cos_sum += inv_v * math.cos(b_i)

            d_fused = num_d / den_inv_var
            var_fused = 1.0 / den_inv_var
            bearing_fused = normalize_angle(math.atan2(sin_sum, cos_sum))

            # Confidence calculation combining weight, dropout reliability, and agreement
            unique_sensors = tuple(sorted({entry[4] for entry in cluster}))
            agree_score = 0.0
            max_possible_w = 0.0
            for r_i, _b_i, _sig_i, w_i, sname in cluster:
                p_drop = self._sensor_dropouts.get(sname, 0.03)
                agreement = math.exp(-abs(r_i - d_fused) / max(self.association_radius_m, 0.1))
                agree_score += w_i * (1.0 - p_drop) * agreement
                max_possible_w += w_i

            base_conf = agree_score / max(max_possible_w, 1e-6)
            # Multi-sensor corroboration boosts confidence slightly
            multi_bonus = 0.12 * (len(unique_sensors) - 1)
            confidence = min(1.0, max(0.0, base_conf * 0.88 + multi_bonus))

            if self.confidence_affects_navigation and confidence < self.min_confidence_threshold:
                filtered_low_confidence += 1
                continue

            # Robot body frame -> world frame via estimated pose
            rx = d_fused * math.cos(bearing_fused)
            ry = d_fused * math.sin(bearing_fused)
            wx = est_pose.x + rx * c_pose - ry * s_pose
            wy = est_pose.y + rx * s_pose + ry * c_pose

            is_fwd = abs(bearing_fused) <= self.forward_half_angle_rad
            detections.append(
                FusedObstacleDetection(
                    sector_index=sec_idx,
                    bearing_robot_rad=bearing_fused,
                    range_m=d_fused,
                    variance_m2=var_fused,
                    world_x=wx,
                    world_y=wy,
                    confidence=confidence,
                    contributing_sensors=unique_sensors,
                    measurement_count=len(cluster),
                    is_forward=is_fwd,
                )
            )

        fwd_dets = [d for d in detections if d.is_forward]
        rear_dets = [d for d in detections if not d.is_forward]
        min_fwd = min((d.range_m for d in fwd_dets), default=math.inf)
        min_rear = min((d.range_m for d in rear_dets), default=math.inf)
        mean_conf = sum(d.confidence for d in detections) / len(detections) if detections else 0.0

        # Directional forward-hemisphere per-sensor nearest readings (rear NEVER affects forward decision)
        def _nearest_forward(readings: list[RangeMeasurement]) -> float:
            vals: list[float] = []
            for m in readings:
                if not (m.valid and not m.dropped and m.hit and math.isfinite(m.measured_range_m)):
                    continue
                rx = m.origin_robot_x + m.measured_range_m * math.cos(m.angle_robot_rad)
                ry = m.origin_robot_y + m.measured_range_m * math.sin(m.angle_robot_rad)
                bearing = normalize_angle(math.atan2(ry, rx))
                if abs(bearing) <= self.forward_half_angle_rad:
                    vals.append(math.hypot(rx, ry))
            return min(vals) if vals else math.inf

        d_l = _nearest_forward(frame.lidar_readings)
        d_u = _nearest_forward(frame.ultrasonic_readings)
        d_d = _nearest_forward(frame.depth_readings)

        # Associated forward-sector fused nearest distance & confidence
        if fwd_dets:
            nearest_fwd_det = min(fwd_dets, key=lambda d: d.range_m)
            d_f = nearest_fwd_det.range_m
            c_dec = nearest_fwd_det.confidence
        else:
            d_f = math.inf
            c_dec = 0.0

        return FusionOutput(
            estimated_pose=est_pose,
            detections=detections,
            forward_detections=fwd_dets,
            min_forward_range_m=min_fwd,
            mean_confidence=mean_conf,
            rejected_outliers=rejected_outliers,
            filtered_low_confidence=filtered_low_confidence,
            raw_valid_hits=raw_hits,
            nearest_lidar_m=d_l,
            nearest_ultrasonic_m=d_u,
            nearest_depth_m=d_d,
            nearest_rear_m=min_rear,
            decision_fused_m=d_f,
            decision_confidence=c_dec,
        )

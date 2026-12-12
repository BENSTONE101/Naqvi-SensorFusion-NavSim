"""Intel RealSense D435-class 2D planar multi-ray depth camera approximation.

Reference datasheet: Intel RealSense D400 Series Product Family Datasheet Rev. 016.
IMPORTANT SIMULATION ASSUMPTION:
This module implements a simplified 2D planar raycast approximation (default 31
horizontal rays across an 87-deg FOV) with depth-squared noise scaling
sigma(d) = sigma_0 + k * d^2 reflecting stereo disparity uncertainty. It is NOT
an image-based RGB-D stereo disparity matcher.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from core.environment import Environment
from core.robot import Pose2D
from sensors.base_sensor import RangeMeasurement, SensorStats
from sensors.sensor_noise import apply_range_noise_and_faults


class DepthCameraSensor:
    """Simplified 2D planar raycast approximation of a forward-facing depth camera."""

    name = "depth_camera"

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.enabled: bool = bool(cfg.get("enabled", True))
        self.min_range_m: float = float(cfg["min_range_m"])
        self.max_range_m: float = float(cfg["max_range_m"])
        self.fov_deg: float = float(cfg["fov_deg"])
        self.ray_count: int = int(cfg["ray_count"])
        self.scan_frequency_hz: float = float(cfg["scan_frequency_hz"])
        self.base_noise_std_m: float = float(cfg["base_noise_std_m"])
        self.quadratic_noise_coeff: float = float(cfg["quadratic_noise_coeff"])
        self.dropout_probability: float = float(cfg["dropout_probability"])
        self.invalid_reading_probability: float = float(cfg.get("invalid_reading_probability", 0.01))
        self.mount_x_m: float = float(cfg.get("mount_x_m", 0.18))
        self.mount_y_m: float = float(cfg.get("mount_y_m", 0.0))
        self.mount_yaw_rad: float = float(cfg.get("mount_yaw_rad", 0.0))

        self.stats = SensorStats()
        self._last_scan_time_s: float = -1e9
        self._cached: list[RangeMeasurement] = []

    def reset(self) -> None:
        self.stats = SensorStats()
        self._last_scan_time_s = -1e9
        self._cached = []

    def sample(
        self,
        sim_time_s: float,
        true_pose: Pose2D,
        environment: Environment,
        rng: np.random.Generator,
    ) -> list[RangeMeasurement]:
        if not self.enabled:
            return []

        period = 1.0 / max(self.scan_frequency_hz, 0.1)
        if sim_time_s - self._last_scan_time_s < period - 1e-9 and self._cached:
            return self._cached
        self._last_scan_time_s = sim_time_s

        fov_rad = math.radians(self.fov_deg)
        rel_angles = np.linspace(-0.5 * fov_rad, 0.5 * fov_rad, self.ray_count)

        c = math.cos(true_pose.theta)
        s = math.sin(true_pose.theta)
        ox = true_pose.x + self.mount_x_m * c - self.mount_y_m * s
        oy = true_pose.y + self.mount_x_m * s + self.mount_y_m * c
        world_angles = true_pose.theta + self.mount_yaw_rad + rel_angles

        true_dists, hit_mask = environment.cast_rays(ox, oy, world_angles, self.max_range_m)
        safe_d = np.where(np.isfinite(true_dists), true_dists, self.max_range_m)
        noise_std = self.base_noise_std_m + self.quadratic_noise_coeff * (safe_d**2)

        measured, valid, dropped, inv_spike = apply_range_noise_and_faults(
            true_dists,
            hit_mask,
            min_range_m=self.min_range_m,
            max_range_m=self.max_range_m,
            noise_std=noise_std,
            dropout_prob=self.dropout_probability,
            invalid_prob=self.invalid_reading_probability,
            rng=rng,
        )

        readings: list[RangeMeasurement] = []
        for i in range(self.ray_count):
            is_drop = bool(dropped[i])
            is_inv = bool(inv_spike[i])
            is_valid = bool(valid[i])
            t_r = float(true_dists[i])
            m_r = float(measured[i])
            is_hit = (not is_drop) and math.isfinite(m_r)

            if is_drop:
                self.stats.dropout_count += 1
            elif is_inv:
                self.stats.invalid_count += 1
            else:
                self.stats.valid_count += 1
                if is_hit and math.isfinite(t_r):
                    self.stats.total_abs_error_m += abs(m_r - t_r)
                    self.stats.error_samples += 1

            readings.append(
                RangeMeasurement(
                    sensor_name=self.name,
                    angle_robot_rad=float(self.mount_yaw_rad + rel_angles[i]),
                    origin_robot_x=self.mount_x_m,
                    origin_robot_y=self.mount_y_m,
                    measured_range_m=m_r,
                    true_range_m=t_r,
                    noise_std_m=float(noise_std[i]),
                    valid=is_valid,
                    hit=is_hit,
                    dropped=is_drop,
                    invalid_spike=is_inv,
                )
            )

        self._cached = readings
        return readings

"""HC-SR04-class multi-mount ultrasonic ranging array simulator.

Reference: HC-SR04 Ultrasonic Ranging Module (0.02–4.0 m, ~15-deg cone).
Simulation assumption: each mounted transducer casts a 5-ray 15-deg cone and
reports the shortest valid hit with Gaussian noise and dropout; no acoustic
cross-talk or specular deflection.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from core.environment import Environment
from core.robot import Pose2D
from sensors.base_sensor import RangeMeasurement, SensorStats


class UltrasonicArraySensor:
    """Configurable array of HC-SR04-class cone rangefinders."""

    name = "ultrasonic"

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.enabled: bool = bool(cfg.get("enabled", False))
        self.min_range_m: float = float(cfg["min_range_m"])
        self.max_range_m: float = float(cfg["max_range_m"])
        self.beam_cone_deg: float = float(cfg["beam_cone_deg"])
        self.rays_per_cone: int = int(cfg["rays_per_cone"])
        self.scan_frequency_hz: float = float(cfg["scan_frequency_hz"])
        self.range_noise_std_m: float = float(cfg["range_noise_std_m"])
        self.dropout_probability: float = float(cfg["dropout_probability"])
        self.invalid_reading_probability: float = float(cfg.get("invalid_reading_probability", 0.01))
        self.array_mounts: dict[str, dict[str, Any]] = dict(cfg.get("array_mounts", {}))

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

        cone_rad = math.radians(self.beam_cone_deg)
        cone_offsets = (
            np.linspace(-0.5 * cone_rad, 0.5 * cone_rad, self.rays_per_cone)
            if self.rays_per_cone > 1
            else np.array([0.0])
        )
        c = math.cos(true_pose.theta)
        s = math.sin(true_pose.theta)

        readings: list[RangeMeasurement] = []
        for mount_name, mount in self.array_mounts.items():
            if not mount.get("enabled", True):
                continue
            mx = float(mount["x_m"])
            my = float(mount["y_m"])
            myaw = math.radians(float(mount["yaw_deg"]))

            ox = true_pose.x + mx * c - my * s
            oy = true_pose.y + mx * s + my * c
            world_angles = true_pose.theta + myaw + cone_offsets

            dists, hit_mask = environment.cast_rays(ox, oy, world_angles, self.max_range_m)
            valid_hits = dists[hit_mask & (dists >= self.min_range_m) & (dists <= self.max_range_m)]
            true_min = float(np.min(valid_hits)) if valid_hits.size > 0 else math.inf

            dropped = bool(rng.random() < self.dropout_probability)
            inv_spike = (not dropped) and bool(rng.random() < self.invalid_reading_probability)

            if dropped:
                meas = math.nan
                is_hit = False
                is_valid = False
                self.stats.dropout_count += 1
            elif inv_spike:
                meas = float(rng.uniform(self.min_range_m, self.max_range_m))
                is_hit = True
                is_valid = True
                self.stats.invalid_count += 1
            elif math.isfinite(true_min):
                meas = float(
                    np.clip(
                        true_min + rng.normal(0.0, self.range_noise_std_m),
                        self.min_range_m,
                        self.max_range_m,
                    )
                )
                is_hit = True
                is_valid = True
                self.stats.valid_count += 1
                self.stats.total_abs_error_m += abs(meas - true_min)
                self.stats.error_samples += 1
            else:
                meas = math.nan
                is_hit = False
                is_valid = True
                self.stats.valid_count += 1

            readings.append(
                RangeMeasurement(
                    sensor_name=self.name,
                    angle_robot_rad=myaw,
                    origin_robot_x=mx,
                    origin_robot_y=my,
                    measured_range_m=meas,
                    true_range_m=true_min,
                    noise_std_m=self.range_noise_std_m,
                    valid=is_valid,
                    hit=is_hit,
                    dropped=dropped,
                    invalid_spike=inv_spike,
                    mount_name=mount_name,
                )
            )

        self._cached = readings
        return readings

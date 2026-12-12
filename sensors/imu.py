"""InvenSense MPU-6050-class 6-axis IMU simulator (2D planar projection).

Reference: InvenSense MPU-6050 Product Specification Rev. 3.4.
Explicitly models longitudinal/lateral acceleration, gravity (az), yaw angular
velocity (wz), Gaussian white noise, constant turn-on bias, Brownian bias drift,
and dropout. Does NOT independently provide absolute position.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from sensors.base_sensor import IMUMeasurement, SensorStats
from sensors.sensor_noise import step_random_walk_bias

GRAVITY_MPS2 = 9.80665


class IMUSensor:
    """Simulated MPU-6050-class 2D planar IMU."""

    name = "imu"

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.enabled: bool = bool(cfg.get("enabled", True))
        self.sampling_frequency_hz: float = float(cfg["sampling_frequency_hz"])
        self.accel_noise_std_mps2: float = float(cfg["accel_noise_std_mps2"])
        self.gyro_noise_std_radps: float = float(cfg["gyro_noise_std_radps"])
        self.initial_accel_bias_mps2: float = float(cfg.get("accel_bias_mps2", 0.01))
        self.initial_gyro_bias_radps: float = float(cfg.get("gyro_bias_radps", 0.002))
        self.gyro_bias_drift_radps_sqrt_s: float = float(cfg.get("gyro_bias_drift_radps_sqrt_s", 0.0005))
        self.dropout_probability: float = float(cfg.get("dropout_probability", 0.005))

        self.current_gyro_bias: float = self.initial_gyro_bias_radps
        self.stats = SensorStats()

    def reset(self) -> None:
        self.current_gyro_bias = self.initial_gyro_bias_radps
        self.stats = SensorStats()

    def sample(
        self,
        sim_time_s: float,
        dt: float,
        *,
        true_v_mps: float,
        true_omega_radps: float,
        true_linear_accel_mps2: float,
        rng: np.random.Generator,
    ) -> IMUMeasurement | None:
        if not self.enabled:
            return None

        self.current_gyro_bias = step_random_walk_bias(
            self.current_gyro_bias, self.gyro_bias_drift_radps_sqrt_s, dt, rng
        )

        if rng.random() < self.dropout_probability:
            self.stats.dropout_count += 1
            return IMUMeasurement(
                timestamp_s=sim_time_s,
                accel_x_mps2=math.nan,
                accel_y_mps2=math.nan,
                accel_z_mps2=math.nan,
                gyro_z_radps=math.nan,
                gyro_bias_radps=self.current_gyro_bias,
                valid=False,
                dropped=True,
            )

        # Centripetal lateral acceleration a_y = v * omega
        true_ax = true_linear_accel_mps2
        true_ay = true_v_mps * true_omega_radps
        ax = true_ax + self.initial_accel_bias_mps2 + float(rng.normal(0.0, self.accel_noise_std_mps2))
        ay = true_ay + float(rng.normal(0.0, self.accel_noise_std_mps2))
        az = GRAVITY_MPS2 + float(rng.normal(0.0, self.accel_noise_std_mps2))
        wz = true_omega_radps + self.current_gyro_bias + float(rng.normal(0.0, self.gyro_noise_std_radps))

        self.stats.valid_count += 1
        self.stats.total_abs_error_m += abs(wz - true_omega_radps)
        self.stats.error_samples += 1

        return IMUMeasurement(
            timestamp_s=sim_time_s,
            accel_x_mps2=ax,
            accel_y_mps2=ay,
            accel_z_mps2=az,
            gyro_z_radps=wz,
            gyro_bias_radps=self.current_gyro_bias,
            valid=True,
            dropped=False,
        )

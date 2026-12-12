"""Shared sensor data structures and base interface.

All measurements produced here are SIMULATED measurements derived from
ground-truth geometry plus calibrated noise/dropout models — never real hardware.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RangeMeasurement:
    """One simulated range reading in the robot's body frame."""

    sensor_name: str  # "lidar", "depth_camera", "ultrasonic"
    angle_robot_rad: float  # bearing in robot frame (0 = forward, +CCW)
    origin_robot_x: float
    origin_robot_y: float
    measured_range_m: float  # NaN if dropped/no-hit
    true_range_m: float  # ground-truth range for evaluation metrics ONLY (never used by fusion/nav)
    noise_std_m: float
    valid: bool
    hit: bool
    dropped: bool = False
    invalid_spike: bool = False
    mount_name: str = ""


@dataclass(frozen=True)
class IMUMeasurement:
    """One simulated MPU-6050-class 2D planar IMU sample (no absolute position)."""

    timestamp_s: float
    accel_x_mps2: float
    accel_y_mps2: float
    accel_z_mps2: float  # gravity (~9.80665 m/s^2) + noise
    gyro_z_radps: float
    gyro_bias_radps: float
    valid: bool
    dropped: bool = False


@dataclass
class SensorStats:
    """Cumulative health and error statistics for one sensor."""

    valid_count: int = 0
    invalid_count: int = 0
    dropout_count: int = 0
    total_abs_error_m: float = 0.0
    error_samples: int = 0

    @property
    def availability(self) -> float:
        total = self.valid_count + self.invalid_count + self.dropout_count
        return self.valid_count / total if total > 0 else 1.0

    @property
    def mean_abs_error_m(self) -> float:
        return self.total_abs_error_m / self.error_samples if self.error_samples > 0 else 0.0


@dataclass
class SensorSuiteFrame:
    """Aggregated sensor outputs for a single simulation step."""

    timestamp_s: float
    lidar_readings: list[RangeMeasurement] = field(default_factory=list)
    depth_readings: list[RangeMeasurement] = field(default_factory=list)
    ultrasonic_readings: list[RangeMeasurement] = field(default_factory=list)
    imu_reading: IMUMeasurement | None = None

    def all_range_readings(self) -> list[RangeMeasurement]:
        return self.lidar_readings + self.depth_readings + self.ultrasonic_readings

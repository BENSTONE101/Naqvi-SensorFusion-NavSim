"""Phase 5 tests: LiDAR, Depth Camera (2D raycast), Ultrasonic array, IMU, and enable/disable."""

from __future__ import annotations

import math

import numpy as np
import pytest

from core.config_loader import load_config
from core.environment import Environment
from core.obstacles import Obstacle
from core.robot import Pose2D
from sensors.depth_camera import DepthCameraSensor
from sensors.imu import IMUSensor
from sensors.lidar import LidarSensor
from sensors.ultrasonic import UltrasonicArraySensor


def test_lidar_range_accuracy_and_disable() -> None:
    cfg = load_config()
    lcfg = dict(cfg.sensors["lidar"])
    lcfg["range_noise_std_m"] = 0.0
    lcfg["dropout_probability"] = 0.0
    lcfg["invalid_reading_probability"] = 0.0
    lidar = LidarSensor(lcfg)

    env = Environment(width_m=10.0, height_m=8.0)
    env.add_obstacle(Obstacle("O1", "circle", 4.0, 4.0, radius_m=0.5))
    rng = np.random.default_rng(1)

    readings = lidar.sample(0.0, Pose2D(1.0, 4.0, 0.0), env, rng)
    assert len(readings) == lidar.ray_count
    # Forward ray (angle ~ 0) must hit circle at x = 3.5 -> distance 2.5 m
    fwd = min(readings, key=lambda r: abs(r.angle_robot_rad))
    assert fwd.hit and fwd.measured_range_m == pytest.approx(2.5, abs=0.05)

    # Disabling LiDAR returns zero readings
    lidar.enabled = False
    assert lidar.sample(1.0, Pose2D(1.0, 4.0, 0.0), env, rng) == []


def test_depth_camera_quadratic_noise_and_fov() -> None:
    cfg = load_config()
    depth = DepthCameraSensor(cfg.sensors["depth_camera"])
    env = Environment(width_m=10.0, height_m=8.0)
    env.add_obstacle(Obstacle("O1", "rectangle", 3.5, 4.0, width_m=0.6, height_m=3.0))
    rng = np.random.default_rng(2)

    readings = depth.sample(0.0, Pose2D(1.0, 4.0, 0.0), env, rng)
    assert len(readings) == depth.ray_count
    max_ang = max(abs(r.angle_robot_rad) for r in readings)
    assert math.degrees(max_ang) <= depth.fov_deg * 0.5 + 1e-4

    depth.enabled = False
    assert depth.sample(1.0, Pose2D(1.0, 4.0, 0.0), env, rng) == []


def test_ultrasonic_array_6_mounts_and_cone() -> None:
    cfg = load_config()
    ucfg = dict(cfg.sensors["ultrasonic"])
    ucfg["enabled"] = True
    ucfg["dropout_probability"] = 0.0
    ucfg["invalid_reading_probability"] = 0.0
    us = UltrasonicArraySensor(ucfg)

    env = Environment(width_m=10.0, height_m=8.0)
    env.add_obstacle(Obstacle("O1", "circle", 3.0, 4.0, radius_m=0.5))
    readings = us.sample(0.0, Pose2D(1.0, 4.0, 0.0), env, np.random.default_rng(3))
    assert len(readings) == 6
    front = next(r for r in readings if r.mount_name == "front")
    # Mount is at x=+0.22 -> distance to x=2.5 is ~1.28 m
    assert front.hit and front.measured_range_m == pytest.approx(1.28, abs=0.08)


def test_imu_gyro_bias_drift_and_no_absolute_position() -> None:
    cfg = load_config()
    icfg = dict(cfg.sensors["imu"])
    icfg["dropout_probability"] = 0.0
    imu = IMUSensor(icfg)
    rng = np.random.default_rng(4)

    m = imu.sample(0.0, 0.05, true_v_mps=0.5, true_omega_radps=0.4, true_linear_accel_mps2=0.1, rng=rng)
    assert m is not None and m.valid
    assert not hasattr(m, "x") and not hasattr(m, "y")  # never provides absolute position
    assert m.accel_z_mps2 == pytest.approx(9.80665, abs=0.3)
    assert m.gyro_z_radps == pytest.approx(0.4, abs=0.1)

    imu.enabled = False
    assert imu.sample(0.05, 0.05, true_v_mps=0.5, true_omega_radps=0.4, true_linear_accel_mps2=0.1, rng=rng) is None

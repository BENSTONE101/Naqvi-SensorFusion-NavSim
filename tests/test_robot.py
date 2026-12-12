"""Phase 2 tests: differential-drive kinematics, RK2 integration, odometry, and collision."""

from __future__ import annotations

import math

import numpy as np
import pytest

from core.config_loader import load_config
from core.environment import Environment
from core.obstacles import Obstacle
from core.physics import (
    apply_acceleration_limits,
    body_to_wheel_velocities,
    integrate_unicycle_rk2,
    normalize_angle,
    wheel_to_body_velocities,
)
from core.robot import Pose2D, Robot, RobotParams


def test_wheel_body_velocity_roundtrip() -> None:
    wl, wr = body_to_wheel_velocities(0.6, 0.8, wheel_radius=0.05, wheel_separation=0.34)
    v, w = wheel_to_body_velocities(wl, wr, wheel_radius=0.05, wheel_separation=0.34)
    assert v == pytest.approx(0.6)
    assert w == pytest.approx(0.8)


def test_rk2_straight_and_circular_arc_accuracy() -> None:
    # Straight line along +X
    x, y, th = integrate_unicycle_rk2(0.0, 0.0, 0.0, v=1.0, omega=0.0, dt=0.5)
    assert x == pytest.approx(0.5)
    assert y == pytest.approx(0.0)
    assert th == pytest.approx(0.0)

    # Quarter circle with v=1.0, omega=1.0 (exact radius R=1.0 over t=pi/2)
    x, y, th = 0.0, 0.0, 0.0
    steps = 100
    dt = (0.5 * math.pi) / steps
    for _ in range(steps):
        x, y, th = integrate_unicycle_rk2(x, y, th, v=1.0, omega=1.0, dt=dt)
    assert x == pytest.approx(1.0, abs=1e-3)
    assert y == pytest.approx(1.0, abs=1e-3)
    assert th == pytest.approx(0.5 * math.pi, abs=1e-6)


def test_acceleration_and_velocity_clamping() -> None:
    v, w = apply_acceleration_limits(
        0.0,
        0.0,
        target_v=5.0,
        target_w=-10.0,
        dt=0.1,
        min_v=-0.25,
        max_v=0.80,
        max_w=1.80,
        max_linear_accel=1.20,
        max_angular_accel=3.00,
    )
    assert v == pytest.approx(0.12)
    assert w == pytest.approx(-0.30)


def test_robot_separates_ground_truth_and_noisy_odometry() -> None:
    cfg = load_config()
    robot = Robot.from_config(cfg.robot)
    rng = np.random.default_rng(7)
    for _ in range(40):
        nxt, nv, nw = robot.predict_next_pose(0.6, 0.25, 0.05)
        robot.commit_motion(nxt, nv, nw, 0.05, rng=rng)

    assert robot.path_length_m > 0.8
    assert len(robot.trajectory) > 10
    # Ground truth and noisy odometry must diverge slightly due to noise + drift
    pose_diff = math.hypot(
        robot.true_pose.x - robot.odom_pose.x,
        robot.true_pose.y - robot.odom_pose.y,
    )
    assert pose_diff > 1e-4


def test_robot_wall_and_obstacle_collision_checks() -> None:
    env = Environment(width_m=10.0, height_m=8.0)
    env.add_obstacle(Obstacle("OBS-01", "circle", 5.0, 4.0, radius_m=0.5))
    env.add_obstacle(Obstacle("OBS-02", "rectangle", 2.0, 2.0, width_m=1.0, height_m=0.6))

    # Clear space
    collided, src = env.check_robot_collision(1.0, 1.0, 0.22)
    assert not collided and src is None

    # Wall collision
    collided, src = env.check_robot_collision(0.15, 4.0, 0.22)
    assert collided and src == "arena_wall"

    # Circle obstacle collision
    collided, src = env.check_robot_collision(5.6, 4.0, 0.22)
    assert collided and src == "OBS-01"

    # Rectangle obstacle collision
    collided, src = env.check_robot_collision(2.6, 2.0, 0.22)
    assert collided and src == "OBS-02"


def test_normalize_angle_range() -> None:
    assert normalize_angle(3.5 * math.pi) == pytest.approx(-0.5 * math.pi)
    assert normalize_angle(-2.5 * math.pi) == pytest.approx(-0.5 * math.pi)

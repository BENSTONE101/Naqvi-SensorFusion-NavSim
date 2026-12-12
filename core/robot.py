"""2D differential-drive mobile robot model.

Explicitly separates ground-truth physical state from noisy wheel-odometry
state estimation so navigation never receives hidden ground-truth pose.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.physics import (
    apply_acceleration_limits,
    body_to_wheel_velocities,
    integrate_unicycle_rk2,
    normalize_angle,
)


@dataclass
class Pose2D:
    x: float
    y: float
    theta: float

    def copy(self) -> Pose2D:
        return Pose2D(self.x, self.y, self.theta)


@dataclass
class RobotParams:
    radius_m: float = 0.22
    wheel_radius_m: float = 0.05
    wheel_separation_m: float = 0.34
    max_linear_speed_mps: float = 0.80
    min_linear_speed_mps: float = -0.25
    max_angular_speed_radps: float = 1.80
    max_linear_accel_mps2: float = 1.20
    max_angular_accel_radps2: float = 3.00
    odometry_linear_noise_std: float = 0.015
    odometry_angular_noise_std: float = 0.020
    odometry_drift_rad_per_m: float = 0.010

    @classmethod
    def from_config(cls, robot_cfg: dict[str, Any]) -> RobotParams:
        return cls(
            radius_m=float(robot_cfg["radius_m"]),
            wheel_radius_m=float(robot_cfg["wheel_radius_m"]),
            wheel_separation_m=float(robot_cfg["wheel_separation_m"]),
            max_linear_speed_mps=float(robot_cfg["max_linear_speed_mps"]),
            min_linear_speed_mps=float(robot_cfg["min_linear_speed_mps"]),
            max_angular_speed_radps=float(robot_cfg["max_angular_speed_radps"]),
            max_linear_accel_mps2=float(robot_cfg["max_linear_accel_mps2"]),
            max_angular_accel_radps2=float(robot_cfg["max_angular_accel_radps2"]),
            odometry_linear_noise_std=float(robot_cfg.get("odometry_linear_noise_std", 0.015)),
            odometry_angular_noise_std=float(robot_cfg.get("odometry_angular_noise_std", 0.020)),
            odometry_drift_rad_per_m=float(robot_cfg.get("odometry_drift_rad_per_m", 0.010)),
        )


@dataclass
class Robot:
    """Simulated differential-drive robot with separate ground truth and odometry."""

    params: RobotParams
    true_pose: Pose2D
    odom_pose: Pose2D = field(init=False)
    v: float = 0.0
    omega: float = 0.0
    prev_v: float = 0.0
    prev_omega: float = 0.0
    linear_accel: float = 0.0
    angular_accel: float = 0.0
    wheel_omega_left: float = 0.0
    wheel_omega_right: float = 0.0
    path_length_m: float = 0.0
    battery_pct: float = 100.0
    collided: bool = False
    trajectory: list[tuple[float, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.true_pose.theta = normalize_angle(self.true_pose.theta)
        self.odom_pose = self.true_pose.copy()
        if not self.trajectory:
            self.trajectory.append((self.true_pose.x, self.true_pose.y))

    @classmethod
    def from_config(cls, robot_cfg: dict[str, Any]) -> Robot:
        params = RobotParams.from_config(robot_cfg)
        start = Pose2D(
            x=float(robot_cfg["start_x_m"]),
            y=float(robot_cfg["start_y_m"]),
            theta=float(robot_cfg.get("start_heading_rad", 0.0)),
        )
        return cls(params=params, true_pose=start)

    def reset(self, x: float, y: float, theta: float) -> None:
        self.true_pose = Pose2D(x, y, normalize_angle(theta))
        self.odom_pose = self.true_pose.copy()
        self.v = 0.0
        self.omega = 0.0
        self.prev_v = 0.0
        self.prev_omega = 0.0
        self.linear_accel = 0.0
        self.angular_accel = 0.0
        self.wheel_omega_left = 0.0
        self.wheel_omega_right = 0.0
        self.path_length_m = 0.0
        self.battery_pct = 100.0
        self.collided = False
        self.trajectory = [(self.true_pose.x, self.true_pose.y)]

    def predict_next_pose(
        self, target_v: float, target_omega: float, dt: float
    ) -> tuple[Pose2D, float, float]:
        """Compute acceleration-clamped velocities and candidate next ground-truth pose."""
        next_v, next_w = apply_acceleration_limits(
            self.v,
            self.omega,
            target_v,
            target_omega,
            dt,
            min_v=self.params.min_linear_speed_mps,
            max_v=self.params.max_linear_speed_mps,
            max_w=self.params.max_angular_speed_radps,
            max_linear_accel=self.params.max_linear_accel_mps2,
            max_angular_accel=self.params.max_angular_accel_radps2,
        )
        nx, ny, ntheta = integrate_unicycle_rk2(
            self.true_pose.x,
            self.true_pose.y,
            self.true_pose.theta,
            next_v,
            next_w,
            dt,
        )
        return Pose2D(nx, ny, ntheta), next_v, next_w

    def commit_motion(
        self,
        next_pose: Pose2D,
        next_v: float,
        next_w: float,
        dt: float,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Apply validated collision-free motion and update noisy wheel odometry."""
        dx = next_pose.x - self.true_pose.x
        dy = next_pose.y - self.true_pose.y
        step_dist = math.hypot(dx, dy)

        self.prev_v = self.v
        self.prev_omega = self.omega
        self.linear_accel = (next_v - self.v) / dt if dt > 0 else 0.0
        self.angular_accel = (next_w - self.omega) / dt if dt > 0 else 0.0
        self.v = next_v
        self.omega = next_w
        self.wheel_omega_left, self.wheel_omega_right = body_to_wheel_velocities(
            self.v, self.omega, self.params.wheel_radius_m, self.params.wheel_separation_m
        )

        self.true_pose = next_pose.copy()
        self.path_length_m += step_dist
        # Simulated battery consumption (idle electronics + traction power)
        drain = (0.012 + 0.055 * abs(next_v) + 0.020 * abs(next_w)) * dt
        self.battery_pct = max(0.0, self.battery_pct - drain)
        if step_dist > 1e-4 or not self.trajectory:
            self.trajectory.append((self.true_pose.x, self.true_pose.y))

        # Update wheel-odometry estimate with realistic velocity noise + drift
        if rng is not None and (abs(next_v) > 1e-6 or abs(next_w) > 1e-6):
            v_meas = next_v + float(rng.normal(0.0, self.params.odometry_linear_noise_std))
            drift_w = self.params.odometry_drift_rad_per_m * abs(next_v)
            w_meas = next_w + drift_w + float(rng.normal(0.0, self.params.odometry_angular_noise_std))
        else:
            v_meas = next_v
            w_meas = next_w

        ox, oy, otheta = integrate_unicycle_rk2(
            self.odom_pose.x, self.odom_pose.y, self.odom_pose.theta, v_meas, w_meas, dt
        )
        self.odom_pose = Pose2D(ox, oy, otheta)

    def halt_on_collision(self) -> None:
        """Zero robot velocities upon collision without advancing through an obstacle."""
        self.prev_v = self.v
        self.prev_omega = self.omega
        self.v = 0.0
        self.omega = 0.0
        self.linear_accel = 0.0
        self.angular_accel = 0.0
        self.wheel_omega_left = 0.0
        self.wheel_omega_right = 0.0
        self.collided = True

"""2D differential-drive kinematics and numerical integration (RK2 midpoint).

Kinematics:
    x_dot     = v * cos(theta)
    y_dot     = v * sin(theta)
    theta_dot = omega
"""

from __future__ import annotations

import math


def normalize_angle(angle_rad: float) -> float:
    """Wrap an angle in radians to the half-open interval [-pi, pi)."""
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def clamp(value: float, low: float, high: float) -> float:
    """Clamp ``value`` to ``[low, high]``."""
    return max(low, min(high, value))


def body_to_wheel_velocities(
    linear_v: float, angular_w: float, wheel_radius: float, wheel_separation: float
) -> tuple[float, float]:
    """Convert body (v, omega) to left/right wheel angular speeds (rad/s)."""
    if wheel_radius <= 0.0 or wheel_separation <= 0.0:
        raise ValueError("wheel_radius and wheel_separation must be positive")
    half_b = 0.5 * wheel_separation
    v_left = linear_v - angular_w * half_b
    v_right = linear_v + angular_w * half_b
    return v_left / wheel_radius, v_right / wheel_radius


def wheel_to_body_velocities(
    omega_left: float, omega_right: float, wheel_radius: float, wheel_separation: float
) -> tuple[float, float]:
    """Convert left/right wheel angular speeds (rad/s) to body (v, omega)."""
    if wheel_radius <= 0.0 or wheel_separation <= 0.0:
        raise ValueError("wheel_radius and wheel_separation must be positive")
    v_left = omega_left * wheel_radius
    v_right = omega_right * wheel_radius
    linear_v = 0.5 * (v_right + v_left)
    angular_w = (v_right - v_left) / wheel_separation
    return linear_v, angular_w


def apply_acceleration_limits(
    current_v: float,
    current_w: float,
    target_v: float,
    target_w: float,
    dt: float,
    *,
    min_v: float,
    max_v: float,
    max_w: float,
    max_linear_accel: float,
    max_angular_accel: float,
) -> tuple[float, float]:
    """Enforce velocity bounds and finite linear/angular acceleration limits."""
    clamped_target_v = clamp(target_v, min_v, max_v)
    clamped_target_w = clamp(target_w, -max_w, max_w)
    dv_max = max_linear_accel * dt
    dw_max = max_angular_accel * dt
    next_v = current_v + clamp(clamped_target_v - current_v, -dv_max, dv_max)
    next_w = current_w + clamp(clamped_target_w - current_w, -dw_max, dw_max)
    return clamp(next_v, min_v, max_v), clamp(next_w, -max_w, max_w)


def integrate_unicycle_rk2(
    x: float,
    y: float,
    theta: float,
    v: float,
    omega: float,
    dt: float,
) -> tuple[float, float, float]:
    """Integrate differential-drive pose over ``dt`` using 2nd-order Runge-Kutta (midpoint).

    Midpoint scheme:
        theta_mid = theta + 0.5 * omega * dt
        x_next    = x + v * cos(theta_mid) * dt
        y_next    = y + v * sin(theta_mid) * dt
        theta_next = wrap(theta + omega * dt)
    """
    theta_mid = theta + 0.5 * omega * dt
    x_next = x + v * math.cos(theta_mid) * dt
    y_next = y + v * math.sin(theta_mid) * dt
    theta_next = normalize_angle(theta + omega * dt)
    return x_next, y_next, theta_next

"""Vectorized Dynamic Window Approach (DWA) local planner and safety override.

Evaluates candidate (v, omega) trajectories strictly against fused obstacle
detections and the observed occupancy grid — never ground-truth obstacles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from core.physics import normalize_angle
from core.robot import Pose2D, RobotParams
from navigation.occupancy_grid import OccupancyGrid
from sensors.sensor_fusion import FusedObstacleDetection


@dataclass(frozen=True)
class LocalControlResult:
    v_cmd: float
    omega_cmd: float
    best_trajectory: list[tuple[float, float]]
    state_label: str
    emergency_override: bool = False


class DWALocalPlanner:
    """Fast NumPy-vectorized Dynamic Window Approach local obstacle avoidance."""

    def __init__(self, nav_cfg: dict[str, Any], robot_params: RobotParams) -> None:
        self.robot_params = robot_params
        dwa = nav_cfg.get("dwa", {})
        replan = nav_cfg.get("replanning", {})
        self.horizon_s: float = float(dwa.get("prediction_horizon_s", 1.6))
        self.sim_dt_s: float = float(dwa.get("sim_dt_s", 0.10))
        self.linear_samples: int = int(dwa.get("linear_samples", 7))
        self.angular_samples: int = int(dwa.get("angular_samples", 15))
        self.w_heading: float = float(dwa.get("weight_heading", 0.45))
        self.w_clearance: float = float(dwa.get("weight_clearance", 0.35))
        self.w_velocity: float = float(dwa.get("weight_velocity", 0.20))
        self.obstacle_cost_radius_m: float = float(dwa.get("obstacle_cost_radius_m", 0.65))
        self.safety_margin_m: float = float(nav_cfg.get("safety_margin_m", 0.14))
        self.emergency_stop_distance_m: float = float(replan.get("emergency_stop_distance_m", 0.26))
        self.goal_tolerance_m: float = float(nav_cfg.get("goal_tolerance_m", 0.25))

    def _select_lookahead(
        self,
        pose: Pose2D,
        global_path: list[tuple[float, float]],
        goal_xy: tuple[float, float],
        lookahead_m: float = 1.25,
    ) -> tuple[float, float]:
        if not global_path:
            return goal_xy
        best_i = 0
        best_d = math.inf
        for i, (wx, wy) in enumerate(global_path):
            d = math.hypot(wx - pose.x, wy - pose.y)
            if d < best_d:
                best_d = d
                best_i = i
        for j in range(best_i, len(global_path)):
            wx, wy = global_path[j]
            if math.hypot(wx - pose.x, wy - pose.y) >= lookahead_m:
                return wx, wy
        return global_path[-1]

    def compute_velocity(
        self,
        est_pose: Pose2D,
        current_v: float,
        current_w: float,
        control_dt: float,
        global_path: list[tuple[float, float]],
        goal_xy: tuple[float, float],
        forward_detections: list[FusedObstacleDetection],
        all_detections: list[FusedObstacleDetection],
        grid: OccupancyGrid,
    ) -> LocalControlResult:
        """Select optimal safe (v, omega) command within the feasible dynamic window."""
        goal_dist = math.hypot(goal_xy[0] - est_pose.x, goal_xy[1] - est_pose.y)
        if goal_dist <= min(0.18, self.goal_tolerance_m * 0.35):
            return LocalControlResult(0.0, 0.0, [(est_pose.x, est_pose.y)], "GOAL_REACHED")

        # Immediate zero-cooldown safety override if a forward obstacle is critically close
        hard_radius = self.robot_params.radius_m + 0.06
        if forward_detections:
            nearest_fwd = min(forward_detections, key=lambda d: d.range_m)
            if nearest_fwd.range_m <= self.robot_params.radius_m + self.emergency_stop_distance_m * 0.55:
                turn_sign = -1.0 if nearest_fwd.bearing_robot_rad >= 0.0 else 1.0
                return LocalControlResult(
                    v_cmd=min(0.0, self.robot_params.min_linear_speed_mps * 0.4),
                    omega_cmd=turn_sign * self.robot_params.max_angular_speed_radps * 0.9,
                    best_trajectory=[(est_pose.x, est_pose.y)],
                    state_label="SAFETY_OVERRIDE",
                    emergency_override=True,
                )

        target_xy = self._select_lookahead(est_pose, global_path, goal_xy)
        tx, ty = target_xy

        # Feasible dynamic window
        dv = self.robot_params.max_linear_accel_mps2 * max(control_dt * 4.0, 0.22)
        dw = self.robot_params.max_angular_accel_radps2 * max(control_dt * 4.0, 0.22)
        v_low = max(0.0, current_v - dv)
        v_high = min(self.robot_params.max_linear_speed_mps, current_v + dv)
        if v_high < 0.15:
            v_high = min(self.robot_params.max_linear_speed_mps, 0.25)
        w_low = max(-self.robot_params.max_angular_speed_radps, current_w - dw)
        w_high = min(self.robot_params.max_angular_speed_radps, current_w + dw)

        v_vec = np.linspace(v_low, v_high, self.linear_samples)
        w_vec = np.linspace(w_low, w_high, self.angular_samples)
        vv, ww = np.meshgrid(v_vec, w_vec, indexing="ij")
        v_flat = vv.ravel()
        w_flat = ww.ravel()
        n_cand = v_flat.shape[0]
        n_steps = max(2, int(round(self.horizon_s / self.sim_dt_s)))

        # Vectorized RK2 rollout for all candidates simultaneously -> shapes (n_steps+1, n_cand)
        xs = np.empty((n_steps + 1, n_cand), dtype=np.float64)
        ys = np.empty((n_steps + 1, n_cand), dtype=np.float64)
        ths = np.empty((n_steps + 1, n_cand), dtype=np.float64)
        xs[0] = est_pose.x
        ys[0] = est_pose.y
        ths[0] = est_pose.theta

        dt = self.sim_dt_s
        for k in range(n_steps):
            th_mid = ths[k] + 0.5 * w_flat * dt
            xs[k + 1] = xs[k] + v_flat * np.cos(th_mid) * dt
            ys[k + 1] = ys[k] + v_flat * np.sin(th_mid) * dt
            ths[k + 1] = (ths[k] + w_flat * dt + math.pi) % (2.0 * math.pi) - math.pi

        # 1. Wall clearance across all rollout points (skip step 0)
        rx = xs[1:]
        ry = ys[1:]
        wall_clr = np.minimum(
            np.minimum(rx, grid.width_m - rx),
            np.minimum(ry, grid.height_m - ry),
        ) - hard_radius
        min_wall_clr = np.min(wall_clr, axis=0)
        collides = min_wall_clr <= 0.0
        min_clr = np.minimum(self.obstacle_cost_radius_m, np.maximum(0.0, min_wall_clr))

        # 2. Observed occupancy grid collision check
        occ_mask = grid.probabilities() > grid.occupied_threshold
        gc = np.clip(np.floor(rx / grid.resolution_m).astype(np.int32), 0, grid.cols - 1)
        gr = np.clip(np.floor(ry / grid.resolution_m).astype(np.int32), 0, grid.rows - 1)
        grid_hit = np.any(occ_mask[gr, gc], axis=0)
        collides |= grid_hit

        # 3. Fused obstacle point clearance (vectorized against nearby fused points)
        obs_pts = np.array(
            [(d.world_x, d.world_y) for d in all_detections if d.range_m <= 3.8],
            dtype=np.float64,
        )
        if obs_pts.size > 0:
            # Broadcast (n_steps, n_cand, 1) vs (1, 1, n_obs)
            dx = rx[:, :, None] - obs_pts[None, None, :, 0]
            dy = ry[:, :, None] - obs_pts[None, None, :, 1]
            d_obs = np.sqrt(dx * dx + dy * dy) - hard_radius
            cand_obs_clr = np.min(d_obs, axis=(0, 2))
            collides |= cand_obs_clr <= 0.0
            min_clr = np.minimum(min_clr, np.maximum(0.0, cand_obs_clr))

        valid_idx = np.where(~collides)[0]
        if valid_idx.size == 0:
            desired_th = math.atan2(ty - est_pose.y, tx - est_pose.x)
            err = normalize_angle(desired_th - est_pose.theta)
            turn = 1.0 if err >= 0.0 else -1.0
            return LocalControlResult(
                v_cmd=0.0,
                omega_cmd=turn * self.robot_params.max_angular_speed_radps * 0.85,
                best_trajectory=[(est_pose.x, est_pose.y)],
                state_label="RECOVERY_ROTATE",
            )

        # Score valid trajectories
        end_x = xs[-1, valid_idx]
        end_y = ys[-1, valid_idx]
        end_th = ths[-1, valid_idx]
        cand_v = v_flat[valid_idx]
        cand_w = w_flat[valid_idx]

        desired_th = np.arctan2(ty - end_y, tx - end_x)
        heading_err = np.abs((desired_th - end_th + math.pi) % (2.0 * math.pi) - math.pi)
        heading_score = 1.0 - (heading_err / math.pi)

        start_dist = math.hypot(tx - est_pose.x, ty - est_pose.y)
        end_dist = np.hypot(tx - end_x, ty - end_y)
        max_step_dist = max(self.robot_params.max_linear_speed_mps * self.horizon_s, 0.2)
        progress_score = np.clip((start_dist - end_dist) / max_step_dist, -1.0, 1.0)

        clearance_score = np.clip(min_clr[valid_idx] / max(self.obstacle_cost_radius_m, 0.1), 0.0, 1.0)
        vel_score = cand_v / max(self.robot_params.max_linear_speed_mps, 0.1)

        # Penalize standing completely still so DWA never chooses standstill over progress
        standstill_penalty = np.where((cand_v < 0.04) & (np.abs(cand_w) < 0.10), -0.65, 0.0)

        scores = (
            self.w_heading * (0.45 * heading_score + 0.55 * progress_score)
            + self.w_clearance * clearance_score
            + self.w_velocity * vel_score
            + standstill_penalty
        )
        best_local = int(np.argmax(scores))
        best_i = int(valid_idx[best_local])
        best_traj = [(float(xs[k, best_i]), float(ys[k, best_i])) for k in range(n_steps + 1)]
        state = (
            "AVOIDING_OBSTACLE"
            if forward_detections and min(d.range_m for d in forward_detections) < 1.35
            else "TRACKING_PATH"
        )
        return LocalControlResult(float(v_flat[best_i]), float(w_flat[best_i]), best_traj, state)

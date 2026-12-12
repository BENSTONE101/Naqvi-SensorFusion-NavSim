"""Replanning trigger monitor with configurable cooldown and event logging."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

from core.robot import Pose2D
from navigation.occupancy_grid import OccupancyGrid
from sensors.sensor_fusion import FusedObstacleDetection


@dataclass(frozen=True)
class ReplanEvent:
    timestamp_s: float
    reason: str
    robot_x: float
    robot_y: float


class ReplanningMonitor:
    """Monitors path validity, deviation, stuck state, and dynamic obstacle threats."""

    def __init__(self, nav_cfg: dict[str, Any], robot_radius_m: float) -> None:
        rp = nav_cfg.get("replanning", {})
        self.cooldown_s: float = float(rp.get("cooldown_s", 0.60))
        self.deviation_threshold_m: float = float(rp.get("path_deviation_threshold_m", 0.60))
        self.stuck_window_s: float = float(rp.get("stuck_window_s", 2.5))
        self.stuck_distance_threshold_m: float = float(rp.get("stuck_distance_threshold_m", 0.08))
        self.emergency_stop_distance_m: float = float(rp.get("emergency_stop_distance_m", 0.26))
        self.inflation_radius_m: float = float(robot_radius_m) + float(nav_cfg.get("safety_margin_m", 0.14))

        self.events: list[ReplanEvent] = []
        self._last_replan_time_s: float = -1e9
        self._pose_history: deque[tuple[float, float, float]] = deque()

    def reset(self) -> None:
        self.events.clear()
        self._last_replan_time_s = -1e9
        self._pose_history.clear()

    def record_event(self, sim_time_s: float, reason: str, pose: Pose2D) -> ReplanEvent:
        self._last_replan_time_s = sim_time_s
        ev = ReplanEvent(sim_time_s, reason, pose.x, pose.y)
        self.events.append(ev)
        return ev

    def evaluate(
        self,
        sim_time_s: float,
        est_pose: Pose2D,
        current_path: list[tuple[float, float]],
        forward_detections: list[FusedObstacleDetection],
        grid: OccupancyGrid,
    ) -> tuple[bool, str]:
        """Return (should_replan, reason)."""
        self._pose_history.append((sim_time_s, est_pose.x, est_pose.y))
        while self._pose_history and sim_time_s - self._pose_history[0][0] > self.stuck_window_s:
            self._pose_history.popleft()

        if not current_path:
            return True, "initial_plan"

        # Immediate safety override bypasses cooldown
        if forward_detections:
            nearest = min(d.range_m for d in forward_detections)
            if nearest <= self.emergency_stop_distance_m + 0.18:
                if sim_time_s - self._last_replan_time_s >= 0.20:
                    return True, "dynamic_obstacle_threat"

        if sim_time_s - self._last_replan_time_s < self.cooldown_s:
            return False, ""

        # Check if upcoming path waypoints are now occupied on observed grid
        inflated = grid.get_inflated_obstacle_mask(self.inflation_radius_m * 0.85)
        for wx, wy in current_path[1:]:
            if math.hypot(wx - est_pose.x, wy - est_pose.y) <= 3.5:
                if grid.is_world_point_occupied(wx, wy, inflated):
                    return True, "blocked_route"

        # Check robot deviation from planned route
        min_path_dist = min(math.hypot(wx - est_pose.x, wy - est_pose.y) for wx, wy in current_path)
        if min_path_dist > self.deviation_threshold_m:
            return True, "robot_deviation"

        # Check stuck / no progress
        if self._pose_history and (sim_time_s - self._pose_history[0][0]) >= self.stuck_window_s * 0.9:
            _, ox, oy = self._pose_history[0]
            if math.hypot(est_pose.x - ox, est_pose.y - oy) < self.stuck_distance_threshold_m:
                return True, "no_progress"

        return False, ""

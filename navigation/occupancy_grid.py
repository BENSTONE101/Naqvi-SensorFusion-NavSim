"""2D probabilistic log-odds occupancy grid updated solely from sensor observations.

Maintains strict separation from ground-truth obstacles. Supports stale-cell
log-odds decay so moving dynamic obstacles clear their prior occupied trails.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation

from core.robot import Pose2D
from sensors.base_sensor import RangeMeasurement
from sensors.sensor_fusion import FusedObstacleDetection

CELL_UNKNOWN = 0
CELL_FREE = 1
CELL_OCCUPIED = 2


def _bresenham(c0: int, r0: int, c1: int, r1: int) -> list[tuple[int, int]]:
    """Integer Bresenham line algorithm returning grid cells from (c0, r0) to (c1, r1)."""
    cells: list[tuple[int, int]] = []
    dc = abs(c1 - c0)
    dr = abs(r1 - r0)
    sc = 1 if c0 < c1 else -1
    sr = 1 if r0 < r1 else -1
    err = dc - dr
    c, r = c0, r0
    while True:
        cells.append((c, r))
        if c == c1 and r == r1:
            break
        e2 = 2 * err
        if e2 > -dr:
            err -= dr
            c += sc
        if e2 < dc:
            err += dc
            r += sr
    return cells


class OccupancyGrid:
    """Log-odds 2D occupancy grid map for autonomous planning."""

    def __init__(self, width_m: float, height_m: float, occ_cfg: dict[str, Any]) -> None:
        self.width_m: float = float(width_m)
        self.height_m: float = float(height_m)
        self.resolution_m: float = float(occ_cfg.get("resolution_m", 0.10))
        self.log_odds_hit: float = float(occ_cfg.get("log_odds_hit", 0.85))
        self.log_odds_miss: float = float(occ_cfg.get("log_odds_miss", -0.40))
        self.log_odds_min: float = float(occ_cfg.get("log_odds_min", -4.0))
        self.log_odds_max: float = float(occ_cfg.get("log_odds_max", 5.0))
        self.occupied_threshold: float = float(occ_cfg.get("occupied_threshold", 0.65))
        self.free_threshold: float = float(occ_cfg.get("free_threshold", 0.35))
        self.decay_rate_per_sec: float = float(occ_cfg.get("decay_rate_per_sec", 0.15))

        self.cols: int = max(2, int(math.ceil(self.width_m / self.resolution_m)))
        self.rows: int = max(2, int(math.ceil(self.height_m / self.resolution_m)))
        self.log_odds: np.ndarray = np.zeros((self.rows, self.cols), dtype=np.float32)

    def reset(self) -> None:
        self.log_odds.fill(0.0)

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        c = int(math.floor(x / self.resolution_m))
        r = int(math.floor(y / self.resolution_m))
        c = max(0, min(self.cols - 1, c))
        r = max(0, min(self.rows - 1, r))
        return c, r

    def grid_to_world(self, c: int, r: int) -> tuple[float, float]:
        return (c + 0.5) * self.resolution_m, (r + 0.5) * self.resolution_m

    def in_bounds(self, c: int, r: int) -> bool:
        return 0 <= c < self.cols and 0 <= r < self.rows

    def probabilities(self) -> np.ndarray:
        """Convert log-odds matrix to occupancy probabilities in [0, 1]."""
        return 1.0 / (1.0 + np.exp(-self.log_odds))

    def cell_states(self) -> np.ndarray:
        """Classify cells into CELL_UNKNOWN (0), CELL_FREE (1), CELL_OCCUPIED (2)."""
        probs = self.probabilities()
        states = np.full(probs.shape, CELL_UNKNOWN, dtype=np.int8)
        states[probs < self.free_threshold] = CELL_FREE
        states[probs > self.occupied_threshold] = CELL_OCCUPIED
        return states

    def decay_stale_cells(self, dt: float) -> None:
        """Gently pull positive occupied log-odds toward 0 so dynamic obstacles clear trails."""
        if self.decay_rate_per_sec <= 0.0 or dt <= 0.0:
            return
        factor = math.exp(-self.decay_rate_per_sec * dt)
        pos = self.log_odds > 0.0
        self.log_odds[pos] *= factor

    def update_from_observations(
        self,
        est_pose: Pose2D,
        raw_readings: list[RangeMeasurement],
        fused_detections: list[FusedObstacleDetection],
        *,
        confidence_weighted: bool = True,
        free_ray_max_m: float = 4.5,
    ) -> None:
        """Carve free space along valid rays and mark occupied endpoints from fused detections."""
        rc, rr = self.world_to_grid(est_pose.x, est_pose.y)
        c_p = math.cos(est_pose.theta)
        s_p = math.sin(est_pose.theta)

        # 1. Free-space ray carving from valid range beams (capped for speed)
        for m in raw_readings:
            if not m.valid or m.dropped:
                continue
            r_len = m.measured_range_m if (m.hit and math.isfinite(m.measured_range_m)) else free_ray_max_m
            r_len = min(r_len, free_ray_max_m)
            if r_len <= 0.05:
                continue
            rx = m.origin_robot_x + r_len * math.cos(m.angle_robot_rad)
            ry = m.origin_robot_y + r_len * math.sin(m.angle_robot_rad)
            ex = est_pose.x + rx * c_p - ry * s_p
            ey = est_pose.y + rx * s_p + ry * c_p
            ec, er = self.world_to_grid(ex, ey)
            ray_cells = _bresenham(rc, rr, ec, er)
            # Carve strictly interior cells (leave endpoint for fused hit update)
            for cc, cr in ray_cells[:-1]:
                self.log_odds[cr, cc] = max(self.log_odds_min, self.log_odds[cr, cc] + self.log_odds_miss)

        # 2. Mark occupied cells at fused obstacle detections weighted by confidence
        for det in fused_detections:
            ec, er = self.world_to_grid(det.world_x, det.world_y)
            ray_cells = _bresenham(rc, rr, ec, er)
            for cc, cr in ray_cells[:-1]:
                self.log_odds[cr, cc] = max(self.log_odds_min, self.log_odds[cr, cc] + 0.5 * self.log_odds_miss)
            weight = det.confidence if confidence_weighted else 1.0
            inc = self.log_odds_hit * max(0.25, weight)
            self.log_odds[er, ec] = min(self.log_odds_max, self.log_odds[er, ec] + inc)

        # Robot's own footprint cell is observed free
        self.log_odds[rr, rc] = max(self.log_odds_min, self.log_odds[rr, rc] + self.log_odds_miss)

    def get_inflated_obstacle_mask(self, inflation_radius_m: float) -> np.ndarray:
        """Return boolean mask of occupied cells inflated by ``inflation_radius_m``."""
        occ_mask = self.probabilities() > self.occupied_threshold
        # Also mark outer 1-cell border as arena wall
        occ_mask[0, :] = True
        occ_mask[-1, :] = True
        occ_mask[:, 0] = True
        occ_mask[:, -1] = True

        rad_cells = max(0, int(math.ceil(inflation_radius_m / self.resolution_m)))
        if rad_cells == 0:
            return occ_mask

        y, x = np.ogrid[-rad_cells : rad_cells + 1, -rad_cells : rad_cells + 1]
        kernel = (x * x + y * y) <= (rad_cells * rad_cells)
        return binary_dilation(occ_mask, structure=kernel)

    def is_world_point_occupied(self, x: float, y: float, inflated_mask: np.ndarray | None = None) -> bool:
        if x <= 0.0 or x >= self.width_m or y <= 0.0 or y >= self.height_m:
            return True
        c, r = self.world_to_grid(x, y)
        if inflated_mask is not None:
            return bool(inflated_mask[r, c])
        return bool(self.probabilities()[r, c] > self.occupied_threshold)

"""A* global path planner with obstacle inflation, path smoothing, and reachability check.

Operates strictly on the sensor-updated OccupancyGrid (never ground truth).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from navigation.occupancy_grid import OccupancyGrid

_NEIGHBORS_8: tuple[tuple[int, int, float], ...] = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, math.sqrt(2.0)),
    (1, -1, math.sqrt(2.0)),
    (-1, 1, math.sqrt(2.0)),
    (-1, -1, math.sqrt(2.0)),
)


@dataclass(frozen=True)
class GlobalPlanResult:
    reachable: bool
    waypoints: list[tuple[float, float]]
    raw_cell_count: int
    reason: str = ""


class AStarGlobalPlanner:
    """8-connected A* global planner on an inflated 2D occupancy grid."""

    def __init__(self, nav_cfg: dict[str, Any], robot_radius_m: float) -> None:
        self.robot_radius_m: float = float(robot_radius_m)
        self.safety_margin_m: float = float(nav_cfg.get("safety_margin_m", 0.14))
        self.enable_smoothing: bool = bool(nav_cfg.get("path_smoothing", True))
        self.weight_data: float = float(nav_cfg.get("smoothing_weight_data", 0.45))
        self.weight_smooth: float = float(nav_cfg.get("smoothing_weight_smooth", 0.30))

    @property
    def inflation_radius_m(self) -> float:
        return self.robot_radius_m + self.safety_margin_m

    def _find_nearest_free(self, mask: np.ndarray, c: int, r: int, max_radius: int = 6) -> tuple[int, int] | None:
        rows, cols = mask.shape
        if not mask[r, c]:
            return c, r
        for rad in range(1, max_radius + 1):
            for dr in range(-rad, rad + 1):
                for dc in range(-rad, rad + 1):
                    if abs(dr) != rad and abs(dc) != rad:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols and not mask[nr, nc]:
                        return nc, nr
        return None

    def plan(
        self,
        grid: OccupancyGrid,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
    ) -> GlobalPlanResult:
        inflated = grid.get_inflated_obstacle_mask(self.inflation_radius_m)
        sc, sr = grid.world_to_grid(start_xy[0], start_xy[1])
        gc, gr = grid.world_to_grid(goal_xy[0], goal_xy[1])

        # Allow robot to plan out of an inflated safety rim while staying inside arena
        start_cell = self._find_nearest_free(inflated, sc, sr, max_radius=5)
        if start_cell is None:
            return GlobalPlanResult(False, [], 0, reason="Start cell surrounded by observed obstacles")
        goal_cell = self._find_nearest_free(inflated, gc, gr, max_radius=3)
        if goal_cell is None:
            return GlobalPlanResult(False, [], 0, reason="Goal cell blocked by observed obstacles")

        sc, sr = start_cell
        gc, gr = goal_cell
        rows, cols = inflated.shape

        g_score: dict[tuple[int, int], float] = {(sc, sr): 0.0}
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        open_heap: list[tuple[float, int, int]] = [(math.hypot(gc - sc, gr - sr), sc, sr)]
        closed: set[tuple[int, int]] = set()

        found = False
        while open_heap:
            _f, cc, cr = heapq.heappop(open_heap)
            if (cc, cr) in closed:
                continue
            if cc == gc and cr == gr:
                found = True
                break
            closed.add((cc, cr))
            cur_g = g_score[(cc, cr)]

            for dc, dr, step_cost in _NEIGHBORS_8:
                nc, nr = cc + dc, cr + dr
                if not (0 <= nc < cols and 0 <= nr < rows):
                    continue
                if inflated[nr, nc]:
                    continue
                # Prevent corner-cutting across diagonal obstacles
                if dc != 0 and dr != 0 and (inflated[cr, nc] or inflated[nr, cc]):
                    continue
                tentative_g = cur_g + step_cost
                if tentative_g < g_score.get((nc, nr), math.inf):
                    g_score[(nc, nr)] = tentative_g
                    came_from[(nc, nr)] = (cc, cr)
                    h = math.hypot(gc - nc, gr - nr)
                    heapq.heappush(open_heap, (tentative_g + h, nc, nr))

        if not found:
            return GlobalPlanResult(False, [], 0, reason="No collision-free path found on occupancy grid")

        # Reconstruct path
        cells: list[tuple[int, int]] = []
        node = (gc, gr)
        while node in came_from:
            cells.append(node)
            node = came_from[node]
        cells.append((sc, sr))
        cells.reverse()

        # Downsample dense grid steps slightly before smoothing
        world_pts = [grid.grid_to_world(c, r) for c, r in cells]
        world_pts[0] = start_xy
        world_pts[-1] = goal_xy

        if len(world_pts) > 3:
            subsampled = [world_pts[0]] + world_pts[2:-1:2] + [world_pts[-1]]
        else:
            subsampled = world_pts

        if self.enable_smoothing and len(subsampled) >= 3:
            smoothed = self._smooth_path(subsampled, grid, inflated)
        else:
            smoothed = subsampled

        return GlobalPlanResult(True, smoothed, len(cells))

    def _smooth_path(
        self,
        path: list[tuple[float, float]],
        grid: OccupancyGrid,
        inflated: np.ndarray,
    ) -> list[tuple[float, float]]:
        pts = [list(p) for p in path]
        orig = [list(p) for p in path]
        for _ in range(18):
            max_change = 0.0
            for i in range(1, len(pts) - 1):
                old_x, old_y = pts[i][0], pts[i][1]
                nx = old_x + self.weight_data * (orig[i][0] - old_x) + self.weight_smooth * (
                    pts[i - 1][0] + pts[i + 1][0] - 2.0 * old_x
                )
                ny = old_y + self.weight_data * (orig[i][1] - old_y) + self.weight_smooth * (
                    pts[i - 1][1] + pts[i + 1][1] - 2.0 * old_y
                )
                if not grid.is_world_point_occupied(nx, ny, inflated):
                    pts[i][0], pts[i][1] = nx, ny
                    max_change = max(max_change, abs(nx - old_x) + abs(ny - old_y))
            if max_change < 1e-3:
                break
        return [(p[0], p[1]) for p in pts]

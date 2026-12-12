"""Static and dynamic 2D obstacles with exact analytic collision & raycasting.

Supports circular, oriented rectangular, and polygonal obstacles with static,
linear, waypoint, and circular/periodic movement patterns.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.physics import normalize_angle

VALID_SHAPES = ("circle", "rectangle", "polygon")
VALID_MOVEMENT_MODES = ("static", "linear", "waypoint", "circular")


def _point_to_segment_distance(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    seg_len_sq = vx * vx + vy * vy
    if seg_len_sq <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / seg_len_sq))
    proj_x = ax + t * vx
    proj_y = ay + t * vy
    return math.hypot(px - proj_x, py - proj_y)


def _point_in_polygon(px: float, py: float, verts: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(verts)
    j = n - 1
    for i in range(n):
        xi, yi = verts[i]
        xj, yj = verts[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi + 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def _ray_segments_batch(
    ox: float,
    oy: float,
    cos_a: np.ndarray,
    sin_a: np.ndarray,
    verts: list[tuple[float, float]],
    max_range: float,
) -> np.ndarray:
    """Vectorized ray-vs-polygon-edges intersection for an array of rays."""
    n_rays = cos_a.shape[0]
    best = np.full(n_rays, np.inf, dtype=np.float64)
    n_v = len(verts)
    for i in range(n_v):
        ax, ay = verts[i]
        bx, by = verts[(i + 1) % n_v]
        sx = bx - ax
        sy = by - ay
        # Solve O + t*D = A + u*S  ->  denom = D x S = cos_a * sy - sin_a * sx
        denom = cos_a * sy - sin_a * sx
        valid = np.abs(denom) > 1e-10
        if not np.any(valid):
            continue
        qpx = ax - ox
        qpy = ay - oy
        t = np.empty(n_rays, dtype=np.float64)
        u = np.empty(n_rays, dtype=np.float64)
        t[valid] = (qpx * sy - qpy * sx) / denom[valid]
        u[valid] = (qpx * sin_a[valid] - qpy * cos_a[valid]) / denom[valid]
        hit = valid & (t >= 0.0) & (t <= max_range) & (u >= 0.0) & (u <= 1.0)
        if np.any(hit):
            best = np.where(hit & (t < best), t, best)
    return best


@dataclass
class Obstacle:
    """Represents a static or dynamic 2D obstacle in the simulation arena."""

    obstacle_id: str
    shape: str = "circle"
    x: float = 2.0
    y: float = 2.0
    angle_rad: float = 0.0
    radius_m: float = 0.45
    width_m: float = 0.90
    height_m: float = 0.60
    local_vertices: list[tuple[float, float]] = field(default_factory=list)
    movement_mode: str = "static"
    dynamic_enabled: bool = True
    speed_mps: float = 0.0
    direction_rad: float = 0.0
    waypoints: list[tuple[float, float]] = field(default_factory=list)
    loop: bool = True
    orbit_center: tuple[float, float] | None = None
    orbit_radius_m: float = 1.0
    bounds: tuple[float, float, float, float] | None = None  # (xmin, ymin, xmax, ymax)
    movement_seed: int = 0

    # Runtime dynamic state (resettable to initial state)
    vx: float = 0.0
    vy: float = 0.0
    _init_x: float = field(init=False, repr=False)
    _init_y: float = field(init=False, repr=False)
    _init_direction: float = field(init=False, repr=False)
    _waypoint_index: int = field(default=0, init=False, repr=False)
    _waypoint_dir: int = field(default=1, init=False, repr=False)
    _orbit_angle: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.shape not in VALID_SHAPES:
            raise ValueError(f"Unsupported obstacle shape: {self.shape}")
        if self.movement_mode not in VALID_MOVEMENT_MODES:
            raise ValueError(f"Unsupported movement_mode: {self.movement_mode}")
        if self.shape == "circle" and self.radius_m <= 0.0:
            raise ValueError("Circle obstacle radius_m must be > 0")
        if self.shape == "rectangle" and (self.width_m <= 0.0 or self.height_m <= 0.0):
            raise ValueError("Rectangle width_m and height_m must be > 0")
        if self.shape == "polygon" and len(self.local_vertices) < 3:
            # Default regular pentagon if none supplied
            r = max(self.radius_m, 0.35)
            self.local_vertices = [
                (r * math.cos(2.0 * math.pi * k / 5.0), r * math.sin(2.0 * math.pi * k / 5.0))
                for k in range(5)
            ]
        if self.speed_mps < 0.0:
            raise ValueError("Obstacle speed_mps cannot be negative")

        self.angle_rad = normalize_angle(self.angle_rad)
        self._init_x = self.x
        self._init_y = self.y
        self._init_direction = self.direction_rad
        if self.movement_mode == "circular":
            if self.orbit_center is None:
                self.orbit_center = (self.x - self.orbit_radius_m, self.y)
            self._orbit_angle = math.atan2(
                self.y - self.orbit_center[1], self.x - self.orbit_center[0]
            )
        if self.movement_mode == "waypoint" and not self.waypoints:
            self.waypoints = [
                (self.x, self.y),
                (
                    self.x + 1.5 * math.cos(self.direction_rad),
                    self.y + 1.5 * math.sin(self.direction_rad),
                ),
            ]

    @property
    def is_dynamic(self) -> bool:
        return self.movement_mode != "static" and self.dynamic_enabled and self.speed_mps > 0.0

    def bounding_radius(self) -> float:
        """Conservative outer bounding radius for fast broad-phase checks."""
        if self.shape == "circle":
            return self.radius_m
        if self.shape == "rectangle":
            return 0.5 * math.hypot(self.width_m, self.height_m)
        return max((math.hypot(vx, vy) for vx, vy in self.local_vertices), default=self.radius_m)

    def world_vertices(self) -> list[tuple[float, float]]:
        """Return world-space polygon vertices (for rectangles and polygons)."""
        c = math.cos(self.angle_rad)
        s = math.sin(self.angle_rad)
        if self.shape == "rectangle":
            hw = 0.5 * self.width_m
            hh = 0.5 * self.height_m
            locals_ = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
        elif self.shape == "polygon":
            locals_ = self.local_vertices
        else:
            return []
        return [(self.x + lx * c - ly * s, self.y + lx * s + ly * c) for lx, ly in locals_]

    def contains_point(self, px: float, py: float) -> bool:
        return self.signed_distance_to_point(px, py) <= 0.0

    def signed_distance_to_point(self, px: float, py: float) -> float:
        """Exact signed Euclidean distance from (px, py) to obstacle boundary (<= 0 if inside)."""
        if self.shape == "circle":
            return math.hypot(px - self.x, py - self.y) - self.radius_m

        if self.shape == "rectangle":
            # Transform into rectangle local frame
            dx = px - self.x
            dy = py - self.y
            c = math.cos(-self.angle_rad)
            s = math.sin(-self.angle_rad)
            lx = dx * c - dy * s
            ly = dx * s + dy * c
            qx = abs(lx) - 0.5 * self.width_m
            qy = abs(ly) - 0.5 * self.height_m
            outside = math.hypot(max(qx, 0.0), max(qy, 0.0))
            inside = min(max(qx, qy), 0.0)
            return outside + inside

        # General polygon
        verts = self.world_vertices()
        n = len(verts)
        min_edge_d = min(
            _point_to_segment_distance(px, py, verts[i][0], verts[i][1], verts[(i + 1) % n][0], verts[(i + 1) % n][1])
            for i in range(n)
        )
        return -min_edge_d if _point_in_polygon(px, py, verts) else min_edge_d

    def collides_with_circle(self, cx: float, cy: float, radius: float) -> bool:
        return self.signed_distance_to_point(cx, cy) <= radius

    def raycast_batch(
        self,
        ox: float,
        oy: float,
        cos_a: np.ndarray,
        sin_a: np.ndarray,
        max_range: float,
    ) -> np.ndarray:
        """Return exact intersection distances (inf if miss) for an array of rays."""
        if self.shape == "circle":
            # Vectorized ray-circle intersection: ||O + t*D - C||^2 = R^2
            fx = ox - self.x
            fy = oy - self.y
            b = 2.0 * (fx * cos_a + fy * sin_a)
            c = fx * fx + fy * fy - self.radius_m * self.radius_m
            disc = b * b - 4.0 * c
            hits = np.full(cos_a.shape, np.inf, dtype=np.float64)
            mask = disc >= 0.0
            if not np.any(mask):
                return hits
            sqrt_d = np.sqrt(disc[mask])
            t1 = 0.5 * (-b[mask] - sqrt_d)
            t2 = 0.5 * (-b[mask] + sqrt_d)
            t = np.where(t1 >= 0.0, t1, np.where(t2 >= 0.0, t2, np.inf))
            t = np.where(t <= max_range, t, np.inf)
            hits[mask] = t
            return hits

        return _ray_segments_batch(ox, oy, cos_a, sin_a, self.world_vertices(), max_range)

    def reset_motion(self) -> None:
        """Restore obstacle to its initial position and motion state."""
        self.x = self._init_x
        self.y = self._init_y
        self.direction_rad = self._init_direction
        self.vx = 0.0
        self.vy = 0.0
        self._waypoint_index = 0
        self._waypoint_dir = 1
        if self.movement_mode == "circular" and self.orbit_center is not None:
            self._orbit_angle = math.atan2(
                self.y - self.orbit_center[1], self.x - self.orbit_center[0]
            )

    def set_position(self, x: float, y: float, *, update_initial: bool = True) -> None:
        dx = x - self.x
        dy = y - self.y
        self.x = float(x)
        self.y = float(y)
        if update_initial:
            self._init_x = self.x
            self._init_y = self.y
            if self.orbit_center is not None:
                self.orbit_center = (self.orbit_center[0] + dx, self.orbit_center[1] + dy)
            if self.waypoints:
                self.waypoints = [(wx + dx, wy + dy) for wx, wy in self.waypoints]

    def step(
        self,
        dt: float,
        arena_width: float,
        arena_height: float,
        *,
        global_dynamic_enabled: bool = True,
    ) -> None:
        """Advance obstacle position by ``dt`` according to its movement mode."""
        if not global_dynamic_enabled or not self.is_dynamic:
            self.vx = 0.0
            self.vy = 0.0
            return

        margin = self.bounding_radius() + 0.05
        if self.bounds is not None:
            xmin, ymin, xmax, ymax = self.bounds
        else:
            xmin, ymin, xmax, ymax = margin, margin, arena_width - margin, arena_height - margin

        prev_x, prev_y = self.x, self.y

        if self.movement_mode == "linear":
            vx = self.speed_mps * math.cos(self.direction_rad)
            vy = self.speed_mps * math.sin(self.direction_rad)
            nx = self.x + vx * dt
            ny = self.y + vy * dt
            if self.loop:
                if nx < xmin:
                    nx = xmin + (xmin - nx)
                    vx = abs(vx)
                elif nx > xmax:
                    nx = xmax - (nx - xmax)
                    vx = -abs(vx)
                if ny < ymin:
                    ny = ymin + (ymin - ny)
                    vy = abs(vy)
                elif ny > ymax:
                    ny = ymax - (ny - ymax)
                    vy = -abs(vy)
                self.direction_rad = math.atan2(vy, vx)
            else:
                nx = max(xmin, min(xmax, nx))
                ny = max(ymin, min(ymax, ny))
            self.x, self.y = nx, ny

        elif self.movement_mode == "waypoint" and len(self.waypoints) >= 2:
            target_x, target_y = self.waypoints[self._waypoint_index]
            dx = target_x - self.x
            dy = target_y - self.y
            dist = math.hypot(dx, dy)
            step_len = self.speed_mps * dt
            if dist <= step_len + 1e-6:
                self.x, self.y = target_x, target_y
                if self.loop:
                    self._waypoint_index = (self._waypoint_index + 1) % len(self.waypoints)
                else:
                    nxt = self._waypoint_index + self._waypoint_dir
                    if nxt >= len(self.waypoints) or nxt < 0:
                        self._waypoint_dir *= -1
                        nxt = self._waypoint_index + self._waypoint_dir
                    self._waypoint_index = max(0, min(len(self.waypoints) - 1, nxt))
            else:
                self.x += (dx / dist) * step_len
                self.y += (dy / dist) * step_len
                self.direction_rad = math.atan2(dy, dx)

        elif self.movement_mode == "circular" and self.orbit_center is not None:
            r = max(self.orbit_radius_m, 0.1)
            omega = self.speed_mps / r
            self._orbit_angle = normalize_angle(self._orbit_angle + omega * dt)
            nx = self.orbit_center[0] + r * math.cos(self._orbit_angle)
            ny = self.orbit_center[1] + r * math.sin(self._orbit_angle)
            self.x = max(xmin, min(xmax, nx))
            self.y = max(ymin, min(ymax, ny))
            self.direction_rad = normalize_angle(self._orbit_angle + 0.5 * math.pi)

        if dt > 0.0:
            self.vx = (self.x - prev_x) / dt
            self.vy = (self.y - prev_y) / dt

    def clone(self) -> Obstacle:
        return copy.deepcopy(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "obstacle_id": self.obstacle_id,
            "shape": self.shape,
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "angle_rad": round(self.angle_rad, 4),
            "radius_m": round(self.radius_m, 4),
            "width_m": round(self.width_m, 4),
            "height_m": round(self.height_m, 4),
            "local_vertices": [[round(vx, 4), round(vy, 4)] for vx, vy in self.local_vertices],
            "movement_mode": self.movement_mode,
            "dynamic_enabled": self.dynamic_enabled,
            "speed_mps": round(self.speed_mps, 4),
            "direction_rad": round(self.direction_rad, 4),
            "waypoints": [[round(wx, 4), round(wy, 4)] for wx, wy in self.waypoints],
            "loop": self.loop,
            "orbit_center": list(self.orbit_center) if self.orbit_center is not None else None,
            "orbit_radius_m": round(self.orbit_radius_m, 4),
            "bounds": list(self.bounds) if self.bounds is not None else None,
            "movement_seed": self.movement_seed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Obstacle:
        return cls(
            obstacle_id=str(data["obstacle_id"]),
            shape=str(data.get("shape", "circle")),
            x=float(data["x"]),
            y=float(data["y"]),
            angle_rad=float(data.get("angle_rad", 0.0)),
            radius_m=float(data.get("radius_m", 0.45)),
            width_m=float(data.get("width_m", 0.90)),
            height_m=float(data.get("height_m", 0.60)),
            local_vertices=[(float(p[0]), float(p[1])) for p in data.get("local_vertices", [])],
            movement_mode=str(data.get("movement_mode", "static")),
            dynamic_enabled=bool(data.get("dynamic_enabled", True)),
            speed_mps=float(data.get("speed_mps", 0.0)),
            direction_rad=float(data.get("direction_rad", 0.0)),
            waypoints=[(float(p[0]), float(p[1])) for p in data.get("waypoints", [])],
            loop=bool(data.get("loop", True)),
            orbit_center=(
                (float(data["orbit_center"][0]), float(data["orbit_center"][1]))
                if data.get("orbit_center") is not None
                else None
            ),
            orbit_radius_m=float(data.get("orbit_radius_m", 1.0)),
            bounds=tuple(float(v) for v in data["bounds"]) if data.get("bounds") is not None else None,
            movement_seed=int(data.get("movement_seed", 0)),
        )

"""2D ground-truth simulation environment, presets, randomizer, and raycasting.

Represents ground-truth geometry ONLY. Sensor modules query this environment to
produce noisy measurements; navigation planners must never read obstacles from
this class directly.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from core.obstacles import Obstacle
from core.robot import Pose2D

ENVIRONMENT_PRESETS: tuple[str, ...] = (
    "warehouse_paper",
    "empty_arena",
    "simple_corridor",
    "narrow_corridor",
    "sparse_obstacles",
    "medium_obstacles",
    "dense_obstacles",
    "random_obstacles",
    "dynamic_obstacles",
    "complex_navigation",
)


@dataclass
class RandomizerSettings:
    min_obstacles: int = 6
    max_obstacles: int = 16
    min_radius_m: float = 0.25
    max_radius_m: float = 0.65
    min_width_m: float = 0.40
    max_width_m: float = 1.30
    min_height_m: float = 0.40
    max_height_m: float = 1.30
    min_spacing_m: float = 0.55
    start_clearance_m: float = 1.10
    goal_clearance_m: float = 1.10
    dynamic_ratio: float = 0.25
    min_dynamic_speed_mps: float = 0.15
    max_dynamic_speed_mps: float = 0.45
    allow_polygons: bool = True
    seed: int = 42

    @classmethod
    def from_config(cls, sim_cfg: dict[str, Any], seed: int | None = None) -> RandomizerSettings:
        r = sim_cfg.get("randomizer", {})
        return cls(
            min_obstacles=int(r.get("min_obstacles", 6)),
            max_obstacles=int(r.get("max_obstacles", 16)),
            min_radius_m=float(r.get("min_radius_m", 0.25)),
            max_radius_m=float(r.get("max_radius_m", 0.65)),
            min_width_m=float(r.get("min_width_m", 0.40)),
            max_width_m=float(r.get("max_width_m", 1.30)),
            min_height_m=float(r.get("min_height_m", 0.40)),
            max_height_m=float(r.get("max_height_m", 1.30)),
            min_spacing_m=float(r.get("min_spacing_m", 0.55)),
            start_clearance_m=float(r.get("start_clearance_m", 1.10)),
            goal_clearance_m=float(r.get("goal_clearance_m", 1.10)),
            dynamic_ratio=float(r.get("dynamic_ratio", 0.25)),
            min_dynamic_speed_mps=float(r.get("min_dynamic_speed_mps", 0.15)),
            max_dynamic_speed_mps=float(r.get("max_dynamic_speed_mps", 0.45)),
            seed=int(seed if seed is not None else sim_cfg.get("default_seed", 42)),
        )


@dataclass
class Environment:
    """Ground-truth 2D rectangular arena containing static and dynamic obstacles."""

    width_m: float = 12.0
    height_m: float = 10.0
    start_pose: Pose2D = field(default_factory=lambda: Pose2D(1.0, 1.0, 0.0))
    goal_xy: tuple[float, float] = (10.5, 8.5)
    named_targets: dict[str, tuple[float, float]] = field(default_factory=dict)
    obstacles: list[Obstacle] = field(default_factory=list)
    dynamic_obstacles_enabled: bool = True
    preset_name: str = "custom"
    environment_seed: int = 42

    def __post_init__(self) -> None:
        if not self.named_targets:
            self.named_targets = {
                "Base": (self.start_pose.x, self.start_pose.y),
                "A": (round(self.width_m * 0.14, 2), round(self.height_m * 0.18, 2)),
                "B": (round(self.width_m * 0.84, 2), round(self.height_m * 0.22, 2)),
                "C": (round(self.width_m * 0.22, 2), round(self.height_m * 0.82, 2)),
                "D": (round(self.width_m * 0.82, 2), round(self.height_m * 0.82, 2)),
            }

    def next_obstacle_id(self) -> str:
        existing = {o.obstacle_id for o in self.obstacles}
        idx = 1
        while f"OBS-{idx:02d}" in existing:
            idx += 1
        return f"OBS-{idx:02d}"

    def add_obstacle(self, obstacle: Obstacle) -> Obstacle:
        self.obstacles.append(obstacle)
        return obstacle

    def remove_obstacle(self, obstacle_id: str) -> bool:
        for i, obs in enumerate(self.obstacles):
            if obs.obstacle_id == obstacle_id:
                del self.obstacles[i]
                return True
        return False

    def get_obstacle(self, obstacle_id: str) -> Obstacle | None:
        for obs in self.obstacles:
            if obs.obstacle_id == obstacle_id:
                return obs
        return None

    def duplicate_obstacle(self, obstacle_id: str, offset: tuple[float, float] = (0.5, 0.5)) -> Obstacle | None:
        src = self.get_obstacle(obstacle_id)
        if src is None:
            return None
        dup = src.clone()
        dup.obstacle_id = self.next_obstacle_id()
        nx = min(max(src.x + offset[0], 0.5), self.width_m - 0.5)
        ny = min(max(src.y + offset[1], 0.5), self.height_m - 0.5)
        dup.set_position(nx, ny, update_initial=True)
        self.obstacles.append(dup)
        return dup

    def pick_obstacle(self, x: float, y: float) -> Obstacle | None:
        """Return topmost obstacle containing world point (x, y), if any."""
        for obs in reversed(self.obstacles):
            if obs.contains_point(x, y):
                return obs
        return None

    @property
    def static_obstacle_count(self) -> int:
        return sum(1 for o in self.obstacles if not (o.is_dynamic and self.dynamic_obstacles_enabled))

    @property
    def dynamic_obstacle_count(self) -> int:
        return sum(1 for o in self.obstacles if o.is_dynamic and self.dynamic_obstacles_enabled)

    def reset_obstacles(self) -> None:
        for obs in self.obstacles:
            obs.reset_motion()

    def step_obstacles(self, dt: float) -> None:
        for obs in self.obstacles:
            obs.step(
                dt,
                self.width_m,
                self.height_m,
                global_dynamic_enabled=self.dynamic_obstacles_enabled,
            )

    def check_robot_collision(self, x: float, y: float, robot_radius: float) -> tuple[bool, str | None]:
        """Return (collided, source_id) for circular robot footprint against walls & obstacles."""
        if (
            x - robot_radius <= 0.0
            or x + robot_radius >= self.width_m
            or y - robot_radius <= 0.0
            or y + robot_radius >= self.height_m
        ):
            return True, "arena_wall"
        for obs in self.obstacles:
            if obs.collides_with_circle(x, y, robot_radius):
                return True, obs.obstacle_id
        return False, None

    def min_clearance(self, x: float, y: float, robot_radius: float) -> float:
        """Exact Euclidean clearance from robot perimeter to nearest wall or obstacle."""
        wall_clearance = min(x, self.width_m - x, y, self.height_m - y) - robot_radius
        best = wall_clearance
        for obs in self.obstacles:
            c = obs.signed_distance_to_point(x, y) - robot_radius
            if c < best:
                best = c
        return best

    def cast_rays(
        self,
        ox: float,
        oy: float,
        angles_rad: np.ndarray,
        max_range: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized raycast against arena boundary walls and all obstacles.

        Returns:
            distances: float64 array of hit distances clipped to ``max_range`` (``inf`` if none)
            hit_obstacle: bool array indicating whether a ray hit an obstacle or wall within ``max_range``
        """
        cos_a = np.cos(angles_rad)
        sin_a = np.sin(angles_rad)
        best = np.full(angles_rad.shape, np.inf, dtype=np.float64)

        # Arena walls: x = 0, x = W, y = 0, y = H
        eps = 1e-10
        tx0 = np.where(cos_a < -eps, -ox / np.where(cos_a < -eps, cos_a, -1.0), np.inf)
        txw = np.where(cos_a > eps, (self.width_m - ox) / np.where(cos_a > eps, cos_a, 1.0), np.inf)
        ty0 = np.where(sin_a < -eps, -oy / np.where(sin_a < -eps, sin_a, -1.0), np.inf)
        tyh = np.where(sin_a > eps, (self.height_m - oy) / np.where(sin_a > eps, sin_a, 1.0), np.inf)

        wall_d = np.minimum(np.minimum(tx0, txw), np.minimum(ty0, tyh))
        wall_d = np.where((wall_d >= 0.0) & (wall_d <= max_range), wall_d, np.inf)
        best = np.minimum(best, wall_d)

        for obs in self.obstacles:
            # Broad-phase distance check
            dist_center = math.hypot(obs.x - ox, obs.y - oy)
            if dist_center - obs.bounding_radius() > max_range:
                continue
            d = obs.raycast_batch(ox, oy, cos_a, sin_a, max_range)
            best = np.minimum(best, d)

        hit_mask = np.isfinite(best)
        return best, hit_mask

    def is_valid_obstacle_placement(
        self,
        candidate: Obstacle,
        *,
        start_clearance: float = 1.0,
        goal_clearance: float = 1.0,
        min_spacing: float = 0.4,
        wall_margin: float = 0.25,
    ) -> bool:
        """Verify candidate respects arena walls, start/goal zones, and spacing."""
        br = candidate.bounding_radius()
        if (
            candidate.x - br < wall_margin
            or candidate.x + br > self.width_m - wall_margin
            or candidate.y - br < wall_margin
            or candidate.y + br > self.height_m - wall_margin
        ):
            return False
        if candidate.signed_distance_to_point(self.start_pose.x, self.start_pose.y) < start_clearance:
            return False
        if candidate.signed_distance_to_point(self.goal_xy[0], self.goal_xy[1]) < goal_clearance:
            return False
        for existing in self.obstacles:
            if existing.obstacle_id == candidate.obstacle_id:
                continue
            center_dist = math.hypot(candidate.x - existing.x, candidate.y - existing.y)
            if center_dist < br + existing.bounding_radius() + min_spacing:
                return False
        return True

    def randomize_obstacles(
        self,
        settings: RandomizerSettings,
        *,
        target_count: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> int:
        """Generate a validated random obstacle layout; returns actual obstacle count placed."""
        gen = rng if rng is not None else np.random.default_rng(settings.seed)
        self.environment_seed = settings.seed
        self.obstacles.clear()

        if target_count is not None:
            desired = max(0, int(target_count))
        elif settings.min_obstacles >= settings.max_obstacles:
            desired = settings.min_obstacles
        else:
            desired = int(gen.integers(settings.min_obstacles, settings.max_obstacles + 1))

        shapes = ["circle", "rectangle", "polygon"] if settings.allow_polygons else ["circle", "rectangle"]
        max_attempts = max(200, desired * 45)
        attempts = 0
        placed = 0

        while placed < desired and attempts < max_attempts:
            attempts += 1
            shape = str(gen.choice(shapes))
            rad = float(gen.uniform(settings.min_radius_m, settings.max_radius_m))
            w = float(gen.uniform(settings.min_width_m, settings.max_width_m))
            h = float(gen.uniform(settings.min_height_m, settings.max_height_m))
            angle = float(gen.uniform(-math.pi, math.pi))
            margin = max(rad, 0.5 * math.hypot(w, h)) + 0.3
            if margin * 2.0 >= min(self.width_m, self.height_m):
                break
            cx = float(gen.uniform(margin, self.width_m - margin))
            cy = float(gen.uniform(margin, self.height_m - margin))

            local_verts: list[tuple[float, float]] = []
            if shape == "polygon":
                n_sides = int(gen.integers(4, 7))
                base_angles = np.linspace(0.0, 2.0 * math.pi, n_sides, endpoint=False)
                for a in base_angles:
                    r_v = rad * float(gen.uniform(0.75, 1.15))
                    local_verts.append((r_v * math.cos(a), r_v * math.sin(a)))

            is_dyn = float(gen.random()) < settings.dynamic_ratio
            mode = str(gen.choice(["linear", "waypoint", "circular"])) if is_dyn else "static"
            speed = (
                float(gen.uniform(settings.min_dynamic_speed_mps, settings.max_dynamic_speed_mps))
                if is_dyn
                else 0.0
            )
            direction = float(gen.uniform(-math.pi, math.pi))
            waypoints: list[tuple[float, float]] = []
            orbit_center: tuple[float, float] | None = None
            orbit_r = 0.8
            if mode == "waypoint":
                wx2 = float(np.clip(cx + 2.0 * math.cos(direction), margin, self.width_m - margin))
                wy2 = float(np.clip(cy + 2.0 * math.sin(direction), margin, self.height_m - margin))
                waypoints = [(cx, cy), (wx2, wy2)]
            elif mode == "circular":
                orbit_r = float(gen.uniform(0.5, 1.1))
                ocx = float(np.clip(cx - orbit_r, margin, self.width_m - margin))
                ocy = float(np.clip(cy, margin, self.height_m - margin))
                orbit_center = (ocx, ocy)

            cand = Obstacle(
                obstacle_id=f"OBS-{placed + 1:02d}",
                shape=shape,
                x=cx,
                y=cy,
                angle_rad=angle,
                radius_m=rad,
                width_m=w,
                height_m=h,
                local_vertices=local_verts,
                movement_mode=mode,
                dynamic_enabled=is_dyn,
                speed_mps=speed,
                direction_rad=direction,
                waypoints=waypoints,
                orbit_center=orbit_center,
                orbit_radius_m=orbit_r,
                movement_seed=int(gen.integers(0, 1_000_000)),
            )
            if self.is_valid_obstacle_placement(
                cand,
                start_clearance=settings.start_clearance_m,
                goal_clearance=settings.goal_clearance_m,
                min_spacing=settings.min_spacing_m,
            ):
                self.obstacles.append(cand)
                placed += 1

        self.preset_name = "random_obstacles"
        return placed

    def clone(self) -> Environment:
        return copy.deepcopy(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "width_m": self.width_m,
            "height_m": self.height_m,
            "start_pose": {
                "x": self.start_pose.x,
                "y": self.start_pose.y,
                "theta": self.start_pose.theta,
            },
            "goal_xy": [self.goal_xy[0], self.goal_xy[1]],
            "named_targets": {k: [v[0], v[1]] for k, v in self.named_targets.items()},
            "dynamic_obstacles_enabled": self.dynamic_obstacles_enabled,
            "preset_name": self.preset_name,
            "environment_seed": self.environment_seed,
            "obstacles": [o.to_dict() for o in self.obstacles],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Environment:
        sp = data["start_pose"]
        raw_targets = data.get("named_targets") or {}
        targets = {str(k): (float(v[0]), float(v[1])) for k, v in raw_targets.items()}
        return cls(
            width_m=float(data["width_m"]),
            height_m=float(data["height_m"]),
            start_pose=Pose2D(float(sp["x"]), float(sp["y"]), float(sp.get("theta", 0.0))),
            goal_xy=(float(data["goal_xy"][0]), float(data["goal_xy"][1])),
            named_targets=targets,
            obstacles=[Obstacle.from_dict(o) for o in data.get("obstacles", [])],
            dynamic_obstacles_enabled=bool(data.get("dynamic_obstacles_enabled", True)),
            preset_name=str(data.get("preset_name", "custom")),
            environment_seed=int(data.get("environment_seed", 42)),
        )

    def save_json(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> Environment:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


def create_preset_environment(
    preset_name: str,
    *,
    width_m: float = 12.0,
    height_m: float = 10.0,
    seed: int = 42,
    rng: np.random.Generator | None = None,
) -> Environment:
    """Build one of the 9 built-in benchmark environments."""
    if preset_name not in ENVIRONMENT_PRESETS:
        raise ValueError(f"Unknown environment preset '{preset_name}'. Valid: {ENVIRONMENT_PRESETS}")

    env = Environment(
        width_m=width_m,
        height_m=height_m,
        start_pose=Pose2D(1.0, 1.0, 0.35),
        goal_xy=(width_m - 1.5, height_m - 1.5),
        preset_name=preset_name,
        environment_seed=seed,
    )

    if preset_name == "warehouse_paper":
        # 24m x 18m indoor warehouse layout matching the conference paper:
        # Center BASE + Points A, B, C, D surrounded by static & optional dynamic obstacles.
        w, h = 24.0, 18.0
        cx, cy = 12.0, 9.0
        env = Environment(
            width_m=w,
            height_m=h,
            start_pose=Pose2D(cx, cy, math.radians(-140.0)),
            goal_xy=(4.0, 3.2),
            named_targets={
                "Base": (cx, cy),
                "A": (4.0, 3.2),
                "B": (20.2, 4.0),
                "C": (5.2, 14.8),
                "D": (19.6, 14.8),
            },
            preset_name="warehouse_paper",
            environment_seed=seed,
        )
        env.obstacles = [
            Obstacle("OBS-01", "rectangle", 8.8, 7.6, width_m=1.4, height_m=1.4),
            Obstacle("OBS-02", "circle", 7.8, 11.4, radius_m=0.85),
            Obstacle("OBS-03", "rectangle", 7.0, 13.0, width_m=1.1, height_m=1.4),
            Obstacle("OBS-04", "rectangle", 10.6, 13.8, width_m=1.6, height_m=1.1),
            Obstacle("OBS-05", "circle", 14.5, 13.2, radius_m=0.85),
            Obstacle("OBS-06", "rectangle", 16.0, 11.2, width_m=1.5, height_m=1.3),
            Obstacle("OBS-07", "rectangle", 19.2, 8.8, width_m=1.3, height_m=1.5),
            Obstacle("OBS-08", "rectangle", 14.8, 5.2, width_m=1.5, height_m=1.3),
            Obstacle("OBS-09", "rectangle", 5.8, 5.8, width_m=1.5, height_m=1.3),
            Obstacle("OBS-10", "rectangle", 11.8, 3.6, width_m=2.2, height_m=1.0),
            Obstacle(
                "OBS-11",
                "circle",
                15.2,
                8.8,
                radius_m=0.55,
                movement_mode="waypoint",
                dynamic_enabled=True,
                speed_mps=0.35,
                waypoints=[(15.2, 7.2), (15.2, 10.4)],
            ),
        ]
        return env

    if preset_name == "empty_arena":
        return env

    if preset_name == "simple_corridor":
        env.start_pose = Pose2D(1.0, height_m * 0.5, 0.0)
        env.goal_xy = (width_m - 1.2, height_m * 0.5)
        env.obstacles = [
            Obstacle("OBS-01", "rectangle", width_m * 0.5, height_m * 0.5 + 1.8, width_m=width_m * 0.65, height_m=0.5),
            Obstacle("OBS-02", "rectangle", width_m * 0.5, height_m * 0.5 - 1.8, width_m=width_m * 0.65, height_m=0.5),
            Obstacle("OBS-03", "circle", width_m * 0.5, height_m * 0.5 + 0.35, radius_m=0.45),
        ]
        return env

    if preset_name == "narrow_corridor":
        env.start_pose = Pose2D(1.0, height_m * 0.5, 0.0)
        env.goal_xy = (width_m - 1.2, height_m * 0.5)
        env.obstacles = [
            Obstacle("OBS-01", "rectangle", width_m * 0.5, height_m * 0.5 + 1.15, width_m=width_m * 0.68, height_m=0.5),
            Obstacle("OBS-02", "rectangle", width_m * 0.5, height_m * 0.5 - 1.15, width_m=width_m * 0.68, height_m=0.5),
            Obstacle("OBS-03", "rectangle", width_m * 0.38, height_m * 0.5 + 0.30, width_m=0.45, height_m=0.55),
            Obstacle("OBS-04", "rectangle", width_m * 0.65, height_m * 0.5 - 0.30, width_m=0.45, height_m=0.55),
        ]
        return env

    if preset_name == "sparse_obstacles":
        settings = RandomizerSettings(
            min_obstacles=6, max_obstacles=6, dynamic_ratio=0.0, min_spacing_m=0.9, seed=seed
        )
        env.randomize_obstacles(settings, target_count=6, rng=rng)
        env.preset_name = preset_name
        return env

    if preset_name == "medium_obstacles":
        settings = RandomizerSettings(
            min_obstacles=11, max_obstacles=11, dynamic_ratio=0.20, min_spacing_m=0.65, seed=seed
        )
        env.randomize_obstacles(settings, target_count=11, rng=rng)
        env.preset_name = preset_name
        return env

    if preset_name == "dense_obstacles":
        settings = RandomizerSettings(
            min_obstacles=18,
            max_obstacles=18,
            max_radius_m=0.55,
            max_width_m=1.0,
            max_height_m=1.0,
            dynamic_ratio=0.15,
            min_spacing_m=0.45,
            seed=seed,
        )
        env.randomize_obstacles(settings, target_count=18, rng=rng)
        env.preset_name = preset_name
        return env

    if preset_name == "random_obstacles":
        settings = RandomizerSettings(min_obstacles=8, max_obstacles=15, dynamic_ratio=0.25, seed=seed)
        env.randomize_obstacles(settings, rng=rng)
        env.preset_name = preset_name
        return env

    if preset_name == "dynamic_obstacles":
        settings = RandomizerSettings(
            min_obstacles=10,
            max_obstacles=10,
            dynamic_ratio=0.70,
            min_dynamic_speed_mps=0.22,
            max_dynamic_speed_mps=0.50,
            min_spacing_m=0.75,
            seed=seed,
        )
        env.randomize_obstacles(settings, target_count=10, rng=rng)
        env.preset_name = preset_name
        return env

    # complex_navigation: structured baffles + dynamic patrol obstacles
    env.obstacles = [
        Obstacle("OBS-01", "rectangle", 3.6, 3.2, width_m=0.45, height_m=4.6),
        Obstacle("OBS-02", "rectangle", 6.5, 6.8, width_m=0.45, height_m=4.6),
        Obstacle("OBS-03", "rectangle", 9.0, 3.4, width_m=0.45, height_m=4.2),
        Obstacle(
            "OBS-04",
            "circle",
            5.0,
            5.0,
            radius_m=0.42,
            movement_mode="waypoint",
            speed_mps=0.35,
            waypoints=[(5.0, 2.2), (5.0, 7.8)],
        ),
        Obstacle(
            "OBS-05",
            "circle",
            7.8,
            5.0,
            radius_m=0.40,
            movement_mode="circular",
            speed_mps=0.32,
            orbit_center=(7.8, 5.0),
            orbit_radius_m=0.9,
        ),
        Obstacle(
            "OBS-06",
            "circle",
            2.2,
            7.2,
            radius_m=0.45,
            movement_mode="linear",
            speed_mps=0.28,
            direction_rad=0.0,
        ),
    ]
    return env

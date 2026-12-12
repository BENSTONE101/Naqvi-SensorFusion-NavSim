"""Phase 3 tests: static/dynamic obstacles, geometry, raycasting, randomizer, presets."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from core.environment import (
    ENVIRONMENT_PRESETS,
    Environment,
    RandomizerSettings,
    create_preset_environment,
)
from core.obstacles import Obstacle


def test_obstacle_shapes_distance_and_raycast() -> None:
    circ = Obstacle("C1", "circle", 4.0, 2.0, radius_m=0.5)
    rect = Obstacle("R1", "rectangle", 6.0, 2.0, width_m=1.0, height_m=1.0, angle_rad=0.0)
    poly = Obstacle(
        "P1",
        "polygon",
        2.0,
        5.0,
        local_vertices=[(-0.5, -0.5), (0.5, -0.5), (0.0, 0.6)],
    )

    assert circ.contains_point(4.0, 2.0)
    assert not circ.contains_point(5.0, 2.0)
    assert rect.signed_distance_to_point(6.0, 2.0) < 0.0
    assert poly.contains_point(2.0, 5.0)

    # Ray from (1.0, 2.0) along +X should hit circle at x=3.5 (distance = 2.5)
    env = Environment(width_m=12.0, height_m=10.0, obstacles=[circ, rect, poly])
    dists, hits = env.cast_rays(1.0, 2.0, np.array([0.0, math.pi]), max_range=10.0)
    assert hits[0] and dists[0] == pytest.approx(2.5, abs=1e-4)
    assert hits[1] and dists[1] == pytest.approx(1.0, abs=1e-4)  # left wall x=0


def test_dynamic_obstacle_modes_and_global_toggle() -> None:
    lin = Obstacle("L1", "circle", 3.0, 3.0, radius_m=0.3, movement_mode="linear", speed_mps=0.5, direction_rad=0.0)
    wp = Obstacle(
        "W1",
        "circle",
        2.0,
        6.0,
        radius_m=0.3,
        movement_mode="waypoint",
        speed_mps=0.5,
        waypoints=[(2.0, 6.0), (4.0, 6.0)],
    )
    orb = Obstacle(
        "O1",
        "circle",
        7.0,
        5.0,
        radius_m=0.3,
        movement_mode="circular",
        speed_mps=0.6,
        orbit_center=(6.0, 5.0),
        orbit_radius_m=1.0,
    )
    env = Environment(width_m=12.0, height_m=10.0, obstacles=[lin, wp, orb], dynamic_obstacles_enabled=True)

    init_positions = [(o.x, o.y) for o in env.obstacles]
    for _ in range(20):
        env.step_obstacles(0.05)
    for (ix, iy), obs in zip(init_positions, env.obstacles):
        assert math.hypot(obs.x - ix, obs.y - iy) > 0.1

    # Global dynamic toggle halts all obstacle motion
    env.dynamic_obstacles_enabled = False
    frozen = [(o.x, o.y) for o in env.obstacles]
    env.step_obstacles(0.1)
    assert [(o.x, o.y) for o in env.obstacles] == frozen

    # Reset restores exact initial layout
    env.reset_obstacles()
    for (ix, iy), obs in zip(init_positions, env.obstacles):
        assert obs.x == pytest.approx(ix)
        assert obs.y == pytest.approx(iy)


def test_randomizer_respects_start_goal_clearance_and_seed() -> None:
    settings = RandomizerSettings(
        min_obstacles=10,
        max_obstacles=12,
        start_clearance_m=1.2,
        goal_clearance_m=1.2,
        min_spacing_m=0.5,
        dynamic_ratio=0.35,
        seed=2026,
    )
    env1 = Environment(width_m=12.0, height_m=10.0)
    env2 = Environment(width_m=12.0, height_m=10.0)
    n1 = env1.randomize_obstacles(settings)
    n2 = env2.randomize_obstacles(settings)
    assert n1 == n2 and n1 >= 6

    # Reproducibility check
    assert env1.to_dict() == env2.to_dict()

    # Safety clearance checks
    for obs in env1.obstacles:
        assert obs.signed_distance_to_point(env1.start_pose.x, env1.start_pose.y) >= 1.2 - 1e-6
        assert obs.signed_distance_to_point(env1.goal_xy[0], env1.goal_xy[1]) >= 1.2 - 1e-6
        assert not env1.check_robot_collision(env1.start_pose.x, env1.start_pose.y, 0.22)[0]


def test_all_builtin_presets_and_json_roundtrip(tmp_path: Path) -> None:
    for name in ENVIRONMENT_PRESETS:
        env = create_preset_environment(name, seed=99)
        assert env.preset_name == name
        collided, src = env.check_robot_collision(env.start_pose.x, env.start_pose.y, 0.22)
        assert not collided, f"Preset {name} spawned robot in collision with {src}"

    sample = create_preset_environment("complex_navigation", seed=99)
    out = tmp_path / "custom_env.json"
    sample.save_json(out)
    loaded = Environment.load_json(out)
    assert loaded.to_dict() == sample.to_dict()

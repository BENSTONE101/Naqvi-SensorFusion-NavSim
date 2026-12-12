"""Phase 7 tests: A* global planner, DWA obstacle avoidance, replanning, and sensor toggles."""

from __future__ import annotations

from core.config_loader import load_config
from core.environment import Environment
from core.obstacles import Obstacle
from core.robot import Pose2D
from core.simulation_engine import SimStatus, SimulationEngine
from navigation.global_planner import AStarGlobalPlanner
from navigation.occupancy_grid import OccupancyGrid


def test_astar_plans_around_observed_wall_and_detects_unreachable() -> None:
    cfg = load_config()
    grid = OccupancyGrid(8.0, 6.0, cfg.fusion["occupancy_grid"])
    planner = AStarGlobalPlanner(cfg.navigation, robot_radius_m=0.22)

    # Mark a partial vertical wall at x=4.0, y in [0.0, 3.8]
    c_wall, _ = grid.world_to_grid(4.0, 2.0)
    for y_idx in range(0, int(3.8 / grid.resolution_m)):
        grid.log_odds[y_idx, c_wall] = 4.0

    res = planner.plan(grid, (1.5, 2.0), (6.5, 2.0))
    assert res.reachable and len(res.waypoints) >= 3
    # Route must go above y=3.8 to clear the observed wall
    assert max(p[1] for p in res.waypoints) > 3.8

    # Completely seal the wall across full height -> must report unreachable honestly
    grid.log_odds[:, c_wall] = 4.0
    blocked = planner.plan(grid, (1.5, 2.0), (6.5, 2.0))
    assert not blocked.reachable


def test_autonomous_navigation_avoids_obstacle_with_c6_sensors() -> None:
    cfg = load_config()
    env = Environment(width_m=10.0, height_m=8.0, start_pose=Pose2D(1.0, 4.0, 0.0), goal_xy=(7.5, 4.0))
    env.add_obstacle(Obstacle("OBS-MID", "circle", 4.0, 4.0, radius_m=0.65))

    engine = SimulationEngine(cfg, environment=env, config_id="C6", seed=17)
    engine.start()
    for _ in range(500):
        snap = engine.step()
        if snap.status != SimStatus.RUNNING:
            break

    assert engine.status == SimStatus.COMPLETED
    assert engine.collision_source is None
    assert engine.robot.path_length_m > 6.0


def test_disabling_sensors_live_updates_config_and_rays() -> None:
    cfg = load_config()
    env = Environment(width_m=10.0, height_m=8.0, start_pose=Pose2D(1.0, 4.0, 0.0), goal_xy=(8.0, 4.0))
    engine = SimulationEngine(cfg, environment=env, config_id="C6", seed=9)
    engine.start()
    snap_on = engine.step()
    assert len(snap_on.sensor_rays) > 20

    # Disable LiDAR and Depth Camera live
    engine.set_sensor_enabled("lidar", False)
    engine.set_sensor_enabled("depth_camera", False)
    assert engine.config_id == "C2"  # only IMU remains -> matches C2!
    snap_off = engine.step()
    assert len(snap_off.sensor_rays) == 0

    # Disable IMU too -> matches C1 (Baseline Only)
    engine.set_sensor_enabled("imu", False)
    assert engine.config_id == "C1"
    snap_none = engine.step()
    assert snap_none.imu_reading is None

"""Core real-time simulation engine integrating kinematics, sensors, fusion, and navigation.

Strictly separates:
- Ground truth (Environment + Robot.true_pose)
- Simulated noisy sensor frames (LiDAR, Depth Camera, Ultrasonic, IMU)
- Sensor fusion output & estimated robot pose
- Observed occupancy grid & A* / DWA navigation decisions
- Actual simulated robot motion & evaluation metrics
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from core.config_loader import AppConfig
from core.environment import Environment, create_preset_environment
from core.random_seed_manager import RandomSeedManager
from core.robot import Pose2D, Robot
from navigation.global_planner import AStarGlobalPlanner
from navigation.local_planner import DWALocalPlanner
from navigation.occupancy_grid import OccupancyGrid
from navigation.replanning import ReplanEvent, ReplanningMonitor
from sensors.base_sensor import IMUMeasurement, SensorSuiteFrame
from sensors.depth_camera import DepthCameraSensor
from sensors.imu import IMUSensor
from sensors.lidar import LidarSensor
from sensors.sensor_fusion import FusedObstacleDetection, FusionOutput, SensorFusionEngine
from sensors.ultrasonic import UltrasonicArraySensor


class SimStatus(str, Enum):
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    COLLISION = "COLLISION"
    TIMEOUT = "TIMEOUT"
    STOPPED = "STOPPED"
    EMERGENCY_STOP = "EMERGENCY_STOP"


@dataclass(frozen=True)
class ObstacleSnapshot:
    obstacle_id: str
    shape: str
    x: float
    y: float
    angle_rad: float
    radius_m: float
    width_m: float
    height_m: float
    world_vertices: tuple[tuple[float, float], ...]
    movement_mode: str
    is_dynamic: bool
    vx: float
    vy: float
    waypoints: tuple[tuple[float, float], ...]
    orbit_center: tuple[float, float] | None
    orbit_radius_m: float


@dataclass(frozen=True)
class SensorTelemetrySummary:
    name: str
    enabled: bool
    valid_count: int
    invalid_count: int
    dropout_count: int
    availability: float
    mean_abs_error_m: float


@dataclass(frozen=True)
class SimulationSnapshot:
    """Immutable frame snapshot emitted to 2D/3D views, dashboards, and loggers."""

    sim_time_s: float
    step_count: int
    status: SimStatus
    nav_state: str
    config_id: str
    active_sensors: tuple[str, ...]
    sensor_flags: tuple[tuple[str, bool], ...]
    sensor_summaries: tuple[SensorTelemetrySummary, ...]
    arena_width_m: float
    arena_height_m: float
    start_xy: tuple[float, float]
    goal_xy: tuple[float, float]
    named_targets: tuple[tuple[str, float, float], ...]
    destination_name: str
    goal_tolerance_m: float
    robot_radius_m: float
    true_pose: Pose2D
    odom_pose: Pose2D
    estimated_pose: Pose2D
    v_mps: float
    omega_radps: float
    battery_pct: float
    goal_distance_m: float
    path_length_m: float
    planned_path_length_m: float
    min_clearance_m: float
    collision_source: str | None
    collision_count: int
    total_detections: int
    goals_reached_count: int
    trajectory: tuple[tuple[float, float], ...]
    obstacles: tuple[ObstacleSnapshot, ...]
    static_obstacle_count: int
    dynamic_obstacle_count: int
    dynamic_obstacles_enabled: bool
    global_path: tuple[tuple[float, float], ...] = ()
    local_trajectory: tuple[tuple[float, float], ...] = ()
    sensor_rays: tuple[tuple[float, float, float, float, str], ...] = ()
    detected_points: tuple[tuple[float, float, float], ...] = ()
    occupancy_grid: np.ndarray | None = None
    occupancy_resolution_m: float = 0.10
    replanning_count: int = 0
    is_replanning: bool = False
    recent_replans: tuple[ReplanEvent, ...] = ()
    fusion_raw_hits: int = 0
    fusion_fused_count: int = 0
    fusion_forward_count: int = 0
    fusion_min_forward_m: float = math.inf
    fusion_mean_confidence: float = 0.0
    fusion_rejected_outliers: int = 0
    fusion_filtered_low_conf: int = 0
    nearest_lidar_m: float = math.inf
    nearest_ultrasonic_m: float = math.inf
    nearest_depth_m: float = math.inf
    nearest_rear_m: float = math.inf
    decision_fused_m: float = math.inf
    decision_confidence: float = 0.0
    depth_ray_count: int = 31
    lidar_ray_count: int = 180
    paper_fusion_mode: str = "All"
    imu_reading: IMUMeasurement | None = None


class SimulationEngine:
    """Single self-contained autonomous robot simulation instance."""

    def __init__(
        self,
        config: AppConfig,
        *,
        environment: Environment | None = None,
        config_id: str = "C6",
        seed: int | None = None,
        experiment_name: str = "Interactive Session",
    ) -> None:
        self.config = config.clone()
        self.experiment_name = experiment_name
        self.config_id = config_id
        self.master_seed = int(seed if seed is not None else self.config.simulation.get("default_seed", 42))
        self.seed_manager = RandomSeedManager(self.master_seed)

        sim_cfg = self.config.simulation
        self.dt_s: float = float(sim_cfg["dt_s"])
        self.max_sim_time_s: float = float(sim_cfg["max_sim_time_s"])
        self.goal_tolerance_m: float = float(self.config.navigation["goal_tolerance_m"])

        if environment is not None:
            self.environment = environment.clone()
        else:
            preset = str(sim_cfg.get("default_preset", "medium_obstacles"))
            self.environment = create_preset_environment(
                preset,
                width_m=float(sim_cfg["arena_width_m"]),
                height_m=float(sim_cfg["arena_height_m"]),
                seed=self.master_seed,
                rng=self.seed_manager.get_rng("environment"),
            )
            self.environment.dynamic_obstacles_enabled = bool(sim_cfg.get("enable_dynamic_obstacles", True))

        self.robot = Robot.from_config(self.config.robot)
        self.robot.reset(
            self.environment.start_pose.x,
            self.environment.start_pose.y,
            self.environment.start_pose.theta,
        )

        # Sensors (Phase 5)
        self.lidar = LidarSensor(self.config.sensors["lidar"])
        self.depth_camera = DepthCameraSensor(self.config.sensors["depth_camera"])
        self.ultrasonic = UltrasonicArraySensor(self.config.sensors["ultrasonic"])
        self.imu = IMUSensor(self.config.sensors["imu"])

        # Fusion & Occupancy Grid (Phase 6)
        self.fusion = SensorFusionEngine(self.config.fusion, self.config.sensors)
        self.occupancy_grid = OccupancyGrid(
            self.environment.width_m,
            self.environment.height_m,
            self.config.fusion["occupancy_grid"],
        )

        # Navigation stack (Phase 7)
        self.global_planner = AStarGlobalPlanner(self.config.navigation, self.robot.params.radius_m)
        self.local_planner = DWALocalPlanner(self.config.navigation, self.robot.params)
        self.replan_monitor = ReplanningMonitor(self.config.navigation, self.robot.params.radius_m)

        # Apply initial configuration cleanly
        self.set_configuration(self.config_id)

        # Runtime state
        self.sim_time_s: float = 0.0
        self.step_count: int = 0
        self.status: SimStatus = SimStatus.IDLE
        self.nav_state: str = "READY"
        self.collision_source: str | None = None
        self.min_clearance_m: float = self.environment.min_clearance(
            self.robot.true_pose.x, self.robot.true_pose.y, self.robot.params.radius_m
        )
        self._global_path: list[tuple[float, float]] = []
        self._local_trajectory: list[tuple[float, float]] = []
        self._last_frame = SensorSuiteFrame(timestamp_s=0.0)
        self._last_fusion = FusionOutput(estimated_pose=self.robot.true_pose.copy())
        self.fusion.reset(self.robot.true_pose)

        # Detection evaluation counters (TP, FP, FN) & session counters
        self.det_tp: int = 0
        self.det_fp: int = 0
        self.det_fn: int = 0
        self.destination_name: str = "A" if "A" in self.environment.named_targets else "Goal"
        self.collision_count: int = 0
        self.total_detections: int = 0
        self.goals_reached_count: int = 0
        self._last_replan_banner_s: float = -10.0

    def set_paper_fusion_mode(self, mode: str) -> None:
        """Apply one of the 6 paper sensor fusion modes (LiDAR, Ultrasonic, Depth, L+U, L+D, All)."""
        table = {
            "LiDAR": (True, False, False),
            "Ultrasonic": (False, True, False),
            "Depth": (False, False, True),
            "L+U": (True, True, False),
            "L+D": (True, False, True),
            "All": (True, True, True),
        }
        if mode not in table:
            raise ValueError(f"Unknown paper fusion mode: {mode}")
        l_on, u_on, d_on = table[mode]
        self.lidar.enabled = l_on
        self.ultrasonic.enabled = u_on
        self.depth_camera.enabled = d_on
        for s in (self.lidar, self.depth_camera, self.ultrasonic):
            if not s.enabled:
                s._cached = []
        self._sync_config_id_from_flags()

    def get_paper_fusion_mode(self) -> str:
        l_on, u_on, d_on = self.lidar.enabled, self.ultrasonic.enabled, self.depth_camera.enabled
        reverse = {
            (True, False, False): "LiDAR",
            (False, True, False): "Ultrasonic",
            (False, False, True): "Depth",
            (True, True, False): "L+U",
            (True, False, True): "L+D",
            (True, True, True): "All",
        }
        return reverse.get((l_on, u_on, d_on), "Custom")

    def set_destination_target(self, name: str, *, auto_start: bool = True) -> tuple[float, float]:
        """Set goal to a named arena waypoint (A, B, C, D, Base) and trigger fresh A* planning."""
        key = name.strip()
        matched = None
        for k in self.environment.named_targets:
            if k.lower() == key.lower():
                matched = k
                break
        if matched is None:
            raise ValueError(f"Unknown destination '{name}'. Available: {list(self.environment.named_targets)}")
        self.destination_name = matched
        self.environment.goal_xy = self.environment.named_targets[matched]
        self._global_path = []
        if auto_start:
            if self.status in (SimStatus.COLLISION, SimStatus.EMERGENCY_STOP, SimStatus.TIMEOUT):
                self.robot.collided = False
            self.status = SimStatus.RUNNING
            self.nav_state = "NAVIGATING"
        return self.environment.goal_xy

    def set_goal_xy(self, x: float, y: float, label: str = "Custom", *, auto_start: bool = False) -> None:
        self.destination_name = label
        self.environment.goal_xy = (
            max(0.4, min(self.environment.width_m - 0.4, float(x))),
            max(0.4, min(self.environment.height_m - 0.4, float(y))),
        )
        self._global_path = []
        if auto_start:
            self.status = SimStatus.RUNNING
            self.nav_state = "NAVIGATING"

    def get_sensor_flags(self) -> dict[str, bool]:
        return {
            "lidar": self.lidar.enabled,
            "depth_camera": self.depth_camera.enabled,
            "ultrasonic": self.ultrasonic.enabled,
            "imu": self.imu.enabled,
        }

    def set_sensor_enabled(self, sensor_name: str, enabled: bool) -> None:
        """Explicitly enable or disable an individual sensor at any time."""
        sensor_map = {
            "lidar": self.lidar,
            "depth_camera": self.depth_camera,
            "ultrasonic": self.ultrasonic,
            "imu": self.imu,
        }
        if sensor_name not in sensor_map:
            raise ValueError(f"Unknown sensor '{sensor_name}'. Valid: {tuple(sensor_map)}")
        sensor_map[sensor_name].enabled = bool(enabled)
        if not enabled:
            # Clear cached readings so disabled sensor immediately stops emitting rays
            if hasattr(sensor_map[sensor_name], "_cached"):
                sensor_map[sensor_name]._cached = []
        self._sync_config_id_from_flags()

    def _sync_config_id_from_flags(self) -> None:
        flags = self.get_sensor_flags()
        for cid, entry in self.config.configurations.items():
            if (
                bool(entry.get("lidar", False)) == flags["lidar"]
                and bool(entry.get("depth_camera", False)) == flags["depth_camera"]
                and bool(entry.get("ultrasonic", False)) == flags["ultrasonic"]
                and bool(entry.get("imu", False)) == flags["imu"]
            ):
                self.config_id = cid
                return
        self.config_id = "CUSTOM"

    def set_configuration(self, config_id: str) -> None:
        if config_id not in self.config.configurations:
            raise ValueError(f"Unknown sensor configuration: {config_id}")
        self.config_id = config_id
        entry = self.config.configurations[config_id]
        self.lidar.enabled = bool(entry.get("lidar", False))
        self.depth_camera.enabled = bool(entry.get("depth_camera", False))
        self.ultrasonic.enabled = bool(entry.get("ultrasonic", False))
        self.imu.enabled = bool(entry.get("imu", False))
        for s in (self.lidar, self.depth_camera, self.ultrasonic):
            if not s.enabled:
                s._cached = []

    def active_sensor_names(self) -> tuple[str, ...]:
        active: list[str] = ["Wheel Odometry (Baseline)"]
        if self.imu.enabled:
            active.append("IMU (MPU-6050)")
        if self.lidar.enabled:
            active.append("LiDAR (RPLIDAR A1)")
        if self.depth_camera.enabled:
            active.append("Depth Camera (D435 2D-Raycast)")
        if self.ultrasonic.enabled:
            active.append("Ultrasonic Array (HC-SR04)")
        return tuple(active)

    def set_environment(self, environment: Environment, *, reset_sim: bool = True) -> None:
        self.environment = environment.clone()
        self.occupancy_grid = OccupancyGrid(
            self.environment.width_m,
            self.environment.height_m,
            self.config.fusion["occupancy_grid"],
        )
        if reset_sim:
            self.reset()

    def start(self) -> None:
        if self.status in (
            SimStatus.COMPLETED,
            SimStatus.COLLISION,
            SimStatus.TIMEOUT,
            SimStatus.EMERGENCY_STOP,
            SimStatus.STOPPED,
        ):
            self.reset()
        self.status = SimStatus.RUNNING
        self.nav_state = "INITIALIZING"

    def pause(self) -> None:
        if self.status == SimStatus.RUNNING:
            self.status = SimStatus.PAUSED
            self.nav_state = "PAUSED"

    def resume(self) -> None:
        if self.status == SimStatus.PAUSED:
            self.status = SimStatus.RUNNING
            self.nav_state = "TRACKING_PATH"

    def stop(self) -> None:
        self.status = SimStatus.STOPPED
        self.nav_state = "STOPPED"
        self.robot.v = 0.0
        self.robot.omega = 0.0

    def emergency_stop(self) -> None:
        self.status = SimStatus.EMERGENCY_STOP
        self.nav_state = "EMERGENCY_STOP"
        self.robot.v = 0.0
        self.robot.omega = 0.0

    def reset(self, *, new_seed: int | None = None) -> None:
        if new_seed is not None:
            self.master_seed = int(new_seed)
        self.seed_manager.reset(self.master_seed)
        self.environment.reset_obstacles()
        self.robot.reset(
            self.environment.start_pose.x,
            self.environment.start_pose.y,
            self.environment.start_pose.theta,
        )
        self.lidar.reset()
        self.depth_camera.reset()
        self.ultrasonic.reset()
        self.imu.reset()
        self.fusion.reset(self.robot.true_pose)
        self.occupancy_grid = OccupancyGrid(
            self.environment.width_m,
            self.environment.height_m,
            self.config.fusion["occupancy_grid"],
        )
        self.replan_monitor.reset()

        self.sim_time_s = 0.0
        self.step_count = 0
        self.status = SimStatus.IDLE
        self.nav_state = "READY"
        self.collision_source = None
        self.min_clearance_m = self.environment.min_clearance(
            self.robot.true_pose.x, self.robot.true_pose.y, self.robot.params.radius_m
        )
        self._global_path = []
        self._local_trajectory = []
        self._last_frame = SensorSuiteFrame(timestamp_s=0.0)
        self._last_fusion = FusionOutput(estimated_pose=self.robot.true_pose.copy())
        self.det_tp = 0
        self.det_fp = 0
        self.det_fn = 0
        self.collision_count = 0
        self.total_detections = 0
        self.goals_reached_count = 0
        self._last_replan_banner_s = -10.0

    def _update_detection_metrics(self, frame: SensorSuiteFrame) -> None:
        """Compare simulated range readings against ground-truth hits for TP/FP/FN."""
        for m in frame.all_range_readings():
            gt_hit = math.isfinite(m.true_range_m)
            meas_hit = m.valid and not m.dropped and m.hit and math.isfinite(m.measured_range_m)
            if gt_hit and meas_hit and not m.invalid_spike:
                self.det_tp += 1
            elif meas_hit and (m.invalid_spike or not gt_hit):
                self.det_fp += 1
            elif gt_hit and not meas_hit:
                self.det_fn += 1

    def step(self) -> SimulationSnapshot:
        """Advance the simulation by one discrete time step ``dt_s``."""
        if self.status != SimStatus.RUNNING:
            return self.get_snapshot()

        # 1. Advance dynamic obstacles in ground truth
        self.environment.step_obstacles(self.dt_s)

        # 2. Sample all enabled simulated sensors
        lidar_readings = self.lidar.sample(
            self.sim_time_s, self.robot.true_pose, self.environment, self.seed_manager.get_rng("lidar")
        )
        depth_readings = self.depth_camera.sample(
            self.sim_time_s, self.robot.true_pose, self.environment, self.seed_manager.get_rng("depth_camera")
        )
        us_readings = self.ultrasonic.sample(
            self.sim_time_s, self.robot.true_pose, self.environment, self.seed_manager.get_rng("ultrasonic")
        )
        imu_reading = self.imu.sample(
            self.sim_time_s,
            self.dt_s,
            true_v_mps=self.robot.v,
            true_omega_radps=self.robot.omega,
            true_linear_accel_mps2=self.robot.linear_accel,
            rng=self.seed_manager.get_rng("imu"),
        )
        frame = SensorSuiteFrame(
            timestamp_s=self.sim_time_s,
            lidar_readings=lidar_readings,
            depth_readings=depth_readings,
            ultrasonic_readings=us_readings,
            imu_reading=imu_reading,
        )
        self._last_frame = frame
        self._update_detection_metrics(frame)

        # 3. Sensor fusion & state estimation (never accesses ground-truth obstacles)
        fusion_out = self.fusion.fuse(frame, self.robot.odom_pose, self.dt_s)
        self._last_fusion = fusion_out
        self.total_detections += fusion_out.raw_valid_hits
        est_pose = fusion_out.estimated_pose

        # 4. Update observed occupancy grid + stale-obstacle decay
        self.occupancy_grid.decay_stale_cells(self.dt_s)
        self.occupancy_grid.update_from_observations(
            est_pose,
            frame.all_range_readings(),
            fusion_out.detections,
            confidence_weighted=self.fusion.confidence_affects_occupancy,
        )

        # 5. Global planning & replanning monitor (reads ONLY observed occupancy grid)
        should_replan, replan_reason = self.replan_monitor.evaluate(
            self.sim_time_s,
            est_pose,
            self._global_path,
            fusion_out.forward_detections,
            self.occupancy_grid,
        )
        if should_replan:
            plan = self.global_planner.plan(
                self.occupancy_grid,
                (est_pose.x, est_pose.y),
                self.environment.goal_xy,
            )
            if plan.reachable:
                self._global_path = plan.waypoints
                if replan_reason != "initial_plan":
                    self.replan_monitor.record_event(self.sim_time_s, replan_reason, est_pose)
                    self._last_replan_banner_s = self.sim_time_s
            else:
                self.replan_monitor.record_event(self.sim_time_s, f"unreachable:{plan.reason}", est_pose)
                self._last_replan_banner_s = self.sim_time_s
                self._global_path = [(est_pose.x, est_pose.y), self.environment.goal_xy]

        # 6. Local obstacle avoidance (DWA)
        ctrl = self.local_planner.compute_velocity(
            est_pose=est_pose,
            current_v=self.robot.v,
            current_w=self.robot.omega,
            control_dt=self.dt_s,
            global_path=self._global_path,
            goal_xy=self.environment.goal_xy,
            forward_detections=fusion_out.forward_detections,
            all_detections=fusion_out.detections,
            grid=self.occupancy_grid,
        )
        self._local_trajectory = ctrl.best_trajectory
        self.nav_state = ctrl.state_label

        # 7. Integrate ground-truth robot kinematics & enforce exact geometric collision checking
        next_pose, next_v, next_w = self.robot.predict_next_pose(ctrl.v_cmd, ctrl.omega_cmd, self.dt_s)
        collided, src = self.environment.check_robot_collision(
            next_pose.x, next_pose.y, self.robot.params.radius_m
        )
        if collided:
            self.robot.halt_on_collision()
            self.collision_source = src
            self.collision_count += 1
            self.status = SimStatus.COLLISION
            self.nav_state = f"COLLISION ({src})"
        else:
            self.robot.commit_motion(
                next_pose,
                next_v,
                next_w,
                self.dt_s,
                rng=self.seed_manager.get_rng("robot_odometry"),
            )

        self.sim_time_s += self.dt_s
        self.step_count += 1

        clearance = self.environment.min_clearance(
            self.robot.true_pose.x, self.robot.true_pose.y, self.robot.params.radius_m
        )
        if clearance < self.min_clearance_m:
            self.min_clearance_m = clearance

        # 8. Termination checks (ground-truth goal reached or timeout)
        goal_dist = math.hypot(
            self.environment.goal_xy[0] - self.robot.true_pose.x,
            self.environment.goal_xy[1] - self.robot.true_pose.y,
        )
        if self.status == SimStatus.RUNNING:
            if goal_dist <= self.goal_tolerance_m:
                self.status = SimStatus.COMPLETED
                self.nav_state = "GOAL_REACHED"
                self.goals_reached_count += 1
                self.robot.v = 0.0
                self.robot.omega = 0.0
            elif self.sim_time_s >= self.max_sim_time_s:
                self.status = SimStatus.TIMEOUT
                self.nav_state = "TIMEOUT"
                self.robot.v = 0.0
                self.robot.omega = 0.0

        return self.get_snapshot()

    def _build_sensor_rays_for_render(self) -> tuple[tuple[float, float, float, float, str], ...]:
        """Build crisp world-space ray segments terminating on obstacle hits (matching paper visuals)."""
        pose = self.robot.true_pose
        c = math.cos(pose.theta)
        s = math.sin(pose.theta)
        rays: list[tuple[float, float, float, float, str]] = []

        # Sample ~72 LiDAR rays; draw clean rays that hit obstacles/walls within visual scan range
        lidar = self._last_frame.lidar_readings
        lidar_step = max(1, len(lidar) // 72)
        for m in lidar[::lidar_step]:
            if m.dropped or not m.valid or not m.hit or not math.isfinite(m.measured_range_m):
                continue
            r = min(m.measured_range_m, 9.0)
            ox = pose.x + m.origin_robot_x * c - m.origin_robot_y * s
            oy = pose.y + m.origin_robot_x * s + m.origin_robot_y * c
            ang = pose.theta + m.angle_robot_rad
            rays.append((ox, oy, ox + r * math.cos(ang), oy + r * math.sin(ang), "lidar"))

        # Sample ~5 horizontal depth columns (rendered across 3 elevations = 5x3 grid in 3D!)
        depth = self._last_frame.depth_readings
        depth_step = max(1, len(depth) // 5)
        for m in depth[::depth_step]:
            if m.dropped or not m.valid:
                continue
            r = m.measured_range_m if (m.hit and math.isfinite(m.measured_range_m)) else min(self.depth_camera.max_range_m, 3.8)
            ox = pose.x + m.origin_robot_x * c - m.origin_robot_y * s
            oy = pose.y + m.origin_robot_x * s + m.origin_robot_y * c
            ang = pose.theta + m.angle_robot_rad
            rays.append((ox, oy, ox + r * math.cos(ang), oy + r * math.sin(ang), "depth"))

        for m in self._last_frame.ultrasonic_readings:
            if m.dropped or not m.valid:
                continue
            r = m.measured_range_m if (m.hit and math.isfinite(m.measured_range_m)) else self.ultrasonic.max_range_m
            ox = pose.x + m.origin_robot_x * c - m.origin_robot_y * s
            oy = pose.y + m.origin_robot_x * s + m.origin_robot_y * c
            ang = pose.theta + m.angle_robot_rad
            rays.append((ox, oy, ox + r * math.cos(ang), oy + r * math.sin(ang), "ultrasonic"))

        return tuple(rays)

    def get_snapshot(self) -> SimulationSnapshot:
        goal_dist = math.hypot(
            self.environment.goal_xy[0] - self.robot.true_pose.x,
            self.environment.goal_xy[1] - self.robot.true_pose.y,
        )
        obs_snaps = tuple(
            ObstacleSnapshot(
                obstacle_id=o.obstacle_id,
                shape=o.shape,
                x=o.x,
                y=o.y,
                angle_rad=o.angle_rad,
                radius_m=o.radius_m,
                width_m=o.width_m,
                height_m=o.height_m,
                world_vertices=tuple(o.world_vertices()),
                movement_mode=o.movement_mode,
                is_dynamic=o.is_dynamic and self.environment.dynamic_obstacles_enabled,
                vx=o.vx,
                vy=o.vy,
                waypoints=tuple(o.waypoints),
                orbit_center=o.orbit_center,
                orbit_radius_m=o.orbit_radius_m,
            )
            for o in self.environment.obstacles
        )
        summaries = tuple(
            SensorTelemetrySummary(
                name=label,
                enabled=s.enabled,
                valid_count=s.stats.valid_count,
                invalid_count=s.stats.invalid_count,
                dropout_count=s.stats.dropout_count,
                availability=s.stats.availability,
                mean_abs_error_m=s.stats.mean_abs_error_m,
            )
            for label, s in (
                ("LiDAR (RPLIDAR A1)", self.lidar),
                ("Depth Camera (D435 2D)", self.depth_camera),
                ("Ultrasonic (HC-SR04)", self.ultrasonic),
                ("IMU (MPU-6050)", self.imu),
            )
        )
        det_pts = tuple(
            (d.world_x, d.world_y, d.confidence) for d in self._last_fusion.detections
        )
        planned_len = 0.0
        for i in range(1, len(self._global_path)):
            planned_len += math.hypot(
                self._global_path[i][0] - self._global_path[i - 1][0],
                self._global_path[i][1] - self._global_path[i - 1][1],
            )
        named_targets = tuple((k, v[0], v[1]) for k, v in self.environment.named_targets.items())
        return SimulationSnapshot(
            sim_time_s=self.sim_time_s,
            step_count=self.step_count,
            status=self.status,
            nav_state=self.nav_state,
            config_id=self.config_id,
            active_sensors=self.active_sensor_names(),
            sensor_flags=tuple(self.get_sensor_flags().items()),
            sensor_summaries=summaries,
            arena_width_m=self.environment.width_m,
            arena_height_m=self.environment.height_m,
            start_xy=(self.environment.start_pose.x, self.environment.start_pose.y),
            goal_xy=self.environment.goal_xy,
            named_targets=named_targets,
            destination_name=self.destination_name,
            goal_tolerance_m=self.goal_tolerance_m,
            robot_radius_m=self.robot.params.radius_m,
            true_pose=self.robot.true_pose.copy(),
            odom_pose=self.robot.odom_pose.copy(),
            estimated_pose=self._last_fusion.estimated_pose.copy(),
            v_mps=self.robot.v,
            omega_radps=self.robot.omega,
            battery_pct=self.robot.battery_pct,
            goal_distance_m=goal_dist,
            path_length_m=self.robot.path_length_m,
            planned_path_length_m=planned_len,
            min_clearance_m=self.min_clearance_m,
            collision_source=self.collision_source,
            collision_count=self.collision_count,
            total_detections=self.total_detections,
            goals_reached_count=self.goals_reached_count,
            trajectory=tuple(self.robot.trajectory),
            obstacles=obs_snaps,
            static_obstacle_count=self.environment.static_obstacle_count,
            dynamic_obstacle_count=self.environment.dynamic_obstacle_count,
            dynamic_obstacles_enabled=self.environment.dynamic_obstacles_enabled,
            global_path=tuple(self._global_path),
            local_trajectory=tuple(self._local_trajectory),
            sensor_rays=self._build_sensor_rays_for_render(),
            detected_points=det_pts,
            occupancy_grid=self.occupancy_grid.probabilities().copy(),
            occupancy_resolution_m=self.occupancy_grid.resolution_m,
            replanning_count=len(self.replan_monitor.events),
            is_replanning=(self.sim_time_s - self._last_replan_banner_s) <= 0.85,
            recent_replans=tuple(self.replan_monitor.events[-8:]),
            fusion_raw_hits=self._last_fusion.raw_valid_hits,
            fusion_fused_count=len(self._last_fusion.detections),
            fusion_forward_count=len(self._last_fusion.forward_detections),
            fusion_min_forward_m=self._last_fusion.min_forward_range_m,
            fusion_mean_confidence=self._last_fusion.mean_confidence,
            fusion_rejected_outliers=self._last_fusion.rejected_outliers,
            fusion_filtered_low_conf=self._last_fusion.filtered_low_confidence,
            nearest_lidar_m=self._last_fusion.nearest_lidar_m,
            nearest_ultrasonic_m=self._last_fusion.nearest_ultrasonic_m,
            nearest_depth_m=self._last_fusion.nearest_depth_m,
            nearest_rear_m=self._last_fusion.nearest_rear_m,
            decision_fused_m=self._last_fusion.decision_fused_m,
            decision_confidence=self._last_fusion.decision_confidence,
            depth_ray_count=self.depth_camera.ray_count,
            lidar_ray_count=self.lidar.ray_count,
            paper_fusion_mode=self.get_paper_fusion_mode(),
            imu_reading=self._last_frame.imu_reading,
        )

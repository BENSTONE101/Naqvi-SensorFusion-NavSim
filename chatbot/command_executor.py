"""Validated simulator command registry and safe executor (no arbitrary code execution)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

from core.environment import RandomizerSettings
from core.obstacles import Obstacle
from core.simulation_engine import SimStatus, SimulationEngine


@dataclass(frozen=True)
class CommandResult:
    ok: bool
    action: str
    message: str


class CommandExecutor:
    """Executes strictly whitelisted commands against a SimulationEngine and optional UI callbacks."""

    def __init__(
        self,
        engine: SimulationEngine,
        *,
        on_speed_change: Callable[[float], None] | None = None,
        on_export_excel: Callable[[], str] | None = None,
        on_export_map_image: Callable[[], str] | None = None,
        on_run_batch: Callable[[int], str] | None = None,
        on_compare: Callable[[], str] | None = None,
        on_state_mutated: Callable[[], None] | None = None,
    ) -> None:
        self.engine = engine
        self._on_speed_change = on_speed_change
        self._on_export_excel = on_export_excel
        self._on_export_map_image = on_export_map_image
        self._on_run_batch = on_run_batch
        self._on_compare = on_compare
        self._on_state_mutated = on_state_mutated

    def _notify(self) -> None:
        if self._on_state_mutated is not None:
            self._on_state_mutated()

    def execute(self, action: str, params: dict) -> CommandResult:
        handler = getattr(self, f"_cmd_{action}", None)
        if handler is None:
            return CommandResult(
                False,
                action,
                f"Unsupported command. Type 'help' to see all supported navigation, sensor, obstacle, and experiment commands.",
            )
        try:
            return handler(params)
        except Exception as exc:
            return CommandResult(False, action, f"Command '{action}' failed: {exc}")

    def _cmd_help(self, _p: dict) -> CommandResult:
        return CommandResult(
            True,
            "help",
            "Supported commands:\n"
            "• Navigation: 'Go to Point A/B/C/D', 'Return to base', 'Start simulation', 'Pause', 'Resume', 'Stop', 'Reset'\n"
            "• Sensors: 'Disable LiDAR', 'Enable Depth camera', 'Enable Ultrasonic', 'Use all sensors', 'LiDAR only', 'Show sensors'\n"
            "• Telemetry: 'Position', 'Battery', 'Speed', 'Status', 'Show path', 'Show replanning count', 'Why did the robot stop?'\n"
            "• Obstacles: 'Add circular obstacle', 'Randomize environment', 'Make all obstacles static', 'Enable dynamic obstacles'\n"
            "• Research: 'Run 10 trials', 'Compare configurations', 'Export results to Excel', 'Explain sensor fusion', 'Explain A*'",
        )

    def _cmd_goto_target(self, p: dict) -> CommandResult:
        target = str(p["target"])
        gx, gy = self.engine.set_destination_target(target, auto_start=True)
        # Immediately compute initial distance estimate
        dist = math.hypot(gx - self.engine.robot.true_pose.x, gy - self.engine.robot.true_pose.y)
        self._notify()
        return CommandResult(
            True,
            "goto_target",
            f"Destination Point {target} ({gx:.1f}m, {gy:.1f}m) accepted. Direct distance {dist:.1f} m. Navigating via A* + DWA.",
        )

    def _cmd_set_goal_xy(self, p: dict) -> CommandResult:
        x, y = float(p["x"]), float(p["y"])
        self.engine.set_goal_xy(x, y, label=f"({x:.1f},{y:.1f})", auto_start=True)
        self._notify()
        return CommandResult(True, "set_goal_xy", f"Goal set to ({x:.2f}m, {y:.2f}m). Autonomous navigation started.")

    def _cmd_set_start_xy(self, p: dict) -> CommandResult:
        x, y = float(p["x"]), float(p["y"])
        self.engine.environment.start_pose.x = max(0.4, min(self.engine.environment.width_m - 0.4, x))
        self.engine.environment.start_pose.y = max(0.4, min(self.engine.environment.height_m - 0.4, y))
        self.engine.reset()
        self._notify()
        return CommandResult(True, "set_start_xy", f"Robot start position updated to ({x:.2f}m, {y:.2f}m) and simulation reset.")

    def _cmd_start_sim(self, _p: dict) -> CommandResult:
        self.engine.start()
        self._notify()
        return CommandResult(True, "start_sim", f"Simulation started targeting {self.engine.destination_name}.")

    def _cmd_pause_sim(self, _p: dict) -> CommandResult:
        self.engine.pause()
        self._notify()
        return CommandResult(True, "pause_sim", "Simulation paused.")

    def _cmd_resume_sim(self, _p: dict) -> CommandResult:
        self.engine.resume()
        self._notify()
        return CommandResult(True, "resume_sim", "Simulation resumed.")

    def _cmd_stop_sim(self, _p: dict) -> CommandResult:
        self.engine.stop()
        self._notify()
        return CommandResult(True, "stop_sim", "Robot stopped.")

    def _cmd_emergency_stop(self, _p: dict) -> CommandResult:
        self.engine.emergency_stop()
        self._notify()
        return CommandResult(True, "emergency_stop", "EMERGENCY STOP engaged. All motion halted.")

    def _cmd_reset_sim(self, _p: dict) -> CommandResult:
        self.engine.reset()
        self._notify()
        return CommandResult(True, "reset_sim", "Simulation reset to Base with 100% battery and cleared occupancy grid.")

    def _cmd_set_sim_speed(self, p: dict) -> CommandResult:
        spd = max(0.25, min(5.0, float(p["speed"])))
        if self._on_speed_change is not None:
            self._on_speed_change(spd)
        return CommandResult(True, "set_sim_speed", f"Simulation playback speed set to {spd:g}x.")

    def _cmd_set_fusion_mode(self, p: dict) -> CommandResult:
        mode = str(p["mode"])
        self.engine.set_paper_fusion_mode(mode)
        self._notify()
        return CommandResult(
            True,
            "set_fusion_mode",
            f"Sensor fusion mode switched to '{mode}'. Active: {', '.join(self.engine.active_sensor_names())}.",
        )

    def _cmd_toggle_sensor(self, p: dict) -> CommandResult:
        sensor = str(p["sensor"])
        enabled = bool(p["enabled"])
        self.engine.set_sensor_enabled(sensor, enabled)
        self._notify()
        state = "enabled" if enabled else "disabled"
        return CommandResult(
            True,
            "toggle_sensor",
            f"Sensor '{sensor}' {state}. Active mode: {self.engine.get_paper_fusion_mode()} ({self.engine.config_id}).",
        )

    def _cmd_toggle_all_sensors(self, p: dict) -> CommandResult:
        enabled = bool(p["enabled"])
        for s in ("lidar", "depth_camera", "ultrasonic", "imu"):
            self.engine.set_sensor_enabled(s, enabled)
        self._notify()
        return CommandResult(
            True,
            "toggle_all_sensors",
            f"All sensors {'enabled' if enabled else 'disabled'}. Active config: {self.engine.config_id}.",
        )

    def _cmd_set_lidar_noise(self, p: dict) -> CommandResult:
        val = max(0.0, min(0.5, float(p["noise"])))
        self.engine.lidar.range_noise_std_m = val
        return CommandResult(True, "set_lidar_noise", f"LiDAR range noise standard deviation set to {val:.3f} m.")

    def _cmd_add_obstacle(self, p: dict) -> CommandResult:
        shape = str(p.get("shape", "circle"))
        env = self.engine.environment
        obs_id = env.next_obstacle_id()
        obs = Obstacle(obs_id, shape=shape, x=env.width_m * 0.5 + 2.0, y=env.height_m * 0.5, radius_m=0.55)
        env.add_obstacle(obs)
        self._notify()
        return CommandResult(True, "add_obstacle", f"Added {shape} obstacle {obs_id} at ({obs.x:.1f}m, {obs.y:.1f}m).")

    def _cmd_add_random_obstacles(self, p: dict) -> CommandResult:
        count = max(1, min(20, int(p.get("count", 3))))
        env = self.engine.environment
        rng = self.engine.seed_manager.get_rng("chatbot_obstacles")
        added = 0
        for _ in range(count * 25):
            if added >= count:
                break
            cx = float(rng.uniform(1.5, env.width_m - 1.5))
            cy = float(rng.uniform(1.5, env.height_m - 1.5))
            cand = Obstacle(env.next_obstacle_id(), "circle", cx, cy, radius_m=float(rng.uniform(0.35, 0.70)))
            if env.is_valid_obstacle_placement(cand, start_clearance=1.2, goal_clearance=1.2, min_spacing=0.5):
                env.add_obstacle(cand)
                added += 1
        self._notify()
        return CommandResult(True, "add_random_obstacles", f"Added {added} validated random obstacle(s). Total obstacles: {len(env.obstacles)}.")

    def _cmd_randomize_env(self, _p: dict) -> CommandResult:
        settings = RandomizerSettings(
            min_obstacles=8,
            max_obstacles=14,
            dynamic_ratio=0.25,
            seed=int(self.engine.master_seed + self.engine.step_count + 1),
        )
        placed = self.engine.environment.randomize_obstacles(settings)
        self.engine.reset()
        self._notify()
        return CommandResult(True, "randomize_env", f"Environment randomized with {placed} valid obstacles (seed={settings.seed}).")

    def _cmd_set_dynamic_obstacles(self, p: dict) -> CommandResult:
        enabled = bool(p["enabled"])
        self.engine.environment.dynamic_obstacles_enabled = enabled
        self._notify()
        return CommandResult(
            True,
            "set_dynamic_obstacles",
            f"Dynamic obstacle motion {'enabled' if enabled else 'disabled (all obstacles static)'}.",
        )

    def _cmd_query_battery(self, _p: dict) -> CommandResult:
        return CommandResult(True, "query_battery", f"Battery level: {self.engine.robot.battery_pct:.1f}%.")

    def _cmd_query_position(self, _p: dict) -> CommandResult:
        p = self.engine.robot.true_pose
        return CommandResult(
            True,
            "query_position",
            f"Robot position: ({p.x:.2f} m, {p.y:.2f} m), heading {math.degrees(p.theta):.1f}°. Destination: {self.engine.destination_name}.",
        )

    def _cmd_query_speed(self, _p: dict) -> CommandResult:
        return CommandResult(
            True,
            "query_speed",
            f"Linear speed: {self.engine.robot.v:.2f} m/s | Angular speed: {self.engine.robot.omega:.2f} rad/s.",
        )

    def _cmd_query_status(self, _p: dict) -> CommandResult:
        snap = self.engine.get_snapshot()
        return CommandResult(
            True,
            "query_status",
            f"State: {snap.status.value} ({snap.nav_state}) | Target: {snap.destination_name} ({snap.goal_distance_m:.2f}m left) | "
            f"Battery: {snap.battery_pct:.0f}% | Fusion: {snap.paper_fusion_mode} (Conf {snap.decision_confidence*100:.0f}%).",
        )

    def _cmd_query_sensors(self, _p: dict) -> CommandResult:
        snap = self.engine.get_snapshot()
        fmt = lambda d: f"{d:.2f}m" if math.isfinite(d) else "Clear"
        return CommandResult(
            True,
            "query_sensors",
            f"Fusion mode: {snap.paper_fusion_mode} ({snap.config_id})\n"
            f"• LiDAR: {'ON' if self.engine.lidar.enabled else 'OFF'} ({fmt(snap.nearest_lidar_m)})\n"
            f"• Ultrasonic: {'ON' if self.engine.ultrasonic.enabled else 'OFF'} ({fmt(snap.nearest_ultrasonic_m)})\n"
            f"• Depth Cam: {'ON' if self.engine.depth_camera.enabled else 'OFF'} ({fmt(snap.nearest_depth_m)})\n"
            f"• IMU: {'ON' if self.engine.imu.enabled else 'OFF'}\n"
            f"• Fused nearest: {fmt(snap.decision_fused_m)} (Conf: {snap.decision_confidence*100:.0f}%)",
        )

    def _cmd_query_confidence(self, _p: dict) -> CommandResult:
        snap = self.engine.get_snapshot()
        return CommandResult(
            True,
            "query_confidence",
            f"Decision-level fusion confidence: {snap.decision_confidence*100:.1f}% | Mean sector confidence: {snap.fusion_mean_confidence*100:.1f}%.",
        )

    def _cmd_query_replans(self, _p: dict) -> CommandResult:
        return CommandResult(
            True,
            "query_replans",
            f"Total replanning events this session: {len(self.engine.replan_monitor.events)}.",
        )

    def _cmd_query_path(self, _p: dict) -> CommandResult:
        snap = self.engine.get_snapshot()
        return CommandResult(
            True,
            "query_path",
            f"Active A* path has {len(snap.global_path)} waypoints (~{snap.planned_path_length_m:.2f} m). Travelled so far: {snap.path_length_m:.2f} m.",
        )

    def _cmd_query_obstacles(self, _p: dict) -> CommandResult:
        env = self.engine.environment
        return CommandResult(
            True,
            "query_obstacles",
            f"Arena has {len(env.obstacles)} obstacles ({env.static_obstacle_count} static, {env.dynamic_obstacle_count} dynamic).",
        )

    def _cmd_explain_stop(self, _p: dict) -> CommandResult:
        st = self.engine.status
        if st == SimStatus.COLLISION:
            return CommandResult(True, "explain_stop", f"Robot halted due to collision with {self.engine.collision_source}.")
        if st == SimStatus.COMPLETED:
            return CommandResult(True, "explain_stop", f"Robot stopped because it reached destination {self.engine.destination_name}.")
        if st == SimStatus.EMERGENCY_STOP:
            return CommandResult(True, "explain_stop", "Robot stopped because Emergency Stop (E-STOP) was triggered.")
        if st == SimStatus.PAUSED:
            return CommandResult(True, "explain_stop", "Simulation is currently paused by the operator.")
        if st == SimStatus.RUNNING:
            return CommandResult(True, "explain_stop", f"Robot is currently active ({self.engine.nav_state}).")
        return CommandResult(True, "explain_stop", f"Robot is in state {st.value} ({self.engine.nav_state}).")

    def _cmd_explain_fusion(self, _p: dict) -> CommandResult:
        f = self.engine.fusion
        return CommandResult(
            True,
            "explain_fusion",
            f"Multi-sensor fusion groups valid hits into {math.degrees(f.angular_sector_rad):.0f}-deg sectors "
            f"(forward avoidance restricted to ±{math.degrees(f.forward_half_angle_rad):.0f} deg so rear hits never affect forward motion), "
            f"rejects Mahalanobis outliers ({f.mahalanobis_gate_sigma:.1f} sigma), and computes inverse-variance weighted range "
            f"using weights {f.sensor_weights}. Detections with C < {f.min_confidence_threshold:.2f} are rejected before navigation, "
            "and accepted detections weight occupancy-grid log-odds updates.",
        )

    def _cmd_explain_astar(self, _p: dict) -> CommandResult:
        return CommandResult(
            True,
            "explain_astar",
            "A* searches an 8-connected inflated 2D occupancy grid updated strictly from sensor observations, minimizing f(n) = g(n) + h(n) "
            "with Euclidean heuristic, followed by gradient path smoothing and DWA local obstacle avoidance.",
        )

    def _cmd_export_excel(self, _p: dict) -> CommandResult:
        if self._on_export_excel is None:
            return CommandResult(False, "export_excel", "Open the Experiments / Export tab to export an experiment workbook.")
        msg = self._on_export_excel()
        return CommandResult(True, "export_excel", msg)

    def _cmd_export_map_image(self, _p: dict) -> CommandResult:
        if self._on_export_map_image is None:
            return CommandResult(False, "export_map_image", "Open the Environment Editor to export an arena map image.")
        return CommandResult(True, "export_map_image", self._on_export_map_image())

    def _cmd_run_batch_experiment(self, p: dict) -> CommandResult:
        trials = int(p.get("trials", 5))
        if self._on_run_batch is None:
            return CommandResult(False, "run_batch_experiment", "Batch runner is available in the Experiments tab.")
        msg = self._on_run_batch(trials)
        return CommandResult(True, "run_batch_experiment", msg)

    def _cmd_compare_configs(self, _p: dict) -> CommandResult:
        if self._on_compare is None:
            return CommandResult(False, "compare_configs", "No completed experiment available to compare yet.")
        return CommandResult(True, "compare_configs", self._on_compare())

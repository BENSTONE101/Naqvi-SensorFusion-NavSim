"""Deterministic matched-seed trial runner for batch & comparative experiments."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

from core.config_loader import AppConfig
from core.environment import Environment, create_preset_environment
from core.random_seed_manager import derive_trial_seed
from core.simulation_engine import SimStatus, SimulationEngine
from experiments.metrics import TrialRecord, safe_prf1

PAPER_CONFIGURATIONS: tuple[str, ...] = ("LiDAR", "Ultrasonic", "Depth", "L+U", "L+D", "All")
PRIMARY_C_CONFIGURATIONS: tuple[str, ...] = ("C1", "C2", "C3", "C4", "C5", "C6")


@dataclass
class ExperimentSpec:
    experiment_id: str = field(default_factory=lambda: f"EXP-{uuid.uuid4().hex[:8].upper()}")
    name: str = "Multi-Sensor Fusion Study"
    description: str = "Matched-seed comparison across six sensor configurations"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))
    configurations: list[str] = field(default_factory=lambda: list(PAPER_CONFIGURATIONS))
    trials_per_config: int = 5
    environment_preset: str = "warehouse_paper"
    destination_target: str = "A"
    base_seed: int = 1000
    seed_step: int = 1
    max_sim_time_s: float = 65.0
    enable_dynamic_obstacles: bool = True


@dataclass
class ExperimentResult:
    spec: ExperimentSpec
    trials: list[TrialRecord] = field(default_factory=list)
    environment_snapshot: dict = field(default_factory=dict)
    config_snapshot: dict = field(default_factory=dict)
    sensor_sample_rows: list[dict] = field(default_factory=list)


def run_single_trial(
    base_config: AppConfig,
    spec: ExperimentSpec,
    configuration: str,
    trial_number: int,
    *,
    custom_environment: Environment | None = None,
) -> tuple[TrialRecord, list[dict]]:
    """Execute one complete, isolated simulation trial and return its verified metrics."""
    trial_seed = derive_trial_seed(spec.base_seed, trial_number - 1, spec.seed_step)
    cfg = base_config.clone()
    cfg.simulation["max_sim_time_s"] = float(spec.max_sim_time_s)
    cfg.simulation["enable_dynamic_obstacles"] = bool(spec.enable_dynamic_obstacles)

    if custom_environment is not None:
        env = custom_environment.clone()
        env.dynamic_obstacles_enabled = spec.enable_dynamic_obstacles
        env.reset_obstacles()
    else:
        env = create_preset_environment(
            spec.environment_preset,
            width_m=float(cfg.simulation["arena_width_m"]),
            height_m=float(cfg.simulation["arena_height_m"]),
            seed=trial_seed,
        )
        env.dynamic_obstacles_enabled = spec.enable_dynamic_obstacles

    # Support single target ("A".."D") or cycling all 4 targets ("ALL_ABCD") fairly across seeds
    if spec.destination_target == "ALL_ABCD":
        cycle = ("A", "B", "C", "D")
        target_name = cycle[(trial_number - 1) % len(cycle)]
    else:
        target_name = spec.destination_target

    if target_name in env.named_targets:
        env.goal_xy = env.named_targets[target_name]

    engine = SimulationEngine(
        cfg,
        environment=env,
        config_id="C6",
        seed=trial_seed,
        experiment_name=spec.name,
    )
    engine.destination_name = target_name

    if configuration in PAPER_CONFIGURATIONS:
        engine.set_paper_fusion_mode(configuration)
    elif configuration in cfg.configurations:
        engine.set_configuration(configuration)
    else:
        raise ValueError(f"Unsupported trial configuration: {configuration}")

    engine.start()
    max_steps = int(math.ceil(spec.max_sim_time_s / engine.dt_s)) + 5
    sensor_samples: list[dict] = []

    for step_i in range(max_steps):
        snap = engine.step()
        if step_i % 20 == 0 or snap.status != SimStatus.RUNNING:
            sensor_samples.append(
                {
                    "Trial ID": f"{spec.experiment_id}-{configuration}-T{trial_number:02d}",
                    "Configuration": configuration,
                    "Sim Time (s)": round(snap.sim_time_s, 2),
                    "Robot X (m)": round(snap.true_pose.x, 3),
                    "Robot Y (m)": round(snap.true_pose.y, 3),
                    "LiDAR Nearest (m)": round(snap.nearest_lidar_m, 3) if math.isfinite(snap.nearest_lidar_m) else None,
                    "Ultrasonic Nearest (m)": round(snap.nearest_ultrasonic_m, 3) if math.isfinite(snap.nearest_ultrasonic_m) else None,
                    "Depth Nearest (m)": round(snap.nearest_depth_m, 3) if math.isfinite(snap.nearest_depth_m) else None,
                    "Fused Nearest (m)": round(snap.decision_fused_m, 3) if math.isfinite(snap.decision_fused_m) else None,
                    "Fusion Confidence": round(snap.decision_confidence, 3),
                }
            )
        if snap.status != SimStatus.RUNNING:
            break

    final = engine.get_snapshot()
    success = final.status == SimStatus.COMPLETED
    failure_reason = "" if success else final.status.value
    prec, rec, f1 = safe_prf1(engine.det_tp, engine.det_fp, engine.det_fn)

    s_valid = sum(s.valid_count for s in final.sensor_summaries if s.enabled)
    s_invalid = sum(s.invalid_count for s in final.sensor_summaries if s.enabled)
    s_drop = sum(s.dropout_count for s in final.sensor_summaries if s.enabled)
    s_total = s_valid + s_invalid + s_drop
    s_avail = s_valid / s_total if s_total > 0 else 1.0

    # Downsample trajectory slightly for lightweight SQLite/replay storage
    traj = list(final.trajectory)
    if len(traj) > 160:
        stride = max(1, len(traj) // 160)
        traj = traj[::stride] + [traj[-1]]

    reason_counts: dict[str, int] = {}
    for ev in engine.replan_monitor.events:
        key = ev.reason.split(":", 1)[0]
        reason_counts[key] = reason_counts.get(key, 0) + 1

    record = TrialRecord(
        trial_id=f"{spec.experiment_id}-{configuration}-T{trial_number:02d}",
        experiment_id=spec.experiment_id,
        scenario_id=f"{spec.environment_preset}_to_{target_name}_s{trial_seed}",
        configuration=configuration,
        trial_number=trial_number,
        seed=trial_seed,
        start_x=env.start_pose.x,
        start_y=env.start_pose.y,
        goal_x=env.goal_xy[0],
        goal_y=env.goal_xy[1],
        obstacle_count=len(env.obstacles),
        static_count=env.static_obstacle_count,
        dynamic_count=env.dynamic_obstacle_count,
        success=success,
        result="SUCCESS" if success else "FAILURE",
        failure_reason=failure_reason,
        collided=final.status == SimStatus.COLLISION or final.collision_count > 0,
        collision_count=final.collision_count,
        collision_source=final.collision_source or "",
        travel_time_s=final.sim_time_s,
        path_length_m=final.path_length_m,
        avg_speed_mps=final.path_length_m / final.sim_time_s if final.sim_time_s > 0 else 0.0,
        min_clearance_m=final.min_clearance_m,
        replanning_count=final.replanning_count,
        goal_error_m=final.goal_distance_m,
        tp=engine.det_tp,
        fp=engine.det_fp,
        fn=engine.det_fn,
        precision=prec,
        recall=rec,
        f1_score=f1,
        sensor_valid=s_valid,
        sensor_invalid=s_invalid,
        sensor_dropouts=s_drop,
        sensor_availability=s_avail,
        destination_name=target_name,
        replan_reasons=reason_counts,
        trajectory=traj,
    )
    return record, sensor_samples


def run_batch_experiment(
    base_config: AppConfig,
    spec: ExperimentSpec,
    *,
    custom_environment: Environment | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> ExperimentResult:
    """Run matched-seed trials across all requested sensor configurations."""
    total = len(spec.configurations) * spec.trials_per_config
    done = 0
    trials: list[TrialRecord] = []
    sensor_rows: list[dict] = []

    sample_env = (
        custom_environment.clone()
        if custom_environment is not None
        else create_preset_environment(
            spec.environment_preset,
            width_m=float(base_config.simulation["arena_width_m"]),
            height_m=float(base_config.simulation["arena_height_m"]),
            seed=spec.base_seed,
        )
    )

    for cfg_name in spec.configurations:
        for t_idx in range(1, spec.trials_per_config + 1):
            if cancel_check is not None and cancel_check():
                break
            rec, samples = run_single_trial(
                base_config, spec, cfg_name, t_idx, custom_environment=custom_environment
            )
            trials.append(rec)
            # Keep sensor log bounded cleanly (first 2 trials per config)
            if t_idx <= 2:
                sensor_rows.extend(samples)
            done += 1
            if progress_cb is not None:
                progress_cb(done, total, f"{cfg_name} — Trial {t_idx}/{spec.trials_per_config}: {rec.result}")
        if cancel_check is not None and cancel_check():
            break

    return ExperimentResult(
        spec=spec,
        trials=trials,
        environment_snapshot=sample_env.to_dict(),
        config_snapshot=base_config.to_dict(),
        sensor_sample_rows=sensor_rows,
    )

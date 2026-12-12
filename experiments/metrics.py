"""Trial-level metrics and configuration-level statistical summaries.

Never fabricates values or hides failed trials; every aggregate explicitly
documents sample size and inclusion scope.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class TrialRecord:
    trial_id: str
    experiment_id: str
    scenario_id: str
    configuration: str
    trial_number: int
    seed: int
    start_x: float
    start_y: float
    goal_x: float
    goal_y: float
    obstacle_count: int
    static_count: int
    dynamic_count: int
    success: bool
    result: str  # "SUCCESS" or "FAILURE"
    failure_reason: str  # "" if success, else "COLLISION", "TIMEOUT", etc.
    collided: bool
    collision_count: int
    collision_source: str
    travel_time_s: float
    path_length_m: float
    avg_speed_mps: float
    min_clearance_m: float
    replanning_count: int
    goal_error_m: float
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1_score: float
    sensor_valid: int
    sensor_invalid: int
    sensor_dropouts: int
    sensor_availability: float
    destination_name: str = ""
    replan_reasons: dict[str, int] = field(default_factory=dict)
    trajectory: list[tuple[float, float]] = field(default_factory=list)

    def to_row_dict(self) -> dict[str, Any]:
        return {
            "Experiment ID": self.experiment_id,
            "Trial ID": self.trial_id,
            "Scenario ID": self.scenario_id,
            "Configuration": self.configuration,
            "Trial #": self.trial_number,
            "Random Seed": self.seed,
            "Target": self.destination_name or "Goal",
            "Start (m)": f"({self.start_x:.2f}, {self.start_y:.2f})",
            "Goal (m)": f"({self.goal_x:.2f}, {self.goal_y:.2f})",
            "Obstacles": self.obstacle_count,
            "Static Obs": self.static_count,
            "Dynamic Obs": self.dynamic_count,
            "Result": self.result,
            "Failure Reason": self.failure_reason or "None",
            "Collision": "Yes" if self.collided else "No",
            "Collisions": self.collision_count,
            "Travel Time (s)": round(self.travel_time_s, 3),
            "Path Length (m)": round(self.path_length_m, 3),
            "Avg Speed (m/s)": round(self.avg_speed_mps, 3),
            "Min Clearance (m)": round(self.min_clearance_m, 3),
            "Replanning Count": self.replanning_count,
            "Goal Error (m)": round(self.goal_error_m, 3),
            "Precision": round(self.precision, 4),
            "Recall": round(self.recall, 4),
            "F1-Score": round(self.f1_score, 4),
            "Sensor Availability": round(self.sensor_availability, 4),
            "Dropouts": self.sensor_dropouts,
        }


@dataclass(frozen=True)
class ConfigSummary:
    configuration: str
    trial_count: int
    success_count: int
    failure_count: int
    success_rate: float
    collision_count_trials: int
    collision_rate: float
    mean_collisions: float
    std_collisions: float
    min_collisions: int
    max_collisions: int
    mean_travel_time_s: float
    std_travel_time_s: float
    min_travel_time_s: float
    max_travel_time_s: float
    mean_path_length_m: float
    std_path_length_m: float
    min_path_length_m: float
    max_path_length_m: float
    mean_replanning: float
    std_replanning: float
    min_replanning: int
    max_replanning: int
    mean_precision: float
    mean_recall: float
    mean_f1: float
    mean_availability: float
    inclusion_note: str = "All completed trials (success + failure)"

    def to_row_dict(self) -> dict[str, Any]:
        return {
            "Configuration": self.configuration,
            "Trials (N)": self.trial_count,
            "Successes": self.success_count,
            "Failures": self.failure_count,
            "Success Rate": self.success_rate,
            "Collision Rate": self.collision_rate,
            "Mean Collisions": round(self.mean_collisions, 3),
            "SD Collisions": round(self.std_collisions, 3),
            "Collisions [Min-Max]": f"[{self.min_collisions}, {self.max_collisions}]",
            "Mean Travel Time (s)": round(self.mean_travel_time_s, 3),
            "SD Travel Time (s)": round(self.std_travel_time_s, 3),
            "Travel Time [Min-Max] (s)": f"[{self.min_travel_time_s:.2f}, {self.max_travel_time_s:.2f}]",
            "Mean Path Length (m)": round(self.mean_path_length_m, 3),
            "SD Path Length (m)": round(self.std_path_length_m, 3),
            "Path Length [Min-Max] (m)": f"[{self.min_path_length_m:.2f}, {self.max_path_length_m:.2f}]",
            "Mean Replans": round(self.mean_replanning, 2),
            "SD Replans": round(self.std_replanning, 2),
            "Replans [Min-Max]": f"[{self.min_replanning}, {self.max_replanning}]",
            "Mean Precision": round(self.mean_precision, 4),
            "Mean Recall": round(self.mean_recall, 4),
            "Mean F1-Score": round(self.mean_f1, 4),
            "Sensor Availability": round(self.mean_availability, 4),
            "Included Trials": self.inclusion_note,
        }


def _stats(vals: list[float]) -> tuple[float, float, float, float]:
    if not vals:
        return 0.0, 0.0, 0.0, 0.0
    arr = np.asarray(vals, dtype=np.float64)
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return float(np.mean(arr)), sd, float(np.min(arr)), float(np.max(arr))


def compute_config_summaries(
    trials: list[TrialRecord], *, order: list[str] | None = None
) -> list[ConfigSummary]:
    """Compute honest configuration-level aggregates across all completed trials."""
    grouped: dict[str, list[TrialRecord]] = {}
    for t in trials:
        grouped.setdefault(t.configuration, []).append(t)

    keys = [k for k in (order or list(grouped.keys())) if k in grouped]
    for k in grouped:
        if k not in keys:
            keys.append(k)

    summaries: list[ConfigSummary] = []
    for cfg in keys:
        items = grouped[cfg]
        n = len(items)
        succ = sum(1 for t in items if t.success)
        fail = n - succ
        coll_trials = sum(1 for t in items if t.collided)
        mt, st, mint, maxt = _stats([t.travel_time_s for t in items])
        mp, sp, minp, maxp = _stats([t.path_length_m for t in items])
        mr, sr, minr, maxr = _stats([float(t.replanning_count) for t in items])
        mc, sc, minc, maxc = _stats([float(t.collision_count) for t in items])
        mprec, _, _, _ = _stats([t.precision for t in items])
        mrec, _, _, _ = _stats([t.recall for t in items])
        mf1, _, _, _ = _stats([t.f1_score for t in items])
        mavail, _, _, _ = _stats([t.sensor_availability for t in items])

        summaries.append(
            ConfigSummary(
                configuration=cfg,
                trial_count=n,
                success_count=succ,
                failure_count=fail,
                success_rate=succ / n if n > 0 else 0.0,
                collision_count_trials=coll_trials,
                collision_rate=coll_trials / n if n > 0 else 0.0,
                mean_collisions=mc,
                std_collisions=sc,
                min_collisions=int(round(minc)),
                max_collisions=int(round(maxc)),
                mean_travel_time_s=mt,
                std_travel_time_s=st,
                min_travel_time_s=mint,
                max_travel_time_s=maxt,
                mean_path_length_m=mp,
                std_path_length_m=sp,
                min_path_length_m=minp,
                max_path_length_m=maxp,
                mean_replanning=mr,
                std_replanning=sr,
                min_replanning=int(round(minr)),
                max_replanning=int(round(maxr)),
                mean_precision=mprec,
                mean_recall=mrec,
                mean_f1=mf1,
                mean_availability=mavail,
            )
        )
    return summaries


def safe_prf1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1

"""Tests for matched-seed batch experiments, statistics, and SQLite persistence."""

from __future__ import annotations

from pathlib import Path

from core.config_loader import load_config
from experiments.metrics import compute_config_summaries
from experiments.trial_runner import ExperimentSpec, run_batch_experiment
from storage.database import ExperimentDatabase


def test_batch_experiment_matched_seeds_and_sqlite_roundtrip(tmp_path: Path) -> None:
    cfg = load_config()
    spec = ExperimentSpec(
        name="Unit Test Fusion Comparison",
        configurations=["LiDAR", "All"],
        trials_per_config=2,
        environment_preset="empty_arena",
        destination_target="A",
        base_seed=500,
        max_sim_time_s=20.0,
        enable_dynamic_obstacles=False,
    )
    res = run_batch_experiment(cfg, spec)
    assert len(res.trials) == 4

    # Verify matched seeds across configurations for trial 1 and trial 2
    lidar_seeds = [t.seed for t in res.trials if t.configuration == "LiDAR"]
    all_seeds = [t.seed for t in res.trials if t.configuration == "All"]
    assert lidar_seeds == all_seeds == [500, 501]

    summaries = compute_config_summaries(res.trials, order=spec.configurations)
    assert len(summaries) == 2
    assert all(s.trial_count == 2 for s in summaries)

    # SQLite persistence round-trip
    db = ExperimentDatabase(tmp_path / "test_exp.db")
    db.save_experiment(res)
    listing = db.list_experiments()
    assert len(listing) == 1 and listing[0]["trial_count"] == 4

    loaded = db.load_experiment(spec.experiment_id)
    assert loaded is not None
    assert len(loaded.trials) == 4
    assert db.rename_experiment(spec.experiment_id, "Renamed Study")
    assert db.load_experiment(spec.experiment_id).spec.name == "Renamed Study"
    assert db.delete_experiment(spec.experiment_id)
    assert db.load_experiment(spec.experiment_id) is None

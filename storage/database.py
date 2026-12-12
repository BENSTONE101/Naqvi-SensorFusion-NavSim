"""SQLite persistence for experiments, trials, environments, and chatbot evaluations."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from chatbot.chatbot_engine import ChatbotTestRecord
from experiments.metrics import TrialRecord
from experiments.trial_runner import ExperimentResult, ExperimentSpec


class ExperimentDatabase:
    """Persistent local SQLite store under the user's Windows AppData directory."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    spec_json TEXT NOT NULL,
                    environment_json TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    sensor_samples_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS trials (
                    trial_id TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL,
                    configuration TEXT NOT NULL,
                    trial_number INTEGER NOT NULL,
                    seed INTEGER NOT NULL,
                    result TEXT NOT NULL,
                    failure_reason TEXT NOT NULL,
                    collided INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS chatbot_tests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_timestamp TEXT NOT NULL,
                    command TEXT NOT NULL,
                    expected_action TEXT NOT NULL,
                    actual_action TEXT NOT NULL,
                    passed INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    response TEXT NOT NULL
                );
                """
            )

    def save_experiment(self, result: ExperimentResult) -> None:
        spec = result.spec
        spec_dict = {
            "experiment_id": spec.experiment_id,
            "name": spec.name,
            "description": spec.description,
            "created_at": spec.created_at,
            "configurations": spec.configurations,
            "trials_per_config": spec.trials_per_config,
            "environment_preset": spec.environment_preset,
            "destination_target": spec.destination_target,
            "base_seed": spec.base_seed,
            "seed_step": spec.seed_step,
            "max_sim_time_s": spec.max_sim_time_s,
            "enable_dynamic_obstacles": spec.enable_dynamic_obstacles,
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiments
                (experiment_id, name, description, created_at, spec_json, environment_json, config_json, sensor_samples_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    spec.experiment_id,
                    spec.name,
                    spec.description,
                    spec.created_at,
                    json.dumps(spec_dict),
                    json.dumps(result.environment_snapshot),
                    json.dumps(result.config_snapshot),
                    json.dumps(result.sensor_sample_rows),
                ),
            )
            conn.execute("DELETE FROM trials WHERE experiment_id = ?", (spec.experiment_id,))
            for t in result.trials:
                conn.execute(
                    """
                    INSERT INTO trials
                    (trial_id, experiment_id, configuration, trial_number, seed, result, failure_reason, collided, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        t.trial_id,
                        t.experiment_id,
                        t.configuration,
                        t.trial_number,
                        t.seed,
                        t.result,
                        t.failure_reason,
                        1 if t.collided else 0,
                        json.dumps(t.__dict__),
                    ),
                )

    def list_experiments(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT e.experiment_id, e.name, e.description, e.created_at,
                       COUNT(t.trial_id) AS trial_count,
                       SUM(CASE WHEN t.result = 'SUCCESS' THEN 1 ELSE 0 END) AS successes
                FROM experiments e
                LEFT JOIN trials t ON e.experiment_id = t.experiment_id
                GROUP BY e.experiment_id
                ORDER BY e.created_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def load_experiment(self, experiment_id: str) -> ExperimentResult | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE experiment_id = ?", (experiment_id,)).fetchone()
            if row is None:
                return None
            trial_rows = conn.execute(
                "SELECT payload_json FROM trials WHERE experiment_id = ? ORDER BY configuration, trial_number",
                (experiment_id,),
            ).fetchall()

        spec_d = json.loads(row["spec_json"])
        spec = ExperimentSpec(**spec_d)
        trials: list[TrialRecord] = []
        for tr in trial_rows:
            p = json.loads(tr["payload_json"])
            p["trajectory"] = [tuple(pt) for pt in p.get("trajectory", [])]
            trials.append(TrialRecord(**p))

        return ExperimentResult(
            spec=spec,
            trials=trials,
            environment_snapshot=json.loads(row["environment_json"]),
            config_snapshot=json.loads(row["config_json"]),
            sensor_sample_rows=json.loads(row["sensor_samples_json"]),
        )

    def delete_experiment(self, experiment_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM experiments WHERE experiment_id = ?", (experiment_id,))
            return cur.rowcount > 0

    def rename_experiment(self, experiment_id: str, new_name: str) -> bool:
        loaded = self.load_experiment(experiment_id)
        if loaded is None:
            return False
        loaded.spec.name = new_name.strip() or loaded.spec.name
        self.save_experiment(loaded)
        return True

    def save_chatbot_tests(self, run_timestamp: str, records: list[ChatbotTestRecord]) -> None:
        with self._connect() as conn:
            for r in records:
                conn.execute(
                    """
                    INSERT INTO chatbot_tests
                    (run_timestamp, command, expected_action, actual_action, passed, latency_ms, response)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_timestamp,
                        r.command,
                        r.expected_action,
                        r.actual_action,
                        1 if r.passed else 0,
                        r.latency_ms,
                        r.response,
                    ),
                )

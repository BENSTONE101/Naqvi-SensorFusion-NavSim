"""Phase 1 verification tests: project layout, YAML validation, paths, and RNG seeding."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

from core.config_loader import (
    CONFIG_FILES,
    AppConfig,
    ConfigValidationError,
    get_bundle_dir,
    get_default_config_dir,
    get_user_data_dir,
    load_config,
    save_config,
)
from core.random_seed_manager import RandomSeedManager, derive_trial_seed


def test_package_structure_imports() -> None:
    for pkg in ("core", "sensors", "navigation", "chatbot", "experiments", "storage", "ui", "tests"):
        assert importlib.import_module(pkg) is not None


def test_default_yaml_configs_exist_and_validate() -> None:
    cfg_dir = get_default_config_dir()
    for fname in CONFIG_FILES:
        assert (cfg_dir / fname).is_file(), f"Missing {fname}"

    cfg = load_config(cfg_dir)
    assert isinstance(cfg, AppConfig)
    assert cfg.application["short_name"] == "MultiSensorFusionSimulator"
    for cid in ("C1", "C2", "C3", "C4", "C5", "C6"):
        assert cid in cfg.configurations


def test_config_roundtrip_and_isolation(tmp_path: Path) -> None:
    original = load_config()
    clone = original.clone()
    clone.robot["radius_m"] = 0.30
    assert original.robot["radius_m"] != clone.robot["radius_m"]

    save_config(clone, tmp_path)
    reloaded = load_config(tmp_path)
    assert reloaded.robot["radius_m"] == pytest.approx(0.30)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d["robot"].__setitem__("radius_m", -0.1),
        lambda d: d["sensors"]["lidar"].__setitem__("min_range_m", 15.0),
        lambda d: d["sensors"]["depth_camera"].__setitem__("dropout_probability", 1.5),
        lambda d: d["fusion"]["occupancy_grid"].__setitem__("free_threshold", 0.9),
        lambda d: d["simulation"].__setitem__("dt_s", 0.0),
        lambda d: d["simulation"]["randomizer"].__setitem__("min_obstacles", 99),
        lambda d: d["experiments"].__setitem__("default_configurations", ["C99"]),
    ],
)
def test_invalid_configs_rejected(mutator) -> None:
    raw = load_config().to_dict()
    mutator(raw)
    with pytest.raises(ConfigValidationError):
        AppConfig.from_dict(raw)


def test_bundle_dir_handles_pyinstaller_meipass(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert get_bundle_dir() == tmp_path


def test_user_data_dir_creates_writable_subfolders(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    data_dir = get_user_data_dir("TestSimApp")
    assert data_dir == tmp_path / "TestSimApp"
    for sub in ("db", "exports", "presets", "environments", "logs"):
        assert (data_dir / sub).is_dir()


def test_random_seed_manager_reproducible_and_isolated() -> None:
    m1 = RandomSeedManager(master_seed=1234)
    m2 = RandomSeedManager(master_seed=1234)

    a1 = m1.get_rng("lidar").normal(size=10)
    a2 = m2.get_rng("lidar").normal(size=10)
    assert np.allclose(a1, a2)

    # Drawing from another stream does not disturb the lidar stream
    _ = m1.get_rng("environment").uniform(size=50)
    b1 = m1.get_rng("lidar").normal(size=5)
    b2 = m2.get_rng("lidar").normal(size=5)
    assert np.allclose(b1, b2)

    # Different streams produce distinct sequences
    c1 = m1.get_rng("imu").normal(size=10)
    assert not np.allclose(a1, c1)


def test_matched_trial_seed_derivation() -> None:
    assert derive_trial_seed(1000, 0) == 1000
    assert derive_trial_seed(1000, 5, seed_step=10) == 1050
    parent = RandomSeedManager(1000)
    t_a = parent.fork_for_trial(3)
    t_b = parent.fork_for_trial(3)
    assert np.allclose(t_a.get_rng("obstacles").random(8), t_b.get_rng("obstacles").random(8))


def test_main_check_setup_cli(tmp_path: Path) -> None:
    import main as app_main

    rc = app_main.main(["--check-setup", "--data-dir", str(tmp_path / "sim_data")])
    assert rc == 0
    assert (tmp_path / "sim_data" / "logs" / "simulator.log").is_file()

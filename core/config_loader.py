"""Configuration loading, validation, and runtime path resolution.

Ensures read-only bundled assets/defaults resolve correctly in both source
and PyInstaller-frozen modes, while writable user data (SQLite DB, exports,
custom presets, logs) always lives under the user's Windows AppData profile.
"""

from __future__ import annotations

import copy
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

CONFIG_FILES: tuple[str, ...] = (
    "application.yaml",
    "robot.yaml",
    "sensors.yaml",
    "fusion.yaml",
    "navigation.yaml",
    "simulation.yaml",
    "experiments.yaml",
)


class ConfigValidationError(ValueError):
    """Raised when a configuration file or parameter fails validation."""


def get_bundle_dir() -> Path:
    """Return the read-only application root (source dir or PyInstaller _MEIPASS)."""
    meipass = getattr(sys, "_MEIPASS", None)
    if getattr(sys, "frozen", False) and meipass:
        return Path(meipass)
    return Path(__file__).resolve().parent.parent


def get_default_config_dir() -> Path:
    """Return the bundled default YAML configuration directory."""
    return get_bundle_dir() / "config"


def get_user_data_dir(
    app_name: str = "MultiSensorFusionSimulator",
    override_dir: Path | None = None,
) -> Path:
    """Return a persistent, writable user-data directory outside PyInstaller temp.

    Resolution order:
    1. Explicit ``override_dir`` argument or ``MSFSIM_DATA_DIR`` env var.
    2. Standard user profile data directory (``%APPDATA%`` on Windows, XDG on POSIX).
    3. Windows ``%LOCALAPPDATA%`` fallback.
    4. Writable working-directory fallback (never inside PyInstaller ``_MEIPASS``).
    """
    candidates: list[Path] = []
    if override_dir is not None:
        candidates.append(Path(override_dir))
    elif os.environ.get("MSFSIM_DATA_DIR"):
        candidates.append(Path(os.environ["MSFSIM_DATA_DIR"]))
    else:
        if os.name == "nt":
            if os.environ.get("APPDATA"):
                candidates.append(Path(os.environ["APPDATA"]) / app_name)
            if os.environ.get("LOCALAPPDATA"):
                candidates.append(Path(os.environ["LOCALAPPDATA"]) / app_name)
            candidates.append(Path.home() / "AppData" / "Roaming" / app_name)
        else:
            base = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
            candidates.append(base / app_name)
        meipass = getattr(sys, "_MEIPASS", None)
        cwd_fallback = Path.cwd() / "user_data" / app_name
        if not meipass or not str(cwd_fallback.resolve()).startswith(str(Path(meipass).resolve())):
            candidates.append(cwd_fallback)

    last_err: OSError | None = None
    for root in candidates:
        try:
            for sub in ("db", "exports", "presets", "environments", "logs"):
                (root / sub).mkdir(parents=True, exist_ok=True)
            return root
        except OSError as exc:
            last_err = exc
    raise PermissionError(f"Could not create writable user data directory; last error: {last_err}")


def setup_logging(log_dir: Path, level_name: str = "INFO") -> Path:
    """Configure root logging to both stderr and a rotating-safe log file."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "simulator.log"
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stderr),
        ],
        force=True,
    )
    return log_path


def _require_number(
    mapping: dict[str, Any],
    key: str,
    path: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
) -> float:
    if key not in mapping:
        raise ConfigValidationError(f"Missing required parameter: {path}.{key}")
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ConfigValidationError(f"{path}.{key} must be numeric, got {type(val).__name__}")
    fval = float(val)
    if min_val is not None and (fval <= min_val if strict_min else fval < min_val):
        op = ">" if strict_min else ">="
        raise ConfigValidationError(f"{path}.{key} must be {op} {min_val}, got {fval}")
    if max_val is not None and fval > max_val:
        raise ConfigValidationError(f"{path}.{key} must be <= {max_val}, got {fval}")
    return fval


def _require_int(
    mapping: dict[str, Any],
    key: str,
    path: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if key not in mapping:
        raise ConfigValidationError(f"Missing required parameter: {path}.{key}")
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ConfigValidationError(f"{path}.{key} must be an integer, got {type(val).__name__}")
    if min_val is not None and val < min_val:
        raise ConfigValidationError(f"{path}.{key} must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ConfigValidationError(f"{path}.{key} must be <= {max_val}, got {val}")
    return val


def validate_config_dict(raw: dict[str, Any]) -> None:
    """Validate all configuration sections and cross-field invariants."""
    required_sections = (
        "application",
        "robot",
        "sensors",
        "configurations",
        "fusion",
        "navigation",
        "simulation",
        "experiments",
    )
    for sec in required_sections:
        if sec not in raw or not isinstance(raw[sec], dict):
            raise ConfigValidationError(f"Missing or invalid top-level section: '{sec}'")

    # Robot checks
    robot = raw["robot"]
    _require_number(robot, "radius_m", "robot", min_val=0.05, max_val=2.0)
    _require_number(robot, "wheel_radius_m", "robot", min_val=0.01, max_val=0.5)
    _require_number(robot, "wheel_separation_m", "robot", min_val=0.05, max_val=2.0)
    max_v = _require_number(robot, "max_linear_speed_mps", "robot", min_val=0.0, strict_min=True)
    min_v = _require_number(robot, "min_linear_speed_mps", "robot")
    if min_v > max_v:
        raise ConfigValidationError("robot.min_linear_speed_mps cannot exceed max_linear_speed_mps")
    _require_number(robot, "max_angular_speed_radps", "robot", min_val=0.0, strict_min=True)
    _require_number(robot, "max_linear_accel_mps2", "robot", min_val=0.0, strict_min=True)
    _require_number(robot, "max_angular_accel_radps2", "robot", min_val=0.0, strict_min=True)
    _require_number(robot, "odometry_linear_noise_std", "robot", min_val=0.0)
    _require_number(robot, "odometry_angular_noise_std", "robot", min_val=0.0)

    # Sensor checks
    sensors = raw["sensors"]
    for name in ("lidar", "depth_camera", "ultrasonic", "imu"):
        if name not in sensors or not isinstance(sensors[name], dict):
            raise ConfigValidationError(f"Missing sensor configuration: sensors.{name}")

    lidar = sensors["lidar"]
    l_min = _require_number(lidar, "min_range_m", "sensors.lidar", min_val=0.0)
    l_max = _require_number(lidar, "max_range_m", "sensors.lidar", min_val=0.0, strict_min=True)
    if l_min >= l_max:
        raise ConfigValidationError("sensors.lidar.min_range_m must be < max_range_m")
    _require_number(lidar, "fov_deg", "sensors.lidar", min_val=0.0, max_val=360.0, strict_min=True)
    _require_int(lidar, "ray_count", "sensors.lidar", min_val=8, max_val=1440)
    _require_number(lidar, "scan_frequency_hz", "sensors.lidar", min_val=0.1, max_val=100.0)
    _require_number(lidar, "range_noise_std_m", "sensors.lidar", min_val=0.0)
    _require_number(lidar, "dropout_probability", "sensors.lidar", min_val=0.0, max_val=1.0)
    _require_number(lidar, "invalid_reading_probability", "sensors.lidar", min_val=0.0, max_val=1.0)

    depth = sensors["depth_camera"]
    d_min = _require_number(depth, "min_range_m", "sensors.depth_camera", min_val=0.0)
    d_max = _require_number(depth, "max_range_m", "sensors.depth_camera", min_val=0.0, strict_min=True)
    if d_min >= d_max:
        raise ConfigValidationError("sensors.depth_camera.min_range_m must be < max_range_m")
    _require_number(depth, "fov_deg", "sensors.depth_camera", min_val=5.0, max_val=180.0)
    _require_int(depth, "ray_count", "sensors.depth_camera", min_val=3, max_val=360)
    _require_number(depth, "scan_frequency_hz", "sensors.depth_camera", min_val=0.1, max_val=120.0)
    _require_number(depth, "base_noise_std_m", "sensors.depth_camera", min_val=0.0)
    _require_number(depth, "quadratic_noise_coeff", "sensors.depth_camera", min_val=0.0)
    _require_number(depth, "dropout_probability", "sensors.depth_camera", min_val=0.0, max_val=1.0)

    us = sensors["ultrasonic"]
    u_min = _require_number(us, "min_range_m", "sensors.ultrasonic", min_val=0.0)
    u_max = _require_number(us, "max_range_m", "sensors.ultrasonic", min_val=0.0, strict_min=True)
    if u_min >= u_max:
        raise ConfigValidationError("sensors.ultrasonic.min_range_m must be < max_range_m")
    _require_number(us, "beam_cone_deg", "sensors.ultrasonic", min_val=1.0, max_val=90.0)
    _require_int(us, "rays_per_cone", "sensors.ultrasonic", min_val=1, max_val=31)
    _require_number(us, "dropout_probability", "sensors.ultrasonic", min_val=0.0, max_val=1.0)

    imu = sensors["imu"]
    _require_number(imu, "sampling_frequency_hz", "sensors.imu", min_val=1.0, max_val=1000.0)
    _require_number(imu, "accel_noise_std_mps2", "sensors.imu", min_val=0.0)
    _require_number(imu, "gyro_noise_std_radps", "sensors.imu", min_val=0.0)
    _require_number(imu, "dropout_probability", "sensors.imu", min_val=0.0, max_val=1.0)

    # Fusion & occupancy grid checks
    fusion = raw["fusion"]
    _require_number(fusion, "angular_sector_deg", "fusion", min_val=1.0, max_val=45.0)
    _require_number(fusion, "association_radius_m", "fusion", min_val=0.01)
    _require_number(fusion, "mahalanobis_gate_sigma", "fusion", min_val=0.5)
    _require_number(fusion, "min_confidence_threshold", "fusion", min_val=0.0, max_val=1.0)
    _require_number(fusion, "imu_complementary_alpha", "fusion", min_val=0.0, max_val=1.0)
    occ = fusion.get("occupancy_grid")
    if not isinstance(occ, dict):
        raise ConfigValidationError("Missing fusion.occupancy_grid section")
    _require_number(occ, "resolution_m", "fusion.occupancy_grid", min_val=0.02, max_val=1.0)
    lo_min = _require_number(occ, "log_odds_min", "fusion.occupancy_grid")
    lo_max = _require_number(occ, "log_odds_max", "fusion.occupancy_grid")
    if not (lo_min < 0.0 < lo_max):
        raise ConfigValidationError("fusion.occupancy_grid requires log_odds_min < 0 < log_odds_max")
    free_t = _require_number(occ, "free_threshold", "fusion.occupancy_grid", min_val=0.0, max_val=1.0)
    occ_t = _require_number(occ, "occupied_threshold", "fusion.occupancy_grid", min_val=0.0, max_val=1.0)
    if free_t >= occ_t:
        raise ConfigValidationError("fusion.occupancy_grid.free_threshold must be < occupied_threshold")

    # Navigation checks
    nav = raw["navigation"]
    _require_number(nav, "grid_resolution_m", "navigation", min_val=0.02, max_val=1.0)
    _require_number(nav, "safety_margin_m", "navigation", min_val=0.0)
    _require_number(nav, "goal_tolerance_m", "navigation", min_val=0.05)
    dwa = nav.get("dwa")
    if not isinstance(dwa, dict):
        raise ConfigValidationError("Missing navigation.dwa section")
    _require_number(dwa, "prediction_horizon_s", "navigation.dwa", min_val=0.1)
    _require_number(dwa, "sim_dt_s", "navigation.dwa", min_val=0.01)
    _require_int(dwa, "linear_samples", "navigation.dwa", min_val=2, max_val=50)
    _require_int(dwa, "angular_samples", "navigation.dwa", min_val=3, max_val=101)

    # Simulation checks
    sim = raw["simulation"]
    dt = _require_number(sim, "dt_s", "simulation", min_val=0.005, max_val=0.5)
    max_t = _require_number(sim, "max_sim_time_s", "simulation", min_val=1.0)
    if max_t <= dt:
        raise ConfigValidationError("simulation.max_sim_time_s must be > simulation.dt_s")
    w = _require_number(sim, "arena_width_m", "simulation", min_val=2.0, max_val=200.0)
    h = _require_number(sim, "arena_height_m", "simulation", min_val=2.0, max_val=200.0)
    _require_number(sim, "goal_x_m", "simulation", min_val=0.0, max_val=w)
    _require_number(sim, "goal_y_m", "simulation", min_val=0.0, max_val=h)
    rand = sim.get("randomizer")
    if not isinstance(rand, dict):
        raise ConfigValidationError("Missing simulation.randomizer section")
    min_obs = _require_int(rand, "min_obstacles", "simulation.randomizer", min_val=0)
    max_obs = _require_int(rand, "max_obstacles", "simulation.randomizer", min_val=0)
    if min_obs > max_obs:
        raise ConfigValidationError("simulation.randomizer.min_obstacles cannot exceed max_obstacles")
    _require_number(rand, "dynamic_ratio", "simulation.randomizer", min_val=0.0, max_val=1.0)

    # Experiment checks
    exp = raw["experiments"]
    _require_int(exp, "default_trials_per_config", "experiments", min_val=1, max_val=500)
    _require_int(exp, "max_concurrent_simulations", "experiments", min_val=1, max_val=32)
    configs = raw["configurations"]
    for cid in ("C1", "C2", "C3", "C4", "C5", "C6"):
        if cid not in configs:
            raise ConfigValidationError(f"Primary sensor configuration '{cid}' missing from sensors.yaml")
    for cid in exp.get("default_configurations", []):
        if cid not in configs:
            raise ConfigValidationError(f"Unknown default experiment configuration: '{cid}'")


@dataclass
class AppConfig:
    """Validated, structured container for all simulator configuration sections."""

    application: dict[str, Any]
    robot: dict[str, Any]
    sensors: dict[str, Any]
    configurations: dict[str, Any]
    fusion: dict[str, Any]
    navigation: dict[str, Any]
    simulation: dict[str, Any]
    experiments: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(
            {
                "application": self.application,
                "robot": self.robot,
                "sensors": self.sensors,
                "configurations": self.configurations,
                "fusion": self.fusion,
                "navigation": self.navigation,
                "simulation": self.simulation,
                "experiments": self.experiments,
            }
        )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> AppConfig:
        validate_config_dict(raw)
        data = copy.deepcopy(raw)
        return cls(
            application=data["application"],
            robot=data["robot"],
            sensors=data["sensors"],
            configurations=data["configurations"],
            fusion=data["fusion"],
            navigation=data["navigation"],
            simulation=data["simulation"],
            experiments=data["experiments"],
        )

    def clone(self) -> AppConfig:
        """Create a deep, isolated copy safe for independent simulation instances."""
        return AppConfig.from_dict(self.to_dict())


def load_config(config_dir: Path | None = None) -> AppConfig:
    """Load and validate all YAML configuration files from ``config_dir``."""
    directory = Path(config_dir) if config_dir is not None else get_default_config_dir()
    merged: dict[str, Any] = {}
    for filename in CONFIG_FILES:
        file_path = directory / filename
        if not file_path.is_file():
            raise ConfigValidationError(f"Required configuration file not found: {file_path}")
        with file_path.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
        if not isinstance(loaded, dict):
            raise ConfigValidationError(f"Configuration file must contain a YAML mapping: {file_path}")
        merged.update(loaded)
    return AppConfig.from_dict(merged)


def save_config(config: AppConfig, target_dir: Path) -> None:
    """Persist a validated ``AppConfig`` back into modular YAML files."""
    raw = config.to_dict()
    validate_config_dict(raw)
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    file_map: dict[str, dict[str, Any]] = {
        "application.yaml": {"application": raw["application"]},
        "robot.yaml": {"robot": raw["robot"]},
        "sensors.yaml": {"sensors": raw["sensors"], "configurations": raw["configurations"]},
        "fusion.yaml": {"fusion": raw["fusion"]},
        "navigation.yaml": {"navigation": raw["navigation"]},
        "simulation.yaml": {"simulation": raw["simulation"]},
        "experiments.yaml": {"experiments": raw["experiments"]},
    }
    for filename, payload in file_map.items():
        with (target_dir / filename).open("w", encoding="utf-8") as fh:
            yaml.safe_dump(payload, fh, sort_keys=False, allow_unicode=True)

"""Application entry point for Multi-Sensor Fusion-Based Autonomous Navigation Simulator."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from core.config_loader import (
    get_default_config_dir,
    get_user_data_dir,
    load_config,
    setup_logging,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="MultiSensorFusionSimulator",
        description="Multi-Sensor Fusion-Based Autonomous Navigation Simulator",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help="Optional path to custom YAML configuration directory.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional writable user-data directory (defaults to Windows %APPDATA%).",
    )
    parser.add_argument(
        "--check-setup",
        action="store_true",
        help="Validate configuration and runtime directories without launching the GUI.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config_dir or get_default_config_dir())
    app_cfg = config.application
    data_dir = get_user_data_dir(
        app_cfg.get("data_dir_name", "MultiSensorFusionSimulator"),
        override_dir=args.data_dir,
    )
    log_path = setup_logging(data_dir / "logs", app_cfg.get("log_level", "INFO"))
    logger = logging.getLogger("simulator.main")
    logger.info(
        "Initialized %s v%s | data_dir=%s | log=%s",
        app_cfg["name"],
        app_cfg["version"],
        data_dir,
        log_path,
    )

    if args.check_setup:
        print(f"{app_cfg['name']} v{app_cfg['version']} - setup OK")
        print(f"User data directory: {data_dir}")
        return 0

    try:
        from ui.main_window import launch_gui
    except ImportError:
        logger.warning("GUI module not yet implemented (Phase 4). Use --check-setup in Phase 1.")
        print("Desktop GUI will be launched here starting in Phase 4. Run with --check-setup to verify Phase 1.")
        return 0

    return launch_gui(config, data_dir)


if __name__ == "__main__":
    raise SystemExit(main())

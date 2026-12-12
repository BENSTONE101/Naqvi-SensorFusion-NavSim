"""Phase 4 tests: incremental simulation engine, collision stop, and headless PySide6 GUI."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from core.config_loader import load_config
from core.environment import Environment, create_preset_environment
from core.obstacles import Obstacle
from core.robot import Pose2D
from core.simulation_engine import SimStatus, SimulationEngine


def test_simulation_engine_incremental_motion_to_goal() -> None:
    cfg = load_config()
    env = create_preset_environment("empty_arena", width_m=10.0, height_m=8.0, seed=11)
    env.start_pose = Pose2D(1.0, 1.0, 0.0)
    env.goal_xy = (4.0, 1.0)
    engine = SimulationEngine(cfg, environment=env, config_id="C6", seed=11)
    engine.start()

    xs: list[float] = [engine.robot.true_pose.x]
    for _ in range(300):
        snap = engine.step()
        xs.append(snap.true_pose.x)
        if snap.status != SimStatus.RUNNING:
            break

    assert engine.status == SimStatus.COMPLETED
    assert engine.step_count > 30  # genuine incremental stepping, not teleportation
    assert xs[-1] > xs[len(xs) // 2] > xs[0]


def test_simulation_engine_halts_on_obstacle_collision() -> None:
    cfg = load_config()
    env = Environment(width_m=10.0, height_m=8.0, start_pose=Pose2D(1.0, 4.0, 0.0), goal_xy=(8.0, 4.0))
    env.add_obstacle(Obstacle("OBS-BLOCK", "circle", 3.0, 4.0, radius_m=0.6))
    engine = SimulationEngine(cfg, environment=env, config_id="C1", seed=5)
    engine.start()

    for _ in range(200):
        snap = engine.step()
        if snap.status != SimStatus.RUNNING:
            break

    assert engine.status == SimStatus.COLLISION
    assert engine.collision_source == "OBS-BLOCK"
    assert engine.robot.true_pose.x < 3.0  # never passed through obstacle center
    assert engine.robot.v == pytest.approx(0.0)


def test_simulation_engine_pause_resume_reset_and_estop() -> None:
    cfg = load_config()
    env = create_preset_environment("empty_arena", seed=7)
    engine = SimulationEngine(cfg, environment=env, seed=7)
    engine.start()
    s1 = engine.step()
    engine.pause()
    s2 = engine.step()
    assert s2.step_count == s1.step_count  # paused does not advance

    engine.resume()
    s3 = engine.step()
    assert s3.step_count == s1.step_count + 1

    engine.emergency_stop()
    assert engine.status == SimStatus.EMERGENCY_STOP
    assert engine.robot.v == pytest.approx(0.0)

    engine.reset()
    assert engine.status == SimStatus.IDLE
    assert engine.step_count == 0
    assert engine.sim_time_s == pytest.approx(0.0)


def test_pyside6_main_window_offscreen_smoke(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from ui.main_window import NAV_SECTIONS, MainWindow

    app = QApplication.instance() or QApplication([])
    cfg = load_config()
    win = MainWindow(cfg, tmp_path)
    win.show()

    # Verify all main navigation tabs switch cleanly
    for section in NAV_SECTIONS:
        win.navigate_to(section)
    win.navigate_to("3D Simulator")

    # Test Environment Editor add + randomize
    before_count = len(win.engine.environment.obstacles)
    win.editor_view._add_obstacle("circle")
    assert len(win.engine.environment.obstacles) == before_count + 1
    win.editor_view._on_randomize()
    assert len(win.engine.environment.obstacles) >= 1

    # Test starting via Quick Goal Point A + chatbot + 3D camera modes + disabling LiDAR
    win.simulation_view.destination_selected.emit("A")
    for _ in range(5):
        win._on_tick()
    app.processEvents()
    assert win.engine.step_count >= 1
    assert win.simulation_view.lbl_elapsed.text() != "0.00 s"

    for cam in ("follow", "topdown", "orbit", "free"):
        win.simulation_view.set_camera_mode(cam)
    win.simulation_view.chk_lidar.setChecked(False)
    assert not win.engine.lidar.enabled
    win.simulation_view.chatbot_panel.send_command("Show battery")
    app.processEvents()

    win._timer.stop()
    win.close()

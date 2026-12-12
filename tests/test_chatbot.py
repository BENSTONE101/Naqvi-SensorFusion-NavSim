"""Tests for offline rule-based Chatbot parser, confirmation flow, and evaluation suite."""

from __future__ import annotations

from chatbot.chatbot_engine import ChatbotEngine
from chatbot.command_executor import CommandExecutor
from core.config_loader import load_config
from core.simulation_engine import SimStatus, SimulationEngine


def test_chatbot_navigation_sensor_toggles_and_confirmations() -> None:
    cfg = load_config()
    engine = SimulationEngine(cfg, config_id="C6_US", seed=42)
    bot = ChatbotEngine(CommandExecutor(engine))

    # Navigation to named destination Point A
    r1 = bot.handle_message("Go to Point A")
    assert r1.ok and r1.action == "goto_target"
    assert engine.destination_name == "A"
    assert engine.status == SimStatus.RUNNING

    # Disable LiDAR via chatbot
    r2 = bot.handle_message("Disable LiDAR")
    assert r2.ok and not engine.lidar.enabled

    # Re-enable all sensors
    r3 = bot.handle_message("Use all sensors")
    assert r3.ok and engine.lidar.enabled and engine.ultrasonic.enabled and engine.depth_camera.enabled

    # Destructive action requires confirmation
    r4 = bot.handle_message("Reset")
    assert r4.action == "confirm:reset_sim"
    r5 = bot.handle_message("yes")
    assert r5.ok and r5.action == "reset_sim"
    assert engine.status == SimStatus.IDLE

    # Ambiguous & unsupported
    assert bot.handle_message("go").action == "ambiguous"
    assert not bot.handle_message("Launch rocket to Jupiter").ok


def test_chatbot_18_command_evaluation_suite_passes() -> None:
    cfg = load_config()
    engine = SimulationEngine(cfg, config_id="C6_US", seed=42)
    bot = ChatbotEngine(CommandExecutor(engine))
    results = bot.run_evaluation_suite()
    assert len(results) == 18
    categories = {r.category for r in results}
    assert {"Navigation", "Sensor Control", "Status Query", "Confirmation", "Ambiguous", "Unsupported"} <= categories
    assert all(r.passed for r in results), [r for r in results if not r.passed]

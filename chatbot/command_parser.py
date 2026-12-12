"""Deterministic rule-based command parser for the offline Robot Assistant chatbot."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ParsedIntent:
    action: str
    params: dict[str, Any] = field(default_factory=dict)
    requires_confirmation: bool = False
    ambiguous: bool = False
    ambiguity_prompt: str = ""


class CommandParser:
    """Parses natural-language simulator commands into validated structured intents."""

    def parse(self, raw_text: str) -> ParsedIntent:
        text = raw_text.strip()
        low = text.lower()
        if not low:
            return ParsedIntent("empty")

        # Confirmation replies
        if low in ("yes", "confirm", "y", "proceed", "ok"):
            return ParsedIntent("confirm_pending")
        if low in ("no", "cancel", "abort", "n"):
            return ParsedIntent("cancel_pending")

        # Help & Explanations
        if low in ("help", "commands", "what can you do", "what can you do?"):
            return ParsedIntent("help")
        if "explain" in low and ("fusion" in low or "sensor fusion" in low):
            return ParsedIntent("explain_fusion")
        if "explain" in low and ("a*" in low or "a star" in low or "path planning" in low):
            return ParsedIntent("explain_astar")
        if "why" in low and ("stop" in low or "halt" in low or "collide" in low):
            return ParsedIntent("explain_stop")

        # Named destination navigation (Go to Point A/B/C/D, Return to Base)
        m_pt = re.search(r"\b(?:go\s+to|navigate\s+to|move\s+to|head\s+to|visit)?\s*point\s*([a-d])\b", low)
        if m_pt:
            return ParsedIntent("goto_target", {"target": m_pt.group(1).upper()})
        m_short_pt = re.match(r"^(?:go\s+to|navigate\s+to|move\s+to)\s+([a-d])$", low)
        if m_short_pt:
            return ParsedIntent("goto_target", {"target": m_short_pt.group(1).upper()})
        if re.search(r"\b(?:return\s+to\s+base|go\s+to\s+base|go\s+home|back\s+to\s+base|base)\b", low):
            return ParsedIntent("goto_target", {"target": "Base"})

        # Explicit goal coordinates: "set goal to x=4, y=3" or "go to x=4 y=3"
        m_xy = re.search(r"x\s*=\s*(-?\d+(?:\.\d+)?)\s*,?\s*y\s*=\s*(-?\d+(?:\.\d+)?)", low)
        if m_xy and ("goal" in low or "destination" in low or "go to" in low):
            return ParsedIntent(
                "set_goal_xy",
                {"x": float(m_xy.group(1)), "y": float(m_xy.group(2))},
            )
        if m_xy and "start" in low:
            return ParsedIntent(
                "set_start_xy",
                {"x": float(m_xy.group(1)), "y": float(m_xy.group(2))},
            )

        # Simulation playback controls
        m_speed = re.search(r"speed\s*(?:to\s*)?(\d+(?:\.\d+)?)\s*x?", low)
        if m_speed and ("sim" in low or "speed" in low) and "obstacle" not in low:
            return ParsedIntent("set_sim_speed", {"speed": float(m_speed.group(1))})
        if re.search(r"\b(?:emergency\s*stop|e-stop|estop)\b", low):
            return ParsedIntent("emergency_stop")
        if re.search(r"\b(?:start|run)\s+(?:the\s+)?sim", low) or low == "start":
            return ParsedIntent("start_sim")
        if re.search(r"\bpause\b", low):
            return ParsedIntent("pause_sim")
        if re.search(r"\bresume\b", low):
            return ParsedIntent("resume_sim")
        if re.search(r"\bstop\b", low) and "obstacle" not in low:
            return ParsedIntent("stop_sim")
        if re.search(r"\breset\b", low):
            return ParsedIntent("reset_sim", requires_confirmation=True)

        # Sensor fusion mode presets & individual sensor toggles
        if re.search(r"\b(?:all\s+sensors|enable\s+all\s+sensors|full\s+fusion)\b", low):
            return ParsedIntent("set_fusion_mode", {"mode": "All"})
        if re.search(r"\b(?:lidar\s*\+\s*ultrasonic|lidar\s+and\s+ultrasonic|l\+u)\b", low):
            return ParsedIntent("set_fusion_mode", {"mode": "L+U"})
        if re.search(r"\b(?:lidar\s*\+\s*depth|lidar\s+and\s+depth|l\+d)\b", low):
            return ParsedIntent("set_fusion_mode", {"mode": "L+D"})
        if re.search(r"\blidar\s+only\b", low):
            return ParsedIntent("set_fusion_mode", {"mode": "LiDAR"})
        if re.search(r"\bultrasonic\s+only\b", low):
            return ParsedIntent("set_fusion_mode", {"mode": "Ultrasonic"})
        if re.search(r"\bdepth\s+(?:camera\s+)?only\b", low):
            return ParsedIntent("set_fusion_mode", {"mode": "Depth"})

        # Individual sensor enable/disable
        m_toggle = re.search(
            r"\b(enable|disable|turn\s+on|turn\s+off)\s+(lidar|depth(?:\s+camera)?|ultrasonic|imu|all\s+sensors)\b",
            low,
        )
        if m_toggle:
            verb = m_toggle.group(1)
            enabled = verb in ("enable", "turn on")
            raw_sensor = m_toggle.group(2)
            if "all" in raw_sensor:
                return ParsedIntent("toggle_all_sensors", {"enabled": enabled})
            sensor_map = {
                "lidar": "lidar",
                "depth": "depth_camera",
                "depth camera": "depth_camera",
                "ultrasonic": "ultrasonic",
                "imu": "imu",
            }
            return ParsedIntent("toggle_sensor", {"sensor": sensor_map[raw_sensor], "enabled": enabled})

        # Obstacle commands
        if "randomize" in low and ("environment" in low or "obstacle" in low or "arena" in low):
            return ParsedIntent("randomize_env", requires_confirmation=True)
        m_add_n = re.search(r"add\s+(\d+)\s+random\s+obstacles?", low)
        if m_add_n:
            return ParsedIntent("add_random_obstacles", {"count": int(m_add_n.group(1))})
        if "add" in low and "obstacle" in low:
            shape = "rectangle" if "rect" in low else ("polygon" if "poly" in low else "circle")
            return ParsedIntent("add_obstacle", {"shape": shape})
        if "enable" in low and "dynamic" in low:
            return ParsedIntent("set_dynamic_obstacles", {"enabled": True})
        if ("disable" in low and "dynamic" in low) or ("all" in low and "static" in low):
            return ParsedIntent("set_dynamic_obstacles", {"enabled": False})
        if "obstacle" in low and ("count" in low or "how many" in low):
            return ParsedIntent("query_obstacles")

        # Experiments & Export
        if "export" in low and ("image" in low or "map" in low or "diagram" in low or "png" in low):
            return ParsedIntent("export_map_image")
        if "export" in low and "excel" in low:
            return ParsedIntent("export_excel")
        if "run" in low and ("experiment" in low or "trial" in low or "all six" in low or "all 6" in low):
            m_tr = re.search(r"(\d+)\s+trials?", low)
            trials = int(m_tr.group(1)) if m_tr else 5
            return ParsedIntent("run_batch_experiment", {"trials": trials})
        if "compare" in low:
            return ParsedIntent("compare_configs")

        # Status & Sensor Queries
        if "battery" in low:
            return ParsedIntent("query_battery")
        if "position" in low or "where" in low or "pose" in low or "coordinates" in low:
            return ParsedIntent("query_position")
        if "speed" in low or "velocity" in low:
            return ParsedIntent("query_speed")
        if "confidence" in low:
            return ParsedIntent("query_confidence")
        if "replan" in low:
            return ParsedIntent("query_replans")
        if "path" in low or "route" in low:
            return ParsedIntent("query_path")
        if "sensor" in low or "lidar" in low or "ultrasonic" in low or "depth" in low:
            if "noise" in low:
                m_noise = re.search(r"(\d+(?:\.\d+)?)", low)
                if m_noise and "lidar" in low:
                    return ParsedIntent("set_lidar_noise", {"noise": float(m_noise.group(1))})
            return ParsedIntent("query_sensors")
        if "status" in low or "state" in low or "report" in low:
            return ParsedIntent("query_status")

        # Detect ambiguous short verbs like "go", "disable", "change"
        if low in ("go", "move", "navigate", "enable", "disable", "export", "run"):
            return ParsedIntent(
                "ambiguous",
                ambiguous=True,
                ambiguity_prompt=(
                    f"Your command '{raw_text}' is ambiguous. Please specify a target or parameter "
                    "(for example: 'Go to Point A', 'Disable LiDAR', 'Export results to Excel', or 'Show status')."
                ),
            )

        return ParsedIntent("unsupported", {"raw": raw_text})

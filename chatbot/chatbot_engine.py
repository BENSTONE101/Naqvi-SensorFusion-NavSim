"""Offline conversational ChatbotEngine with confirmation flow and automated evaluation suite."""

from __future__ import annotations

import time
from dataclasses import dataclass

from chatbot.command_executor import CommandExecutor, CommandResult
from chatbot.command_parser import CommandParser, ParsedIntent


@dataclass(frozen=True)
class ChatbotTestRecord:
    command: str
    expected_action: str
    actual_action: str
    passed: bool
    latency_ms: float
    response: str
    category: str = "General"


class ChatbotEngine:
    """Manages conversational state, destructive-command confirmations, and test evaluation."""

    def __init__(self, executor: CommandExecutor) -> None:
        self.parser = CommandParser()
        self.executor = executor
        self._pending_intent: ParsedIntent | None = None
        self.history: list[tuple[str, str]] = []
        self.last_test_results: list[ChatbotTestRecord] = []

    def handle_message(self, user_text: str) -> CommandResult:
        intent = self.parser.parse(user_text)

        if intent.action == "empty":
            return CommandResult(False, "empty", "Please enter a command or question (try 'Go to Point A' or 'help').")

        if intent.action == "confirm_pending":
            if self._pending_intent is None:
                res = CommandResult(False, "confirm_pending", "There is no pending action awaiting confirmation.")
            else:
                pending = self._pending_intent
                self._pending_intent = None
                res = self.executor.execute(pending.action, pending.params)
            self.history.append((user_text, res.message))
            return res

        if intent.action == "cancel_pending":
            if self._pending_intent is not None:
                cancelled = self._pending_intent.action
                self._pending_intent = None
                res = CommandResult(True, "cancel_pending", f"Cancelled pending action '{cancelled}'.")
            else:
                res = CommandResult(True, "cancel_pending", "No pending action to cancel.")
            self.history.append((user_text, res.message))
            return res

        if intent.ambiguous:
            res = CommandResult(False, "ambiguous", intent.ambiguity_prompt)
            self.history.append((user_text, res.message))
            return res

        if intent.action == "unsupported":
            res = CommandResult(
                False,
                "unsupported",
                f"I do not support '{user_text}'. Type 'help' to view supported navigation, sensor, and experiment commands.",
            )
            self.history.append((user_text, res.message))
            return res

        if intent.requires_confirmation:
            self._pending_intent = intent
            res = CommandResult(
                True,
                f"confirm:{intent.action}",
                f"Confirm destructive action '{intent.action}'? Reply 'yes' to proceed or 'cancel' to abort.",
            )
            self.history.append((user_text, res.message))
            return res

        res = self.executor.execute(intent.action, intent.params)
        self.history.append((user_text, res.message))
        return res

    def run_evaluation_suite(self) -> list[ChatbotTestRecord]:
        """Execute 18 categorized supported, confirmation, ambiguous, and unsupported tests."""
        cases: list[tuple[str, str, str]] = [
            ("Navigation", "Go to Point A", "goto_target"),
            ("Navigation", "Go to Point D", "goto_target"),
            ("Navigation", "Return to base", "goto_target"),
            ("Navigation", "Stop", "stop_sim"),
            ("Status Query", "Show battery", "query_battery"),
            ("Status Query", "Show robot position", "query_position"),
            ("Status Query", "Show active sensors", "query_sensors"),
            ("Status Query", "Show replanning count", "query_replans"),
            ("Sensor Control", "Disable LiDAR", "toggle_sensor"),
            ("Sensor Control", "Enable LiDAR", "toggle_sensor"),
            ("Sensor Control", "Use all sensors", "set_fusion_mode"),
            ("Explanation", "Explain sensor fusion", "explain_fusion"),
            ("Explanation", "Explain A*", "explain_astar"),
            ("Confirmation", "Reset", "confirm:reset_sim"),
            ("Confirmation", "cancel", "cancel_pending"),
            ("Ambiguous", "go", "ambiguous"),
            ("Ambiguous", "disable", "ambiguous"),
            ("Unsupported", "Fly to Mars and brew coffee", "unsupported"),
        ]
        results: list[ChatbotTestRecord] = []
        for category, cmd, expected in cases:
            t0 = time.perf_counter()
            res = self.handle_message(cmd)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            passed = res.action == expected
            results.append(
                ChatbotTestRecord(
                    command=cmd,
                    expected_action=expected,
                    actual_action=res.action,
                    passed=passed,
                    latency_ms=round(dt_ms, 3),
                    response=res.message,
                    category=category,
                )
            )
        self.last_test_results = results
        return results

"""Tests for 10-sheet Excel workbook, CSV, PDF, and JSON experiment exports."""

from __future__ import annotations

import json
from pathlib import Path

from openpyxl import load_workbook

from chatbot.chatbot_engine import ChatbotEngine
from chatbot.command_executor import CommandExecutor
from core.config_loader import load_config
from core.simulation_engine import SimulationEngine
from experiments.trial_runner import ExperimentSpec, run_batch_experiment
from storage.excel_export import export_experiment_to_excel
from core.environment import create_preset_environment
from storage.exporters import (
    export_environment_map_image,
    export_experiment_to_csv,
    export_experiment_to_json,
    export_experiment_to_pdf,
    export_paper_ready_report,
)


def test_excel_10_sheets_csv_pdf_and_json_exports(tmp_path: Path) -> None:
    cfg = load_config()
    spec = ExperimentSpec(
        name="Export Verification",
        configurations=["LiDAR", "All"],
        trials_per_config=1,
        environment_preset="empty_arena",
        destination_target="A",
        base_seed=77,
        max_sim_time_s=18.0,
        enable_dynamic_obstacles=False,
    )
    res = run_batch_experiment(cfg, spec)

    bot = ChatbotEngine(CommandExecutor(SimulationEngine(cfg, config_id="C6_US")))
    cb_tests = bot.run_evaluation_suite()

    # 1. Excel 10-sheet export
    xlsx_path = export_experiment_to_excel(res, tmp_path / "study.xlsx", chatbot_tests=cb_tests)
    assert xlsx_path.is_file()
    wb = load_workbook(str(xlsx_path))
    expected_sheets = [
        "Experiment Overview",
        "Individual Trial Results",
        "Configuration Summary",
        "Successful Trials",
        "Failed Trials",
        "Sensor Data",
        "Environment Details",
        "Chatbot Evaluation",
        "Configuration Parameters",
        "Charts",
    ]
    assert wb.sheetnames == expected_sheets
    assert wb["Individual Trial Results"].max_row == 3  # header + 2 trials
    assert wb["Chatbot Evaluation"].max_row == 19  # header + 18 commands
    assert len(wb["Charts"]._charts) == 2

    # 2. CSV export
    csv_files = export_experiment_to_csv(res, tmp_path / "csv_out")
    assert len(csv_files) >= 2
    assert all(p.is_file() for p in csv_files)

    # 3. JSON export
    json_path = export_experiment_to_json(res, tmp_path / "study.json")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(data["trials"]) == 2 and len(data["summary"]) == 2

    # 4. PDF report export (with Page 3 chatbot evaluation table)
    pdf_path = export_experiment_to_pdf(res, tmp_path / "study.pdf", chatbot_tests=cb_tests)
    assert pdf_path.is_file() and pdf_path.stat().st_size > 5000

    # 5. Paper-ready Markdown + LaTeX Table II report
    md_path = export_paper_ready_report(res, tmp_path / "paper_report.md", chatbot_tests=cb_tests)
    md_text = md_path.read_text(encoding="utf-8")
    assert "\\begin{table*}" in md_text
    assert "2D planar raycast approximation" in md_text
    assert "Conversational Chatbot Evaluation (18/18 Passed)" in md_text

    # 6. Annotated Arena Map + Obstacle Details Image export (PNG + SVG)
    env = create_preset_environment("warehouse_paper", seed=42)
    png_path = export_environment_map_image(env, tmp_path / "arena_map.png")
    svg_path = export_environment_map_image(env, tmp_path / "arena_map.svg")
    assert png_path.is_file() and png_path.stat().st_size > 15000
    assert svg_path.is_file() and svg_path.stat().st_size > 5000

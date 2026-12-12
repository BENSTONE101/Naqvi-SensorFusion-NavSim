"""Professional 10-sheet openpyxl Excel workbook exporter for research experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from chatbot.chatbot_engine import ChatbotTestRecord
from experiments.metrics import compute_config_summaries
from experiments.trial_runner import ExperimentResult

HEADER_FILL = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
HEADER_FONT = Font(name="Segoe UI", size=10, bold=True, color="F8FAFC")
BODY_FONT = Font(name="Segoe UI", size=10, color="0F172A")
SUCCESS_FILL = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
FAIL_FILL = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
WARN_FILL = PatternFill(start_color="FFEDD5", end_color="FFEDD5", fill_type="solid")


def _style_table_sheet(ws, headers: list[str], rows: list[list[Any]]) -> None:
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for r in rows:
        ws.append(r)

    ws.freeze_panes = "A2"
    if headers:
        last_col = get_column_letter(len(headers))
        last_row = max(1, len(rows) + 1)
        ws.auto_filter.ref = f"A1:{last_col}{last_row}"

    # Auto-fit column widths sensibly
    for col_idx, header in enumerate(headers, start=1):
        max_len = len(str(header))
        for row_idx in range(2, min(len(rows) + 2, 200)):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is not None:
                max_len = max(max_len, len(str(val)))
        ws.column_dimensions[get_column_letter(col_idx)].width = min(42, max(12, max_len + 3))


def _flatten_dict(d: dict[str, Any], prefix: str = "") -> list[list[Any]]:
    rows: list[list[Any]] = []
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            rows.extend(_flatten_dict(v, key))
        else:
            rows.append([key, str(v)])
    return rows


def export_experiment_to_excel(
    result: ExperimentResult,
    output_path: Path,
    *,
    chatbot_tests: list[ChatbotTestRecord] | None = None,
    filter_mode: str = "all",  # "all", "success", "failed"
) -> Path:
    """Create a formatted 10-sheet Excel research workbook (.xlsx)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    wb = Workbook()
    spec = result.spec
    all_trials = result.trials
    if filter_mode == "success":
        active_trials = [t for t in all_trials if t.success]
    elif filter_mode == "failed":
        active_trials = [t for t in all_trials if not t.success]
    else:
        active_trials = list(all_trials)

    summaries = compute_config_summaries(all_trials, order=spec.configurations)

    # SHEET 1 — Experiment Overview
    ws1 = wb.active
    ws1.title = "Experiment Overview"
    overview_rows = [
        ["Experiment Name", spec.name],
        ["Experiment ID", spec.experiment_id],
        ["Timestamp (UTC)", spec.created_at],
        ["Description", spec.description],
        ["Configurations", ", ".join(spec.configurations)],
        ["Trials per Configuration", spec.trials_per_config],
        ["Total Completed Trials", len(all_trials)],
        ["Export Filter", filter_mode.upper()],
        ["Environment Preset", spec.environment_preset],
        ["Destination Target", spec.destination_target],
        ["Dynamic Obstacles Enabled", str(spec.enable_dynamic_obstacles)],
        ["Random Seed Policy", f"Matched seeds across configs: base={spec.base_seed}, step={spec.seed_step}"],
        ["Max Trial Time (s)", spec.max_sim_time_s],
        ["Simulation Note", "All values are verified simulation outcomes (not physical hardware measurements)."],
    ]
    _style_table_sheet(ws1, ["Property", "Value"], overview_rows)

    # Helper for trial tables
    sample_headers = list(all_trials[0].to_row_dict().keys()) if all_trials else ["Result"]

    def _trial_rows(items) -> list[list[Any]]:
        return [list(t.to_row_dict().values()) for t in items]

    # SHEET 2 — Individual Trial Results
    ws2 = wb.create_sheet("Individual Trial Results")
    _style_table_sheet(ws2, sample_headers, _trial_rows(active_trials))
    if active_trials and "Result" in sample_headers:
        res_col = get_column_letter(sample_headers.index("Result") + 1)
        rng = f"{res_col}2:{res_col}{len(active_trials) + 1}"
        ws2.conditional_formatting.add(rng, CellIsRule(operator="equal", formula=['"SUCCESS"'], fill=SUCCESS_FILL))
        ws2.conditional_formatting.add(rng, CellIsRule(operator="equal", formula=['"FAILURE"'], fill=FAIL_FILL))
    if active_trials and "Collision" in sample_headers:
        col_col = get_column_letter(sample_headers.index("Collision") + 1)
        ws2.conditional_formatting.add(
            f"{col_col}2:{col_col}{len(active_trials) + 1}",
            CellIsRule(operator="equal", formula=['"Yes"'], fill=WARN_FILL),
        )

    # SHEET 3 — Configuration Summary
    ws3 = wb.create_sheet("Configuration Summary")
    sum_headers = list(summaries[0].to_row_dict().keys()) if summaries else ["Configuration"]
    sum_rows = [list(s.to_row_dict().values()) for s in summaries]
    _style_table_sheet(ws3, sum_headers, sum_rows)
    if summaries:
        for col_name in ("Success Rate", "Collision Rate", "Sensor Availability"):
            if col_name in sum_headers:
                c_idx = sum_headers.index(col_name) + 1
                for r_idx in range(2, len(summaries) + 2):
                    ws3.cell(row=r_idx, column=c_idx).number_format = "0.0%"

    # SHEET 4 — Successful Trials
    ws4 = wb.create_sheet("Successful Trials")
    succ_trials = [t for t in all_trials if t.success]
    _style_table_sheet(ws4, sample_headers, _trial_rows(succ_trials))

    # SHEET 5 — Failed Trials
    ws5 = wb.create_sheet("Failed Trials")
    fail_trials = [t for t in all_trials if not t.success]
    _style_table_sheet(ws5, sample_headers, _trial_rows(fail_trials))

    # SHEET 6 — Sensor Data
    ws6 = wb.create_sheet("Sensor Data")
    if result.sensor_sample_rows:
        s_headers = list(result.sensor_sample_rows[0].keys())
        s_rows = [[row.get(h) for h in s_headers] for row in result.sensor_sample_rows]
    else:
        s_headers = ["Info"]
        s_rows = [["No sampled sensor rows recorded."]]
    _style_table_sheet(ws6, s_headers, s_rows)

    # SHEET 7 — Environment Details
    ws7 = wb.create_sheet("Environment Details")
    env_obs = result.environment_snapshot.get("obstacles", [])
    env_headers = [
        "Obstacle ID",
        "Shape",
        "X (m)",
        "Y (m)",
        "Angle (rad)",
        "Radius (m)",
        "Width (m)",
        "Height (m)",
        "Movement Mode",
        "Dynamic Enabled",
        "Speed (m/s)",
        "Seed",
    ]
    env_rows = [
        [
            o.get("obstacle_id"),
            o.get("shape"),
            o.get("x"),
            o.get("y"),
            o.get("angle_rad"),
            o.get("radius_m"),
            o.get("width_m"),
            o.get("height_m"),
            o.get("movement_mode"),
            o.get("dynamic_enabled"),
            o.get("speed_mps"),
            o.get("movement_seed"),
        ]
        for o in env_obs
    ]
    _style_table_sheet(ws7, env_headers, env_rows)

    # SHEET 8 — Chatbot Evaluation
    ws8 = wb.create_sheet("Chatbot Evaluation")
    cb_headers = ["Category", "Test Command", "Expected Action", "Actual Action", "Status", "Latency (ms)", "Actual Response"]
    cb_rows = [
        [
            c.category,
            c.command,
            c.expected_action,
            c.actual_action,
            "PASS" if c.passed else "FAIL",
            c.latency_ms,
            c.response,
        ]
        for c in (chatbot_tests or [])
    ]
    _style_table_sheet(ws8, cb_headers, cb_rows)

    # SHEET 9 — Configuration Parameters
    ws9 = wb.create_sheet("Configuration Parameters")
    _style_table_sheet(ws9, ["Parameter Path", "Value"], _flatten_dict(result.config_snapshot))

    # SHEET 10 — Charts
    ws10 = wb.create_sheet("Charts")
    ws10["A1"] = f"Experimental Comparison Charts — {spec.name} ({spec.experiment_id})"
    ws10["A1"].font = Font(name="Segoe UI", size=13, bold=True)

    if summaries and len(summaries) >= 1:
        n_cfg = len(summaries)
        cats = Reference(ws3, min_col=1, min_row=2, max_row=n_cfg + 1)

        # Chart 1: Success Rate & Collision Rate
        if "Success Rate" in sum_headers and "Collision Rate" in sum_headers:
            c1 = BarChart()
            c1.type = "col"
            c1.grouping = "clustered"
            c1.title = f"Success Rate vs Collision Rate (N={spec.trials_per_config}/config)"
            c1.y_axis.title = "Rate"
            c1.x_axis.title = "Sensor Configuration"
            col_s = sum_headers.index("Success Rate") + 1
            col_c = sum_headers.index("Collision Rate") + 1
            c1.add_data(Reference(ws3, min_col=col_s, min_row=1, max_row=n_cfg + 1), titles_from_data=True)
            c1.add_data(Reference(ws3, min_col=col_c, min_row=1, max_row=n_cfg + 1), titles_from_data=True)
            c1.set_categories(cats)
            c1.width = 16
            c1.height = 10
            ws10.add_chart(c1, "A3")

        # Chart 2: Mean Travel Time (s) & Mean Path Length (m)
        if "Mean Travel Time (s)" in sum_headers and "Mean Path Length (m)" in sum_headers:
            c2 = BarChart()
            c2.type = "col"
            c2.grouping = "clustered"
            c2.title = "Mean Travel Time (s) & Path Length (m)"
            c2.x_axis.title = "Sensor Configuration"
            col_t = sum_headers.index("Mean Travel Time (s)") + 1
            col_p = sum_headers.index("Mean Path Length (m)") + 1
            c2.add_data(Reference(ws3, min_col=col_t, min_row=1, max_row=n_cfg + 1), titles_from_data=True)
            c2.add_data(Reference(ws3, min_col=col_p, min_row=1, max_row=n_cfg + 1), titles_from_data=True)
            c2.set_categories(cats)
            c2.width = 16
            c2.height = 10
            ws10.add_chart(c2, "A22")

    wb.save(str(output_path))
    return output_path

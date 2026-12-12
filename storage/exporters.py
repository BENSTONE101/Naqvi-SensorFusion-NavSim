"""CSV, multi-page PDF report, and reproducible JSON exporters."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from chatbot.chatbot_engine import ChatbotTestRecord
from core.environment import Environment
from experiments.metrics import compute_config_summaries
from experiments.trial_runner import ExperimentResult


def export_experiment_to_csv(result: ExperimentResult, output_dir: Path) -> list[Path]:
    """Export trials, configuration summaries, and sensor readings to CSV files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = result.spec.experiment_id
    written: list[Path] = []

    # 1. Individual trials
    trials_path = output_dir / f"{prefix}_trials.csv"
    if result.trials:
        headers = list(result.trials[0].to_row_dict().keys())
        with trials_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=headers)
            w.writeheader()
            for t in result.trials:
                w.writerow(t.to_row_dict())
        written.append(trials_path)

    # 2. Configuration summary
    summary_path = output_dir / f"{prefix}_summary.csv"
    summaries = compute_config_summaries(result.trials, order=result.spec.configurations)
    if summaries:
        headers = list(summaries[0].to_row_dict().keys())
        with summary_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=headers)
            w.writeheader()
            for s in summaries:
                w.writerow(s.to_row_dict())
        written.append(summary_path)

    # 3. Sensor samples
    if result.sensor_sample_rows:
        sensor_path = output_dir / f"{prefix}_sensors.csv"
        headers = list(result.sensor_sample_rows[0].keys())
        with sensor_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=headers)
            w.writeheader()
            w.writerows(result.sensor_sample_rows)
        written.append(sensor_path)

    return written


def export_experiment_to_json(result: ExperimentResult, output_path: Path) -> Path:
    """Export full reproducible experiment metadata, config, environment, and trials to JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summaries = compute_config_summaries(result.trials, order=result.spec.configurations)
    payload = {
        "spec": result.spec.__dict__,
        "summary": [s.__dict__ for s in summaries],
        "trials": [t.__dict__ for t in result.trials],
        "environment": result.environment_snapshot,
        "configuration": result.config_snapshot,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def export_experiment_to_pdf(
    result: ExperimentResult,
    output_path: Path,
    *,
    chatbot_tests: list[ChatbotTestRecord] | None = None,
) -> Path:
    """Generate a publication-grade multi-page PDF experiment report with charts and methodology."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summaries = compute_config_summaries(result.trials, order=result.spec.configurations)
    spec = result.spec

    with PdfPages(str(output_path)) as pdf:
        # Page 1: Summary & Table
        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle(
            f"Multi-Sensor Fusion Navigation Experiment Report\n{spec.name} ({spec.experiment_id})",
            fontsize=14,
            fontweight="bold",
        )
        ax_txt = fig.add_axes([0.06, 0.56, 0.88, 0.32])
        ax_txt.axis("off")
        meta = (
            f"Timestamp: {spec.created_at}\n"
            f"Environment: {spec.environment_preset}   |   Target: Point {spec.destination_target}   |   "
            f"Dynamic Obstacles: {spec.enable_dynamic_obstacles}\n"
            f"Matched Seed Policy: base={spec.base_seed}, step={spec.seed_step}   |   "
            f"Trials per Config: {spec.trials_per_config} (Total N={len(result.trials)})\n\n"
            "Methodology & Limitations:\n"
            "- All metrics represent verified simulation outcomes; failed trials are never hidden.\n"
            "- LiDAR, Ultrasonic, and Depth Camera (2D raycast approximation) are simulated raycast models with\n"
            "  noise and dropout, not physical hardware or real RGB-D stereo image processing."
        )
        ax_txt.text(0.0, 0.95, meta, va="top", fontsize=9.5, family="monospace")

        ax_tbl = fig.add_axes([0.05, 0.08, 0.90, 0.44])
        ax_tbl.axis("off")
        if summaries:
            cols = ["Config", "N", "Succ", "Fail", "Succ %", "Coll %", "Time (s) M±SD", "Path (m) M±SD", "Replans"]
            rows = [
                [
                    s.configuration,
                    str(s.trial_count),
                    str(s.success_count),
                    str(s.failure_count),
                    f"{s.success_rate*100:.1f}%",
                    f"{s.collision_rate*100:.1f}%",
                    f"{s.mean_travel_time_s:.1f}±{s.std_travel_time_s:.1f}",
                    f"{s.mean_path_length_m:.1f}±{s.std_path_length_m:.1f}",
                    f"{s.mean_replanning:.1f}",
                ]
                for s in summaries
            ]
            tbl = ax_tbl.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center")
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(8.5)
            tbl.scale(1.0, 1.55)
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: Comparative Bar Charts with SD Error Bars
        if summaries:
            fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
            fig.suptitle(f"Configuration Comparison — {spec.name} (N={spec.trials_per_config}/config)", fontsize=13, fontweight="bold")
            names = [s.configuration for s in summaries]
            x = range(len(names))

            # 1. Success vs Failure counts
            axes[0, 0].bar(x, [s.success_count for s in summaries], color="#10b981", label="Success")
            axes[0, 0].bar(
                x,
                [s.failure_count for s in summaries],
                bottom=[s.success_count for s in summaries],
                color="#ef4444",
                label="Failure",
            )
            axes[0, 0].set_title("Success & Failure Counts")
            axes[0, 0].set_xticks(list(x))
            axes[0, 0].set_xticklabels(names, rotation=20)
            axes[0, 0].set_ylabel("Trial Count")
            axes[0, 0].legend()

            # 2. Travel Time (Mean ± SD)
            axes[0, 1].bar(
                x,
                [s.mean_travel_time_s for s in summaries],
                yerr=[s.std_travel_time_s for s in summaries],
                capsize=4,
                color="#38bdf8",
            )
            axes[0, 1].set_title("Travel Time (Mean ± SD)")
            axes[0, 1].set_xticks(list(x))
            axes[0, 1].set_xticklabels(names, rotation=20)
            axes[0, 1].set_ylabel("Seconds (s)")

            # 3. Path Length (Mean ± SD)
            axes[1, 0].bar(
                x,
                [s.mean_path_length_m for s in summaries],
                yerr=[s.std_path_length_m for s in summaries],
                capsize=4,
                color="#a855f7",
            )
            axes[1, 0].set_title("Path Length (Mean ± SD)")
            axes[1, 0].set_xticks(list(x))
            axes[1, 0].set_xticklabels(names, rotation=20)
            axes[1, 0].set_ylabel("Meters (m)")

            # 4. Replanning & Collisions
            axes[1, 1].bar([i - 0.18 for i in x], [s.mean_replanning for s in summaries], width=0.35, color="#f59e0b", label="Mean Replans")
            axes[1, 1].bar([i + 0.18 for i in x], [s.mean_collisions for s in summaries], width=0.35, color="#ef4444", label="Mean Collisions")
            axes[1, 1].set_title("Replanning & Collisions")
            axes[1, 1].set_xticks(list(x))
            axes[1, 1].set_xticklabels(names, rotation=20)
            axes[1, 1].set_ylabel("Mean Count")
            axes[1, 1].legend()

            fig.tight_layout(rect=[0, 0, 1, 0.94])
            pdf.savefig(fig)
            plt.close(fig)

        # Page 3: Chatbot Evaluation Table (addresses reviewer requirement for representative commands)
        if chatbot_tests:
            fig = plt.figure(figsize=(11, 8.5))
            passed = sum(1 for c in chatbot_tests if c.passed)
            fig.suptitle(
                f"Conversational Chatbot Evaluation — {passed}/{len(chatbot_tests)} Passed",
                fontsize=13,
                fontweight="bold",
            )
            ax_cb = fig.add_axes([0.04, 0.06, 0.92, 0.84])
            ax_cb.axis("off")
            cb_cols = ["Category", "Command", "Status", "Latency", "Actual Response"]
            cb_widths = [0.14, 0.21, 0.08, 0.09, 0.48]
            cb_rows = [
                [
                    c.category,
                    c.command,
                    "PASS" if c.passed else "FAIL",
                    f"{c.latency_ms:.2f} ms",
                    (c.response.replace("\n", " ")[:68] + "...") if len(c.response) > 68 else c.response.replace("\n", " "),
                ]
                for c in chatbot_tests
            ]
            tbl = ax_cb.table(cellText=cb_rows, colLabels=cb_cols, colWidths=cb_widths, loc="center", cellLoc="left")
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(7.2)
            tbl.scale(1.0, 1.35)
            pdf.savefig(fig)
            plt.close(fig)

    return output_path


def export_paper_ready_report(
    result: ExperimentResult,
    output_path: Path,
    *,
    chatbot_tests: list[ChatbotTestRecord] | None = None,
) -> Path:
    """Export a reviewer-ready Markdown + LaTeX Table II report directly from real completed runs."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    spec = result.spec
    summaries = compute_config_summaries(result.trials, order=spec.configurations)
    cfg = result.config_snapshot
    fusion_cfg = cfg.get("fusion", {})
    occ_cfg = fusion_cfg.get("occupancy_grid", {})
    nav_cfg = cfg.get("navigation", {})
    rp_cfg = nav_cfg.get("replanning", {})
    depth_cfg = cfg.get("sensors", {}).get("depth_camera", {})
    lidar_cfg = cfg.get("sensors", {}).get("lidar", {})
    env_snap = result.environment_snapshot
    start_p = env_snap.get("start_pose", {})
    seeds = sorted({t.seed for t in result.trials})
    targets_tested = sorted({t.destination_name or spec.destination_target for t in result.trials})

    # Replanning reason breakdown across experiment
    reason_totals: dict[str, int] = {}
    for t in result.trials:
        for k, v in t.replan_reasons.items():
            reason_totals[k] = reason_totals.get(k, 0) + v

    lines: list[str] = [
        f"# Conference Paper Experimental Report — {spec.name}",
        f"**Experiment ID:** `{spec.experiment_id}`  |  **Generated (UTC):** {spec.created_at}",
        "",
        "## 1. Reproducible Experimental Protocol",
        f"- **Exact Runs per Configuration:** $N = {spec.trials_per_config}$ completed trials per configuration ({len(result.trials)} total trials; no failed trials omitted).",
        f"- **Arena & Layout:** `{spec.environment_preset}` ({env_snap.get('width_m', 24.0)} m × {env_snap.get('height_m', 18.0)} m), {len(env_snap.get('obstacles', []))} obstacles, dynamic obstacles enabled = `{spec.enable_dynamic_obstacles}`.",
        f"- **Start Point:** `({start_p.get('x', 0.0):.2f} m, {start_p.get('y', 0.0):.2f} m)`.",
        f"- **Tested Destination(s):** {', '.join(f'Point {t}' for t in targets_tested)}.",
        f"- **Matched Random Seeds:** `{seeds}` (identical environment layout, obstacle trajectories, and start/goal pair across all configurations for each trial index).",
        f"- **Depth Camera Modeling Disclosure:** Explicitly modeled as a simplified **{depth_cfg.get('ray_count', 31)}-ray 2D planar raycast approximation** (`{depth_cfg.get('fov_deg', 87.0)}°` FOV, `{depth_cfg.get('min_range_m', 0.30)}–{depth_cfg.get('max_range_m', 4.0)} m`, quadratic range noise) — NOT an RGB-D stereo image processor.",
        f"- **LiDAR Modeling:** `{lidar_cfg.get('ray_count', 180)}` planar 360° rays (`{lidar_cfg.get('min_range_m', 0.15)}–{lidar_cfg.get('max_range_m', 12.0)} m`, Gaussian noise $\\sigma = {lidar_cfg.get('range_noise_std_m', 0.015)}$ m, dropout `{lidar_cfg.get('dropout_probability', 0.02)}`).",
        "",
        "## 2. Sensor Association, Weighting, Confidence & Navigation Parameters",
        f"- **Directional Association:** Valid sensor hits are transformed into the robot frame and bucketed into `{fusion_cfg.get('angular_sector_deg', 5.0)}°` angular sectors before clustering (`association_radius = {fusion_cfg.get('association_radius_m', 0.35)} m`, Mahalanobis gate `{fusion_cfg.get('mahalanobis_gate_sigma', 3.0)}σ`). Forward obstacle avoidance queries ONLY sectors within `±{fusion_cfg.get('forward_avoidance_half_angle_deg', 90.0)}°`; rear readings never trigger forward avoidance.",
        f"- **Role of Sensor Weights:** Configured weights (`{fusion_cfg.get('sensor_weights', {})}`) directly weight both inverse-variance range fusion $d_{{\\text{{fused}}}} = \\frac{{\\sum w_i d_i / \\sigma_i^2}}{{\\sum w_i / \\sigma_i^2}}$ and detection confidence $C$.",
        f"- **Role of Confidence Threshold:** Detections with $C < {fusion_cfg.get('min_confidence_threshold', 0.25)}$ are rejected prior to navigation, and accepted detections scale occupancy-grid log-odds increments ($\\Delta L = L_{{\\text{{hit}}}} \\cdot C$).",
        f"- **Dynamic Obstacles & Occupancy Grid:** Resolution `{occ_cfg.get('resolution_m', 0.10)} m`; occupied log-odds decay exponentially at `{occ_cfg.get('decay_rate_per_sec', 0.15)} s^-1` so moving obstacles clear stale trails.",
        f"- **Local Avoidance (DWA) & Replanning:** DWA evaluates `{nav_cfg.get('dwa', {}).get('linear_samples', 7)} × {nav_cfg.get('dwa', {}).get('angular_samples', 15)}` velocity trajectories over `{nav_cfg.get('dwa', {}).get('prediction_horizon_s', 1.6)} s` against fused detections & observed grid (never ground truth). Replanning cooldown = `{rp_cfg.get('cooldown_s', 0.60)} s` with zero-cooldown emergency safety override at `{rp_cfg.get('emergency_stop_distance_m', 0.26)} m`. Observed replan trigger breakdown: `{reason_totals}`.",
        "",
        "## 3. Verified Experimental Results (Markdown Table II — Mean ± SD and [Min, Max])",
        "| Configuration | N | Success Rate (%) | Travel Time (s) Mean±SD [Min–Max] | Path Length (m) Mean±SD [Min–Max] | Replans Mean±SD [Min–Max] | Collisions Mean±SD [Min–Max] | F1-Score |",
        "|---|---:|---:|---|---|---|---|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| {s.configuration} | {s.trial_count} | {s.success_rate*100:.1f}% ({s.success_count}/{s.trial_count}) "
            f"| {s.mean_travel_time_s:.2f} ± {s.std_travel_time_s:.2f} [{s.min_travel_time_s:.2f}, {s.max_travel_time_s:.2f}] "
            f"| {s.mean_path_length_m:.2f} ± {s.std_path_length_m:.2f} [{s.min_path_length_m:.2f}, {s.max_path_length_m:.2f}] "
            f"| {s.mean_replanning:.2f} ± {s.std_replanning:.2f} [{s.min_replanning}, {s.max_replanning}] "
            f"| {s.mean_collisions:.2f} ± {s.std_collisions:.2f} [{s.min_collisions}, {s.max_collisions}] "
            f"| {s.mean_f1:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 4. IEEE LaTeX Table II (Copy-Paste Ready)",
            "```latex",
            "\\begin{table*}[t]",
            "\\centering",
            f"\\caption{{Comparative Navigation Performance Across Sensor Configurations ($N={spec.trials_per_config}$ Matched-Seed Trials per Configuration; Mean $\\pm$ SD and [Min, Max])}}",
            "\\label{tab:performance_comparison}",
            "\\begin{tabular}{lcccccc}",
            "\\hline",
            "\\textbf{Configuration} & \\textbf{Success (\\%)} & \\textbf{Travel Time (s)} & \\textbf{Path Length (m)} & \\textbf{Replans} & \\textbf{Collisions} & \\textbf{F1} \\\\",
            "\\hline",
        ]
    )
    for s in summaries:
        cfg_tex = s.configuration.replace("_", "\\_")
        lines.append(
            f"{cfg_tex} & {s.success_rate*100:.1f} & "
            f"${s.mean_travel_time_s:.2f} \\pm {s.std_travel_time_s:.2f}$ [{s.min_travel_time_s:.1f}, {s.max_travel_time_s:.1f}] & "
            f"${s.mean_path_length_m:.2f} \\pm {s.std_path_length_m:.2f}$ [{s.min_path_length_m:.1f}, {s.max_path_length_m:.1f}] & "
            f"${s.mean_replanning:.2f} \\pm {s.std_replanning:.2f}$ [{s.min_replanning}, {s.max_replanning}] & "
            f"${s.mean_collisions:.2f} \\pm {s.std_collisions:.2f}$ [{s.min_collisions}, {s.max_collisions}] & "
            f"{s.mean_f1:.3f} \\\\"
        )
    lines.extend(["\\hline", "\\end{tabular}", "\\end{table*}", "```", ""])

    if chatbot_tests:
        passed = sum(1 for c in chatbot_tests if c.passed)
        lines.extend(
            [
                f"## 5. Conversational Chatbot Evaluation ({passed}/{len(chatbot_tests)} Passed)",
                "| Category | Command | Expected Action | Actual Action | Status | Latency (ms) | Response |",
                "|---|---|---|---|---|---:|---|",
            ]
        )
        for c in chatbot_tests:
            resp = c.response.replace("\n", " ").replace("|", "/")
            lines.append(
                f"| {c.category} | `{c.command}` | `{c.expected_action}` | `{c.actual_action}` | "
                f"{'PASS' if c.passed else 'FAIL'} | {c.latency_ms:.2f} | {resp} |"
            )

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def export_environment_map_image(
    environment: Environment,
    output_path: Path,
    *,
    title: str | None = None,
    dpi: int = 240,
) -> Path:
    """Export a high-resolution annotated arena map + full obstacle details table (PNG/PDF/SVG).

    Clearly distinguishes static vs. movable/dynamic obstacles, draws waypoint/linear/orbit
    trajectories and speed labels, marks BASE and named destinations (A–D), and renders a
    complete structured Obstacle Specification Table beside the map.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    aw, ah = environment.width_m, environment.height_m
    n_obs = len(environment.obstacles)
    n_dyn = environment.dynamic_obstacle_count
    n_stat = environment.static_obstacle_count

    fig = plt.figure(figsize=(15.5, 8.8), facecolor="#0a101b")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.46, 1.0], wspace=0.07, left=0.05, right=0.98, top=0.84, bottom=0.08)

    # Title banner
    heading = title or f"Environment Layout & Obstacle Specification — {environment.preset_name.replace('_', ' ').title()}"
    fig.suptitle(heading, color="#f8fafc", fontsize=14, fontweight="bold", y=0.955)
    subtitle = (
        f"Arena: {aw:.1f} m × {ah:.1f} m   |   Obstacles: {n_obs} total ({n_stat} static, {n_dyn} movable)   |   "
        f"Dynamic Enabled: {environment.dynamic_obstacles_enabled}   |   Seed: {environment.environment_seed}   |   "
        f"Start: ({environment.start_pose.x:.1f}, {environment.start_pose.y:.1f}) m"
    )
    fig.text(0.5, 0.905, subtitle, ha="center", va="center", color="#94a3b8", fontsize=9.5, family="monospace")

    # ================= LEFT PANEL: ANNOTATED 2D ARENA MAP =================
    ax = fig.add_subplot(gs[0, 0])
    ax.set_facecolor("#111927")
    ax.set_xlim(0.0, aw)
    ax.set_ylim(0.0, ah)
    ax.set_aspect("equal", adjustable="box")

    # Meter grid
    x_step = 2.0 if aw >= 14.0 else 1.0
    y_step = 2.0 if ah >= 12.0 else 1.0
    ax.set_xticks([i * x_step for i in range(int(aw // x_step) + 1)])
    ax.set_yticks([i * y_step for i in range(int(ah // y_step) + 1)])
    ax.set_xticks([float(i) for i in range(int(math.ceil(aw)) + 1)], minor=True)
    ax.set_yticks([float(i) for i in range(int(math.ceil(ah)) + 1)], minor=True)
    ax.grid(which="major", color="#223149", linewidth=0.9, zorder=0)
    ax.grid(which="minor", color="#182336", linewidth=0.5, zorder=0)
    ax.tick_params(colors="#94a3b8", labelsize=8.5)
    ax.set_xlabel("X Position (m)", color="#cbd5e1", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Y Position (m)", color="#cbd5e1", fontsize=9.5, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_color("#475569")
        spine.set_linewidth(1.8)

    # Named targets (BASE + A, B, C, D) & active goal
    for tname, (tx, ty) in environment.named_targets.items():
        if tname.lower() == "base":
            ring = mpatches.Circle((tx, ty), 0.55, facecolor="#10b98128", edgecolor="#10e898", linewidth=2.0, zorder=3)
            ax.add_patch(ring)
            ax.text(tx, ty + 0.78, "BASE", color="#10e898", fontsize=8.5, fontweight="bold", ha="center", va="bottom", zorder=6)
        else:
            ring = mpatches.Circle((tx, ty), 0.52, facecolor="#06b6d422", edgecolor="#00d4ff", linewidth=1.8, zorder=3)
            ax.add_patch(ring)
            ax.text(tx, ty + 0.72, f"Point {tname}", color="#38bdf8", fontsize=8.5, fontweight="bold", ha="center", va="bottom", zorder=6)

    # Start robot footprint + heading arrow
    sx, sy, sth = environment.start_pose.x, environment.start_pose.y, environment.start_pose.theta
    ax.add_patch(mpatches.Circle((sx, sy), 0.30, facecolor="#0284c7", edgecolor="#e0f2fe", linewidth=1.6, zorder=5))
    ax.annotate(
        "",
        xy=(sx + 0.65 * math.cos(sth), sy + 0.65 * math.sin(sth)),
        xytext=(sx, sy),
        arrowprops=dict(arrowstyle="->", color="#f8fafc", lw=1.8),
        zorder=6,
    )

    # Active Goal marker
    gx, gy = environment.goal_xy
    ax.add_patch(mpatches.Circle((gx, gy), 0.34, facecolor="#10b981", edgecolor="#ecfdf5", linewidth=1.6, zorder=5))
    ax.text(gx, gy, "G", color="#052e16", fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=6)

    # Obstacles (static steel-blue vs. movable amber + full motion paths & arrows!)
    for obs in environment.obstacles:
        movable = obs.is_dynamic and environment.dynamic_obstacles_enabled
        face = "#d97706" if movable else "#334155"
        edge = "#fcd34d" if movable else "#94a3b8"
        alpha = 0.85 if movable else 0.88

        if obs.shape == "circle":
            patch = mpatches.Circle((obs.x, obs.y), obs.radius_m, facecolor=face, edgecolor=edge, linewidth=1.8 if movable else 1.3, alpha=alpha, zorder=4)
            ax.add_patch(patch)
        else:
            verts = obs.world_vertices()
            patch = mpatches.Polygon(verts, closed=True, facecolor=face, edgecolor=edge, linewidth=1.8 if movable else 1.3, alpha=alpha, zorder=4)
            ax.add_patch(patch)

        # Draw motion trajectory / arrows / speed annotation for movable obstacles
        if movable:
            if obs.movement_mode == "waypoint" and len(obs.waypoints) >= 2:
                wxs = [p[0] for p in obs.waypoints]
                wys = [p[1] for p in obs.waypoints]
                ax.plot(wxs, wys, linestyle="--", color="#fbbf24", linewidth=1.6, zorder=3)
                ax.scatter(wxs, wys, color="#fde68a", s=24, zorder=5)
                # Arrow showing movement direction along waypoint segment
                ax.annotate(
                    "",
                    xy=(wxs[1], wys[1]),
                    xytext=(wxs[0], wys[0]),
                    arrowprops=dict(arrowstyle="<->" if obs.loop else "->", color="#fbbf24", lw=1.5),
                    zorder=5,
                )
            elif obs.movement_mode == "circular" and obs.orbit_center is not None:
                ocx, ocy = obs.orbit_center
                orbit_patch = mpatches.Circle((ocx, ocy), obs.orbit_radius_m, fill=False, linestyle="--", edgecolor="#fbbf24", linewidth=1.5, zorder=3)
                ax.add_patch(orbit_patch)
                ax.scatter([ocx], [ocy], color="#fbbf24", marker="+", s=36, zorder=4)
            elif obs.movement_mode == "linear":
                arrow_len = max(1.2, obs.speed_mps * 3.0)
                ex = max(0.3, min(aw - 0.3, obs.x + arrow_len * math.cos(obs.direction_rad)))
                ey = max(0.3, min(ah - 0.3, obs.y + arrow_len * math.sin(obs.direction_rad)))
                ax.annotate(
                    "",
                    xy=(ex, ey),
                    xytext=(obs.x, obs.y),
                    arrowprops=dict(arrowstyle="<->" if obs.loop else "->", color="#fbbf24", lw=1.8),
                    zorder=5,
                )
            # Speed tag below movable obstacle
            ax.text(
                obs.x,
                obs.y - obs.bounding_radius() - 0.35,
                f"{obs.movement_mode.upper()} {obs.speed_mps:.2f} m/s",
                color="#fde68a",
                fontsize=7.2,
                fontweight="bold",
                ha="center",
                va="top",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#451a03", edgecolor="#f59e0b", lw=0.8),
                zorder=7,
            )

        # Obstacle ID label
        ax.text(
            obs.x,
            obs.y,
            obs.obstacle_id,
            color="#f8fafc",
            fontsize=7.8,
            fontweight="bold",
            family="monospace",
            ha="center",
            va="center",
            zorder=7,
        )

    # Legend placed cleanly below the Obstacle Details table (never covers arena targets!)
    legend_handles = [
        mpatches.Patch(facecolor="#334155", edgecolor="#94a3b8", label=f"Static Obstacle ({n_stat})"),
        mpatches.Patch(facecolor="#d97706", edgecolor="#fcd34d", label=f"Movable Obstacle ({n_dyn})"),
        plt.Line2D([0], [0], color="#fbbf24", lw=1.6, linestyle="--", label="Movable Path / Orbit"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#0284c7", markersize=7, lw=0, label="Robot Start"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#10b981", markersize=7, lw=0, label="Active Goal / BASE"),
        plt.Line2D([0], [0], marker="o", color="#00d4ff", markerfacecolor="none", markersize=7, lw=0, markeredgewidth=1.8, label="Targets A–D"),
    ]

    # ================= RIGHT PANEL: OBSTACLE DETAILS SPECIFICATION TABLE =================
    ax_tbl = fig.add_subplot(gs[0, 1])
    ax_tbl.set_facecolor("#0a101b")
    ax_tbl.axis("off")
    ax_tbl.set_title("Obstacle Details & Motion Parameters", color="#38bdf8", fontsize=11, fontweight="bold", pad=10)
    ax_tbl.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=2,
        fontsize=8.2,
        facecolor="#0f1726",
        edgecolor="#243244",
        labelcolor="#e2e8f0",
        framealpha=0.95,
    )

    col_labels = ["ID", "Shape", "Pos (m)", "Size (m)", "Motion", "Speed / Path"]
    rows: list[list[str]] = []
    row_movable: list[bool] = []
    for obs in environment.obstacles:
        movable = obs.is_dynamic and environment.dynamic_obstacles_enabled
        row_movable.append(movable)
        if obs.shape == "circle":
            size_str = f"r={obs.radius_m:.2f}"
        elif obs.shape == "rectangle":
            ang_deg = math.degrees(obs.angle_rad)
            size_str = f"{obs.width_m:.1f}×{obs.height_m:.1f}" + (f" @{ang_deg:.0f}°" if abs(ang_deg) > 1 else "")
        else:
            size_str = f"poly({len(obs.local_vertices)}v)"

        if movable:
            motion_str = obs.movement_mode.title()
            if obs.movement_mode == "waypoint" and len(obs.waypoints) >= 2:
                p0, p1 = obs.waypoints[0], obs.waypoints[-1]
                detail_str = f"{obs.speed_mps:.2f} m/s ({p0[0]:.1f},{p0[1]:.1f})↔({p1[0]:.1f},{p1[1]:.1f})"
            elif obs.movement_mode == "circular" and obs.orbit_center is not None:
                detail_str = f"{obs.speed_mps:.2f} m/s orbit R={obs.orbit_radius_m:.1f}m"
            else:
                detail_str = f"{obs.speed_mps:.2f} m/s dir={math.degrees(obs.direction_rad):.0f}°"
        else:
            motion_str = "Static"
            detail_str = "Fixed"

        rows.append([obs.obstacle_id, obs.shape[:4].title(), f"({obs.x:.1f}, {obs.y:.1f})", size_str, motion_str, detail_str])

    if not rows:
        ax_tbl.text(0.5, 0.5, "No obstacles in arena.", color="#94a3b8", ha="center", va="center", fontsize=11)
    else:
        max_display = 26
        display_rows = rows[:max_display]
        if len(rows) > max_display:
            display_rows.append(["...", f"+{len(rows) - max_display}", "more", "obstacles", "", "See JSON/Excel"])
            row_movable.append(False)

        col_widths = [0.12, 0.11, 0.17, 0.16, 0.13, 0.31]
        tbl = ax_tbl.table(
            cellText=display_rows,
            colLabels=col_labels,
            colWidths=col_widths,
            loc="upper center",
            cellLoc="center",
        )
        tbl.auto_set_font_size(False)
        font_sz = 8.0 if len(display_rows) <= 16 else 6.8
        tbl.set_fontsize(font_sz)
        row_scale = 1.65 if len(display_rows) <= 14 else (1.28 if len(display_rows) <= 20 else 1.05)
        tbl.scale(1.0, row_scale)

        for (r_idx, c_idx), cell in tbl.get_celld().items():
            cell.set_edgecolor("#1e2d42")
            cell.set_linewidth(0.7)
            if r_idx == 0:
                cell.set_facecolor("#162336")
                cell.set_text_props(color="#7dd3fc", fontweight="bold")
            else:
                is_mov = row_movable[r_idx - 1]
                if is_mov:
                    cell.set_facecolor("#3a1d06")
                    cell.set_text_props(color="#fde68a", fontweight="bold" if c_idx in (0, 4) else "normal")
                else:
                    cell.set_facecolor("#0f1726" if r_idx % 2 == 1 else "#131e30")
                    cell.set_text_props(color="#e2e8f0")

    fig.savefig(str(output_path), dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path

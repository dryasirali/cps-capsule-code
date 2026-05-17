"""Generate plots for experiment analysis and paper figures."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.capsule import METHOD_LABELS
from simulation.utils import ensure_dirs, load_yaml, make_environment


FIG_DIR = ROOT / "results" / "figures"
PAPER_FIG_DIR = ROOT / "paper" / "figures"

mpl.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.sans-serif": ["Times New Roman", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
    }
)


CORE_METHODS = ["cloud_only", "conventional_failsafe", "auth_only", "shield_only", "simplex_backup", "cps_capsule"]
METHOD_COLORS = {
    "cloud_only": "#7f7f7f",
    "conventional_failsafe": "#1f77b4",
    "auth_only": "#ff7f0e",
    "obstacle_aware_failsafe": "#8c564b",
    "shield_only": "#d62728",
    "trust_only": "#bcbd22",
    "simplex_backup": "#9467bd",
    "robust_local_fallback": "#17becf",
    "emergency_landing_no_rehandover": "#e377c2",
    "cps_capsule": "#2ca02c",
    "ablation_no_trust": "#9467bd",
    "ablation_no_shield": "#d62728",
    "ablation_no_recovery": "#8c564b",
    "ablation_no_rehandover": "#17becf",
}
METHOD_STYLES = {
    "cloud_only": "-",
    "conventional_failsafe": "--",
    "auth_only": ":",
    "shield_only": "-.",
    "simplex_backup": (0, (3, 1, 1, 1)),
    "cps_capsule": "-",
}
VALIDATION3D_LABELS = {
    "cloud_only": "Cloud-only",
    "safety_filter_only": "Safety filter only",
    "cps_capsule_3d": "3D CPS-Capsule",
}
QUAD_LABELS = {
    "cloud_only": "Cloud-only",
    "trust_only_quadrotor": "Trust only",
    "safety_filter_only": "Safety filter only",
    "quad_cps_capsule": "Quadrotor CPS-Capsule",
}


def _save(fig: plt.Figure, name: str, tight: bool = True) -> None:
    ensure_dirs([FIG_DIR, PAPER_FIG_DIR])
    if tight:
        fig.tight_layout()
    out = FIG_DIR / name
    fig.savefig(out, bbox_inches="tight", format=out.suffix.lstrip(".") or "pdf")
    shutil.copy2(out, PAPER_FIG_DIR / name)
    if out.suffix.lower() == ".pdf":
        svg_name = out.with_suffix(".svg").name
        svg_out = FIG_DIR / svg_name
        fig.savefig(svg_out, bbox_inches="tight", format="svg")
        shutil.copy2(svg_out, PAPER_FIG_DIR / svg_name)
    plt.close(fig)


def make_architecture_figure() -> None:
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.5)

    def box(x: float, y: float, w: float, h: float, text: str, fc: str, fs: float = 8.5) -> None:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.05", fc=fc, ec="#222222", lw=0.9)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    ax.text(2.25, 5.1, "Cloud Layer", ha="center", fontsize=11, weight="bold")
    box(0.35, 4.25, 1.55, 0.58, "Mission\nPlanner", "#e7eef8")
    box(2.15, 4.25, 1.75, 0.58, "Cloud Controller\n/ MPC", "#e7eef8")
    box(4.15, 4.25, 1.45, 0.58, "Digital\nTwin", "#e7eef8")

    ax.text(5.35, 3.35, "Communication Layer", ha="center", fontsize=11, weight="bold")
    box(3.75, 2.55, 1.55, 0.58, "Wireless\nLink", "#fff0cf")
    box(5.95, 2.45, 2.45, 0.78, "DoS / Jamming\nReplay / Delay / Injection", "#ffe0d7", fs=8.0)

    ax.text(4.05, 1.85, "UAV Layer", ha="center", fontsize=11, weight="bold")
    capsule = FancyBboxPatch((0.45, 0.35), 7.2, 1.20, boxstyle="round,pad=0.04,rounding_size=0.06", fc="#edf7ee", ec="#1d6b2a", lw=1.2)
    ax.add_patch(capsule)
    ax.text(4.05, 1.35, "Cyber-Physical Safety Capsule", ha="center", va="center", fontsize=10, weight="bold", color="#1d6b2a")
    box(0.75, 0.62, 1.45, 0.48, "Trust-Aware\nVerifier", "#f6fff6", fs=8.0)
    box(2.40, 0.62, 1.20, 0.48, "Safety\nShield", "#f6fff6", fs=8.0)
    box(3.80, 0.62, 1.45, 0.48, "Recovery\nController", "#f6fff6", fs=8.0)
    box(5.45, 0.62, 1.70, 0.48, "Secure\nRe-Handover", "#f6fff6", fs=8.0)
    box(8.20, 0.58, 1.45, 0.58, "Flight\nDynamics", "#eeeeee")

    arrow = dict(arrowstyle="->", lw=1.0, color="#333333")
    ax.annotate("", xy=(2.15, 4.54), xytext=(1.90, 4.54), arrowprops=arrow)
    ax.annotate("", xy=(4.15, 4.54), xytext=(3.90, 4.54), arrowprops=arrow)
    ax.annotate("", xy=(4.50, 3.13), xytext=(3.05, 4.25), arrowprops=arrow)
    ax.annotate("", xy=(5.95, 2.84), xytext=(5.30, 2.84), arrowprops=arrow)
    ax.annotate("", xy=(1.48, 1.55), xytext=(4.35, 2.55), arrowprops=arrow)
    ax.annotate("", xy=(8.20, 0.87), xytext=(7.65, 0.87), arrowprops=arrow)
    ax.text(5.62, 2.98, "attacked\nchannel", ha="center", va="bottom", fontsize=7.5, color="#7a2f24")

    # Feedback to the cloud digital twin is routed around the attack block to avoid a
    # misleading diagonal line through the communication layer.
    feedback_x = [8.95, 9.20, 9.20, 5.60]
    feedback_y = [1.16, 1.65, 4.54, 4.54]
    ax.plot(feedback_x, feedback_y, "--", color="#777777", lw=0.9)
    ax.annotate("", xy=(5.60, 4.54), xytext=(5.83, 4.54), arrowprops=dict(arrowstyle="->", lw=0.9, color="#777777", linestyle="--"))
    ax.text(9.05, 3.0, "state feedback", rotation=90, ha="center", va="center", fontsize=7.5, color="#777777")
    _save(fig, "cps_capsule_architecture.pdf")


def plot_trajectories(samples: pd.DataFrame) -> None:
    default_cfg = load_yaml("config/default.yaml")
    scenario_cfgs = load_yaml("config/attack_scenarios.yaml")["scenarios"]
    grid = load_yaml("config/experiment_grid.yaml")
    for scenario in grid["paper_focus_scenarios"]:
        env = make_environment(default_cfg, scenario_cfgs[scenario])
        fig, ax = plt.subplots(figsize=(5.6, 5.1))
        for obs in env.obstacles:
            ax.add_patch(Circle(obs.center, obs.radius, color="#333333", alpha=0.16))
            ax.add_patch(Circle(obs.center, obs.radius + env.clearance, fill=False, ec="#333333", alpha=0.35, lw=0.7))
        ax.plot(env.mission_waypoints[:, 0], env.mission_waypoints[:, 1], "--", color="#444444", lw=1.0, label="Mission path")
        for method in CORE_METHODS:
            g = samples[(samples["scenario"] == scenario) & (samples["method"] == method)]
            if g.empty:
                continue
            ax.plot(g["px"], g["py"], lw=1.7, color=METHOD_COLORS[method], label=METHOD_LABELS[method])
            if g["crash"].max() > 0:
                crash = g[g["crash"] == 1].iloc[0]
                ax.scatter(crash["px"], crash["py"], marker="x", s=55, color=METHOD_COLORS[method])
        ax.scatter(env.mission_waypoints[0, 0], env.mission_waypoints[0, 1], marker="o", color="black", s=28, label="Start")
        ax.scatter(env.mission_waypoints[-1, 0], env.mission_waypoints[-1, 1], marker="*", color="black", s=70, label="Goal")
        ax.set_title(scenario.replace("_", " "))
        ax.set_xlabel("x position (m)")
        ax.set_ylabel("y position (m)")
        ax.set_xlim(env.xmin, env.xmax)
        ax.set_ylim(env.ymin, env.ymax)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7, loc="best")
        _save(fig, f"trajectory_{scenario}.pdf")


def plot_timeseries(samples: pd.DataFrame) -> None:
    focus = "S10_mixed"
    cps = samples[(samples["scenario"] == focus) & (samples["method"] == "cps_capsule")]
    if cps.empty:
        return

    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    ax.plot(cps["time"], cps["trust_score"], color=METHOD_COLORS["cps_capsule"], lw=1.5)
    ax.axhline(0.75, color="#555555", ls="--", lw=0.8)
    ax.axhline(0.45, color="#888888", ls=":", lw=0.8)
    ax.set_ylim(-0.02, 1.03)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("CCTS")
    ax.grid(True, alpha=0.25)
    _save(fig, "trust_score_S10_mixed_cps_capsule.pdf")

    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    ax.plot(cps["time"], cps["u_x"], label="u_x", lw=1.2)
    ax.plot(cps["time"], cps["u_y"], label="u_y", lw=1.2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Applied accel. (m/s^2)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, "applied_control_S10_mixed_cps_capsule.pdf")

    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    for method in CORE_METHODS:
        g = samples[(samples["scenario"] == focus) & (samples["method"] == method)]
        if not g.empty:
            ax.plot(g["time"], g["nearest_obstacle_distance"], label=METHOD_LABELS[method], lw=1.2, color=METHOD_COLORS[method])
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Obstacle clearance (m)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7)
    _save(fig, "obstacle_distance_S10_mixed.pdf")

    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    ax.step(cps["time"], cps["mode_code"], where="post", color=METHOD_COLORS["cps_capsule"], lw=1.3)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mode")
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_yticklabels(["Cloud", "Susp.", "Backup", "Recovery", "Land", "Re-HO"], fontsize=8)
    ax.grid(True, alpha=0.25)
    _save(fig, "mode_timeline_S10_mixed_cps_capsule.pdf")

    fig, ax1 = plt.subplots(figsize=(6.2, 2.6))
    ax1.plot(cps["time"], cps["channel_delay"], color="#1f77b4", lw=1.2, label="Delay")
    ax1.set_ylabel("Delay (s)", color="#1f77b4")
    ax2 = ax1.twinx()
    ax2.step(cps["time"], cps["channel_loss_event"], where="post", color="#d62728", lw=0.9, alpha=0.8, label="Loss")
    ax2.set_ylabel("Loss event", color="#d62728")
    ax1.set_xlabel("Time (s)")
    ax1.grid(True, alpha=0.25)
    _save(fig, "packet_loss_delay_S10_mixed.pdf")

    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    ax.step(cps["time"], cps["shield_intervention"], where="post", color="#d62728", lw=1.0)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Shield intervention")
    ax.grid(True, alpha=0.25)
    _save(fig, "shield_intervention_S10_mixed_cps_capsule.pdf")

    dos = samples[(samples["scenario"] == "S2_dos") & (samples["method"] == "cps_capsule")]
    if not dos.empty:
        fig, ax = plt.subplots(figsize=(6.2, 2.6))
        ax.plot(dos["time"], dos["trust_score"], lw=1.1, label="CCTS")
        ax.step(dos["time"], dos["mode_code"] / 5.0, where="post", lw=1.1, label="Mode code / 5")
        ax.step(dos["time"], dos["rehandover_success"], where="post", lw=1.1, label="Re-handover success")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Normalized value")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
        _save(fig, "rehandover_S2_dos_cps_capsule.pdf")


def plot_bar_charts(summary: pd.DataFrame) -> None:
    core = summary[summary["method"].isin(CORE_METHODS)].copy()
    scenarios = list(core["scenario"].drop_duplicates())
    x = np.arange(len(scenarios))
    width = 0.18
    plots = [
        ("safety_violation_count_mean", "Mean safety violations", "bar_safety_violation_rate.pdf"),
        ("crash_rate", "Crash rate", "bar_crash_rate.pdf"),
        ("mission_success_rate", "Mission completion rate", "bar_mission_success_rate.pdf"),
    ]
    for col, ylabel, name in plots:
        fig, ax = plt.subplots(figsize=(8.0, 3.2))
        for i, method in enumerate(CORE_METHODS):
            vals = []
            for scenario in scenarios:
                row = core[(core["scenario"] == scenario) & (core["method"] == method)]
                vals.append(float(row[col].iloc[0]) if not row.empty else np.nan)
            ax.bar(x + (i - 1.5) * width, vals, width=width, label=METHOD_LABELS[method], color=METHOD_COLORS[method])
        ax.set_xticks(x)
        ax.set_xticklabels([s.replace("_", "\n") for s in scenarios], fontsize=7)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=7, ncol=2)
        _save(fig, name)


def _scenario_sort(values: list[str]) -> list[str]:
    return sorted(values, key=lambda s: int(str(s).split("_")[0][1:]) if str(s).startswith("S") else 999)


def plot_major_trajectories(samples: pd.DataFrame) -> None:
    default_cfg = load_yaml("config/default.yaml")
    scenario_cfgs = load_yaml("config/attack_scenarios.yaml")["scenarios"]
    scenarios = [("S2_dos", "(a) DoS attack"), ("S10_mixed", "(b) Mixed attack")]
    methods = ["cloud_only", "conventional_failsafe", "shield_only", "simplex_backup", "cps_capsule"]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.1), sharex=False, sharey=False)
    for ax, (scenario, title) in zip(axes, scenarios):
        env = make_environment(default_cfg, scenario_cfgs[scenario])
        for obs in env.obstacles:
            ax.add_patch(Circle(obs.center, obs.radius, color="#444444", alpha=0.18, lw=0))
            ax.add_patch(Circle(obs.center, obs.radius + env.clearance, fill=False, ec="#444444", alpha=0.45, lw=0.7))
        ax.plot(env.mission_waypoints[:, 0], env.mission_waypoints[:, 1], color="black", ls=":", lw=1.0, label="Mission")
        for method in methods:
            g = samples[(samples["scenario"] == scenario) & (samples["method"] == method)]
            if g.empty:
                continue
            ax.plot(
                g["px"],
                g["py"],
                lw=1.5,
                color=METHOD_COLORS.get(method, "black"),
                ls=METHOD_STYLES.get(method, "-"),
                label=METHOD_LABELS.get(method, method),
            )
            if g["crash"].max() > 0:
                crash = g[g["crash"] == 1].iloc[0]
                ax.scatter(crash["px"], crash["py"], marker="x", s=55, color=METHOD_COLORS.get(method, "black"))
        ax.scatter(env.mission_waypoints[0, 0], env.mission_waypoints[0, 1], marker="o", color="black", s=20)
        ax.scatter(env.mission_waypoints[-1, 0], env.mission_waypoints[-1, 1], marker="*", color="black", s=55)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_xlim(env.xmin, env.xmax)
        ax.set_ylim(env.ymin, env.ymax)
        ax.grid(True, alpha=0.25)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7, frameon=False)
    fig.subplots_adjust(bottom=0.22)
    _save(fig, "trajectory_major_scenarios.pdf", tight=False)


def plot_trust_shield_mixed(samples: pd.DataFrame) -> None:
    cps = samples[(samples["scenario"] == "S10_mixed") & (samples["method"] == "cps_capsule")]
    if cps.empty:
        return
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 5.1), sharex=True)
    attack = cps[cps["attack_active"] == 1]
    if not attack.empty:
        for ax in axes:
            ax.axvspan(attack["time"].min(), attack["time"].max(), color="#f4c7b8", alpha=0.35, lw=0)
    axes[0].plot(cps["time"], cps["trust_score"], color=METHOD_COLORS["cps_capsule"], lw=1.4)
    axes[0].axhline(0.75, color="black", ls="--", lw=0.8, label="trusted")
    axes[0].axhline(0.45, color="black", ls=":", lw=0.8, label="suspicious")
    axes[0].set_ylabel("CCTS")
    axes[0].set_ylim(-0.03, 1.03)
    axes[0].set_title("(a) Trust score", fontsize=9, loc="left")
    axes[0].legend(fontsize=7, loc="lower right")
    axes[1].plot(cps["time"], cps["nearest_obstacle_distance"], color="#444444", lw=1.3)
    axes[1].axhline(load_yaml("config/default.yaml")["environment"]["clearance"], color="#d62728", ls="--", lw=0.8)
    axes[1].set_ylabel("clearance (m)")
    axes[1].set_title("(b) Obstacle clearance", fontsize=9, loc="left")
    axes[2].step(cps["time"], cps["shield_obstacle_correction"], where="post", label="obstacle", lw=1.0)
    axes[2].step(cps["time"], cps["shield_geofence_correction"], where="post", label="geofence", lw=1.0)
    axes[2].step(cps["time"], cps["shield_rejected"], where="post", label="rejected", lw=1.0)
    axes[2].set_ylabel("event")
    axes[2].set_xlabel("time (s)")
    axes[2].set_ylim(-0.05, 1.08)
    axes[2].set_title("(c) Shield events", fontsize=9, loc="left")
    axes[2].legend(fontsize=7, ncol=3, loc="upper right")
    for ax in axes:
        ax.grid(True, alpha=0.25)
    _save(fig, "trust_shield_mixed.pdf")


def plot_rehandover_detail(samples: pd.DataFrame) -> None:
    cfg = load_yaml("config/default.yaml")
    dos = samples[(samples["scenario"] == "S2_dos") & (samples["method"] == "cps_capsule")]
    if dos.empty:
        return
    transition_steps = float(cfg["rehandover"]["transition_steps"])
    lam = np.where(dos["rehandover_state"].eq("BLENDING"), dos["rehandover_duration_steps"] / transition_steps, 0.0)
    lam = np.clip(lam, 0.0, 1.0)
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 5.0), sharex=True)
    attack = dos[dos["attack_active"] == 1]
    if not attack.empty:
        for ax in axes:
            ax.axvspan(attack["time"].min(), attack["time"].max(), color="#f4c7b8", alpha=0.35, lw=0, label="attack")
    blending = dos[dos["rehandover_state"].eq("BLENDING")]
    if not blending.empty:
        for ax in axes:
            ax.axvspan(blending["time"].min(), blending["time"].max(), color="#d9ead3", alpha=0.35, lw=0, label="re-handover")
    axes[0].plot(dos["time"], dos["trust_score"], color=METHOD_COLORS["cps_capsule"], lw=1.3)
    axes[0].axhline(0.75, color="black", ls="--", lw=0.8)
    axes[0].axhline(0.45, color="black", ls=":", lw=0.8)
    axes[0].set_ylabel("CCTS")
    axes[0].set_title("(a) Trust recovery", fontsize=9, loc="left")
    axes[1].step(dos["time"], dos["mode_code"], where="post", color="#444444", lw=1.1)
    axes[1].set_yticks([0, 1, 2, 3, 4, 5])
    axes[1].set_yticklabels(["Cloud", "Susp.", "Backup", "Recovery", "Land", "Re-HO"], fontsize=7)
    axes[1].set_ylabel("mode")
    axes[1].set_title("(b) Operating mode", fontsize=9, loc="left")
    axes[2].plot(dos["time"], lam, color="#1f77b4", lw=1.2, label="blend lambda")
    success = dos[dos["rehandover_success"] == 1]
    if not success.empty:
        axes[2].scatter(success["time"].iloc[0], 1.0, marker="*", s=70, color="#2ca02c", label="success")
    axes[2].set_ylim(-0.05, 1.08)
    axes[2].set_ylabel("lambda")
    axes[2].set_xlabel("time (s)")
    axes[2].set_title("(c) Cloud-authority blend", fontsize=9, loc="left")
    axes[2].legend(fontsize=7, loc="lower right")
    for ax in axes:
        ax.grid(True, alpha=0.25)
    _save(fig, "rehandover_detail_S2_dos.pdf")


def plot_aggregate_panel(summary: pd.DataFrame) -> None:
    methods = ["cloud_only", "conventional_failsafe", "shield_only", "simplex_backup", "cps_capsule"]
    scenarios = _scenario_sort(list(summary["scenario"].unique()))
    metrics = [
        ("crash_rate", "Crash rate"),
        ("mission_success_rate", "Mission completion"),
        ("safe_recovery_or_landing_rate", "Safe incomplete"),
        ("safety_violation_count_mean", "Safety violations"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.4), sharex=True)
    x = np.arange(len(scenarios))
    width = 0.15
    for ax, (col, title) in zip(axes.ravel(), metrics):
        for i, method in enumerate(methods):
            vals = []
            for scenario in scenarios:
                row = summary[(summary["scenario"] == scenario) & (summary["method"] == method)]
                vals.append(float(row[col].iloc[0]) if not row.empty else np.nan)
            ax.bar(x + (i - 2) * width, vals, width=width, label=METHOD_LABELS.get(method, method), color=METHOD_COLORS[method])
        ax.set_title(title, fontsize=9, loc="left")
        ax.grid(True, axis="y", alpha=0.25)
        if col.endswith("_rate"):
            ax.set_ylim(0.0, 1.05)
        ax.set_xticks(x)
        ax.set_xticklabels([s.split("_")[0] for s in scenarios], fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=3, fontsize=7, frameon=False)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.94, bottom=0.24, hspace=0.42, wspace=0.18)
    _save(fig, "aggregate_performance_panel.pdf", tight=False)


def plot_mission_safety_pareto(summary: pd.DataFrame) -> None:
    """Plot the attacked-scenario mission/safety tradeoff for all primary methods."""

    methods = [
        "cloud_only",
        "conventional_failsafe",
        "auth_only",
        "obstacle_aware_failsafe",
        "shield_only",
        "trust_only",
        "simplex_backup",
        "robust_local_fallback",
        "emergency_landing_no_rehandover",
        "cps_capsule",
    ]
    attacked = summary[(summary["scenario"] != "S1_nominal") & (summary["method"].isin(methods))].copy()
    if attacked.empty:
        return
    fig, ax = plt.subplots(figsize=(4.3, 3.4))
    for method in methods:
        g = attacked[attacked["method"] == method]
        if g.empty:
            continue
        crash = float(g["crash_rate"].mean())
        mission = float(g["mission_success_rate"].mean())
        safe = float(g["safe_recovery_or_landing_rate"].mean()) if "safe_recovery_or_landing_rate" in g else 0.0
        size = 38 + 90 * safe
        ax.scatter(
            crash,
            mission,
            s=size,
            color=METHOD_COLORS.get(method, "#333333"),
            marker="*" if method == "cps_capsule" else "o",
            edgecolor="black",
            linewidth=0.4,
            alpha=0.90,
            label=METHOD_LABELS.get(method, method),
        )
    ax.set_xlabel("Crash rate")
    ax.set_ylabel("Mission completion")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=6.5, loc="lower left", ncol=1, frameon=True)
    _save(fig, "mission_safety_pareto.pdf")


def plot_sensitivity_panel(sensitivity: pd.DataFrame) -> None:
    if sensitivity.empty:
        return
    cps = sensitivity[sensitivity["method"] == "cps_capsule"].copy()
    if cps.empty:
        return
    cps = cps.sort_values("scenario")
    x = np.arange(len(cps))
    fig, ax = plt.subplots(figsize=(8.8, 3.2))
    ax.plot(x, cps["crash_rate"], marker="o", lw=1.2, label="crash")
    ax.plot(x, cps["mission_success_rate"], marker="s", lw=1.2, label="mission")
    ax.plot(x, cps["safe_recovery_or_landing_rate"], marker="^", lw=1.2, label="safe incomplete")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s).replace("_", "\n") for s in cps["scenario"]], fontsize=6)
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("rate")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, ncol=3, loc="upper center")
    _save(fig, "sensitivity_panel.pdf")


def _draw_cylinder_wire(ax, center: np.ndarray, radius: float, z_min: float, z_max: float) -> None:
    theta = np.linspace(0.0, 2.0 * np.pi, 80)
    xs = center[0] + radius * np.cos(theta)
    ys = center[1] + radius * np.sin(theta)
    ax.plot(xs, ys, np.full_like(xs, z_min), color="#555555", alpha=0.35, lw=0.6)
    ax.plot(xs, ys, np.full_like(xs, z_max), color="#555555", alpha=0.35, lw=0.6)
    for idx in np.linspace(0, len(theta) - 1, 8, dtype=int):
        ax.plot([xs[idx], xs[idx]], [ys[idx], ys[idx]], [z_min, z_max], color="#555555", alpha=0.22, lw=0.5)


def plot_validation3d(timeseries: pd.DataFrame) -> None:
    if timeseries.empty:
        return
    cfg = load_yaml("config/validation3d.yaml")
    scenarios = [("V3D_dos", "(a) 3D DoS recovery"), ("V3D_jamming_false", "(b) 3D jamming/injection")]
    methods = ["cloud_only", "safety_filter_only", "cps_capsule_3d"]
    fig = plt.figure(figsize=(8.8, 4.2))
    for i, (scenario, title) in enumerate(scenarios, start=1):
        ax = fig.add_subplot(1, 2, i, projection="3d")
        for obs in cfg["environment"]["obstacles"]:
            _draw_cylinder_wire(
                ax,
                np.asarray(obs["center"], dtype=float),
                float(obs["radius"]),
                float(obs["z_min"]),
                float(obs["z_max"]),
            )
        waypoints = np.asarray(cfg["environment"]["mission_waypoints"], dtype=float)
        ax.plot(waypoints[:, 0], waypoints[:, 1], waypoints[:, 2], ":", color="black", lw=1.0, label="Mission")
        for method in methods:
            g = timeseries[
                (timeseries["scenario"] == scenario)
                & (timeseries["method"] == method)
                & (timeseries["seed"] == 0)
            ]
            if g.empty:
                continue
            color = METHOD_COLORS.get("cps_capsule" if method == "cps_capsule_3d" else method, "#333333")
            ax.plot(g["px"], g["py"], g["pz"], lw=1.4, color=color, label=VALIDATION3D_LABELS[method])
            if g["crash"].max() > 0:
                crash = g[g["crash"] == 1].iloc[0]
                ax.scatter(crash["px"], crash["py"], crash["pz"], marker="x", s=45, color=color)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("x (m)", labelpad=1)
        ax.set_ylabel("y (m)", labelpad=1)
        ax.set_zlabel("z (m)", labelpad=1)
        ax.set_xlim(0, 60)
        ax.set_ylim(0, 60)
        ax.set_zlim(0, 24)
        ax.view_init(elev=24, azim=-62)
        ax.tick_params(labelsize=7)
    handles, labels = fig.axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.subplots_adjust(left=0.02, right=0.99, top=0.96, bottom=0.18, wspace=0.03)
    _save(fig, "validation3d_trajectories.pdf", tight=False)

    cps = timeseries[
        (timeseries["scenario"] == "V3D_jamming_false")
        & (timeseries["method"] == "cps_capsule_3d")
        & (timeseries["seed"] == 0)
    ]
    if cps.empty:
        return
    fig, axes = plt.subplots(4, 1, figsize=(8.6, 5.7), sharex=True)
    attack = cps[cps["attack_active"] == 1]
    if not attack.empty:
        for ax in axes:
            ax.axvspan(attack["time"].min(), attack["time"].max(), color="#f4c7b8", alpha=0.35, lw=0)
    axes[0].plot(cps["time"], cps["trust_score"], color=METHOD_COLORS["cps_capsule"], lw=1.2)
    axes[0].axhline(0.75, color="black", ls="--", lw=0.8)
    axes[0].axhline(0.45, color="black", ls=":", lw=0.8)
    axes[0].set_ylabel("CCTS")
    axes[0].set_title("(a) Trust response", fontsize=9, loc="left")
    axes[1].plot(cps["time"], cps["pz"], color="#1f77b4", lw=1.2)
    axes[1].axhline(float(cfg["uav"]["recovery_altitude"]), color="#444444", ls="--", lw=0.8)
    axes[1].set_ylabel("altitude (m)")
    axes[1].set_title("(b) Recovery climb", fontsize=9, loc="left")
    axes[2].plot(cps["time"], cps["nearest_obstacle_distance"], color="#444444", lw=1.2)
    axes[2].axhline(float(cfg["environment"]["clearance"]), color="#d62728", ls="--", lw=0.8)
    axes[2].set_ylabel("clearance (m)")
    axes[2].set_title("(c) Cylinder clearance", fontsize=9, loc="left")
    axes[3].step(cps["time"], cps["mode_code"], where="post", color="#333333", lw=1.0, label="mode")
    axes[3].plot(cps["time"], 5.0 * cps["blend_lambda"], color="#2ca02c", lw=1.0, label="5 lambda")
    axes[3].set_yticks([0, 1, 2, 3, 4, 5])
    axes[3].set_yticklabels(["Cloud", "Susp.", "Backup", "Recovery", "Land", "Re-HO"], fontsize=7)
    axes[3].set_xlabel("time (s)")
    axes[3].set_ylabel("mode")
    axes[3].set_title("(d) Mode and re-handover blend", fontsize=9, loc="left")
    axes[3].legend(fontsize=7, loc="lower right")
    for ax in axes:
        ax.grid(True, alpha=0.25)
    _save(fig, "validation3d_attack_response.pdf")


def plot_quadrotor_validation(timeseries: pd.DataFrame) -> None:
    """Plot nonlinear-attitude quadrotor validation trajectories and response."""

    if timeseries.empty:
        return
    cfg = load_yaml("config/quadrotor_validation.yaml")
    scenarios = [("Q3D_evasive_false", "(a) CCTS-evasive false command"), ("Q3D_mixed", "(b) Mixed attack")]
    methods = ["cloud_only", "trust_only_quadrotor", "safety_filter_only", "quad_cps_capsule"]
    fig = plt.figure(figsize=(8.8, 4.2))
    for i, (scenario, title) in enumerate(scenarios, start=1):
        ax = fig.add_subplot(1, 2, i, projection="3d")
        for obs in cfg["environment"]["obstacles"]:
            z = np.linspace(float(obs["z_min"]), float(obs["z_max"]), 8)
            theta = np.linspace(0, 2 * np.pi, 32)
            zz, tt = np.meshgrid(z, theta)
            x = float(obs["center"][0]) + float(obs["radius"]) * np.cos(tt)
            y = float(obs["center"][1]) + float(obs["radius"]) * np.sin(tt)
            ax.plot_surface(x, y, zz, color="#d9d9d9", alpha=0.18, linewidth=0)
        for method in methods:
            g = timeseries[
                (timeseries["scenario"] == scenario)
                & (timeseries["method"] == method)
                & (timeseries["seed"] == 0)
            ].copy()
            if g.empty:
                continue
            key = "cps_capsule" if method == "quad_cps_capsule" else ("trust_only" if method == "trust_only_quadrotor" else method)
            color = METHOD_COLORS.get(key, "#333333")
            ax.plot(g["px"], g["py"], g["pz"], lw=1.35, color=color, label=QUAD_LABELS[method])
            if g["crash"].max() > 0:
                crash = g[g["crash"] == 1].iloc[0]
                ax.scatter(crash["px"], crash["py"], crash["pz"], marker="x", s=45, color=color)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("x (m)", labelpad=1)
        ax.set_ylabel("y (m)", labelpad=1)
        ax.set_zlabel("z (m)", labelpad=1)
        ax.view_init(elev=24, azim=-60)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.subplots_adjust(left=0.02, right=0.99, top=0.95, bottom=0.18, wspace=0.04)
    _save(fig, "quadrotor_validation_trajectories.pdf", tight=False)

    cps = timeseries[
        (timeseries["scenario"] == "Q3D_evasive_false")
        & (timeseries["method"] == "quad_cps_capsule")
        & (timeseries["seed"] == 0)
    ].copy()
    if cps.empty:
        return
    fig, axes = plt.subplots(4, 1, figsize=(7.1, 5.7), sharex=True)
    for ax in axes:
        ax.axvspan(10.0, 26.0, color="#d62728", alpha=0.10)
    axes[0].plot(cps["time"], cps["trust_score"], color="#2ca02c", lw=1.4)
    axes[0].axhline(0.75, color="#444444", lw=0.8, ls="--")
    axes[0].axhline(0.45, color="#777777", lw=0.8, ls=":")
    axes[0].set_ylabel("CCTS")
    axes[1].plot(cps["time"], cps["nearest_obstacle_distance"], color="#1f77b4", lw=1.4)
    axes[1].axhline(float(cfg["environment"]["clearance"]), color="#444444", lw=0.8, ls="--", label="clearance")
    axes[1].set_ylabel("Clearance (m)")
    axes[2].step(cps["time"], cps["shield_obstacle_correction"], where="post", color="#d62728", lw=1.1, label="obstacle correction")
    axes[2].step(cps["time"], cps["unsafe_command_accepted_after_shield"], where="post", color="#000000", lw=1.1, label="accepted unsafe")
    axes[2].set_ylabel("Shield")
    axes[2].legend(fontsize=7, loc="upper right")
    axes[3].plot(cps["time"], np.rad2deg(cps["roll"]), color="#9467bd", lw=1.0, label="roll")
    axes[3].plot(cps["time"], np.rad2deg(cps["pitch"]), color="#8c564b", lw=1.0, label="pitch")
    axes[3].set_ylabel("Att. (deg)")
    axes[3].set_xlabel("Time (s)")
    axes[3].legend(fontsize=7, loc="upper right")
    for ax in axes:
        ax.grid(True, alpha=0.25)
    _save(fig, "quadrotor_evasive_response.pdf")


def plot_trust_calibration() -> None:
    roc_path = ROOT / "results" / "csv" / "trust_calibration_roc.csv"
    summary_path = ROOT / "results" / "csv" / "trust_calibration_summary.csv"
    if not roc_path.exists():
        return
    roc = pd.read_csv(roc_path)
    summary = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
    fig, ax = plt.subplots(figsize=(4.2, 3.3))
    ax.plot(roc["fpr"], roc["tpr"], color=METHOD_COLORS["cps_capsule"], lw=1.5, label="CCTS")
    ax.plot([0, 1], [0, 1], color="#777777", ls="--", lw=0.8)
    if not summary.empty:
        for _, row in summary.iterrows():
            marker = "o" if row["operating_point"] == "trusted_gate" else "s"
            ax.scatter(row["fpr"], row["tpr"], s=36, marker=marker, label=str(row["operating_point"]).replace("_", " "))
        auc_col = "auc_heldout" if "auc_heldout" in summary.columns else "auc_all"
        auc = float(summary[auc_col].iloc[0])
        ax.text(0.62, 0.08, f"AUC={auc:.3f}", transform=ax.transAxes, fontsize=8)
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7, loc="lower right")
    _save(fig, "trust_calibration_roc.pdf")


def make_all_plots() -> None:
    ensure_dirs([FIG_DIR, PAPER_FIG_DIR])
    make_architecture_figure()
    sample_path = ROOT / "results" / "csv" / "timeseries_samples.csv"
    summary_path = ROOT / "results" / "csv" / "summary_by_method_scenario.csv"
    if sample_path.exists():
        samples = pd.read_csv(sample_path, low_memory=False)
        plot_trajectories(samples)
        plot_timeseries(samples)
        plot_major_trajectories(samples)
        plot_trust_shield_mixed(samples)
        plot_rehandover_detail(samples)
    if summary_path.exists():
        summary = pd.read_csv(summary_path)
        plot_bar_charts(summary)
        plot_aggregate_panel(summary)
        plot_mission_safety_pareto(summary)
    sensitivity_path = ROOT / "results" / "csv" / "sensitivity_summary.csv"
    if sensitivity_path.exists():
        plot_sensitivity_panel(pd.read_csv(sensitivity_path))
    validation3d_path = ROOT / "results" / "csv" / "validation3d_timeseries.csv"
    if validation3d_path.exists():
        plot_validation3d(pd.read_csv(validation3d_path, low_memory=False))
    quad_path = ROOT / "results" / "csv" / "quadrotor_validation_timeseries.csv"
    if quad_path.exists():
        plot_quadrotor_validation(pd.read_csv(quad_path, low_memory=False))
    plot_trust_calibration()


if __name__ == "__main__":
    make_all_plots()

"""Generate paper tables, generated prose, and supplementary material."""

from __future__ import annotations

import math
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.capsule import METHOD_LABELS
from simulation.utils import ensure_dirs, load_yaml


TABLE_DIR = ROOT / "results" / "tables"
PAPER_TABLE_DIR = ROOT / "paper" / "tables"
PAPER_SECTION_DIR = ROOT / "paper" / "sections"

PRIMARY_METHODS = [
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
ABLATION_METHODS = [
    "cps_capsule",
    "ablation_no_trust",
    "ablation_no_shield",
    "ablation_no_recovery",
    "ablation_no_rehandover",
]


def esc(text: object) -> str:
    return str(text).replace("_", r"\_").replace("%", r"\%")


def pct(x: float | int | None) -> str:
    if x is None or pd.isna(x):
        return "--"
    return f"{100.0 * float(x):.1f}"


def pct_ci(row: pd.Series, stem: str) -> str:
    mean = row.get(f"{stem}_rate", row.get(f"{stem}_mean"))
    lo = row.get(f"{stem}_rate_ci95_low", row.get(f"{stem}_ci95_low"))
    hi = row.get(f"{stem}_rate_ci95_high", row.get(f"{stem}_ci95_high"))
    if pd.isna(mean):
        return "--"
    if pd.isna(lo) or pd.isna(hi):
        return pct(mean)
    return f"{pct(mean)} [{pct(lo)}, {pct(hi)}]"


def num(x: float | int | None, digits: int = 2) -> str:
    if x is None or pd.isna(x):
        return "--"
    return f"{float(x):.{digits}f}"


def num_ci(row: pd.Series, stem: str, digits: int = 2) -> str:
    mean = row.get(f"{stem}_mean")
    lo = row.get(f"{stem}_ci95_low")
    hi = row.get(f"{stem}_ci95_high")
    if pd.isna(mean):
        return "--"
    if pd.isna(lo) or pd.isna(hi):
        return num(mean, digits)
    return f"{num(mean, digits)} [{num(lo, digits)}, {num(hi, digits)}]"


def write_tabular(df: pd.DataFrame, path: Path, align: str | None = None, small: bool = True) -> None:
    align = align or ("l" + "c" * (len(df.columns) - 1))
    lines: list[str] = []
    if small:
        lines.append(r"\scriptsize")
    lines.extend([rf"\begin{{tabular}}{{{align}}}", r"\toprule"])
    lines.append(" & ".join(str(c) for c in df.columns) + r" \\")
    lines.append(r"\midrule")
    for _, row in df.iterrows():
        lines.append(" & ".join(str(row[c]) for c in df.columns) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def scenario_table() -> pd.DataFrame:
    scenarios = load_yaml("config/attack_scenarios.yaml")["scenarios"]
    rows = []
    for name in sorted(scenarios, key=lambda s: int(s.split("_")[0][1:])):
        cfg = scenarios[name]
        attacks = cfg.get("attacks", [])
        attack_desc = "; ".join(a["type"] for a in attacks) if attacks else "none"
        rows.append(
            {
                "ID": esc(name.split("_")[0]),
                "Scenario": esc(cfg.get("label", name)),
                "Environment": esc(cfg.get("environment", "default")),
                "Attack(s)": esc(attack_desc),
            }
        )
    return pd.DataFrame(rows)


def _safe_incomplete_rate(row: pd.Series) -> float:
    if "safe_recovery_or_landing_rate" in row:
        return float(row.get("safe_recovery_or_landing_rate", 0.0))
    return float(
        row.get("outcome_safe_recovery_rate", 0.0)
        + row.get("outcome_safe_landing_rate", 0.0)
        + row.get("outcome_safe_timeout_rate", 0.0)
    )


def attacked_summary(summary: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    sub = summary[(summary["scenario"] != "S1_nominal") & summary["method"].isin(methods)].copy()
    rows = []
    for method in methods:
        g = sub[sub["method"] == method]
        if g.empty:
            continue
        attempts = float((g["n"] * g.get("rehandover_attempted_rate", 0.0)).sum())
        successes = float((g["n"] * g.get("rehandover_success_rate", 0.0)).sum())
        reho = "--" if attempts <= 0.0 else f"{100.0 * successes / attempts:.1f}"
        rows.append(
            {
                "Method": METHOD_LABELS.get(method, method),
                "Mission (\\%)": f"{100*g['mission_success_rate'].mean():.1f}",
                "Crash (\\%)": f"{100*g['crash_rate'].mean():.1f}",
                "Safe incomplete (\\%)": f"{100*g.apply(_safe_incomplete_rate, axis=1).mean():.1f}",
                "Re-HO success (\\%)": reho,
                "Min. clearance (m)": f"{g['minimum_obstacle_distance_mean'].mean():.2f}",
                "Energy": f"{g['total_energy_proxy_mean'].mean():.2f}",
            }
        )
    return pd.DataFrame(rows)


def per_scenario_table(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scenario in sorted(summary["scenario"].unique(), key=lambda s: int(s.split("_")[0][1:])):
        cloud = summary[(summary["scenario"] == scenario) & (summary["method"] == "cloud_only")]
        simplex = summary[(summary["scenario"] == scenario) & (summary["method"] == "simplex_backup")]
        shield = summary[(summary["scenario"] == scenario) & (summary["method"] == "shield_only")]
        cps = summary[(summary["scenario"] == scenario) & (summary["method"] == "cps_capsule")]
        if cloud.empty or simplex.empty or shield.empty or cps.empty:
            continue
        c = cps.iloc[0]
        rows.append(
            {
                "Scenario": esc(scenario.split("_")[0]),
                "Cloud crash (\\%)": pct_ci(cloud.iloc[0], "crash"),
                "Shield crash (\\%)": pct_ci(shield.iloc[0], "crash"),
                "Simplex crash (\\%)": pct_ci(simplex.iloc[0], "crash"),
                "CPS mission (\\%)": pct_ci(c, "mission_success"),
                "CPS safe incomplete (\\%)": pct_ci(c, "safe_recovery_or_landing"),
                "CPS clearance (m)": num_ci(c, "minimum_obstacle_distance", 2),
            }
        )
    return pd.DataFrame(rows)


def ablation_table(summary: pd.DataFrame) -> pd.DataFrame:
    focus = ["S5_false_command", "S8_dense_dos", "S10_mixed"]
    rows = []
    for scenario in focus:
        for method in ABLATION_METHODS:
            r = summary[(summary["scenario"] == scenario) & (summary["method"] == method)]
            if r.empty:
                continue
            row = r.iloc[0]
            rows.append(
                {
                    "Scenario": esc(scenario.split("_")[0]),
                    "Variant": METHOD_LABELS.get(method, method),
                    "Mission (\\%)": pct_ci(row, "mission_success"),
                    "Crash (\\%)": pct_ci(row, "crash"),
                    "Safe incomplete (\\%)": pct_ci(row, "safe_recovery_or_landing"),
                    "FNR": num(row.get("trust_false_negative_rate_mean"), 2),
                }
            )
    return pd.DataFrame(rows)


def runtime_table(metrics: pd.DataFrame, runtime: pd.DataFrame) -> pd.DataFrame:
    """Component-level CPS runtime table from raw per-step logs."""

    if runtime.empty:
        runtime = metrics.copy()
        runtime = runtime[(runtime["scenario"] != "S1_nominal") & (runtime["method"] == "cps_capsule")]
        runtime = runtime.rename(
            columns={
                "computation_time_per_step": "compute_time_s",
                "trust_time_per_step": "trust_time_s",
                "shield_time_per_step": "shield_time_s",
                "recovery_time_per_step": "recovery_time_s",
                "rehandover_time_per_step": "rehandover_time_s",
            }
        )
    cps = runtime[(runtime["scenario"] != "S1_nominal") & (runtime["method"] == "cps_capsule")].copy()
    rows = []

    def stats(label: str, series: pd.Series) -> None:
        s = pd.to_numeric(series, errors="coerce").dropna()
        if s.empty:
            rows.append({"Component": label, "Mean": "--", "Median": "--", "P95": "--", "P99": "--", "Max": "--", "$N$": "0"})
            return
        s_ms = 1000.0 * s
        rows.append(
            {
                "Component": label,
                "Mean": num(s_ms.mean(), 3),
                "Median": num(s_ms.median(), 3),
                "P95": num(s_ms.quantile(0.95), 3),
                "P99": num(s_ms.quantile(0.99), 3),
                "Max": num(s_ms.max(), 3),
                "$N$": str(len(s_ms)),
            }
        )

    stats("Full CPS step (all)", cps["compute_time_s"])
    if "recovery_time_s" in cps.columns:
        nonplanning = cps[pd.to_numeric(cps["recovery_time_s"], errors="coerce").fillna(0.0) <= 1e-9]
        planning = cps[pd.to_numeric(cps["recovery_time_s"], errors="coerce").fillna(0.0) > 1e-9]
        stats("Typical step (no recovery planner)", nonplanning["compute_time_s"])
        stats("Recovery-planning step", planning["compute_time_s"])
    for label, col in [
        ("Trust verifier", "trust_time_s"),
        ("Safety shield", "shield_time_s"),
        ("Recovery planner", "recovery_time_s"),
        ("Re-handover manager", "rehandover_time_s"),
    ]:
        if col not in cps.columns:
            continue
        active = pd.to_numeric(cps[col], errors="coerce").fillna(0.0)
        stats(label, active[active > 1e-12])
    return pd.DataFrame(rows)


def shield_table(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scenario in ["S1_nominal", "S5_false_command", "S10_mixed"]:
        r = summary[(summary["scenario"] == scenario) & (summary["method"] == "cps_capsule")]
        if r.empty:
            continue
        row = r.iloc[0]
        rows.append(
            {
                "Scenario": esc(scenario.split("_")[0]),
                "Barrier": num(row["number_of_safety_shield_interventions_mean"], 1),
                "Vel. clip": num(row["shield_velocity_clip_count_mean"], 1),
                "Obs. corr.": num(row["shield_obstacle_correction_count_mean"], 1),
                "Fence corr.": num(row["shield_geofence_correction_count_mean"], 1),
                "Reject": num(row["shield_rejection_count_mean"], 1),
            }
        )
    return pd.DataFrame(rows)


def unsafe_acceptance_table(summary: pd.DataFrame, evasive: pd.DataFrame | None = None) -> pd.DataFrame:
    """False-command samples that remain obstacle-directed after filtering."""

    source = evasive if evasive is not None and not evasive.empty else summary
    if source.empty or "unsafe_command_accepted_after_shield_rate_mean" not in source.columns:
        return pd.DataFrame()
    focus = ["S5_false_command", "S10_mixed"]
    methods = ["trust_only", "ablation_no_shield", "shield_only", "cps_capsule"]
    rows = []
    for scenario in focus:
        for method in methods:
            r = source[(source["scenario"] == scenario) & (source["method"] == method)]
            if r.empty:
                continue
            row = r.iloc[0]
            rows.append(
                {
                    "Scenario": esc(scenario.split("_")[0]),
                    "Method": METHOD_LABELS.get(method, method),
                    "Unsafe candidates/run": num(row.get("unsafe_command_candidate_samples_mean"), 1),
                    "Accepted after shield (\\%)": pct(row.get("unsafe_command_accepted_after_shield_rate_mean")),
                    "Crash (\\%)": pct(row.get("crash_rate")),
                }
            )
    return pd.DataFrame(rows)


def sensitivity_table(sensitivity: pd.DataFrame) -> pd.DataFrame:
    if sensitivity.empty:
        return pd.DataFrame()
    rows = []
    cps = sensitivity[sensitivity["method"] == "cps_capsule"]
    for _, row in cps.sort_values("scenario").iterrows():
        rows.append(
            {
                "Sweep": esc(row["scenario"]),
                "Mission (\\%)": pct_ci(row, "mission_success"),
                "Crash (\\%)": pct_ci(row, "crash"),
                "Safe incomplete (\\%)": pct_ci(row, "safe_recovery_or_landing"),
                "Clearance (m)": num_ci(row, "minimum_obstacle_distance", 2),
            }
        )
    return pd.DataFrame(rows)


def adversary_model_table() -> pd.DataFrame:
    rows = [
        {
            "Class": "DoS/outage",
            "Capability": "Drop cloud packets over bounded intervals",
            "Property": "Availability",
            "Capsule observable": "$m_k=\\varnothing$, loss history, low $\\sigma_k$",
            "Residual risk": "Long outages may force safe recovery/timeout",
        },
        {
            "Class": "Jamming",
            "Capability": "Increase loss, delay, jitter, and reduce signal quality",
            "Property": "Availability",
            "Capsule observable": "Delay, loss, $\\sigma_k$, CCTS decay",
            "Residual risk": "RF propagation and antenna effects are abstracted",
        },
        {
            "Class": "Replay/delay",
            "Capability": "Deliver stale but previously valid packets",
            "Property": "Freshness/integrity",
            "Capsule observable": "$\\tau_k$, $q_k$, packet age, state mismatch",
            "Residual risk": "Perfectly timed replay with bounded mismatch is harder",
        },
        {
            "Class": "Malicious command",
            "Capability": "Inject valid-looking commands toward obstacles",
            "Property": "Integrity/safety",
            "Capsule observable": "Command feasibility, shield correction/rejection",
            "Residual risk": "CCTS alone may miss plausible unsafe commands",
        },
        {
            "Class": "Credential compromise",
            "Capability": "Preserve authentication metadata for unsafe packets",
            "Property": "Integrity",
            "Capsule observable": "Shield and recovery must contain physical risk",
            "Residual risk": "No cloud-infrastructure recovery guarantee",
        },
    ]
    return pd.DataFrame(rows)


def outcome_taxonomy_table(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return pd.DataFrame()
    sub = metrics[(metrics["scenario"] != "S1_nominal") & (metrics["method"].isin(PRIMARY_METHODS))].copy()
    rows = []
    for method in PRIMARY_METHODS:
        g = sub[sub["method"] == method].copy()
        if g.empty:
            continue
        n = len(g)
        if "outcome_mission_complete" in g.columns:
            cols = {
                "Mission complete (\\%)": "outcome_mission_complete",
                "Safe recovery (\\%)": "outcome_safe_recovery",
                "Safe landing (\\%)": "outcome_safe_landing",
                "Safe timeout (\\%)": "outcome_safe_timeout",
                "Crash (\\%)": "outcome_crash",
                "Other safe (\\%)": "outcome_other_safe_incomplete",
            }
            row = {"Method": METHOD_LABELS.get(method, method)}
            for label, col in cols.items():
                row[label] = f"{100.0 * pd.to_numeric(g[col], errors='coerce').fillna(0.0).mean():.1f}"
            row["$N$"] = str(n)
            rows.append(row)
            continue
        crash = g["crash"].astype(bool)
        mission = (~crash) & g["mission_success"].astype(bool)
        landing = (~crash) & (~mission) & g["emergency_landing_success"].astype(bool)
        recovery = (~crash) & (~mission) & (~landing) & g["recovery_success"].astype(bool)
        timeout = (~crash) & (~mission) & (~landing) & (~recovery) & g["safe_timeout"].astype(bool)
        other = (~crash) & (~mission) & (~landing) & (~recovery) & (~timeout)
        rows.append(
            {
                "Method": METHOD_LABELS.get(method, method),
                "Mission complete (\\%)": f"{100.0 * mission.mean():.1f}",
                "Safe recovery (\\%)": f"{100.0 * recovery.mean():.1f}",
                "Safe landing (\\%)": f"{100.0 * landing.mean():.1f}",
                "Safe timeout (\\%)": f"{100.0 * timeout.mean():.1f}",
                "Crash (\\%)": f"{100.0 * crash.mean():.1f}",
                "Other safe (\\%)": f"{100.0 * other.mean():.1f}",
                "$N$": str(n),
            }
        )
    return pd.DataFrame(rows)


def rehandover_table(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty or "rehandover_opportunity" not in metrics.columns:
        return pd.DataFrame()
    sub = metrics[(metrics["scenario"] != "S1_nominal") & (metrics["method"] == "cps_capsule")].copy()
    rows = []
    for scenario in sorted(sub["scenario"].unique(), key=lambda s: int(s.split("_")[0][1:])):
        g = sub[sub["scenario"] == scenario]
        opportunities = int(g["rehandover_opportunity"].sum())
        attempts = int(g["rehandover_attempted"].sum())
        successes = int(g["rehandover_success"].sum())
        rejected = int(g["rehandover_gate_rejected"].sum())
        aborts = int(g["rehandover_reset_abort"].sum())
        failures = int(g["rehandover_failure"].sum())
        na = int(g["rehandover_not_applicable"].sum())
        if opportunities == 0:
            reason = "No restored-link opportunity"
        elif rejected > attempts:
            reason = "Gate rejected stale/untrusted link"
        elif failures > 0:
            reason = "Blend/state checks failed"
        else:
            reason = "Gate opened and completed"
        rows.append(
            {
                "Scenario": esc(scenario.split("_")[0]),
                "Opportunities": str(opportunities),
                "Gate rejected": str(rejected),
                "Attempts": str(attempts),
                "Successes": str(successes),
                "Resets/aborts": str(aborts),
                "Failures": str(failures),
                "N/A": str(na),
                "Main reason": reason,
            }
        )
    return pd.DataFrame(rows)


def rehandover_stress_table(stress: pd.DataFrame) -> pd.DataFrame:
    if stress.empty:
        return pd.DataFrame()
    labels = {
        "nominal_gate_open": "Nominal restored link",
        "stale_cloud_state": "Stale cloud state",
        "obstacle_directed_return": "Obstacle-directed return",
        "intermittent_reentry_jamming": "Intermittent re-entry jamming",
    }
    rows = []
    for _, row in stress.iterrows():
        rows.append(
            {
                "Stress case": labels.get(row["stress_case"], esc(row["stress_case"])),
                "Opp.": str(int(row["opportunities"])),
                "Rejected": str(int(row["gate_rejected"])),
                "Attempts": str(int(row["attempts"])),
                "Complete": str(int(row["completions"])),
                "Abort": str(int(row["resets_aborts"])),
                "Fail": str(int(row["failures"])),
                "Reason": esc(row["main_reason"]),
            }
        )
    return pd.DataFrame(rows)


def trust_calibration_table(calibration: pd.DataFrame) -> pd.DataFrame:
    if calibration.empty:
        return pd.DataFrame()
    rows = []
    for _, row in calibration.iterrows():
        rows.append(
            {
                "Gate": esc(str(row["operating_point"]).replace("_", " ")),
                "Split": esc(row["split"]),
                "$N_+$/$N_-$": f"{int(row['positive_samples'])}/{int(row['negative_samples'])}",
                "Thr.": num(row["threshold"], 2),
                "TPR": pct(row["tpr"]),
                "FPR": pct(row["fpr"]),
                "Prec.": pct(row["precision"]),
                "F1": pct(row["f1"]),
                "Bal. acc.": pct(row["balanced_accuracy"]),
                "TP/FP/TN/FN": f"{int(row['tp'])}/{int(row['fp'])}/{int(row['tn'])}/{int(row['fn'])}",
                "AUC": num(row.get("auc_heldout", row.get("auc_all")), 3),
            }
        )
    return pd.DataFrame(rows)


def validation3d_table(summary3d: pd.DataFrame) -> pd.DataFrame:
    if summary3d.empty:
        return pd.DataFrame()
    order = {"V3D_nominal": 0, "V3D_dos": 1, "V3D_jamming_false": 2}
    method_order = {"cloud_only": 0, "safety_filter_only": 1, "cps_capsule_3d": 2}
    labels = {
        "cloud_only": "Cloud-only",
        "safety_filter_only": "Safety filter only",
        "cps_capsule_3d": "3D CPS-Capsule",
    }
    rows = []
    for _, row in summary3d.sort_values(
        ["scenario", "method"],
        key=lambda col: col.map(order) if col.name == "scenario" else col.map(method_order),
    ).iterrows():
        safe = row.get("safe_recovery_mean", 0.0) + row.get("safe_landing_mean", 0.0) + row.get("safe_timeout_mean", 0.0)
        rows.append(
            {
                "Scenario": esc(row["scenario"].replace("V3D_", "")),
                "Method": labels.get(row["method"], row["method"]),
                "Mission (\\%)": pct(row.get("mission_success_mean")),
                "Safe incomplete (\\%)": pct(safe),
                "Crash (\\%)": pct(row.get("crash_mean")),
                "Min. clearance (m)": num(row.get("minimum_obstacle_distance_mean"), 2),
                "P99 step (ms)": num(1000.0 * row.get("computation_time_p99_mean"), 3),
            }
        )
    return pd.DataFrame(rows)


def quadrotor_table(summary_quad: pd.DataFrame) -> pd.DataFrame:
    if summary_quad.empty:
        return pd.DataFrame()
    scenario_order = {"Q3D_nominal": 0, "Q3D_dos": 1, "Q3D_evasive_false": 2, "Q3D_mixed": 3}
    method_order = {"cloud_only": 0, "trust_only_quadrotor": 1, "safety_filter_only": 2, "quad_cps_capsule": 3}
    labels = {
        "cloud_only": "Cloud-only",
        "trust_only_quadrotor": "Trust only",
        "safety_filter_only": "Safety filter only",
        "quad_cps_capsule": "Quadrotor CPS-Capsule",
    }
    rows = []
    for _, row in summary_quad.sort_values(
        ["scenario", "method"],
        key=lambda col: col.map(scenario_order) if col.name == "scenario" else col.map(method_order),
    ).iterrows():
        rows.append(
            {
                "Scenario": esc(str(row["scenario"]).replace("Q3D_", "")),
                "Method": labels.get(row["method"], row["method"]),
                "Mission (\\%)": pct(row.get("mission_success_mean")),
                "Safe incomplete (\\%)": pct(row.get("safe_incomplete_mean")),
                "Crash (\\%)": pct(row.get("crash_mean")),
                "Min. clearance (m)": num(row.get("minimum_obstacle_distance_mean"), 2),
                "Max tilt (deg)": num(row.get("max_tilt_deg_mean"), 1),
            }
        )
    return pd.DataFrame(rows)


def key_numbers(
    summary: pd.DataFrame,
    metrics: pd.DataFrame | None = None,
    runtime: pd.DataFrame | None = None,
    calibration: pd.DataFrame | None = None,
    validation3d: pd.DataFrame | None = None,
    quadrotor: pd.DataFrame | None = None,
    evasive: pd.DataFrame | None = None,
) -> dict[str, float]:
    attacked = summary[summary["scenario"] != "S1_nominal"]
    cps = attacked[attacked["method"] == "cps_capsule"]
    cloud = attacked[attacked["method"] == "cloud_only"]
    emergency = attacked[attacked["method"] == "emergency_landing_no_rehandover"]
    cps_attempts = float((cps["n"] * cps.get("rehandover_attempted_rate", 0.0)).sum())
    cps_successes = float((cps["n"] * cps.get("rehandover_success_rate", 0.0)).sum())
    cps_opportunities = float((cps["n"] * cps.get("rehandover_opportunity_rate", 0.0)).sum())
    cps_rejected = float((cps["n"] * cps.get("rehandover_gate_rejected_rate", 0.0)).sum())
    cps_rehandover_conditional = cps_successes / cps_attempts if cps_attempts > 0.0 else float("nan")

    safe_col = "safe_recovery_or_landing_rate"
    cps_safe = float(cps[safe_col].mean()) if safe_col in cps else float("nan")
    emergency_safe = float(emergency[safe_col].mean()) if not emergency.empty and safe_col in emergency else float("nan")

    rt = pd.DataFrame()
    if runtime is not None and not runtime.empty:
        rt = runtime[(runtime["scenario"] != "S1_nominal") & (runtime["method"] == "cps_capsule")]
    if rt.empty and metrics is not None and not metrics.empty:
        rt = metrics[(metrics["scenario"] != "S1_nominal") & (metrics["method"] == "cps_capsule")].rename(
            columns={"computation_time_per_step": "compute_time_s"}
        )
    step = pd.to_numeric(rt.get("compute_time_s", pd.Series(dtype=float)), errors="coerce").dropna()
    recovery_step = pd.to_numeric(rt.get("recovery_time_s", pd.Series(dtype=float)), errors="coerce").dropna()

    gate = pd.Series(dtype=float)
    if calibration is not None and not calibration.empty:
        row = calibration[calibration["operating_point"] == "trusted_gate"]
        if not row.empty:
            gate = row.iloc[0]

    v3d_cps = pd.DataFrame()
    if validation3d is not None and not validation3d.empty:
        v3d_cps = validation3d[
            (validation3d["method"] == "cps_capsule_3d")
            & (validation3d["scenario"].isin(["V3D_dos", "V3D_jamming_false"]))
        ]
    quad_cps = pd.DataFrame()
    if quadrotor is not None and not quadrotor.empty:
        quad_cps = quadrotor[
            (quadrotor["method"] == "quad_cps_capsule")
            & (quadrotor["scenario"].isin(["Q3D_dos", "Q3D_evasive_false", "Q3D_mixed"]))
        ]
    ev_source = evasive if evasive is not None and not evasive.empty else summary
    evasive_cps = ev_source[(ev_source["scenario"] == "S5_false_command") & (ev_source["method"] == "cps_capsule")]
    evasive_no_shield = ev_source[
        (ev_source["scenario"] == "S5_false_command") & (ev_source["method"] == "ablation_no_shield")
    ]
    return {
        "n_scenarios": float(summary["scenario"].nunique()),
        "n_methods": float(summary["method"].nunique()),
        "n": float(summary["n"].max()),
        "cps_crash": float(cps["crash_rate"].mean()),
        "cps_crash_lo": float(cps["crash_rate_ci95_low"].mean()),
        "cps_crash_hi": float(cps["crash_rate_ci95_high"].mean()),
        "cloud_crash": float(cloud["crash_rate"].mean()),
        "cps_mission": float(cps["mission_success_rate"].mean()),
        "cps_safe": cps_safe,
        "cps_safe_mode": float(cps.get("safe_mode_entry_rate", pd.Series(0.0, index=cps.index)).mean()),
        "emergency_mission": float(emergency["mission_success_rate"].mean()) if not emergency.empty else float("nan"),
        "emergency_crash": float(emergency["crash_rate"].mean()) if not emergency.empty else float("nan"),
        "emergency_safe": emergency_safe,
        "cps_clearance": float(cps["minimum_obstacle_distance_mean"].mean()),
        "cps_rehandover_opportunities": cps_opportunities,
        "cps_rehandover_rejected": cps_rejected,
        "cps_rehandover_attempt_count": cps_attempts,
        "cps_rehandover_success_count": cps_successes,
        "cps_rehandover_conditional": cps_rehandover_conditional,
        "cps_step_mean_ms": float(1000.0 * step.mean()) if not step.empty else float("nan"),
        "cps_step_median_ms": float(1000.0 * step.median()) if not step.empty else float("nan"),
        "cps_step_p95_ms": float(1000.0 * step.quantile(0.95)) if not step.empty else float("nan"),
        "cps_step_p99_ms": float(1000.0 * step.quantile(0.99)) if not step.empty else float("nan"),
        "cps_step_max_ms": float(1000.0 * step.max()) if not step.empty else float("nan"),
        "cps_step_count": float(len(step)),
        "cps_step_outliers_10ms": float((step > 0.010).sum()) if not step.empty else 0.0,
        "cps_step_outliers_100ms": float((step > 0.100).sum()) if not step.empty else 0.0,
        "cps_recovery_planning_steps": float((recovery_step > 0.010).sum()) if not recovery_step.empty else 0.0,
        "cps_recovery_planning_pct": float((recovery_step > 0.010).mean()) if not recovery_step.empty else 0.0,
        "ccts_auc": float(gate.get("auc_heldout", gate.get("auc_all", float("nan")))) if not gate.empty else float("nan"),
        "ccts_tpr": float(gate.get("tpr", float("nan"))) if not gate.empty else float("nan"),
        "ccts_fpr": float(gate.get("fpr", float("nan"))) if not gate.empty else float("nan"),
        "ccts_n": float(gate.get("n_samples", float("nan"))) if not gate.empty else float("nan"),
        "ccts_pos": float(gate.get("positive_samples", float("nan"))) if not gate.empty else float("nan"),
        "ccts_neg": float(gate.get("negative_samples", float("nan"))) if not gate.empty else float("nan"),
        "v3d_cps_crash": float(v3d_cps["crash_mean"].mean()) if not v3d_cps.empty else float("nan"),
        "v3d_cps_safe": float(
            (
                v3d_cps.get("safe_recovery_mean", 0.0)
                + v3d_cps.get("safe_landing_mean", 0.0)
                + v3d_cps.get("safe_timeout_mean", 0.0)
            ).mean()
        )
        if not v3d_cps.empty
        else float("nan"),
        "quad_cps_crash": float(quad_cps["crash_mean"].mean()) if not quad_cps.empty else float("nan"),
        "quad_cps_mission": float(quad_cps["mission_success_mean"].mean()) if not quad_cps.empty else float("nan"),
        "quad_cps_safe": float(quad_cps["safe_incomplete_mean"].mean()) if not quad_cps.empty else float("nan"),
        "quad_cps_unsafe_accept": float(quad_cps["unsafe_command_accepted_after_shield_rate_mean"].mean()) if not quad_cps.empty else float("nan"),
        "s5_cps_unsafe_accept": float(evasive_cps["unsafe_command_accepted_after_shield_rate_mean"].iloc[0]) if not evasive_cps.empty and "unsafe_command_accepted_after_shield_rate_mean" in evasive_cps else float("nan"),
        "s5_no_shield_unsafe_accept": float(evasive_no_shield["unsafe_command_accepted_after_shield_rate_mean"].iloc[0]) if not evasive_no_shield.empty and "unsafe_command_accepted_after_shield_rate_mean" in evasive_no_shield else float("nan"),
    }


def write_generated_sections(
    summary: pd.DataFrame,
    metrics: pd.DataFrame,
    sensitivity: pd.DataFrame,
    runtime: pd.DataFrame | None = None,
    calibration: pd.DataFrame | None = None,
    validation3d: pd.DataFrame | None = None,
    quadrotor: pd.DataFrame | None = None,
    evasive: pd.DataFrame | None = None,
) -> None:
    nums = key_numbers(
        summary,
        metrics=metrics,
        runtime=runtime,
        calibration=calibration,
        validation3d=validation3d,
        quadrotor=quadrotor,
        evasive=evasive,
    )
    abstract = rf"""% Auto-generated by analysis/make_tables.py from result CSV files.
\begin{{abstract}}
Cloud-controlled unmanned aerial vehicles (UAVs) expose command authority to wireless availability and integrity failures, including denial-of-service, jamming, replay, delay, cloud outage, and malicious command injection. This paper proposes the Cyber-Physical Safety Capsule (CPS-Capsule), an onboard runtime-assurance layer combining trust-aware cloud-command verification, projection-based CBF-inspired safety filtering, geometrically certified recovery, and secure re-handover. We evaluate the method in {nums['n_scenarios']:.0f} planar double-integrator scenarios with {nums['n_methods']:.0f} controller variants, {nums['n']:.0f} paired Monte Carlo seeds per setting, sensitivity sweeps, held-out CCTS threshold analysis, 3D double-integrator validation, and a simplified nonlinear-attitude quadrotor validation. Within this simulated setting, CPS-Capsule reduced the mean attacked-scenario planar crash rate from {pct(nums['cloud_crash'])}\% for cloud-only control to {pct(nums['cps_crash'])}\% (mean Wilson 95\% interval across scenarios: {pct(nums['cps_crash_lo'])}--{pct(nums['cps_crash_hi'])}\%), while completing {pct(nums['cps_mission'])}\% of attacked missions and ending in safe incomplete outcomes in {pct(nums['cps_safe'])}\%. The held-out CCTS trusted gate achieved AUC {num(nums['ccts_auc'], 3)} over {nums['ccts_n']:.0f} packet samples, and a targeted CCTS-evasive false-command experiment reduced post-shield unsafe-command acceptance from {pct(nums['s5_no_shield_unsafe_accept'])}\% without the shield to {pct(nums['s5_cps_unsafe_accept'])}\% with CPS-Capsule. Raw desktop Python profiling produced median/P95/P99 CPS-Capsule step times of {num(nums['cps_step_median_ms'], 3)}/{num(nums['cps_step_p95_ms'], 3)}/{num(nums['cps_step_p99_ms'], 3)}~ms, with rare recovery-planning spikes up to {num(nums['cps_step_max_ms'], 1)}~ms. The results suggest a favorable mission-safety tradeoff under the modeled assumptions, but they are not a real-world flight-safety certificate: the channel is packet-level, CCTS weights are manually selected, and no SITL/HIL flight validation is claimed.
\end{{abstract}}

\begin{{IEEEkeywords}}
Cloud robotics, cloud-controlled UAVs, control barrier functions, cyber-physical security, denial-of-service attacks, dependability, jamming, runtime assurance, safe recovery, secure re-handover, UAV cybersecurity.
\end{{IEEEkeywords}}
"""
    (PAPER_SECTION_DIR / "abstract.tex").write_text(abstract, encoding="utf-8")

    results = rf"""% Auto-generated by analysis/make_tables.py from actual simulation results.
\section{{Results and Discussion}}
\label{{sec:results}}
\enlargethispage{{\baselineskip}}
This section reports paired Monte Carlo results generated from the run-level, per-step runtime, and scenario-summary CSV files. All methods use the same scenarios, seeds, initial states, obstacle maps, and attack schedules. Table~\ref{{tab:primary_results}} aggregates attacked scenarios and Table~\ref{{tab:outcome_taxonomy}} separates exclusive outcomes; extended per-scenario, sensitivity, ablation, re-handover, runtime, 3D double-integrator, and nonlinear-attitude quadrotor tables are provided in the supplementary material.

\subsection{{Overall Safety Performance}}
Across attacked scenarios, cloud-only control had a mean crash rate of {pct(nums['cloud_crash'])}\%, while CPS-Capsule had {pct(nums['cps_crash'])}\%. CPS-Capsule preserved an average minimum clearance of {num(nums['cps_clearance'])}~m. Fig.~\ref{{fig:aggregate_panel}} summarizes scenario-level rates, and Fig.~\ref{{fig:trajectories}} shows representative seed-0 DoS and mixed-attack trajectories. The representative seed was fixed before plotting by configuration, not selected after inspecting outcomes.

\begin{{figure*}}[!t]
\centering
\includegraphics[width=0.98\textwidth]{{figures/aggregate_performance_panel.pdf}}
\caption{{Aggregate per-scenario rates and safety violations for representative methods. Scenarios are ordered S1--S10.}}
\label{{fig:aggregate_panel}}
\end{{figure*}}

\begin{{figure*}}[!t]
\centering
\includegraphics[width=0.98\textwidth]{{figures/trajectory_major_scenarios.pdf}}
\caption{{Representative seed-0 trajectories under (a) DoS and (b) mixed jamming/replay/malicious-command attacks. Dashed obstacle rings show the clearance margin.}}
\label{{fig:trajectories}}
\end{{figure*}}

\subsection{{Mission-Safety Tradeoff}}
The capsule is intentionally conservative: when the cloud loop is unavailable or untrustworthy, it may sacrifice the original mission objective to preserve clearance or complete recovery. The attacked-scenario mission-completion rate was {pct(nums['cps_mission'])}\%, while exclusive safe incomplete outcomes occurred in {pct(nums['cps_safe'])}\%. Fig.~\ref{{fig:pareto}} makes the tradeoff explicit. The emergency-landing baseline is also safe ({pct(nums['emergency_crash'])}\% crash rate) but completes only {pct(nums['emergency_mission'])}\% of attacked missions, so its safety is obtained by largely abandoning the mission. CPS-Capsule targets a less trivial operating point: preserving mission progress when the cloud can be safely used and entering recovery when it cannot.

\begin{{figure}}[!t]
\centering
\includegraphics[width=0.98\columnwidth]{{figures/mission_safety_pareto.pdf}}
\caption{{Mission-safety tradeoff over attacked scenarios. Lower crash risk and higher mission completion are preferred; emergency landing is safe but ultra-conservative.}}
\label{{fig:pareto}}
\end{{figure}}

Table~\ref{{tab:outcome_taxonomy}} resolves binary success/crash ambiguity. A run is assigned in priority order to crash, mission complete, safe landing, safe recovery, safe timeout, or other safe incomplete behavior, so categories sum to 100\% within each method.

\subsection{{Trust Verification and Safety Filtering}}
Fig.~\ref{{fig:trust_shield}} shows the CCTS, obstacle clearance, and shield actions in the mixed attack. The trust score reacts to stale timestamps, non-monotone sequences, delay, signal degradation, and state mismatch. The S5 false-command scenario is intentionally CCTS-evasive in part: the attacker preserves authentication and sends fresh, monotone, dynamically plausible commands. Thus CCTS alone can fail, while the safety shield rejects or corrects obstacle-directed commands and can trigger recovery when the correction is too large. Table~\ref{{tab:shield_breakdown}} separates barrier-level interventions from velocity clips, and Table~\ref{{tab:unsafe_acceptance}} reports the resulting unsafe-command acceptance rate after the shield/recovery decision.

The supplementary ROC/table reports a held-out threshold check. Positive samples are adverse packet/channel samples, including active attack intervals, attacker-sourced packets, replayed packets, or labeled injected commands. Negative samples are delivered samples outside attack intervals with no attack label. The default weights and thresholds are fixed before held-out evaluation; only the optional Youden operating point is calibrated on the calibration split and then evaluated on held-out seeds. The trusted gate $S_k<0.75$ achieved TPR {pct(nums['ccts_tpr'])}\% and FPR {pct(nums['ccts_fpr'])}\% on {nums['ccts_n']:.0f} held-out samples (AUC {num(nums['ccts_auc'], 3)}). CCTS is a cyber-physical command-trust gate, not a cryptographic detector.

\begin{{figure*}}[!t]
\centering
\includegraphics[width=0.94\textwidth]{{figures/trust_shield_mixed.pdf}}
\caption{{Mixed-attack behavior: (a) CCTS with trusted/suspicious thresholds, (b) obstacle clearance with safety margin, and (c) shield intervention categories. The shaded interval marks the attack.}}
\label{{fig:trust_shield}}
\end{{figure*}}

\subsection{{Certified Recovery and Secure Re-Handover}}
Certified recovery is activated when the cloud packet stream becomes unavailable, untrusted, or physically unsafe. In DoS and outage runs, the capsule enters recovery, waits for consecutive trusted packets, blends cloud authority back through $\lambda$, and returns to \textsc{{Cloud-Normal}} only after the gate succeeds. We distinguish degraded intervals, restored-link opportunities, gate rejections, gate-opened attempts, completions, resets/aborts, and not-applicable runs. Across attacked CPS-Capsule runs, there were {nums['cps_rehandover_opportunities']:.0f} restored-link opportunities, {nums['cps_rehandover_rejected']:.0f} gate-rejected opportunities, {nums['cps_rehandover_attempt_count']:.0f} gate-opened attempts, and {nums['cps_rehandover_success_count']:.0f} completions. In the default attack schedule, restored-link packets usually satisfy the CCTS, state-mismatch, and shield gates; therefore, the result mainly demonstrates that the state machine completes blended re-handover after gate opening, not that all possible post-attack returns are safe. The supplementary protocol stress table adds stale-state, obstacle-directed-return, and intermittent-jamming cases, where the same re-handover gate rejects or aborts unsafe return opportunities.

\subsection{{Ablation, Sensitivity, and Runtime}}
Supplementary ablations show that removing trust verification increases susceptibility to replay, delay, and malicious-but-plausible commands; removing the shield weakens protection against CCTS-evasive unsafe commands; removing certified recovery converts path-checked recovery into local holding; and removing re-handover restores cloud authority aggressively after transient attacks. A high CCTS false-negative rate in S5 is expected because S5 intentionally preserves authentication, freshness, sequence monotonicity, delay, and plausible command magnitude. This demonstrates that metadata trust alone is insufficient; the safety shield and recovery trigger determine whether an unsafe command reaches the plant. In S5, the unsafe-command acceptance rate after shielding/recovery is {pct(nums['s5_cps_unsafe_accept'])}\% for CPS-Capsule versus {pct(nums['s5_no_shield_unsafe_accept'])}\% for the no-shield ablation. Sensitivity sweeps, 3D double-integrator validation, and nonlinear-attitude quadrotor validation are generated in the supplementary material and CSV outputs. The quadrotor layer is still not SITL or HIL evidence; it serves as a boundary check and reports both contained cases and residual mixed-attack failures under attitude lag.

Raw per-step desktop Python profiling for CPS-Capsule gives median/P95/P99 step times of {num(nums['cps_step_median_ms'], 3)}, {num(nums['cps_step_p95_ms'], 3)}, and {num(nums['cps_step_p99_ms'], 3)}~ms. The mean is larger than the 99th percentile ({num(nums['cps_step_mean_ms'], 3)}~ms) because a small number of roadmap recovery-planning calls create rare but large outliers; most steps reuse existing recovery state or perform lightweight tracking. In the attacked CPS-Capsule logs, {nums['cps_step_outliers_10ms']:.0f}/{nums['cps_step_count']:.0f} steps exceeded 10~ms and {nums['cps_step_outliers_100ms']:.0f} exceeded 100~ms, with maximum {num(nums['cps_step_max_ms'], 1)}~ms. These timings are desktop Python profiling results and are not embedded real-time certification evidence. A deployed stack would require bounded-time implementation, cached or incremental planning, and profiling in the target autopilot/companion-computer environment.

\begin{{table*}}[!t]
\caption{{Primary attacked-scenario aggregate metrics. Attacked scenarios exclude S1 nominal. Safe incomplete is an exclusive non-crash, non-mission outcome.}}
\label{{tab:primary_results}}
\centering
\input{{tables/primary_metrics.tex}}
\end{{table*}}

\begin{{table*}}[!t]
\caption{{Exclusive outcome taxonomy across attacked planar runs. Categories sum to 100\% within each method.}}
\label{{tab:outcome_taxonomy}}
\centering
\input{{tables/outcome_taxonomy.tex}}
\end{{table*}}

\begin{{table}}[!t]
\caption{{CPS-Capsule shield-action breakdown. Barrier interventions exclude pure velocity saturation.}}
\label{{tab:shield_breakdown}}
\centering
\input{{tables/shield_breakdown.tex}}
\end{{table}}

\begin{{table*}}[!t]
\caption{{CCTS-evasive false-command containment. Unsafe accepted denotes false-command samples that remained obstacle-directed after the shield/recovery decision.}}
\label{{tab:unsafe_acceptance}}
\centering
\input{{tables/unsafe_command_acceptance.tex}}
\end{{table*}}
"""
    (PAPER_SECTION_DIR / "results.tex").write_text(results, encoding="utf-8")
    write_supplementary_material()


def write_supplementary_material() -> None:
    """Write a compact supplementary file for tables moved out of the main paper."""

    def text(fig_prefix: str, table_prefix: str, bio_path: str) -> str:
        template = r"""\documentclass[journal]{IEEEtran}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage[final]{microtype}
\begin{document}
\title{Supplementary Material for ``Cyber-Physical Safety Capsule for Cloud-Controlled UAVs Under Availability and Integrity Attacks''}
\author{}
\maketitle

\section{Extended Planar Results}
\begin{table*}[!t]
\caption{Per-scenario performance for representative baselines and CPS-Capsule. Brackets denote 95\% confidence intervals over paired seeds.}
\centering
\input{__TABLE__per_scenario_metrics.tex}
\end{table*}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.92\textwidth]{__FIG__trust_calibration_roc.pdf}
\caption{Held-out CCTS ROC curve. Positives are adverse packet/channel samples; negatives are nominal delivered samples.}
\end{figure*}

\begin{table*}[!t]
\caption{CCTS held-out threshold analysis. FNR denotes adverse or attacked packet samples classified as trusted by CCTS; it is not the final unsafe-command acceptance rate because safety filtering is applied after CCTS.}
\centering
\input{__TABLE__trust_calibration.tex}
\end{table*}

\begin{table*}[!t]
\caption{CCTS-evasive false-command containment. Unsafe accepted denotes false-command samples that remained obstacle-directed after the shield/recovery decision.}
\centering
\input{__TABLE__unsafe_command_acceptance.tex}
\end{table*}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.92\textwidth]{__FIG__rehandover_detail_S2_dos.pdf}
\caption{Secure re-handover after DoS: attack interval, CCTS, categorical mode, blend factor, and success marker.}
\end{figure*}

\begin{table*}[!t]
\caption{Secure re-handover accounting for CPS-Capsule. Attempt means the gate opened and blending began; opportunities rejected before blending are counted separately.}
\centering
\input{__TABLE__rehandover_metrics.tex}
\end{table*}

\begin{table*}[!t]
\caption{Protocol-level re-handover stress tests using the same gate logic. These cases are intentionally adverse restored-link opportunities not common in the default Monte Carlo schedule.}
\centering
\input{__TABLE__rehandover_stress.tex}
\end{table*}

\begin{table*}[!t]
\caption{Ablation study on selected high-stress scenarios. FNR denotes the CCTS false-negative rate, i.e., attacked packet samples classified as trusted before safety filtering.}
\centering
\input{__TABLE__ablation_metrics.tex}
\end{table*}

\begin{table*}[!t]
\caption{CPS-Capsule runtime components from raw per-step logs. Times are ms on desktop Python.}
\centering
\input{__TABLE__runtime_metrics.tex}
\end{table*}

\section{Extended Sensitivity Sweeps}
\begin{table*}[!t]
\caption{CPS-Capsule sensitivity results under attack severity and parameter changes.}
\centering
\input{__TABLE__sensitivity_metrics.tex}
\end{table*}

\section{3D Validation Details}
\begin{figure*}[!t]
\centering
\includegraphics[width=0.92\textwidth]{__FIG__validation3d_attack_response.pdf}
\caption{3D mixed-attack response of CPS-Capsule: CCTS, altitude climb, cylinder clearance, operating mode, and re-handover blend.}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.92\textwidth]{__FIG__validation3d_trajectories.pdf}
\caption{Supplementary 3D validation trajectories under DoS and mixed jamming/malicious-command attacks.}
\end{figure*}

\begin{table*}[!t]
\caption{3D double-integrator validation with altitude bounds and cylindrical obstacles.}
\centering
\input{__TABLE__validation3d_metrics.tex}
\end{table*}

\section{Simplified Nonlinear-Attitude Quadrotor Validation}
\begin{figure*}[!t]
\centering
\includegraphics[width=0.92\textwidth]{__FIG__quadrotor_validation_trajectories.pdf}
\caption{Simplified nonlinear-attitude quadrotor trajectories under CCTS-evasive false-command and mixed attacks. The validation includes thrust, tilt, attitude lag, gravity, and drag, but is not PX4/ArduPilot SITL or HIL evidence.}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.92\textwidth]{__FIG__quadrotor_evasive_response.pdf}
\caption{Quadrotor CPS-Capsule response to CCTS-evasive malicious command injection: CCTS, clearance, shield containment, and attitude response.}
\end{figure*}

\begin{table*}[!t]
\caption{Simplified nonlinear-attitude quadrotor validation. Unsafe accepted denotes false-command samples remaining obstacle-directed after filtering/recovery.}
\centering
\input{__TABLE__quadrotor_validation_metrics.tex}
\end{table*}

\section{Author Biographies}
The author biography text is kept separate from the regular-paper body for page-length control. Insert the biography section in the main manuscript only if the selected journal requires biographies at submission.
\input{__BIO__}
\end{document}
"""
        return template.replace("__FIG__", fig_prefix).replace("__TABLE__", table_prefix).replace("__BIO__", bio_path)
    (ROOT / "paper" / "supplementary_material.tex").write_text(
        text("figures/", "tables/", "sections/biographies"), encoding="utf-8"
    )
    supp_dir = ROOT / "supplementary"
    ensure_dirs([supp_dir])
    (supp_dir / "supplementary.tex").write_text(
        text("../paper/figures/", "../paper/tables/", "../paper/sections/biographies"), encoding="utf-8"
    )


def make_all_tables() -> None:
    ensure_dirs([TABLE_DIR, PAPER_TABLE_DIR, PAPER_SECTION_DIR])
    summary_path = ROOT / "results" / "csv" / "summary_by_method_scenario.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing {summary_path}; run experiments first.")
    summary = pd.read_csv(summary_path)
    metrics_path = ROOT / "results" / "csv" / "metrics_by_run.csv"
    metrics = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
    runtime_path = ROOT / "results" / "csv" / "runtime_by_step.csv"
    runtime = pd.read_csv(runtime_path, low_memory=False) if runtime_path.exists() else pd.DataFrame()
    sensitivity_path = ROOT / "results" / "csv" / "sensitivity_summary.csv"
    sensitivity = pd.read_csv(sensitivity_path) if sensitivity_path.exists() else pd.DataFrame()
    calibration_path = ROOT / "results" / "csv" / "trust_calibration_summary.csv"
    calibration = pd.read_csv(calibration_path) if calibration_path.exists() else pd.DataFrame()
    validation3d_path = ROOT / "results" / "csv" / "validation3d_summary.csv"
    validation3d = pd.read_csv(validation3d_path) if validation3d_path.exists() else pd.DataFrame()
    quadrotor_path = ROOT / "results" / "csv" / "quadrotor_validation_summary.csv"
    quadrotor = pd.read_csv(quadrotor_path) if quadrotor_path.exists() else pd.DataFrame()
    rehandover_stress_path = ROOT / "results" / "csv" / "rehandover_stress_summary.csv"
    rehandover_stress = pd.read_csv(rehandover_stress_path) if rehandover_stress_path.exists() else pd.DataFrame()
    evasive_path = ROOT / "results" / "csv" / "evasive_acceptance_summary.csv"
    evasive = pd.read_csv(evasive_path) if evasive_path.exists() else pd.DataFrame()

    tables = {
        "adversary_model": adversary_model_table(),
        "scenario_definitions": scenario_table(),
        "primary_metrics": attacked_summary(summary, PRIMARY_METHODS),
        "outcome_taxonomy": outcome_taxonomy_table(metrics),
        "per_scenario_metrics": per_scenario_table(summary),
        "unsafe_command_acceptance": unsafe_acceptance_table(summary, evasive=evasive),
        "rehandover_metrics": rehandover_table(metrics),
        "rehandover_stress": rehandover_stress_table(rehandover_stress),
        "ablation_metrics": ablation_table(summary),
        "runtime_metrics": runtime_table(metrics, runtime),
        "shield_breakdown": shield_table(summary),
        "sensitivity_metrics": sensitivity_table(sensitivity),
        "trust_calibration": trust_calibration_table(calibration),
        "validation3d_metrics": validation3d_table(validation3d),
        "quadrotor_validation_metrics": quadrotor_table(quadrotor),
    }
    alignments = {
        "adversary_model": r"p{0.12\textwidth}p{0.18\textwidth}p{0.11\textwidth}p{0.25\textwidth}p{0.22\textwidth}",
        "rehandover_metrics": r"lcccccccp{0.20\textwidth}",
        "rehandover_stress": r"p{0.20\textwidth}ccccccp{0.28\textwidth}",
    }
    for name, df in tables.items():
        df.to_csv(TABLE_DIR / f"{name}.csv", index=False)
        write_tabular(df, TABLE_DIR / f"{name}.tex", align=alignments.get(name))
        shutil.copy2(TABLE_DIR / f"{name}.tex", PAPER_TABLE_DIR / f"{name}.tex")
    write_generated_sections(
        summary,
        metrics,
        sensitivity,
        runtime=runtime,
        calibration=calibration,
        validation3d=validation3d,
        quadrotor=quadrotor,
        evasive=evasive,
    )


if __name__ == "__main__":
    make_all_tables()

"""Metric computation for CPS-Capsule experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd


SAFETY_MODES = {"LOCAL_BACKUP", "CERTIFIED_RECOVERY", "EMERGENCY_LAND", "SECURE_REHANDOVER"}


def compute_run_metrics(df: pd.DataFrame, scenario: str, method: str, seed: int) -> dict[str, float | int | str | bool]:
    """Compute one row of scalar metrics from a simulator time-series."""

    if df.empty:
        raise ValueError("Cannot compute metrics from an empty time-series")
    crash = bool(df["crash"].any())
    reached_goal = bool((df["distance_to_goal"] <= 2.5).any())
    final_goal_dist = float(df["distance_to_goal"].iloc[-1])
    mission_success = bool(reached_goal and not crash)
    timed_out_safe = bool((not mission_success) and (not crash) and df["time"].iloc[-1] >= df["time"].max())
    safety_violation_count = int(df["safety_violation"].sum())
    attack_rows = df[df["attack_active"] == 1]
    detected_rows = df[
        (df["attack_active"] == 1)
        & (
            df["trust_label"].isin(["suspicious", "untrusted", "unavailable"])
            | df["mode"].isin(list(SAFETY_MODES))
        )
    ]
    if not attack_rows.empty and not detected_rows.empty:
        attack_detection_time = float(detected_rows["time"].iloc[0] - attack_rows["time"].iloc[0])
    else:
        attack_detection_time = float("nan")
    switched_rows = df[(df["attack_active"] == 1) & df["mode"].isin(list(SAFETY_MODES))]
    if not attack_rows.empty and not switched_rows.empty:
        control_switching_time = float(switched_rows["time"].iloc[0] - attack_rows["time"].iloc[0])
    else:
        control_switching_time = float("nan")

    safe_mode_entry = bool(df["mode"].isin(list(SAFETY_MODES)).any())
    recovery_used = bool(df["mode"].isin(["CERTIFIED_RECOVERY", "EMERGENCY_LAND"]).any())
    recovery_success = bool(recovery_used and not crash and df["recovery_certified"].max() >= 1)
    emergency_used = bool((df["mode"] == "EMERGENCY_LAND").any())
    emergency_landing_success = bool(emergency_used and df["nearest_landing_distance"].iloc[-1] <= 3.5 and not crash)
    outcome_crash = bool(crash)
    outcome_mission_complete = bool((not crash) and mission_success)
    outcome_safe_landing = bool((not crash) and (not outcome_mission_complete) and emergency_landing_success)
    outcome_safe_recovery = bool(
        (not crash) and (not outcome_mission_complete) and (not outcome_safe_landing) and recovery_success
    )
    outcome_safe_timeout = bool(
        (not crash)
        and (not outcome_mission_complete)
        and (not outcome_safe_landing)
        and (not outcome_safe_recovery)
        and timed_out_safe
    )
    outcome_other_safe_incomplete = bool(
        (not crash)
        and (not outcome_mission_complete)
        and (not outcome_safe_landing)
        and (not outcome_safe_recovery)
        and (not outcome_safe_timeout)
    )
    safe_recovery_or_landing = bool(outcome_safe_landing or outcome_safe_recovery or outcome_safe_timeout)
    degraded_rows = df["mode"].isin(list(SAFETY_MODES))
    restored_rows = degraded_rows & df["packet_source"].astype(str).ne("none")
    rehandover_opportunity = bool(restored_rows.any())
    rehandover_attempted = bool(df["rehandover_state"].isin(["BLENDING", "COMPLETE", "FAILED"]).any())
    rehandover_success = bool(df["rehandover_success"].max() >= 1)
    rehandover_gate_rejected = bool(rehandover_opportunity and not rehandover_attempted)
    rehandover_failure = bool(rehandover_attempted and not rehandover_success)
    rehandover_reset_abort = bool(
        (pd.to_numeric(df.get("rehandover_failures", pd.Series(0, index=df.index)), errors="coerce").fillna(0).max() > 0)
        or rehandover_failure
    )
    rehandover_not_applicable = bool(not rehandover_opportunity)
    rehandover_duration_steps = float(df["rehandover_duration_steps"].max())
    dt = float(np.median(np.diff(df["time"].values))) if len(df) > 1 else 0.0
    rehandover_duration = rehandover_duration_steps * dt

    trust_eval = df[df["trust_label"].isin(["trusted", "suspicious", "untrusted"])]
    nominal_eval = trust_eval[trust_eval["attack_active"] == 0]
    attack_eval = trust_eval[trust_eval["attack_active"] == 1]
    if nominal_eval.empty:
        fp_rate = float("nan")
    else:
        fp_rate = float((nominal_eval["trust_label"] != "trusted").mean())
    if attack_eval.empty:
        fn_rate = float("nan")
    else:
        fn_rate = float((attack_eval["trust_label"] == "trusted").mean())

    generated = df["channel_generated"] == 1
    if generated.any():
        packet_loss_rate = float(df.loc[generated, "channel_loss_event"].mean())
    else:
        packet_loss_rate = float("nan")
    delay_rows = df[df["channel_delay"] > 0]
    average_delay = float(delay_rows["channel_delay"].mean()) if not delay_rows.empty else 0.0
    shield_interventions = int(df["shield_intervention"].sum())
    if shield_interventions:
        avg_correction = float(df.loc[df["shield_intervention"] == 1, "shield_correction_norm"].mean())
    else:
        avg_correction = 0.0
    false_command_samples = int(
        pd.to_numeric(df.get("packet_false_command", pd.Series(0, index=df.index)), errors="coerce").fillna(0).sum()
    )
    unsafe_candidate_samples = int(
        pd.to_numeric(
            df.get("false_command_obstacle_directed_candidate", pd.Series(0, index=df.index)),
            errors="coerce",
        )
        .fillna(0)
        .sum()
    )
    unsafe_after_shield_count = int(
        pd.to_numeric(
            df.get("unsafe_command_accepted_after_shield", pd.Series(0, index=df.index)),
            errors="coerce",
        )
        .fillna(0)
        .sum()
    )
    unsafe_after_shield_rate = (
        float(unsafe_after_shield_count / unsafe_candidate_samples) if unsafe_candidate_samples > 0 else float("nan")
    )

    return {
        "scenario": scenario,
        "method": method,
        "seed": int(seed),
        "mission_success": int(mission_success),
        "safe_recovery_or_landing": int(safe_recovery_or_landing),
        "safe_mode_entry": int(safe_mode_entry),
        "outcome_mission_complete": int(outcome_mission_complete),
        "outcome_safe_recovery": int(outcome_safe_recovery),
        "outcome_safe_landing": int(outcome_safe_landing),
        "outcome_safe_timeout": int(outcome_safe_timeout),
        "outcome_crash": int(outcome_crash),
        "outcome_other_safe_incomplete": int(outcome_other_safe_incomplete),
        "safe_timeout": int(timed_out_safe),
        "crash": int(crash),
        "safety_violation_count": safety_violation_count,
        "minimum_obstacle_distance": float(df["nearest_obstacle_distance"].min()),
        "maximum_tracking_error": float(df["tracking_error"].max()),
        "mean_tracking_error": float(df["tracking_error"].mean()),
        "final_goal_distance": final_goal_dist,
        "attack_detection_time": attack_detection_time,
        "control_switching_time": control_switching_time,
        "recovery_success": int(recovery_success),
        "emergency_landing_success": int(emergency_landing_success),
        "rehandover_opportunity": int(rehandover_opportunity),
        "rehandover_gate_rejected": int(rehandover_gate_rejected),
        "rehandover_attempted": int(rehandover_attempted),
        "rehandover_success": int(rehandover_success),
        "rehandover_reset_abort": int(rehandover_reset_abort),
        "rehandover_failure": int(rehandover_failure),
        "rehandover_not_applicable": int(rehandover_not_applicable),
        "rehandover_opportunity_steps": int(restored_rows.sum()),
        "rehandover_duration": rehandover_duration,
        "trust_false_positive_rate": fp_rate,
        "trust_false_negative_rate": fn_rate,
        "total_energy_proxy": float(df["energy_step"].sum()),
        "number_of_safety_shield_interventions": shield_interventions,
        "shield_accel_clip_count": int(df.get("shield_accel_clip", pd.Series(0, index=df.index)).sum()),
        "shield_velocity_clip_count": int(df.get("shield_velocity_clip", pd.Series(0, index=df.index)).sum()),
        "shield_obstacle_correction_count": int(df.get("shield_obstacle_correction", pd.Series(0, index=df.index)).sum()),
        "shield_geofence_correction_count": int(df.get("shield_geofence_correction", pd.Series(0, index=df.index)).sum()),
        "shield_rejection_count": int(df["shield_rejected"].sum()),
        "average_shield_correction_norm": avg_correction,
        "false_command_packet_samples": false_command_samples,
        "unsafe_command_candidate_samples": unsafe_candidate_samples,
        "unsafe_command_accepted_after_shield_count": unsafe_after_shield_count,
        "unsafe_command_accepted_after_shield_rate": unsafe_after_shield_rate,
        "packet_loss_rate": packet_loss_rate,
        "average_delay": average_delay,
        "computation_time_per_step": float(df["compute_time_s"].mean()),
        "max_computation_time_per_step": float(df["compute_time_s"].max()),
        "trust_time_per_step": float(df.get("trust_time_s", pd.Series(0.0, index=df.index)).mean()),
        "shield_time_per_step": float(df.get("shield_time_s", pd.Series(0.0, index=df.index)).mean()),
        "recovery_time_per_step": float(df.get("recovery_time_s", pd.Series(0.0, index=df.index)).mean()),
        "rehandover_time_per_step": float(df.get("rehandover_time_s", pd.Series(0.0, index=df.index)).mean()),
        "max_trust_time_per_step": float(df.get("trust_time_s", pd.Series(0.0, index=df.index)).max()),
        "max_shield_time_per_step": float(df.get("shield_time_s", pd.Series(0.0, index=df.index)).max()),
        "max_recovery_time_per_step": float(df.get("recovery_time_s", pd.Series(0.0, index=df.index)).max()),
        "max_rehandover_time_per_step": float(df.get("rehandover_time_s", pd.Series(0.0, index=df.index)).max()),
        "completed_steps": int(len(df)),
    }


def summarize_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate metrics across Monte Carlo seeds."""

    rate_cols = [
        "mission_success",
        "safe_recovery_or_landing",
        "safe_mode_entry",
        "outcome_mission_complete",
        "outcome_safe_recovery",
        "outcome_safe_landing",
        "outcome_safe_timeout",
        "outcome_crash",
        "outcome_other_safe_incomplete",
        "safe_timeout",
        "crash",
        "recovery_success",
        "emergency_landing_success",
        "rehandover_opportunity",
        "rehandover_gate_rejected",
        "rehandover_attempted",
        "rehandover_success",
        "rehandover_reset_abort",
        "rehandover_failure",
        "rehandover_not_applicable",
    ]
    numeric_cols = [c for c in metrics_df.columns if c not in {"scenario", "method", "seed"}]
    grouped = metrics_df.groupby(["scenario", "method"], as_index=False)
    rows = []
    for (scenario, method), group in grouped:
        row: dict[str, float | str] = {"scenario": scenario, "method": method, "n": len(group)}
        for col in numeric_cols:
            vals = pd.to_numeric(group[col], errors="coerce")
            row[f"{col}_mean"] = float(vals.mean(skipna=True))
            row[f"{col}_std"] = float(vals.std(skipna=True))
            clean = vals.dropna()
            if len(clean) > 1:
                se = float(clean.std(ddof=1) / np.sqrt(len(clean)))
                row[f"{col}_ci95_low"] = float(clean.mean() - 1.96 * se)
                row[f"{col}_ci95_high"] = float(clean.mean() + 1.96 * se)
            elif len(clean) == 1:
                row[f"{col}_ci95_low"] = float(clean.iloc[0])
                row[f"{col}_ci95_high"] = float(clean.iloc[0])
            else:
                row[f"{col}_ci95_low"] = float("nan")
                row[f"{col}_ci95_high"] = float("nan")
        for col in rate_cols:
            vals = pd.to_numeric(group[col], errors="coerce")
            clean = vals.dropna()
            rate = float(clean.mean(skipna=True)) if len(clean) else float("nan")
            row[f"{col}_rate"] = rate
            if len(clean):
                lo, hi = wilson_ci(int(clean.sum()), int(len(clean)))
                row[f"{col}_rate_ci95_low"] = lo
                row[f"{col}_rate_ci95_high"] = hi
            else:
                row[f"{col}_rate_ci95_low"] = float("nan")
                row[f"{col}_rate_ci95_high"] = float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""

    if n <= 0:
        return float("nan"), float("nan")
    phat = successes / n
    denom = 1.0 + z**2 / n
    center = (phat + z**2 / (2 * n)) / denom
    half = z * np.sqrt((phat * (1 - phat) + z**2 / (4 * n)) / n) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))

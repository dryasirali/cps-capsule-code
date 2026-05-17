"""Small statistical summary report for Monte Carlo outputs."""

from __future__ import annotations

import sys
from math import erfc, sqrt
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.utils import ensure_dirs


def write_statistical_summary() -> None:
    metrics_path = ROOT / "results" / "csv" / "metrics_by_run.csv"
    out = ROOT / "results" / "tables" / "statistical_summary.md"
    ensure_dirs([out.parent])
    if not metrics_path.exists():
        out.write_text("No metrics_by_run.csv found. Run experiments first.\n", encoding="utf-8")
        return
    df = pd.read_csv(metrics_path)
    rows = ["# Statistical Summary", ""]
    for method, group in df.groupby("method"):
        rows.append(f"## {method}")
        rows.append(f"- Runs: {len(group)}")
        rows.append(f"- Mission success mean: {group['mission_success'].mean():.3f}")
        rows.append(f"- Crash mean: {group['crash'].mean():.3f}")
        rows.append(f"- Minimum clearance mean/std: {group['minimum_obstacle_distance'].mean():.3f} / {group['minimum_obstacle_distance'].std():.3f}")
        rows.append(f"- Safety violations mean/std: {group['safety_violation_count'].mean():.3f} / {group['safety_violation_count'].std():.3f}")
        rows.append("")

    rows.extend(["## Paired McNemar-Style Binary Comparisons", ""])
    attacked = df[df["scenario"] != "S1_nominal"].copy()
    for baseline in ["cloud_only", "conventional_failsafe", "shield_only", "simplex_backup"]:
        for metric in ["crash", "mission_success"]:
            p_text = _paired_mcnemar(attacked, baseline, "cps_capsule", metric)
            rows.append(f"- `{metric}`: `{baseline}` vs `cps_capsule`: {p_text}")
    rows.append("")
    out.write_text("\n".join(rows), encoding="utf-8")


def _paired_mcnemar(df: pd.DataFrame, a: str, b: str, metric: str) -> str:
    pivot = df[df["method"].isin([a, b])].pivot_table(
        index=["scenario", "seed"],
        columns="method",
        values=metric,
        aggfunc="first",
    )
    if a not in pivot.columns or b not in pivot.columns:
        return "not applicable"
    pivot = pivot.dropna(subset=[a, b])
    n10 = int(((pivot[a] == 1) & (pivot[b] == 0)).sum())
    n01 = int(((pivot[a] == 0) & (pivot[b] == 1)).sum())
    discordant = n10 + n01
    if discordant == 0:
        return "no discordant pairs"
    chi2 = (abs(n10 - n01) - 1.0) ** 2 / discordant
    p_value = erfc(sqrt(max(0.0, chi2) / 2.0))
    return f"n10={n10}, n01={n01}, continuity-corrected chi2={chi2:.3f}, p~{p_value:.4f}"


if __name__ == "__main__":
    write_statistical_summary()

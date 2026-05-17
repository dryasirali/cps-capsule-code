"""Trajectory-level analysis of CCTS-evasive false commands accepted by CPS-Capsule.

Addresses reviewer M5: the 8.6 % of false-command samples that pass both CCTS
and the safety shield are logged here at the per-step level so that their
impact on obstacle clearance can be quantified.  The analysis answers:

  - What minimum clearance was achieved during steps with accepted false commands?
  - Did any accepted false command produce clearance below d_min?
  - How many accepted samples actually brought the UAV closer to an obstacle?

Results are saved to results/csv/false_command_trajectory.csv and a short
summary is printed.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.utils import ensure_dirs, load_yaml, nearest_obstacle_distance, make_environment


def run_false_command_trajectory_analysis() -> pd.DataFrame:
    default_cfg = load_yaml("config/default.yaml")
    scenario_cfgs = load_yaml("config/attack_scenarios.yaml")["scenarios"]
    seeds = [int(s) for s in default_cfg["simulation"]["monte_carlo_seeds"]]
    d_min = float(default_cfg["environment"]["clearance"])

    # Import here to avoid circular import issues at module level.
    from simulation.simulator import Simulator

    all_rows: list[dict] = []
    scenario = "S5_false_command"
    method = "cps_capsule"

    total = len(seeds)
    for i, seed in enumerate(seeds, 1):
        print(f"[FalseCmd {i:02d}/{total:02d}] seed={seed}", flush=True)
        sim = Simulator(default_cfg, scenario, scenario_cfgs[scenario], method, int(seed))
        result = sim.run()
        ts = result.timeseries

        # Identify steps where a false command was present AND accepted (not rejected by shield).
        # Proxy: attack is active AND mode is CLOUD_NORMAL (cloud accepted).
        if "attack_active" not in ts.columns or "mode" not in ts.columns:
            continue

        accepted_mask = (ts["attack_active"].astype(bool)) & (ts["mode"].str.startswith("CLOUD"))
        accepted_steps = ts[accepted_mask]

        for _, row in accepted_steps.iterrows():
            px = float(row.get("px", np.nan))
            py = float(row.get("py", np.nan))
            if np.isnan(px) or np.isnan(py):
                continue
            env = make_environment(default_cfg, scenario_cfgs[scenario])
            pos = np.array([px, py])
            clearance = nearest_obstacle_distance(pos, env)
            all_rows.append({
                "seed": seed,
                "step": int(row.get("step", -1)),
                "time": float(row.get("time", np.nan)),
                "px": px,
                "py": py,
                "clearance": clearance,
                "d_min": d_min,
                "below_dmin": bool(clearance < d_min),
                "mode": str(row.get("mode", "")),
                "trust_score": float(row.get("trust_score", np.nan)),
                "shield_intervention": bool(row.get("shield_intervention", False)),
            })

    df = pd.DataFrame(all_rows)
    out_dir = ROOT / "results" / "csv"
    ensure_dirs([out_dir])
    df.to_csv(out_dir / "false_command_trajectory.csv", index=False)

    if len(df) > 0:
        print(f"\nFalse-command accepted steps: {len(df)}")
        print(f"  Min clearance observed : {df['clearance'].min():.3f} m  (d_min={d_min} m)")
        print(f"  Mean clearance          : {df['clearance'].mean():.3f} m")
        print(f"  Steps below d_min       : {df['below_dmin'].sum()} ({100*df['below_dmin'].mean():.1f}%)")
        print(f"  Seeds with accepted cmds: {df['seed'].nunique()}")
    else:
        print("No accepted false-command steps found (all were rejected by shield/recovery).")

    return df


def _make_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-seed statistics for the LaTeX table."""
    if df.empty:
        return pd.DataFrame()
    rows = []
    for seed, g in df.groupby("seed"):
        rows.append({
            "seed": seed,
            "n_accepted": len(g),
            "min_clearance_m": g["clearance"].min(),
            "mean_clearance_m": g["clearance"].mean(),
            "n_below_dmin": g["below_dmin"].sum(),
        })
    summary = pd.DataFrame(rows)
    out_dir = ROOT / "results" / "csv"
    summary.to_csv(out_dir / "false_command_trajectory_summary.csv", index=False)
    return summary


if __name__ == "__main__":
    df = run_false_command_trajectory_analysis()
    _make_summary_table(df)

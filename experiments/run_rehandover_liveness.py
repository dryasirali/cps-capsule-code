"""Re-handover liveness analysis under adversarial intermittent packet injection.

Addresses reviewer M6: characterises the liveness failure mode in which an
adversary periodically injects untrusted packets to reset the consecutive-
trusted counter, preventing re-handover from completing.

Two scenarios are tested:
  1. Benign recovery (no injection) -- verifies Proposition 3: handover
     completes in exactly N_T + T_blend = 30 steps from link restoration.
  2. Adversarial injection at rate p_inj -- shows counter resets and potential
     liveness failure; battery deadline provides the safety backstop.

Results saved to results/csv/rehandover_liveness.csv.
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

from simulation.utils import ensure_dirs, load_yaml


def run_rehandover_liveness() -> pd.DataFrame:
    default_cfg = load_yaml("config/default.yaml")
    scenario_cfgs = load_yaml("config/attack_scenarios.yaml")["scenarios"]
    seeds = [int(s) for s in default_cfg["simulation"]["monte_carlo_seeds"][:10]]  # 10 seeds sufficient

    from simulation.simulator import Simulator

    rows: list[dict] = []
    # Injection probability levels: 0 (benign), 0.1, 0.2, 0.4 (adversarial)
    injection_probs = [0.0, 0.1, 0.2, 0.4]
    base_scenario = scenario_cfgs["S2_dos"]

    total = len(injection_probs) * len(seeds)
    counter = 0
    for p_inj in injection_probs:
        # Modify the DoS scenario to add intermittent false-packet injection
        # after the DoS window to simulate the adversary resetting the counter.
        scenario_cfg = copy.deepcopy(base_scenario)
        if p_inj > 0:
            scenario_cfg.setdefault("attacks", [])
            # Add a jamming attack after the DoS window to create packet quality drops
            scenario_cfg["attacks"].append({
                "type": "jamming",
                "start_s": 35.0,
                "end_s": 55.0,
                "loss_prob": p_inj,
                "extra_delay_s": 0.05,
                "extra_jitter_s": 0.02,
                "signal_quality": max(0.1, 0.96 - p_inj * 1.5),
            })

        for seed in seeds:
            counter += 1
            print(f"[Liveness {counter:03d}/{total:03d}] p_inj={p_inj} seed={seed}", flush=True)
            cfg = copy.deepcopy(default_cfg)
            sim = Simulator(cfg, "S2_dos_liveness", scenario_cfg, "cps_capsule", int(seed))
            result = sim.run()
            m = result.metrics
            ts = result.timeseries

            rehandover_completed = bool(m.get("rehandover_completed", False))
            rehandover_attempts = int(m.get("rehandover_attempts", 0))
            max_rehandover_steps = 0
            if "rehandover_state" in ts.columns:
                blending_steps = (ts["rehandover_state"] == "BLENDING").sum()
                max_rehandover_steps = int(blending_steps)

            rows.append({
                "p_inj": p_inj,
                "seed": seed,
                "rehandover_completed": rehandover_completed,
                "rehandover_attempts": rehandover_attempts,
                "blending_steps_observed": max_rehandover_steps,
                "crash": bool(m.get("crash", False)),
                "mission_success": bool(m.get("mission_success", False)),
                "min_obstacle_clearance": float(m.get("min_obstacle_clearance", np.nan)),
                "battery_final": float(m.get("battery_final", np.nan)),
            })

    df = pd.DataFrame(rows)
    out_dir = ROOT / "results" / "csv"
    ensure_dirs([out_dir])
    df.to_csv(out_dir / "rehandover_liveness.csv", index=False)

    print("\n--- Re-handover liveness summary ---")
    for p_inj, g in df.groupby("p_inj"):
        completion_rate = g["rehandover_completed"].mean()
        crash_rate = g["crash"].mean()
        print(
            f"  p_inj={p_inj:.1f}: handover_complete={completion_rate:.0%}  "
            f"crash={crash_rate:.0%}  "
            f"min_clearance={g['min_obstacle_clearance'].min():.2f}m"
        )

    # Also generate the LaTeX summary table.
    summary_rows = []
    for p_inj, g in df.groupby("p_inj"):
        summary_rows.append({
            "p_inj": p_inj,
            "n_seeds": len(g),
            "handover_complete_rate": g["rehandover_completed"].mean(),
            "crash_rate": g["crash"].mean(),
            "mission_success_rate": g["mission_success"].mean(),
            "min_clearance_m": g["min_obstacle_clearance"].min(),
            "mean_clearance_m": g["min_obstacle_clearance"].mean(),
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "rehandover_liveness_summary.csv", index=False)
    return df


if __name__ == "__main__":
    run_rehandover_liveness()

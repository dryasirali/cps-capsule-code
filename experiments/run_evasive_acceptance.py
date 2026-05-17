"""Targeted CCTS-evasive false-command containment experiment."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.simulator import Simulator
from simulation.utils import ensure_dirs, load_yaml


SCENARIOS = ["S5_false_command", "S10_mixed"]
METHODS = ["trust_only", "ablation_no_shield", "shield_only", "cps_capsule"]


def run_evasive_acceptance() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run focused false-command containment experiments and save CSVs."""

    default_cfg = load_yaml("config/default.yaml")
    scenario_cfgs = load_yaml("config/attack_scenarios.yaml")["scenarios"]
    seeds = [int(s) for s in default_cfg["simulation"]["monte_carlo_seeds"]]
    rows = []
    total = len(SCENARIOS) * len(METHODS) * len(seeds)
    counter = 0
    for scenario in SCENARIOS:
        for method in METHODS:
            for seed in seeds:
                counter += 1
                print(f"[Evasive {counter:03d}/{total:03d}] {scenario} / {method} / seed={seed}", flush=True)
                result = Simulator(default_cfg, scenario, scenario_cfgs[scenario], method, seed).run()
                rows.append(result.metrics)
    raw = pd.DataFrame(rows)
    summary_rows = []
    for (scenario, method), group in raw.groupby(["scenario", "method"], sort=False):
        summary_rows.append(
            {
                "scenario": scenario,
                "method": method,
                "n": len(group),
                "unsafe_command_candidate_samples_mean": group["unsafe_command_candidate_samples"].mean(),
                "unsafe_command_accepted_after_shield_rate_mean": group["unsafe_command_accepted_after_shield_rate"].mean(),
                "crash_rate": group["crash"].mean(),
                "mission_success_rate": group["mission_success"].mean(),
            }
        )
    summary = pd.DataFrame(summary_rows)
    out_dir = ROOT / "results" / "csv"
    ensure_dirs([out_dir])
    raw.to_csv(out_dir / "evasive_acceptance_runs.csv", index=False)
    summary.to_csv(out_dir / "evasive_acceptance_summary.csv", index=False)
    return raw, summary


if __name__ == "__main__":
    run_evasive_acceptance()

"""Batch Monte Carlo experiment driver."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.metrics import summarize_metrics
from simulation.simulator import Simulator
from simulation.utils import ensure_dirs, load_yaml


def run_batch(
    scenarios: Iterable[str] | None = None,
    methods: Iterable[str] | None = None,
    seeds: Iterable[int] | None = None,
    save_timeseries: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the requested grid and write canonical CSV files."""

    default_cfg = load_yaml("config/default.yaml")
    scenario_cfgs = load_yaml("config/attack_scenarios.yaml")["scenarios"]
    grid = load_yaml("config/experiment_grid.yaml")
    scenario_names = list(scenarios or grid["default_scenarios"])
    method_names = list(methods or grid["methods"])
    seed_values = [int(s) for s in (seeds or default_cfg["simulation"]["monte_carlo_seeds"])]
    sample_seed = int(default_cfg["simulation"]["sample_timeseries_seed"])
    focus_scenarios = set(grid["paper_focus_scenarios"] + ["S1_nominal"])
    focus_methods = set(grid["core_methods"] + ["ablation_no_shield", "ablation_no_rehandover"])

    metrics_rows: list[dict] = []
    sample_frames: list[pd.DataFrame] = []
    runtime_frames: list[pd.DataFrame] = []
    total = len(scenario_names) * len(method_names) * len(seed_values)
    counter = 0
    for scenario in scenario_names:
        for method in method_names:
            for seed in seed_values:
                counter += 1
                print(f"[{counter:03d}/{total:03d}] {scenario} / {method} / seed={seed}", flush=True)
                sim = Simulator(default_cfg, scenario, scenario_cfgs[scenario], method, int(seed))
                result = sim.run()
                metrics_rows.append(result.metrics)
                runtime_cols = [
                    "scenario",
                    "method",
                    "seed",
                    "step",
                    "time",
                    "mode",
                    "compute_time_s",
                    "trust_time_s",
                    "shield_time_s",
                    "recovery_time_s",
                    "rehandover_time_s",
                    "recovery_status",
                    "rehandover_state",
                ]
                runtime_frames.append(result.timeseries[runtime_cols].copy())
                if save_timeseries and int(seed) == sample_seed and scenario in focus_scenarios and method in focus_methods:
                    sample_frames.append(result.timeseries)

    metrics_df = pd.DataFrame(metrics_rows)
    summary_df = summarize_metrics(metrics_df)
    timeseries_df = pd.concat(sample_frames, ignore_index=True) if sample_frames else pd.DataFrame()
    runtime_df = pd.concat(runtime_frames, ignore_index=True) if runtime_frames else pd.DataFrame()
    out_dir = ROOT / "results" / "csv"
    ensure_dirs([out_dir])
    metrics_df.to_csv(out_dir / "metrics_by_run.csv", index=False)
    summary_df.to_csv(out_dir / "summary_by_method_scenario.csv", index=False)
    runtime_df.to_csv(out_dir / "runtime_by_step.csv", index=False)
    if save_timeseries:
        timeseries_df.to_csv(out_dir / "timeseries_samples.csv", index=False)
    return metrics_df, summary_df, timeseries_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--no-timeseries", action="store_true")
    args = parser.parse_args()
    run_batch(args.scenarios, args.methods, args.seeds, save_timeseries=not args.no_timeseries)


if __name__ == "__main__":
    main()

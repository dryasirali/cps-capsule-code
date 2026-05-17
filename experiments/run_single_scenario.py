"""Run one CPS-Capsule scenario/method/seed and save CSV outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.simulator import Simulator
from simulation.utils import ensure_dirs, load_yaml


def run_single(scenario: str, method: str, seed: int, save: bool = True) -> tuple[pd.DataFrame, dict]:
    default_cfg = load_yaml("config/default.yaml")
    scenarios = load_yaml("config/attack_scenarios.yaml")["scenarios"]
    if scenario not in scenarios:
        raise KeyError(f"Unknown scenario {scenario!r}. Valid scenarios: {list(scenarios)}")
    sim = Simulator(default_cfg, scenario, scenarios[scenario], method, seed)
    result = sim.run()
    if save:
        out_dir = ROOT / "results" / "csv" / "single_runs"
        ensure_dirs([out_dir])
        stem = f"{scenario}__{method}__seed{seed}"
        result.timeseries.to_csv(out_dir / f"{stem}_timeseries.csv", index=False)
        pd.DataFrame([result.metrics]).to_csv(out_dir / f"{stem}_metrics.csv", index=False)
    return result.timeseries, result.metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="S2_dos")
    parser.add_argument("--method", default="cps_capsule")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    _, metrics = run_single(args.scenario, args.method, args.seed, save=not args.no_save)
    print(pd.Series(metrics).to_string())


if __name__ == "__main__":
    main()

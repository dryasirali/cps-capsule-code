"""Run only CPS-Capsule ablation experiments."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_batch_experiments import run_batch
from simulation.utils import load_yaml


def main() -> None:
    grid = load_yaml("config/experiment_grid.yaml")
    methods = [m for m in grid["methods"] if m.startswith("ablation_")] + ["cps_capsule"]
    run_batch(scenarios=grid["default_scenarios"], methods=methods)


if __name__ == "__main__":
    main()

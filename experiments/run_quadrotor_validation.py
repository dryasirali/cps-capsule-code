"""Command-line entry point for nonlinear-attitude quadrotor validation."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.quadrotor_validation import run_quadrotor_validation


if __name__ == "__main__":
    run_quadrotor_validation()

"""Run the 3D CPS-Capsule validation experiments."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.validation3d import run_validation3d


def main() -> None:
    run_validation3d()


if __name__ == "__main__":
    main()

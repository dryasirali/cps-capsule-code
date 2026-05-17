from __future__ import annotations

import numpy as np

from simulation.validation3d import ThreeDValidationSimulator
from simulation.utils import load_yaml


def test_3d_recovery_path_certificate_is_valid() -> None:
    cfg = load_yaml("config/validation3d.yaml")
    sim = ThreeDValidationSimulator(cfg, "V3D_dos", "cps_capsule_3d", 0)
    path = np.asarray(cfg["environment"]["recovery_path"], dtype=float)
    certificate = sim.certify_recovery_path(path)
    assert certificate.certified
    assert certificate.minimum_clearance > cfg["environment"]["clearance"]


def test_3d_capsule_survives_dos_seed_zero() -> None:
    cfg = load_yaml("config/validation3d.yaml")
    sim = ThreeDValidationSimulator(cfg, "V3D_dos", "cps_capsule_3d", 0)
    _, metrics = sim.run()
    assert metrics["crash"] == 0
    assert metrics["recovery_certified"] == 1

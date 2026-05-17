from __future__ import annotations

import numpy as np

from simulation.dynamics import UAVLimits
from simulation.recovery import certify_recovery_path
from simulation.utils import load_yaml, make_environment


def test_recovery_path_certification_accepts_safe_path() -> None:
    cfg = load_yaml("config/default.yaml")
    env = make_environment(cfg)
    limits = UAVLimits(cfg["uav"]["max_speed"], cfg["uav"]["max_accel"])
    path = np.array([[5.0, 5.0], [8.0, 20.0], [8.0, 48.0]])
    cert = certify_recovery_path(path, env, limits, min_clearance=1.0, max_segment_length=30.0)
    assert cert.certified
    assert cert.minimum_clearance >= 1.0


def test_recovery_path_certification_rejects_obstacle_collision() -> None:
    cfg = load_yaml("config/default.yaml")
    env = make_environment(cfg)
    limits = UAVLimits(cfg["uav"]["max_speed"], cfg["uav"]["max_accel"])
    obs = env.obstacles[0]
    path = np.array([[5.0, 5.0], obs.center, [55.0, 55.0]])
    cert = certify_recovery_path(path, env, limits, min_clearance=1.0, max_segment_length=100.0)
    assert not cert.certified
    assert cert.reason == "insufficient_clearance"

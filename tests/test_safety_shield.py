from __future__ import annotations

import numpy as np

from simulation.dynamics import UAVLimits
from simulation.safety_shield import SafetyShield
from simulation.utils import load_yaml, make_environment


def test_safety_shield_intervenes_near_obstacle() -> None:
    cfg = load_yaml("config/default.yaml")
    env = make_environment(cfg)
    limits = UAVLimits(cfg["uav"]["max_speed"], cfg["uav"]["max_accel"])
    shield = SafetyShield(cfg["safety_shield"], limits, env, cfg["simulation"]["dt"])
    obs = env.obstacles[0]
    state = np.array([obs.center[0] - obs.radius - env.clearance * 0.8, obs.center[1], 1.0, 0.0])
    unsafe_toward_obstacle = np.array([3.0, 0.0])
    result = shield.filter(state, unsafe_toward_obstacle)
    assert result.intervention
    assert "predicted_obstacle_clearance" in result.violated_constraints or any(
        v.startswith("obstacle:") for v in result.violated_constraints
    )
    assert np.linalg.norm(result.command) <= limits.max_accel + 1e-9

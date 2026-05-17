from __future__ import annotations

import numpy as np

from simulation.dynamics import PointMassUAV, UAVLimits, UAVState


def test_dynamics_respects_acceleration_and_velocity_limits() -> None:
    limits = UAVLimits(max_speed=1.0, max_accel=2.0)
    model = PointMassUAV(0.1, limits, 0.0, 0.0, 0.0)
    state = UAVState(np.array([0.0, 0.0, 0.9, 0.0]), battery=100.0)
    nxt, applied, _ = model.step(state, np.array([100.0, 0.0]))
    assert np.linalg.norm(applied) <= limits.max_accel + 1e-9
    assert np.linalg.norm(nxt.v) <= limits.max_speed + 1e-9

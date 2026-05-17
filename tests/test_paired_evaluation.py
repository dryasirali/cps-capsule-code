from __future__ import annotations

import numpy as np

from simulation.simulator import Simulator
from simulation.utils import load_yaml


def test_paired_methods_share_dos_attack_trace() -> None:
    default_cfg = load_yaml("config/default.yaml")
    scenarios = load_yaml("config/attack_scenarios.yaml")["scenarios"]
    scenario = scenarios["S2_dos"]
    first = Simulator(default_cfg, "S2_dos", scenario, "cloud_only", seed=7).run().timeseries
    second = Simulator(default_cfg, "S2_dos", scenario, "cps_capsule", seed=7).run().timeseries

    n = min(len(first), len(second))
    assert np.array_equal(first["attack_active"].to_numpy()[:n], second["attack_active"].to_numpy()[:n])
    assert np.array_equal(first["channel_dropped"].to_numpy()[:n], second["channel_dropped"].to_numpy()[:n])
    assert np.array_equal(first["channel_loss_event"].to_numpy()[:n], second["channel_loss_event"].to_numpy()[:n])

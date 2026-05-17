from experiments.run_rehandover_stress import run_rehandover_stress
from simulation.quadrotor_validation import QuadrotorValidationSimulator
from simulation.simulator import Simulator
from simulation.utils import load_yaml


def test_false_command_unsafe_acceptance_metric_separates_shield() -> None:
    cfg = load_yaml("config/default.yaml")
    scenarios = load_yaml("config/attack_scenarios.yaml")["scenarios"]
    no_shield = Simulator(cfg, "S5_false_command", scenarios["S5_false_command"], "ablation_no_shield", 0).run().metrics
    cps = Simulator(cfg, "S5_false_command", scenarios["S5_false_command"], "cps_capsule", 0).run().metrics

    assert no_shield["unsafe_command_accepted_after_shield_rate"] > 0.9
    assert cps["unsafe_command_accepted_after_shield_rate"] < 0.2
    assert cps["crash"] == 0


def test_rehandover_stress_exposes_gate_rejections_and_aborts() -> None:
    _, summary = run_rehandover_stress()
    stale = summary[summary["stress_case"] == "stale_cloud_state"].iloc[0]
    obstacle = summary[summary["stress_case"] == "obstacle_directed_return"].iloc[0]
    intermittent = summary[summary["stress_case"] == "intermittent_reentry_jamming"].iloc[0]

    assert int(stale["gate_rejected"]) > 0
    assert int(obstacle["gate_rejected"]) > 0
    assert int(intermittent["resets_aborts"]) > 0


def test_quadrotor_capsule_contains_seed0_evasive_attack() -> None:
    cfg = load_yaml("config/quadrotor_validation.yaml")
    sim = QuadrotorValidationSimulator(cfg, "Q3D_evasive_false", "quad_cps_capsule", 0)
    _, metrics = sim.run()

    assert metrics["crash"] == 0
    assert metrics["safe_incomplete"] == 1 or metrics["mission_success"] == 1

"""Sensitivity sweeps for attack severity and capsule parameters."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.metrics import summarize_metrics
from simulation.simulator import Simulator
from simulation.utils import ensure_dirs, load_yaml


def _scenario(base: dict, attack: dict, environment: str = "default") -> dict:
    cfg = copy.deepcopy(base)
    cfg["environment"] = environment
    cfg["attacks"] = [attack]
    return cfg


def sensitivity_configs(default_cfg: dict, scenario_cfgs: dict) -> list[tuple[str, dict, dict]]:
    """Return named sensitivity configurations.

    Each item is (sensitivity_name, default_cfg_override, scenario_cfg).
    """

    base = scenario_cfgs["S1_nominal"]
    configs: list[tuple[str, dict, dict]] = []
    for duration in [5.0, 10.0, 20.0, 30.0]:
        attack = {"type": "dos", "start_s": 20.0, "end_s": 20.0 + duration}
        configs.append((f"dos_duration_{int(duration)}s", copy.deepcopy(default_cfg), _scenario(base, attack)))
    for label, loss, delay, sig in [
        ("jamming_low", 0.25, 0.20, 0.55),
        ("jamming_medium", 0.50, 0.35, 0.35),
        ("jamming_high", 0.75, 0.60, 0.18),
    ]:
        attack = {
            "type": "jamming",
            "start_s": 15.0,
            "end_s": 42.0,
            "loss_prob": loss,
            "extra_delay_s": delay,
            "extra_jitter_s": delay,
            "signal_quality": sig,
        }
        configs.append((label, copy.deepcopy(default_cfg), _scenario(base, attack)))
    for fresh, trusted, suspicious in [
        (1.0, 0.70, 0.40),
        (1.2, 0.75, 0.45),
        (1.4, 0.82, 0.52),
    ]:
        cfg = copy.deepcopy(default_cfg)
        cfg["trust"]["freshness_horizon_s"] = fresh
        cfg["trust"]["trusted_threshold"] = trusted
        cfg["trust"]["suspicious_threshold"] = suspicious
        configs.append((f"trust_thr_{trusted:.2f}_{suspicious:.2f}", cfg, copy.deepcopy(scenario_cfgs["S10_mixed"])))
    for margin in [0.8, 1.2, 1.6, 2.0]:
        cfg = copy.deepcopy(default_cfg)
        cfg["environment"]["clearance"] = margin
        cfg["environment"]["recovery_clearance"] = max(margin + 0.4, 1.4)
        configs.append((f"safety_margin_{margin:.1f}m", cfg, copy.deepcopy(scenario_cfgs["S5_false_command"])))
    for noise in [0.0, 0.15, 0.30]:
        cfg = copy.deepcopy(default_cfg)
        cfg["simulation"]["state_estimation_noise_std"] = noise
        configs.append((f"state_noise_{noise:.2f}m", cfg, copy.deepcopy(scenario_cfgs["S10_mixed"])))

    # Per-weight sensitivity: vary each CCTS weight ±50% and renormalise.
    base_weights = default_cfg["trust"]["weights"]
    component_names = list(base_weights.keys())
    for comp in component_names:
        for scale_label, scale in [("low", 0.5), ("high", 1.5)]:
            cfg = copy.deepcopy(default_cfg)
            new_w = {k: float(v) * (scale if k == comp else 1.0) for k, v in base_weights.items()}
            total = sum(new_w.values())
            new_w = {k: v / total for k, v in new_w.items()}
            cfg["trust"]["weights"] = new_w
            configs.append((
                f"weight_{comp}_{scale_label}",
                cfg,
                copy.deepcopy(scenario_cfgs["S5_false_command"]),
            ))

    # Per-component ablation: set each weight to 0 and renormalise.
    for comp in component_names:
        cfg = copy.deepcopy(default_cfg)
        new_w = {k: 0.0 if k == comp else float(v) for k, v in base_weights.items()}
        total = sum(new_w.values())
        if total > 1e-9:
            new_w = {k: v / total for k, v in new_w.items()}
        cfg["trust"]["weights"] = new_w
        configs.append((
            f"ablate_component_{comp}",
            cfg,
            copy.deepcopy(scenario_cfgs["S5_false_command"]),
        ))

    return configs


def run_sensitivity(methods: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    default_cfg = load_yaml("config/default.yaml")
    scenario_cfgs = load_yaml("config/attack_scenarios.yaml")["scenarios"]
    seeds = [int(s) for s in default_cfg["simulation"]["monte_carlo_seeds"]]
    methods = methods or ["cps_capsule", "shield_only", "simplex_backup"]
    rows: list[dict] = []
    configs = sensitivity_configs(default_cfg, scenario_cfgs)
    total = len(configs) * len(methods) * len(seeds)
    counter = 0
    for sens_name, cfg, scenario_cfg in configs:
        for method in methods:
            for seed in seeds:
                counter += 1
                print(f"[sens {counter:03d}/{total:03d}] {sens_name} / {method} / seed={seed}", flush=True)
                sim = Simulator(cfg, sens_name, scenario_cfg, method, seed)
                result = sim.run()
                row = dict(result.metrics)
                row["sensitivity"] = sens_name
                rows.append(row)
    metrics_df = pd.DataFrame(rows)
    summary_df = summarize_metrics(metrics_df)
    out_dir = ROOT / "results" / "csv"
    ensure_dirs([out_dir])
    metrics_df.to_csv(out_dir / "sensitivity_metrics_by_run.csv", index=False)
    summary_df.to_csv(out_dir / "sensitivity_summary.csv", index=False)
    return metrics_df, summary_df


def main() -> None:
    run_sensitivity()


if __name__ == "__main__":
    main()

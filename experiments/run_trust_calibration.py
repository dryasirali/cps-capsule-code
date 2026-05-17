"""Generate CCTS threshold and ROC calibration outputs from simulator logs."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.simulator import Simulator
from simulation.utils import ensure_dirs, load_yaml


def _rates(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    pred = scores < threshold
    pos = labels == 1
    neg = ~pos
    tp = float(np.sum(pred & pos))
    fp = float(np.sum(pred & neg))
    tn = float(np.sum((~pred) & neg))
    fn = float(np.sum((~pred) & pos))
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    tnr = tn / max(fp + tn, 1.0)
    return {
        "threshold": float(threshold),
        "tpr": recall,
        "fpr": fp / max(fp + tn, 1.0),
        "fnr": fn / max(tp + fn, 1.0),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "balanced_accuracy": 0.5 * (recall + tnr),
        "accuracy": (tp + tn) / max(tp + fp + tn + fn, 1.0),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def _auc(roc: pd.DataFrame) -> float:
    ordered = roc.sort_values("fpr")
    return float(np.trapezoid(ordered["tpr"].to_numpy(), ordered["fpr"].to_numpy()))


def run_trust_calibration() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run CPS-Capsule traces and write ROC/threshold CSV files."""

    default_cfg = load_yaml("config/default.yaml")
    scenario_cfgs = load_yaml("config/attack_scenarios.yaml")["scenarios"]
    grid = load_yaml("config/experiment_grid.yaml")
    seeds = [int(s) for s in default_cfg["simulation"]["monte_carlo_seeds"]]
    rows: list[pd.DataFrame] = []
    total = len(grid["default_scenarios"]) * len(seeds)
    counter = 0
    for scenario in grid["default_scenarios"]:
        for seed in seeds:
            counter += 1
            print(f"[CCTS {counter:03d}/{total:03d}] {scenario} / cps_capsule / seed={seed}", flush=True)
            sim = Simulator(default_cfg, scenario, scenario_cfgs[scenario], "cps_capsule", seed)
            result = sim.run()
            cols = [
                "scenario",
                "seed",
                "time",
                "trust_score",
                "trust_label",
                "attack_active",
                "packet_source",
                "packet_attack_labels",
                "channel_loss_event",
                "channel_signal_quality",
                "channel_delay",
            ]
            frame = result.timeseries[cols].copy()
            frame["adverse_channel_or_packet"] = (
                (frame["attack_active"] == 1)
                | frame["packet_source"].astype(str).str.startswith("attacker")
                | frame["packet_attack_labels"].fillna("").astype(str).ne("")
            ).astype(int)
            rows.append(frame)
    samples = pd.concat(rows, ignore_index=True)
    samples["trust_score"] = pd.to_numeric(samples["trust_score"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    roc_samples = samples[(samples["adverse_channel_or_packet"] == 1) | (samples["packet_source"] != "none")].copy()
    thresholds = np.linspace(0.0, 1.0, 101)

    split_seed = int(np.median(seeds))
    roc_samples["split"] = np.where(roc_samples["seed"] < split_seed, "calibration", "heldout")
    samples["split"] = np.where(samples["seed"] < split_seed, "calibration", "heldout")
    calibration = roc_samples[roc_samples["split"] == "calibration"]
    heldout = roc_samples[roc_samples["split"] == "heldout"]
    calib_labels = calibration["adverse_channel_or_packet"].to_numpy(dtype=int)
    calib_scores = calibration["trust_score"].to_numpy(dtype=float)
    held_labels = heldout["adverse_channel_or_packet"].to_numpy(dtype=int)
    held_scores = heldout["trust_score"].to_numpy(dtype=float)
    calib_roc = pd.DataFrame([_rates(calib_labels, calib_scores, th) for th in thresholds])
    held_roc = pd.DataFrame([_rates(held_labels, held_scores, th) for th in thresholds])
    roc = held_roc.copy()
    roc["split"] = "heldout"
    auc_calibration = _auc(calib_roc)
    auc_heldout = _auc(held_roc)
    best = calib_roc.iloc[(calib_roc["tpr"] - calib_roc["fpr"]).idxmax()]
    trusted_threshold = float(default_cfg["trust"]["trusted_threshold"])
    suspicious_threshold = float(default_cfg["trust"]["suspicious_threshold"])
    summary_rows = []
    for name, th, split, lbls, scs in [
        ("trusted_gate", trusted_threshold, "heldout", held_labels, held_scores),
        ("untrusted_gate", suspicious_threshold, "heldout", held_labels, held_scores),
        ("calibrated_youden", float(best["threshold"]), "heldout", held_labels, held_scores),
    ]:
        row = _rates(lbls, scs, th)
        row.update(
            {
                "operating_point": name,
                "split": split,
                "auc_calibration": auc_calibration,
                "auc_heldout": auc_heldout,
                "calibration_samples": int(len(calib_labels)),
                "calibration_positive_samples": int(np.sum(calib_labels)),
                "calibration_negative_samples": int(len(calib_labels) - np.sum(calib_labels)),
                "n_samples": int(len(lbls)),
                "positive_samples": int(np.sum(lbls)),
                "negative_samples": int(len(lbls) - np.sum(lbls)),
            }
        )
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    out_dir = ROOT / "results" / "csv"
    ensure_dirs([out_dir])
    samples.to_csv(out_dir / "trust_calibration_samples.csv", index=False)
    roc.to_csv(out_dir / "trust_calibration_roc.csv", index=False)
    summary.to_csv(out_dir / "trust_calibration_summary.csv", index=False)
    return samples, roc, summary


def main() -> None:
    run_trust_calibration()


if __name__ == "__main__":
    main()

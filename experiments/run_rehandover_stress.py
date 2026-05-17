"""Protocol-level secure re-handover stress tests.

These tests exercise the same SecureRehandoverManager used in the simulator,
but inject controlled restored-link conditions that are rare in the default
Monte Carlo schedule: stale cloud state, obstacle-directed return commands, and
intermittent jamming during the blend window. The goal is to report gate
rejections and aborted attempts separately from successful gate-opened handovers.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.communication import CommandPacket
from simulation.rehandover import SecureRehandoverManager
from simulation.trust_verifier import TrustResult
from simulation.utils import ensure_dirs, load_yaml


CASES = [
    "nominal_gate_open",
    "stale_cloud_state",
    "obstacle_directed_return",
    "intermittent_reentry_jamming",
]


def _trusted(score: float = 0.92, label: str = "trusted") -> TrustResult:
    return TrustResult(
        score=score,
        label=label,
        components={
            "authentication": 1.0,
            "freshness": 1.0,
            "sequence": 1.0,
            "delay": 1.0,
            "loss_history": 1.0,
            "magnitude": 1.0,
            "dynamics": 1.0,
            "signal_quality": 1.0,
        },
        reason_codes=[],
    )


def _packet(t: float, sequence: int, predicted_xy: tuple[float, float]) -> CommandPacket:
    return CommandPacket(
        command=np.array([0.4, 0.0], dtype=float),
        timestamp=t,
        sequence=sequence,
        auth_valid=True,
        signal_quality=0.95,
        generated_delay=0.05,
        predicted_state=np.array([predicted_xy[0], predicted_xy[1], 0.0, 0.0], dtype=float),
        target=np.array([8.0, 0.0], dtype=float),
    )


def _run_one(case: str, seed: int, cfg: dict) -> dict:
    manager = SecureRehandoverManager(cfg["rehandover"])
    rng = np.random.default_rng(seed + 90210)
    state = np.array([0.0, 0.0, 0.05 * rng.normal(), 0.05 * rng.normal()], dtype=float)
    opportunity = 1
    gate_rejected = 0
    attempted = 0
    completed = 0
    reset_abort = 0
    failure = 0
    main_reason = "Gate opened and completed"

    for k in range(80):
        t = 0.1 * k
        packet = _packet(t, k, predicted_xy=(0.1, 0.1))
        trust = _trusted()
        shield_ok = True

        if case == "stale_cloud_state":
            packet = _packet(t, k, predicted_xy=(20.0, -18.0))
            main_reason = "Rejected: cloud predicted state mismatch"
        elif case == "obstacle_directed_return":
            shield_ok = False
            packet.attack_labels.append("obstacle_directed_return")
            main_reason = "Rejected: restored command failed safety shield"
        elif case == "intermittent_reentry_jamming":
            if k >= int(cfg["rehandover"]["consecutive_trusted_packets"]) + 2 and k % 4 == 0:
                packet = None
                trust = _trusted(score=0.0, label="unavailable")
                main_reason = "Aborted: intermittent jamming reset blend gate"

        status = manager.update(
            t=t,
            state=state,
            packet=packet,
            trust=trust,
            shield_ok=shield_ok,
            in_degraded_mode=True,
        )
        attempted = int(attempted or status.state in {"BLENDING", "COMPLETE", "FAILED"})
        completed = int(completed or status.success)
        reset_abort = int(reset_abort or status.failures > 0)
        failure = int(failure or status.state == "FAILED")
        if completed or failure:
            break

    if not attempted and not completed:
        gate_rejected = 1
    return {
        "stress_case": case,
        "seed": seed,
        "opportunity": opportunity,
        "gate_rejected": gate_rejected,
        "attempted": attempted,
        "completed": completed,
        "reset_abort": reset_abort,
        "failure": failure,
        "main_reason": main_reason,
    }


def summarize_stress(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for case, group in df.groupby("stress_case", sort=False):
        reason = str(group["main_reason"].mode().iloc[0])
        rows.append(
            {
                "stress_case": case,
                "opportunities": int(group["opportunity"].sum()),
                "gate_rejected": int(group["gate_rejected"].sum()),
                "attempts": int(group["attempted"].sum()),
                "completions": int(group["completed"].sum()),
                "resets_aborts": int(group["reset_abort"].sum()),
                "failures": int(group["failure"].sum()),
                "main_reason": reason,
            }
        )
    return pd.DataFrame(rows)


def run_rehandover_stress() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run protocol-level stress cases and save CSV outputs."""

    cfg = load_yaml("config/default.yaml")
    seeds = [int(s) for s in cfg["simulation"]["monte_carlo_seeds"]]
    rows = [_run_one(case, seed, cfg) for case in CASES for seed in seeds]
    raw = pd.DataFrame(rows)
    summary = summarize_stress(raw)
    out_dir = ROOT / "results" / "csv"
    ensure_dirs([out_dir])
    raw.to_csv(out_dir / "rehandover_stress_runs.csv", index=False)
    summary.to_csv(out_dir / "rehandover_stress_summary.csv", index=False)
    return raw, summary


if __name__ == "__main__":
    run_rehandover_stress()

from __future__ import annotations

import numpy as np

from simulation.communication import CommandPacket
from simulation.trust_verifier import TrustVerifier
from simulation.utils import load_yaml


def _packet(
    sequence: int = 1,
    timestamp: float = 0.0,
    auth: bool = True,
    signal_quality: float = 0.95,
    generated_delay: float = 0.05,
) -> CommandPacket:
    return CommandPacket(
        command=np.array([0.1, 0.0]),
        timestamp=timestamp,
        sequence=sequence,
        auth_valid=auth,
        signal_quality=signal_quality,
        generated_delay=generated_delay,
        predicted_state=np.array([0.01, 0.0, 0.1, 0.0]),
    )


def test_trust_verifier_trusts_fresh_valid_packet() -> None:
    cfg = load_yaml("config/default.yaml")
    verifier = TrustVerifier(cfg["trust"])
    result = verifier.evaluate(_packet(sequence=1, timestamp=0.0), t=0.05, state=np.zeros(4), max_accel=3.0)
    assert result.label == "trusted"
    assert result.score >= cfg["trust"]["trusted_threshold"]


def test_trust_verifier_detects_replay_and_staleness() -> None:
    cfg = load_yaml("config/default.yaml")
    verifier = TrustVerifier(cfg["trust"])
    verifier.evaluate(_packet(sequence=10, timestamp=1.0), t=1.05, state=np.zeros(4), max_accel=3.0)
    replay = verifier.evaluate(_packet(sequence=5, timestamp=0.0), t=3.0, state=np.zeros(4), max_accel=3.0)
    assert replay.label in {"suspicious", "untrusted"}
    assert "non_monotone_sequence" in replay.reason_codes
    assert "stale_timestamp" in replay.reason_codes


def test_trust_verifier_penalizes_delay_and_jamming_quality() -> None:
    cfg = load_yaml("config/default.yaml")
    nominal = TrustVerifier(cfg["trust"]).evaluate(
        _packet(sequence=1, timestamp=0.0),
        t=0.05,
        state=np.zeros(4),
        max_accel=3.0,
    )
    degraded = TrustVerifier(cfg["trust"]).evaluate(
        _packet(sequence=1, timestamp=0.0, signal_quality=0.2, generated_delay=1.2),
        t=0.9,
        state=np.zeros(4),
        max_accel=3.0,
    )
    assert degraded.score < nominal.score
    assert degraded.label in {"suspicious", "untrusted"}
    assert "high_delay" in degraded.reason_codes
    assert "low_signal_quality" in degraded.reason_codes

from __future__ import annotations

import numpy as np

from simulation.communication import CommandPacket
from simulation.rehandover import SecureRehandoverManager
from simulation.trust_verifier import TrustResult
from simulation.utils import load_yaml


def test_secure_rehandover_requires_consecutive_trusted_packets() -> None:
    cfg = load_yaml("config/default.yaml")
    manager = SecureRehandoverManager(cfg["rehandover"])
    trust = TrustResult(score=0.9, label="trusted", components={}, reason_codes=[])
    state = np.zeros(4)
    packet = CommandPacket(
        command=np.zeros(2),
        timestamp=0.0,
        sequence=1,
        auth_valid=True,
        signal_quality=1.0,
        generated_delay=0.01,
        predicted_state=np.zeros(4),
    )
    for k in range(cfg["rehandover"]["consecutive_trusted_packets"] - 1):
        status = manager.update(k * 0.1, state, packet, trust, shield_ok=True, in_degraded_mode=True)
        assert status.state != "BLENDING"
    status = manager.update(1.0, state, packet, trust, shield_ok=True, in_degraded_mode=True)
    assert status.state == "BLENDING"


def test_secure_rehandover_rejects_state_mismatch() -> None:
    cfg = load_yaml("config/default.yaml")
    manager = SecureRehandoverManager(cfg["rehandover"])
    trust = TrustResult(score=0.9, label="trusted", components={}, reason_codes=[])
    packet = CommandPacket(
        command=np.zeros(2),
        timestamp=0.0,
        sequence=1,
        auth_valid=True,
        signal_quality=1.0,
        generated_delay=0.01,
        predicted_state=np.array([100.0, 0.0, 0.0, 0.0]),
    )
    status = manager.update(0.0, np.zeros(4), packet, trust, shield_ok=True, in_degraded_mode=True)
    assert status.state == "WAIT_TRUST"
    assert status.consecutive_trusted == 0

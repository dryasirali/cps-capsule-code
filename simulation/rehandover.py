"""Secure re-handover protocol after degraded cloud trust."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from simulation.communication import CommandPacket
from simulation.trust_verifier import TrustResult


@dataclass
class RehandoverStatus:
    """Current re-handover state and transition diagnostics."""

    state: str = "IDLE"
    consecutive_trusted: int = 0
    blend_step: int = 0
    start_time: float | None = None
    duration: float = 0.0
    success: bool = False
    failures: int = 0
    state_mismatch: float = float("inf")


class SecureRehandoverManager:
    """State machine for gradual, trust-gated authority transfer to the cloud."""

    def __init__(self, cfg: dict) -> None:
        self.required_trusted = int(cfg["consecutive_trusted_packets"])
        self.transition_steps = int(cfg["transition_steps"])
        self.max_state_mismatch = float(cfg["max_state_mismatch"])
        self.stable_speed_threshold = float(cfg["stable_speed_threshold"])
        self.max_failed_attempts = int(cfg.get("max_failed_attempts", 3))
        self.status = RehandoverStatus()

    def reset(self) -> None:
        self.status = RehandoverStatus()

    def update(
        self,
        t: float,
        state: np.ndarray,
        packet: CommandPacket | None,
        trust: TrustResult,
        shield_ok: bool,
        in_degraded_mode: bool,
    ) -> RehandoverStatus:
        """Advance the re-handover protocol."""

        if not in_degraded_mode:
            if self.status.state not in {"IDLE"} and self.status.success:
                pass
            self.status = RehandoverStatus()
            return self.status

        mismatch = self._state_mismatch(state, packet)
        self.status.state_mismatch = mismatch
        trusted_now = (
            packet is not None
            and trust.label == "trusted"
            and mismatch <= self.max_state_mismatch
            and shield_ok
            and float(np.linalg.norm(state[2:4])) <= self.stable_speed_threshold
        )
        if trusted_now:
            self.status.consecutive_trusted += 1
        else:
            if self.status.state == "BLENDING":
                self.status.failures += 1
            self.status.consecutive_trusted = 0
            if self.status.failures > self.max_failed_attempts:
                self.status.state = "FAILED"
            elif self.status.state != "FAILED":
                self.status.state = "WAIT_TRUST"
            return self.status

        if self.status.consecutive_trusted >= self.required_trusted and self.status.state not in {"BLENDING", "COMPLETE"}:
            self.status.state = "BLENDING"
            self.status.start_time = t
            self.status.blend_step = 0

        if self.status.state == "BLENDING":
            self.status.blend_step += 1
            self.status.duration = self.status.blend_step
            if self.status.blend_step >= self.transition_steps:
                self.status.state = "COMPLETE"
                self.status.success = True
        return self.status

    def blend_weight(self) -> float:
        """Weight applied to the cloud command while blending from local control."""

        if self.status.state != "BLENDING":
            return 0.0
        return float(np.clip(self.status.blend_step / max(self.transition_steps, 1), 0.0, 1.0))

    def _state_mismatch(self, state: np.ndarray, packet: CommandPacket | None) -> float:
        if packet is None or packet.predicted_state is None:
            return float("inf")
        return float(np.linalg.norm(packet.predicted_state[:2] - state[:2]))

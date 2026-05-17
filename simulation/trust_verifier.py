"""Trust-aware cloud command verification."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from simulation.communication import CommandPacket


@dataclass
class TrustResult:
    """Trust-verification result with component-level interpretability."""

    score: float
    label: str
    components: dict[str, float]
    reason_codes: list[str] = field(default_factory=list)


class TrustVerifier:
    """Cloud Command Trust Score (CCTS) implementation.

    The CCTS is a weighted score over authentication, freshness, sequence
    monotonicity, communication health, feasibility, and dynamics consistency.
    """

    def __init__(self, cfg: dict, dt: float = 0.1, max_speed: float | None = None) -> None:
        self.trusted_threshold = float(cfg["trusted_threshold"])
        self.suspicious_threshold = float(cfg["suspicious_threshold"])
        self.freshness_horizon_s = float(cfg["freshness_horizon_s"])
        self.delay_horizon_s = float(cfg["delay_horizon_s"])
        self.state_mismatch_scale = float(cfg["state_mismatch_scale"])
        self.max_command_norm_factor = float(cfg["max_command_norm_factor"])
        self.recent_window = int(cfg["recent_window"])
        self.weights = {k: float(v) for k, v in cfg["weights"].items()}
        self.dt = float(dt)
        self.max_speed = None if max_speed is None else float(max_speed)
        self.last_sequence = -1
        self.loss_history: list[int] = []

    def reset(self) -> None:
        self.last_sequence = -1
        self.loss_history.clear()

    def evaluate(
        self,
        packet: CommandPacket | None,
        t: float,
        state: np.ndarray,
        max_accel: float,
    ) -> TrustResult:
        """Return CCTS, label, and reason codes for a candidate packet."""

        if packet is None:
            self._append_loss(1)
            return TrustResult(
                score=0.0,
                label="unavailable",
                components=self._zero_components(loss_history=1.0 - self._loss_rate()),
                reason_codes=["no_packet"],
            )

        self._append_loss(0)
        age = max(0.0, float(t - packet.timestamp))
        components: dict[str, float] = {}
        components["authentication"] = 1.0 if packet.auth_valid and not packet.corrupted else 0.0
        components["freshness"] = float(np.clip(1.0 - age / self.freshness_horizon_s, 0.0, 1.0))
        components["sequence"] = 1.0 if packet.sequence > self.last_sequence else 0.0
        components["delay"] = float(np.clip(1.0 - packet.generated_delay / self.delay_horizon_s, 0.0, 1.0))
        components["loss_history"] = float(np.clip(1.0 - self._loss_rate(), 0.0, 1.0))
        command_norm = float(np.linalg.norm(packet.command))
        allowed = max_accel * self.max_command_norm_factor
        components["magnitude"] = float(np.clip(1.0 - max(0.0, command_norm - allowed) / max(allowed, 1e-9), 0.0, 1.0))
        if packet.predicted_state is None:
            components["dynamics"] = 0.55
            mismatch = 0.0
        else:
            pos_dim = min(len(packet.command), len(state) // 2, len(packet.predicted_state) // 2)
            local_pred = self._predict_next_state(state, packet.command, pos_dim)
            pred_dim = min(2 * pos_dim, len(packet.predicted_state), len(local_pred))
            mismatch = float(np.linalg.norm(packet.predicted_state[:pred_dim] - local_pred[:pred_dim]))
            components["dynamics"] = float(np.exp(-mismatch / self.state_mismatch_scale))
        components["signal_quality"] = float(np.clip(packet.signal_quality, 0.0, 1.0))
        score = float(sum(self.weights[k] * components[k] for k in self.weights))

        reasons: list[str] = []
        if components["authentication"] < 0.5:
            reasons.append("auth_invalid")
        if components["freshness"] < 0.5:
            reasons.append("stale_timestamp")
        if components["sequence"] < 0.5:
            reasons.append("non_monotone_sequence")
        if components["delay"] < 0.5:
            reasons.append("high_delay")
        if components["magnitude"] < 0.8:
            reasons.append("command_magnitude")
        if components["dynamics"] < 0.55 or mismatch > self.state_mismatch_scale:
            reasons.append("state_mismatch")
        if components["signal_quality"] < 0.45:
            reasons.append("low_signal_quality")
        if components["loss_history"] < 0.65:
            reasons.append("recent_packet_loss")

        if packet.sequence > self.last_sequence:
            self.last_sequence = packet.sequence

        if score >= self.trusted_threshold:
            label = "trusted"
        elif score >= self.suspicious_threshold:
            label = "suspicious"
        else:
            label = "untrusted"
        return TrustResult(score=score, label=label, components=components, reason_codes=reasons)

    def _append_loss(self, loss: int) -> None:
        self.loss_history.append(int(loss))
        if len(self.loss_history) > self.recent_window:
            self.loss_history = self.loss_history[-self.recent_window :]

    def _loss_rate(self) -> float:
        if not self.loss_history:
            return 0.0
        return float(np.mean(self.loss_history))

    def _zero_components(self, loss_history: float = 0.0) -> dict[str, float]:
        return {
            "authentication": 0.0,
            "freshness": 0.0,
            "sequence": 0.0,
            "delay": 0.0,
            "loss_history": float(loss_history),
            "magnitude": 0.0,
            "dynamics": 0.0,
            "signal_quality": 0.0,
        }

    def _predict_next_state(self, state: np.ndarray, command: np.ndarray, pos_dim: int) -> np.ndarray:
        """Approximate the onboard one-step prediction used for consistency checks."""

        pred = np.asarray(state, dtype=float).copy()
        p = pred[:pos_dim]
        v = pred[pos_dim : 2 * pos_dim].copy()
        u = np.asarray(command, dtype=float)[:pos_dim]
        v_next = v + self.dt * u
        if self.max_speed is not None:
            speed = float(np.linalg.norm(v_next))
            if speed > self.max_speed:
                v_next = v_next / max(speed, 1e-9) * self.max_speed
        pred[pos_dim : 2 * pos_dim] = v_next
        pred[:pos_dim] = p + self.dt * v_next
        return pred

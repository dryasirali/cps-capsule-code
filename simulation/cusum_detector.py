"""CUSUM-based anomaly detector for cloud command verification.

Implements the cumulative-sum (CUSUM) fault-detection principle from:

    Pasqualetti, F., Dörfler, F., & Bullo, F. (2013).
    Attack detection and identification in cyber-physical systems.
    IEEE Transactions on Automatic Control, 58(11), 2715-2729.

The detector maintains a chi-squared-normalised cumulative residual over the
mismatch between the onboard one-step prediction and the cloud-supplied
predicted state.  When the cumulative score exceeds a threshold, an alarm is
raised and the capsule discards the cloud command.
"""

from __future__ import annotations

import numpy as np

from simulation.communication import CommandPacket


class CUSUMDetector:
    """One-sided CUSUM over cloud-state residuals.

    The reference slack ``k_slack`` is set to half the expected chi-squared
    value under normal operation so that the cumulative sum drifts to zero
    under benign channels and rises quickly under attack.
    """

    def __init__(
        self,
        threshold: float = 6.0,
        sigma: float = 1.8,
        k_slack: float = 0.5,
        dt: float = 0.1,
        max_speed: float = 5.0,
    ) -> None:
        self.threshold = float(threshold)
        self.sigma = float(sigma)
        self.k_slack = float(k_slack)
        self.dt = float(dt)
        self.max_speed = float(max_speed)
        self._cumsum: float = 0.0
        self._alarm: bool = False

    def reset(self) -> None:
        self._cumsum = 0.0
        self._alarm = False

    @property
    def cumsum(self) -> float:
        return self._cumsum

    @property
    def alarm(self) -> bool:
        return self._alarm

    def update(self, packet: CommandPacket | None, state: np.ndarray) -> bool:
        """Advance CUSUM with the current packet and onboard state.

        Returns True if the alarm is active (cloud command should be rejected).
        """
        if packet is None:
            residual = self.sigma * 3.0
        elif packet.predicted_state is None:
            residual = 0.0
        else:
            local_pred = self._predict(state, packet.command)
            pos_dim = min(len(packet.command), len(state) // 2)
            pred_len = min(2 * pos_dim, len(packet.predicted_state), len(local_pred))
            residual = float(np.linalg.norm(
                packet.predicted_state[:pred_len] - local_pred[:pred_len]
            ))

        score = residual / max(self.sigma, 1e-9) - self.k_slack
        self._cumsum = max(0.0, self._cumsum + score)
        self._alarm = self._cumsum >= self.threshold
        if self._alarm:
            self._cumsum = 0.0
        return self._alarm

    def _predict(self, state: np.ndarray, command: np.ndarray) -> np.ndarray:
        pos_dim = min(len(command), len(state) // 2)
        p = np.asarray(state[:pos_dim], dtype=float)
        v = np.asarray(state[pos_dim: 2 * pos_dim], dtype=float)
        u = np.asarray(command, dtype=float)[:pos_dim]
        v_next = v + self.dt * u
        speed = float(np.linalg.norm(v_next))
        if speed > self.max_speed:
            v_next = v_next / speed * self.max_speed
        p_next = p + self.dt * v_next
        pred = np.zeros(len(state), dtype=float)
        pred[:pos_dim] = p_next
        pred[pos_dim: 2 * pos_dim] = v_next
        return pred

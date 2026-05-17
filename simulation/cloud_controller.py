"""Cloud-side trajectory tracking controller."""

from __future__ import annotations

import numpy as np

from simulation.dynamics import UAVLimits


class CloudController:
    """PD trajectory tracking controller over a waypoint mission."""

    def __init__(
        self,
        waypoints: np.ndarray,
        limits: UAVLimits,
        kp: float = 0.75,
        kd: float = 1.15,
        waypoint_tolerance: float = 1.8,
        lookahead: int = 1,
    ) -> None:
        self.waypoints = np.asarray(waypoints, dtype=float)
        self.limits = limits
        self.kp = float(kp)
        self.kd = float(kd)
        self.waypoint_tolerance = float(waypoint_tolerance)
        self.lookahead = int(lookahead)
        self.index = 1 if len(self.waypoints) > 1 else 0

    def reset(self) -> None:
        self.index = 1 if len(self.waypoints) > 1 else 0

    def target_for_state(self, x: np.ndarray) -> np.ndarray:
        """Return the active waypoint, advancing as the vehicle gets close."""

        p = x[:2]
        while self.index < len(self.waypoints) - 1 and np.linalg.norm(p - self.waypoints[self.index]) < self.waypoint_tolerance:
            self.index += 1
        idx = min(self.index + max(0, self.lookahead - 1), len(self.waypoints) - 1)
        return self.waypoints[idx]

    def command(self, x: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Compute a bounded acceleration command and the target waypoint."""

        target = self.target_for_state(x)
        pos_error = target - x[:2]
        desired_velocity = self._desired_velocity(pos_error)
        vel_error = desired_velocity - x[2:4]
        u = self.kp * pos_error + self.kd * vel_error
        norm = float(np.linalg.norm(u))
        if norm > self.limits.max_accel:
            u = u / (norm + 1e-12) * self.limits.max_accel
        return u.astype(float), target.copy()

    def _desired_velocity(self, pos_error: np.ndarray) -> np.ndarray:
        dist = float(np.linalg.norm(pos_error))
        if dist < 1e-9:
            return np.zeros(2)
        speed = min(0.82 * self.limits.max_speed, 0.65 * dist)
        return pos_error / dist * speed

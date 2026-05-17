"""Onboard backup and recovery controllers."""

from __future__ import annotations

import numpy as np

from simulation.dynamics import UAVLimits


class LocalController:
    """PD controller for hover, waypoint recovery, and landing-zone approach."""

    def __init__(
        self,
        limits: UAVLimits,
        kp: float = 0.9,
        kd: float = 1.35,
        hover_kp: float = 0.6,
        hover_kd: float = 1.3,
        waypoint_tolerance: float = 1.3,
    ) -> None:
        self.limits = limits
        self.kp = float(kp)
        self.kd = float(kd)
        self.hover_kp = float(hover_kp)
        self.hover_kd = float(hover_kd)
        self.waypoint_tolerance = float(waypoint_tolerance)

    def hover(self, x: np.ndarray, hold_position: np.ndarray) -> np.ndarray:
        pos_error = np.asarray(hold_position, dtype=float) - x[:2]
        u = self.hover_kp * pos_error - self.hover_kd * x[2:4]
        return self._clip(u)

    def track_waypoint(self, x: np.ndarray, waypoint: np.ndarray) -> np.ndarray:
        waypoint = np.asarray(waypoint, dtype=float)
        pos_error = waypoint - x[:2]
        dist = float(np.linalg.norm(pos_error))
        if dist < 1e-9:
            desired_velocity = np.zeros(2)
        else:
            desired_velocity = pos_error / dist * min(self.limits.max_speed * 0.75, 0.9 * dist)
        u = self.kp * pos_error + self.kd * (desired_velocity - x[2:4])
        return self._clip(u)

    def stop(self, x: np.ndarray) -> np.ndarray:
        return self._clip(-self.hover_kd * x[2:4])

    def _clip(self, u: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(u))
        if norm > self.limits.max_accel:
            u = u / (norm + 1e-12) * self.limits.max_accel
        return np.asarray(u, dtype=float)

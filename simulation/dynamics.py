"""Discrete-time UAV point-mass dynamics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class UAVLimits:
    """Control and velocity limits for the 2D UAV model."""

    max_speed: float
    max_accel: float


@dataclass
class UAVState:
    """Planar state and battery proxy."""

    vector: np.ndarray
    battery: float

    @property
    def p(self) -> np.ndarray:
        return self.vector[:2]

    @property
    def v(self) -> np.ndarray:
        return self.vector[2:4]


class PointMassUAV:
    """Bounded-acceleration, bounded-velocity UAV model.

    The model is intentionally small enough for Monte Carlo sweeps but keeps the
    cyber-physical coupling explicit: malicious or stale accelerations affect
    velocity, position, obstacle clearance, and an energy proxy.
    """

    def __init__(
        self,
        dt: float,
        limits: UAVLimits,
        battery_base_drain: float,
        battery_speed_coeff: float,
        battery_accel_coeff: float,
    ) -> None:
        self.dt = float(dt)
        self.limits = limits
        self.battery_base_drain = float(battery_base_drain)
        self.battery_speed_coeff = float(battery_speed_coeff)
        self.battery_accel_coeff = float(battery_accel_coeff)

    def clip_control(self, u: np.ndarray) -> np.ndarray:
        """Clip a requested acceleration to the vehicle limit."""

        u = np.asarray(u, dtype=float).reshape(2)
        norm = float(np.linalg.norm(u))
        if norm > self.limits.max_accel:
            u = u / (norm + 1e-12) * self.limits.max_accel
        return u

    def predict(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Predict one step forward after applying bounded acceleration."""

        u = self.clip_control(u)
        p = np.asarray(x[:2], dtype=float)
        v = np.asarray(x[2:4], dtype=float)
        v_next = v + u * self.dt
        speed = float(np.linalg.norm(v_next))
        if speed > self.limits.max_speed:
            v_next = v_next / (speed + 1e-12) * self.limits.max_speed
        p_next = p + v_next * self.dt
        return np.array([p_next[0], p_next[1], v_next[0], v_next[1]], dtype=float)

    def step(self, state: UAVState, u: np.ndarray) -> tuple[UAVState, np.ndarray, float]:
        """Advance the UAV and return the next state, applied clipped command, and energy cost."""

        u_clip = self.clip_control(u)
        x_next = self.predict(state.vector, u_clip)
        speed = float(np.linalg.norm(x_next[2:4]))
        accel_norm = float(np.linalg.norm(u_clip))
        energy_cost = self.dt * (
            self.battery_base_drain
            + self.battery_speed_coeff * speed
            + self.battery_accel_coeff * accel_norm**2
        )
        next_battery = max(0.0, float(state.battery) - energy_cost)
        return UAVState(x_next, next_battery), u_clip, energy_cost

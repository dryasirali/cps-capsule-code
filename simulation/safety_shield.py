"""CBF-inspired projection safety shield."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from simulation.dynamics import UAVLimits
from simulation.utils import Environment, nearest_obstacle_distance, point_in_geofence

try:  # Optional dependency: experiments remain reproducible without it.
    import cvxpy as cp
except Exception:  # pragma: no cover - exercised only when cvxpy is installed.
    cp = None


@dataclass
class ShieldResult:
    """Safety-shield output and diagnostics."""

    command: np.ndarray
    intervention: bool
    correction_norm: float
    violated_constraints: list[str] = field(default_factory=list)
    rejected: bool = False
    predicted_min_distance: float = float("inf")


class SafetyShield:
    """Runtime safety filter for geofence, velocity, acceleration, and obstacles.

    The default implementation projects the nominal acceleration onto linearized
    one-step barrier constraints. It is not a formal continuous-time CBF proof,
    but it gives a reproducible CBF-inspired safety layer without requiring a QP
    solver.
    """

    def __init__(self, cfg: dict, limits: UAVLimits, env: Environment, dt: float) -> None:
        self.alpha = float(cfg["alpha"])
        self.boundary_margin = float(cfg["boundary_margin"])
        self.emergency_margin = float(cfg["emergency_margin"])
        self.rejection_correction_norm = float(cfg["rejection_correction_norm"])
        self.backend = str(cfg.get("backend", "projection")).lower()
        self.limits = limits
        self.env = env
        self.dt = float(dt)

    def filter(self, state: np.ndarray, u_nominal: np.ndarray) -> ShieldResult:
        if self.backend in {"cvxpy", "qp", "auto"} and cp is not None:
            qp_result = self._filter_qp(state, u_nominal)
            if qp_result is not None:
                return qp_result
        return self._filter_projection(state, u_nominal)

    def _filter_projection(self, state: np.ndarray, u_nominal: np.ndarray) -> ShieldResult:
        u0 = np.asarray(u_nominal, dtype=float).reshape(2)
        u = self._clip_accel(u0)
        violations: list[str] = []
        if np.linalg.norm(u - u0) > 1e-8:
            violations.append("acceleration_limit")

        p = state[:2]
        v = state[2:4]
        constraints = self._barrier_constraints(p, v)
        for name, a, b in constraints:
            # Constraint: a dot u >= b. Euclidean projection onto the half-space.
            if float(np.dot(a, u)) < b:
                denom = float(np.dot(a, a))
                if denom > 1e-12:
                    u = u + (b - float(np.dot(a, u))) / denom * a
                    violations.append(name)
                    u = self._clip_accel(u)

        u = self._enforce_velocity_limit(v, u, violations)
        predicted_p = self._predict_position(p, v, u)
        predicted_min_distance = nearest_obstacle_distance(predicted_p, self.env)
        if predicted_min_distance < self.env.clearance:
            violations.append("predicted_obstacle_clearance")
            u = self._repulsive_adjustment(p, v, u)
            u = self._clip_accel(u)
            predicted_p = self._predict_position(p, v, u)
            predicted_min_distance = nearest_obstacle_distance(predicted_p, self.env)

        if not point_in_geofence(predicted_p, self.env, margin=0.0):
            violations.append("predicted_geofence")

        correction_norm = float(np.linalg.norm(u - u0))
        safety_critical = any(
            v.startswith("obstacle:")
            or v.startswith("geofence")
            or v in {"predicted_obstacle_clearance", "predicted_geofence"}
            for v in violations
        )
        rejected = bool(
            predicted_min_distance < self.emergency_margin
            or not point_in_geofence(predicted_p, self.env, margin=-1e-6)
            or (correction_norm > self.rejection_correction_norm and safety_critical)
        )
        report_intervention = any(v != "velocity_limit" for v in violations)
        return ShieldResult(
            command=u.astype(float),
            intervention=report_intervention,
            correction_norm=correction_norm,
            violated_constraints=sorted(set(violations)),
            rejected=rejected,
            predicted_min_distance=float(predicted_min_distance),
        )

    def _filter_qp(self, state: np.ndarray, u_nominal: np.ndarray) -> ShieldResult | None:
        """Solve the one-step linearized CBF-QP when cvxpy is available.

        The QP uses the same linearized half-space constraints as the projection
        fallback. If the solver fails or returns an unsafe command, the caller
        falls back to the deterministic projection implementation.
        """

        assert cp is not None
        u0 = np.asarray(u_nominal, dtype=float).reshape(2)
        p = state[:2]
        v = state[2:4]
        u = cp.Variable(2)
        constraints = [
            cp.norm(u, 2) <= self.limits.max_accel,
            cp.norm(v + self.dt * u, 2) <= self.limits.max_speed,
        ]
        violated: list[str] = []
        for name, a, b in self._barrier_constraints(p, v):
            constraints.append(a @ u >= b)
            if float(np.dot(a, self._clip_accel(u0))) < b:
                violated.append(name)
        problem = cp.Problem(cp.Minimize(cp.sum_squares(u - u0)), constraints)
        try:
            problem.solve(solver=cp.CLARABEL, warm_start=True, verbose=False)
        except Exception:
            try:
                problem.solve(warm_start=True, verbose=False)
            except Exception:
                return None
        if u.value is None or problem.status not in {"optimal", "optimal_inaccurate"}:
            return None
        u_safe = np.asarray(u.value, dtype=float).reshape(2)
        predicted_p = self._predict_position(p, v, u_safe)
        predicted_min_distance = nearest_obstacle_distance(predicted_p, self.env)
        if predicted_min_distance < self.env.clearance:
            violated.append("predicted_obstacle_clearance")
        if not point_in_geofence(predicted_p, self.env, margin=0.0):
            violated.append("predicted_geofence")
        correction_norm = float(np.linalg.norm(u_safe - u0))
        safety_critical = any(
            name.startswith("obstacle:")
            or name.startswith("geofence")
            or name in {"predicted_obstacle_clearance", "predicted_geofence"}
            for name in violated
        )
        rejected = bool(
            predicted_min_distance < self.emergency_margin
            or not point_in_geofence(predicted_p, self.env, margin=-1e-6)
            or (correction_norm > self.rejection_correction_norm and safety_critical)
        )
        return ShieldResult(
            command=u_safe,
            intervention=bool(correction_norm > 1e-8 or violated),
            correction_norm=correction_norm,
            violated_constraints=sorted(set(violated)),
            rejected=rejected,
            predicted_min_distance=float(predicted_min_distance),
        )

    def _clip_accel(self, u: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(u))
        if norm > self.limits.max_accel:
            return u / (norm + 1e-12) * self.limits.max_accel
        return u.copy()

    def _enforce_velocity_limit(self, v: np.ndarray, u: np.ndarray, violations: list[str]) -> np.ndarray:
        v_next = v + u * self.dt
        speed = float(np.linalg.norm(v_next))
        if speed <= self.limits.max_speed:
            return u
        v_next = v_next / (speed + 1e-12) * self.limits.max_speed
        violations.append("velocity_limit")
        return (v_next - v) / self.dt

    def _predict_position(self, p: np.ndarray, v: np.ndarray, u: np.ndarray) -> np.ndarray:
        v_next = v + u * self.dt
        speed = float(np.linalg.norm(v_next))
        if speed > self.limits.max_speed:
            v_next = v_next / (speed + 1e-12) * self.limits.max_speed
        return p + v_next * self.dt

    def _barrier_constraints(self, p: np.ndarray, v: np.ndarray) -> list[tuple[str, np.ndarray, float]]:
        constraints: list[tuple[str, np.ndarray, float]] = []
        for obs in self.env.obstacles:
            radius = obs.radius + self.env.clearance
            rel = p - obs.center
            h = float(np.dot(rel, rel) - radius**2)
            grad = 2.0 * rel
            a = grad * self.dt
            b = -self.alpha * h - float(np.dot(grad, v))
            constraints.append((f"obstacle:{obs.name}", a, b))

        xmin, xmax, ymin, ymax = self.env.geofence
        boundary_defs = [
            ("geofence_xmin", np.array([1.0, 0.0]), p[0] - xmin - self.boundary_margin),
            ("geofence_xmax", np.array([-1.0, 0.0]), xmax - p[0] - self.boundary_margin),
            ("geofence_ymin", np.array([0.0, 1.0]), p[1] - ymin - self.boundary_margin),
            ("geofence_ymax", np.array([0.0, -1.0]), ymax - p[1] - self.boundary_margin),
        ]
        for name, grad, h in boundary_defs:
            a = grad * self.dt
            b = -self.alpha * float(h) - float(np.dot(grad, v))
            constraints.append((name, a, b))
        return constraints

    def _repulsive_adjustment(self, p: np.ndarray, v: np.ndarray, u: np.ndarray) -> np.ndarray:
        total = u.copy()
        for obs in self.env.obstacles:
            rel = p - obs.center
            dist = float(np.linalg.norm(rel))
            safe_radius = obs.radius + self.env.clearance
            if dist < safe_radius + 1.0:
                direction = rel / (dist + 1e-9) if dist > 1e-9 else np.array([1.0, 0.0])
                gain = (safe_radius + 1.0 - dist) / max(safe_radius, 1e-6)
                total += direction * gain * self.limits.max_accel
        return total

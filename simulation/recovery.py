"""Certified recovery-path planning and tracking."""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush

import numpy as np

from simulation.dynamics import UAVLimits
from simulation.local_controller import LocalController
from simulation.utils import Environment, geofence_margin, path_clearance, point_is_safe, segment_clearance


@dataclass
class RecoveryCertificate:
    """Certification output for a recovery corridor/path."""

    certified: bool
    minimum_clearance: float
    feasibility_margin: float
    reason: str


@dataclass
class RecoveryPlan:
    """Recovery path and tracking status."""

    path: np.ndarray
    certificate: RecoveryCertificate
    target_name: str
    emergency_land: bool = False
    index: int = 0


def certify_recovery_path(
    path: np.ndarray,
    env: Environment,
    limits: UAVLimits,
    min_clearance: float,
    max_segment_length: float,
) -> RecoveryCertificate:
    """Check geofence validity, obstacle clearance, segment length, and terminal safety."""

    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[0] == 0 or path.shape[1] != 2:
        return RecoveryCertificate(False, -float("inf"), -float("inf"), "empty_or_invalid_path")
    for p in path:
        if geofence_margin(p, env) < 0.0:
            return RecoveryCertificate(False, geofence_margin(p, env), -float("inf"), "geofence_violation")
    min_clear = path_clearance(path, env)
    if min_clear < min_clearance:
        return RecoveryCertificate(False, min_clear, min_clear - min_clearance, "insufficient_clearance")
    if len(path) > 1:
        max_seg = max(float(np.linalg.norm(path[i + 1] - path[i])) for i in range(len(path) - 1))
    else:
        max_seg = 0.0
    if max_seg > max_segment_length:
        return RecoveryCertificate(False, min_clear, max_segment_length - max_seg, "dynamic_segment_limit")
    if not point_is_safe(path[-1], env, min_clearance):
        return RecoveryCertificate(False, min_clear, min_clear - min_clearance, "unsafe_terminal")
    feasibility_margin = min(min_clear - min_clearance, max_segment_length - max_seg if len(path) > 1 else max_segment_length)
    return RecoveryCertificate(True, min_clear, feasibility_margin, "certified")


class RecoveryManager:
    """A* grid recovery planner plus waypoint tracker."""

    def __init__(self, cfg: dict, env: Environment, limits: UAVLimits, controller: LocalController) -> None:
        self.grid_resolution = float(cfg["grid_resolution"])
        self.max_segment_length = float(cfg["max_segment_length"])
        self.tracking_error_bound = float(cfg["tracking_error_bound"])
        self.env = env
        self.limits = limits
        self.controller = controller
        self.plan: RecoveryPlan | None = None

    def reset(self) -> None:
        self.plan = None

    def ensure_plan(self, state: np.ndarray, battery: float, low_battery_threshold: float) -> RecoveryPlan:
        """Create or reuse a certified recovery plan."""

        if self.plan is not None and self.plan.certificate.certified:
            return self.plan

        start = state[:2].copy()
        emergency_land = battery <= low_battery_threshold
        targets = self._target_points(emergency_land)
        best: RecoveryPlan | None = None
        for name, target in targets:
            path = self._plan_grid_path(start, target)
            if path is None:
                continue
            path = self._smooth_path(path)
            cert = certify_recovery_path(
                path,
                self.env,
                self.limits,
                self.env.recovery_clearance,
                self.max_segment_length,
            )
            if cert.certified:
                plan = RecoveryPlan(path=path, certificate=cert, target_name=name, emergency_land=emergency_land)
                if best is None or cert.minimum_clearance > best.certificate.minimum_clearance:
                    best = plan
        if best is None:
            hover_path = np.vstack([start, start])
            cert = certify_recovery_path(
                hover_path,
                self.env,
                self.limits,
                min(self.env.clearance, self.env.recovery_clearance),
                self.max_segment_length,
            )
            best = RecoveryPlan(
                path=hover_path,
                certificate=cert,
                target_name="hold_position",
                emergency_land=emergency_land,
            )
        self.plan = best
        return best

    def command(self, state: np.ndarray, battery: float, low_battery_threshold: float) -> tuple[np.ndarray, RecoveryPlan]:
        plan = self.ensure_plan(state, battery, low_battery_threshold)
        if len(plan.path) == 0:
            return self.controller.stop(state), plan
        if plan.index >= len(plan.path):
            plan.index = len(plan.path) - 1
        target = plan.path[plan.index]
        if np.linalg.norm(state[:2] - target) < self.controller.waypoint_tolerance and plan.index < len(plan.path) - 1:
            plan.index += 1
            target = plan.path[plan.index]
        if plan.index == len(plan.path) - 1 and np.linalg.norm(state[:2] - target) < self.controller.waypoint_tolerance:
            return self.controller.hover(state, target), plan
        return self.controller.track_waypoint(state, target), plan

    def _target_points(self, emergency_land: bool) -> list[tuple[str, np.ndarray]]:
        if emergency_land:
            return [(z.name, z.center.copy()) for z in self.env.landing_zones]
        points = [(f"recovery_{i}", p.copy()) for i, p in enumerate(self.env.recovery_waypoints)]
        points.extend((z.name, z.center.copy()) for z in self.env.landing_zones)
        return points

    def _plan_grid_path(self, start: np.ndarray, goal: np.ndarray) -> np.ndarray | None:
        r = self.grid_resolution
        xmin, xmax, ymin, ymax = self.env.geofence

        def to_cell(p: np.ndarray) -> tuple[int, int]:
            return (int(round((p[0] - xmin) / r)), int(round((p[1] - ymin) / r)))

        def to_point(cell: tuple[int, int]) -> np.ndarray:
            return np.array([xmin + cell[0] * r, ymin + cell[1] * r], dtype=float)

        nx = int(round((xmax - xmin) / r))
        ny = int(round((ymax - ymin) / r))
        start_cell = to_cell(start)
        goal_cell = to_cell(goal)

        def free(cell: tuple[int, int]) -> bool:
            i, j = cell
            if i < 0 or i > nx or j < 0 or j > ny:
                return False
            p = to_point(cell)
            return point_is_safe(p, self.env, self.env.recovery_clearance)

        if not free(start_cell):
            # Start may be close to a nominal corridor edge; permit it if it is not inside an obstacle.
            if not point_is_safe(start, self.env, self.env.clearance * 0.5):
                return None
        if not free(goal_cell):
            return None

        neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
        frontier: list[tuple[float, tuple[int, int]]] = []
        heappush(frontier, (0.0, start_cell))
        came_from: dict[tuple[int, int], tuple[int, int] | None] = {start_cell: None}
        cost: dict[tuple[int, int], float] = {start_cell: 0.0}
        while frontier:
            _, current = heappop(frontier)
            if current == goal_cell:
                break
            for di, dj in neighbors:
                nxt = (current[0] + di, current[1] + dj)
                if not free(nxt):
                    continue
                p0, p1 = to_point(current), to_point(nxt)
                if segment_clearance(p0, p1, self.env, samples=5) < self.env.recovery_clearance:
                    continue
                step_cost = float(np.linalg.norm(p1 - p0))
                new_cost = cost[current] + step_cost
                if nxt not in cost or new_cost < cost[nxt]:
                    cost[nxt] = new_cost
                    priority = new_cost + float(np.linalg.norm(p1 - goal))
                    heappush(frontier, (priority, nxt))
                    came_from[nxt] = current
        if goal_cell not in came_from:
            return None
        cells = []
        cur: tuple[int, int] | None = goal_cell
        while cur is not None:
            cells.append(cur)
            cur = came_from[cur]
        cells.reverse()
        points = [start]
        points.extend(to_point(c) for c in cells[1:-1])
        points.append(goal)
        return np.asarray(points, dtype=float)

    def _smooth_path(self, path: np.ndarray) -> np.ndarray:
        if len(path) <= 2:
            return path
        smoothed = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1:
                seg_len = float(np.linalg.norm(path[j] - path[i]))
                if seg_len <= self.max_segment_length and segment_clearance(path[i], path[j], self.env, samples=12) >= self.env.recovery_clearance:
                    break
                j -= 1
            smoothed.append(path[j])
            i = j
        return np.asarray(smoothed, dtype=float)

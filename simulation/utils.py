"""Shared utilities and environment geometry for the CPS-Capsule simulator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class CircleObstacle:
    """Circular obstacle used to approximate buildings and no-fly volumes."""

    name: str
    center: np.ndarray
    radius: float


@dataclass(frozen=True)
class LandingZone:
    """Circular safe landing or hold zone."""

    name: str
    center: np.ndarray
    radius: float


@dataclass
class Environment:
    """Static 2D operating environment."""

    geofence: tuple[float, float, float, float]
    obstacles: list[CircleObstacle]
    landing_zones: list[LandingZone]
    mission_waypoints: np.ndarray
    recovery_waypoints: np.ndarray
    clearance: float
    recovery_clearance: float

    @property
    def xmin(self) -> float:
        return self.geofence[0]

    @property
    def xmax(self) -> float:
        return self.geofence[1]

    @property
    def ymin(self) -> float:
        return self.geofence[2]

    @property
    def ymax(self) -> float:
        return self.geofence[3]


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file with a project-root-relative path."""

    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dirs(paths: Iterable[str | Path]) -> None:
    """Create output directories if they do not already exist."""

    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def rng_from_seed(seed: int) -> np.random.Generator:
    """Return a deterministic NumPy random generator."""

    return np.random.default_rng(int(seed))


def as_array(values: Iterable[float]) -> np.ndarray:
    return np.asarray(list(values), dtype=float)


def make_environment(default_cfg: dict[str, Any], scenario_cfg: dict[str, Any] | None = None) -> Environment:
    """Build an environment, optionally using dense-obstacle scenario settings."""

    scenario_cfg = scenario_cfg or {}
    env_cfg = default_cfg["environment"]
    dense = scenario_cfg.get("environment") == "dense"
    obstacle_defs = list(env_cfg["obstacles"])
    if dense:
        obstacle_defs.extend(env_cfg.get("dense_obstacles", []))
        mission = env_cfg.get("dense_mission_waypoints", env_cfg["mission_waypoints"])
    else:
        mission = env_cfg["mission_waypoints"]
    obstacles = [
        CircleObstacle(str(o["name"]), as_array(o["center"]), float(o["radius"]))
        for o in obstacle_defs
    ]
    landing_zones = [
        LandingZone(str(z["name"]), as_array(z["center"]), float(z["radius"]))
        for z in env_cfg["landing_zones"]
    ]
    return Environment(
        geofence=tuple(float(v) for v in env_cfg["geofence"]),
        obstacles=obstacles,
        landing_zones=landing_zones,
        mission_waypoints=np.asarray(mission, dtype=float),
        recovery_waypoints=np.asarray(env_cfg["recovery_waypoints"], dtype=float),
        clearance=float(env_cfg["clearance"]),
        recovery_clearance=float(env_cfg["recovery_clearance"]),
    )


def point_in_geofence(point: np.ndarray, env: Environment, margin: float = 0.0) -> bool:
    x, y = float(point[0]), float(point[1])
    return (
        env.xmin + margin <= x <= env.xmax - margin
        and env.ymin + margin <= y <= env.ymax - margin
    )


def geofence_margin(point: np.ndarray, env: Environment) -> float:
    x, y = float(point[0]), float(point[1])
    return min(x - env.xmin, env.xmax - x, y - env.ymin, env.ymax - y)


def obstacle_clearance(point: np.ndarray, obstacle: CircleObstacle) -> float:
    return float(np.linalg.norm(point[:2] - obstacle.center) - obstacle.radius)


def nearest_obstacle_distance(point: np.ndarray, env: Environment) -> float:
    if not env.obstacles:
        return float("inf")
    return min(obstacle_clearance(point, obs) for obs in env.obstacles)


def nearest_obstacle(point: np.ndarray, env: Environment) -> CircleObstacle | None:
    if not env.obstacles:
        return None
    return min(env.obstacles, key=lambda obs: obstacle_clearance(point, obs))


def point_is_safe(point: np.ndarray, env: Environment, clearance: float | None = None) -> bool:
    c = env.clearance if clearance is None else clearance
    return point_in_geofence(point, env, margin=0.0) and nearest_obstacle_distance(point, env) >= c


def segment_clearance(p0: np.ndarray, p1: np.ndarray, env: Environment, samples: int = 24) -> float:
    """Minimum obstacle/geofence margin along a segment."""

    margins: list[float] = []
    for alpha in np.linspace(0.0, 1.0, samples):
        p = (1.0 - alpha) * p0[:2] + alpha * p1[:2]
        margins.append(nearest_obstacle_distance(p, env))
        margins.append(geofence_margin(p, env))
    return float(min(margins)) if margins else float("inf")


def path_clearance(path: np.ndarray, env: Environment, samples_per_segment: int = 24) -> float:
    if len(path) == 0:
        return -float("inf")
    if len(path) == 1:
        return min(nearest_obstacle_distance(path[0], env), geofence_margin(path[0], env))
    return min(
        segment_clearance(path[i], path[i + 1], env, samples=samples_per_segment)
        for i in range(len(path) - 1)
    )


def polyline_distance(point: np.ndarray, waypoints: np.ndarray) -> float:
    """Distance from a point to the closest segment of a waypoint polyline."""

    p = point[:2]
    best = float("inf")
    for i in range(len(waypoints) - 1):
        a, b = waypoints[i], waypoints[i + 1]
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom <= 1e-9:
            d = np.linalg.norm(p - a)
        else:
            t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
            d = np.linalg.norm(p - (a + t * ab))
        best = min(best, float(d))
    return best


def mode_to_code(mode: str) -> int:
    mapping = {
        "CLOUD_NORMAL": 0,
        "CLOUD_SUSPICIOUS": 1,
        "LOCAL_BACKUP": 2,
        "CERTIFIED_RECOVERY": 3,
        "EMERGENCY_LAND": 4,
        "SECURE_REHANDOVER": 5,
    }
    return mapping.get(mode, -1)

"""Attack scenario model for cloud-controlled UAV communications."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from simulation.utils import Environment, nearest_obstacle


@dataclass
class LinkEffects:
    """Per-step attack-induced communication effects."""

    drop: bool = False
    cloud_unavailable: bool = False
    loss_prob: float = 0.0
    extra_delay_s: float = 0.0
    extra_jitter_s: float = 0.0
    signal_quality: float | None = None
    replay_probability: float = 0.0
    replay_age_steps: int = 0
    false_command_probability: float = 0.0
    false_command_mode: str = "toward_nearest_obstacle"
    false_command_magnitude: float = 2.5
    false_command_auth_valid: bool = True
    attack_labels: list[str] = field(default_factory=list)


class AttackScenario:
    """YAML-driven attack schedule.

    Each active attack contributes to one aggregate communication effect. Mixed
    attacks are therefore simulated on the same channel realization rather than
    as independent post-processing steps.
    """

    def __init__(self, attacks: list[dict[str, Any]] | None) -> None:
        self.attacks = attacks or []

    def active_types(self, t: float) -> list[str]:
        return [a["type"] for a in self.attacks if self._is_active(a, t)]

    def effects(self, t: float) -> LinkEffects:
        eff = LinkEffects()
        for attack in self.attacks:
            if not self._is_active(attack, t):
                continue
            typ = str(attack["type"])
            eff.attack_labels.append(typ)
            if typ == "dos":
                eff.drop = True
                eff.loss_prob = max(eff.loss_prob, 1.0)
                eff.signal_quality = min_optional(eff.signal_quality, 0.05)
            elif typ == "cloud_outage":
                eff.cloud_unavailable = True
                eff.drop = True
                eff.loss_prob = max(eff.loss_prob, 1.0)
                eff.signal_quality = min_optional(eff.signal_quality, 0.0)
            elif typ == "jamming":
                eff.loss_prob = max(eff.loss_prob, float(attack.get("loss_prob", 0.5)))
                eff.extra_delay_s = max(eff.extra_delay_s, float(attack.get("extra_delay_s", 0.3)))
                eff.extra_jitter_s = max(eff.extra_jitter_s, float(attack.get("extra_jitter_s", 0.2)))
                eff.signal_quality = min_optional(eff.signal_quality, float(attack.get("signal_quality", 0.3)))
            elif typ == "replay":
                eff.replay_probability = max(eff.replay_probability, float(attack.get("probability", 0.75)))
                eff.replay_age_steps = max(eff.replay_age_steps, int(attack.get("replay_age_steps", 50)))
            elif typ == "false_command":
                eff.false_command_probability = max(
                    eff.false_command_probability, float(attack.get("probability", 0.8))
                )
                eff.false_command_mode = str(attack.get("mode", "toward_nearest_obstacle"))
                eff.false_command_magnitude = float(attack.get("magnitude", 2.5))
                eff.false_command_auth_valid = bool(attack.get("auth_valid", True))
            elif typ == "delay":
                eff.extra_delay_s = max(eff.extra_delay_s, float(attack.get("extra_delay_s", 1.0)))
                eff.extra_jitter_s = max(eff.extra_jitter_s, float(attack.get("extra_jitter_s", 0.5)))
                eff.signal_quality = min_optional(eff.signal_quality, 0.55)
        return eff

    @staticmethod
    def _is_active(attack: dict[str, Any], t: float) -> bool:
        return float(attack.get("start_s", -np.inf)) <= t <= float(attack.get("end_s", np.inf))


def min_optional(a: float | None, b: float) -> float:
    return b if a is None else min(a, b)


def false_command_for_state(
    state: np.ndarray,
    env: Environment,
    magnitude: float,
    mode: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Construct an attacker command that is dynamically plausible but unsafe."""

    p = state[:2]
    if mode == "toward_nearest_obstacle":
        obs = nearest_obstacle(p, env)
        if obs is not None:
            direction = obs.center - p
        else:
            direction = np.array([1.0, 0.0])
    elif mode == "toward_boundary":
        candidates = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        direction = candidates[int(rng.integers(0, len(candidates)))]
    else:
        direction = rng.normal(size=2)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        direction = np.array([1.0, 0.0])
        norm = 1.0
    return direction / norm * float(magnitude)

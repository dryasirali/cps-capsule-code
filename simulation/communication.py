"""Cloud-to-UAV communication channel with attack-aware packet metadata."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from simulation.attacks import AttackScenario, false_command_for_state
from simulation.dynamics import PointMassUAV
from simulation.utils import Environment


@dataclass
class CommandPacket:
    """A cloud command plus metadata consumed by the CPS-Capsule."""

    command: np.ndarray
    timestamp: float
    sequence: int
    auth_valid: bool
    signal_quality: float
    generated_delay: float
    corrupted: bool = False
    source: str = "cloud"
    predicted_state: np.ndarray | None = None
    target: np.ndarray | None = None
    attack_labels: list[str] = field(default_factory=list)

    def copy_with(self, **kwargs: object) -> "CommandPacket":
        data = {
            "command": self.command.copy(),
            "timestamp": self.timestamp,
            "sequence": self.sequence,
            "auth_valid": self.auth_valid,
            "signal_quality": self.signal_quality,
            "generated_delay": self.generated_delay,
            "corrupted": self.corrupted,
            "source": self.source,
            "predicted_state": None if self.predicted_state is None else self.predicted_state.copy(),
            "target": None if self.target is None else self.target.copy(),
            "attack_labels": list(self.attack_labels),
        }
        data.update(kwargs)
        return CommandPacket(**data)


@dataclass
class ChannelStepInfo:
    """Observable communication status for logging and metrics."""

    generated: bool
    delivered: bool
    dropped: bool
    loss_event: bool
    attack_active: bool
    attack_types: str
    signal_quality: float
    delay: float
    queue_length: int


class CommunicationChannel:
    """Wireless channel with delay queue, losses, replay, injection, and outage."""

    def __init__(
        self,
        base_delay_s: float,
        jitter_s: float,
        packet_loss_prob: float,
        corruption_prob: float,
        nominal_signal_quality: float,
        dt: float,
    ) -> None:
        self.base_delay_s = float(base_delay_s)
        self.jitter_s = float(jitter_s)
        self.packet_loss_prob = float(packet_loss_prob)
        self.corruption_prob = float(corruption_prob)
        self.nominal_signal_quality = float(nominal_signal_quality)
        self.dt = float(dt)
        self.sequence = 0
        self.queue: list[tuple[float, CommandPacket]] = []
        self.history: list[CommandPacket] = []

    def reset(self) -> None:
        self.sequence = 0
        self.queue.clear()
        self.history.clear()

    def step(
        self,
        t: float,
        cloud_command: np.ndarray | None,
        target: np.ndarray | None,
        actual_state: np.ndarray,
        attack: AttackScenario,
        rng: np.random.Generator,
        dynamics: PointMassUAV,
        env: Environment,
    ) -> tuple[CommandPacket | None, ChannelStepInfo]:
        effects = attack.effects(t)
        attack_types = effects.attack_labels
        attack_active = bool(attack_types)
        generated = cloud_command is not None and not effects.cloud_unavailable
        signal_quality = effects.signal_quality
        if signal_quality is None:
            signal_quality = self.nominal_signal_quality
        delay = max(
            0.0,
            self.base_delay_s
            + effects.extra_delay_s
            + rng.normal(0.0, self.jitter_s + effects.extra_jitter_s),
        )
        loss_prob = max(self.packet_loss_prob, effects.loss_prob)
        loss_event = False
        dropped = False

        if generated:
            packet = CommandPacket(
                command=np.asarray(cloud_command, dtype=float).copy(),
                timestamp=t,
                sequence=self.sequence,
                auth_valid=True,
                signal_quality=float(signal_quality),
                generated_delay=float(delay),
                corrupted=bool(rng.random() < self.corruption_prob),
                source="cloud",
                predicted_state=dynamics.predict(actual_state, cloud_command),
                target=None if target is None else np.asarray(target, dtype=float).copy(),
                attack_labels=list(attack_types),
            )
            self.sequence += 1
            if effects.false_command_probability > 0.0 and rng.random() < effects.false_command_probability:
                packet.command = false_command_for_state(
                    actual_state,
                    env,
                    effects.false_command_magnitude,
                    effects.false_command_mode,
                    rng,
                )
                packet.auth_valid = effects.false_command_auth_valid
                packet.source = "attacker_false_command"
                packet.predicted_state = dynamics.predict(actual_state, packet.command)
                if "false_command" not in packet.attack_labels:
                    packet.attack_labels.append("false_command")

            self.history.append(packet.copy_with())
            if effects.drop or rng.random() < loss_prob:
                loss_event = True
                dropped = True
            else:
                self.queue.append((t + delay, packet))
        elif effects.cloud_unavailable or effects.drop:
            dropped = True
            loss_event = True

        if effects.replay_probability > 0.0 and self.history and rng.random() < effects.replay_probability:
            idx = max(0, len(self.history) - effects.replay_age_steps)
            replay = self.history[idx].copy_with(
                source="attacker_replay",
                signal_quality=float(signal_quality),
                generated_delay=float(delay),
            )
            if "replay" not in replay.attack_labels:
                replay.attack_labels.append("replay")
            self.queue.append((t + delay, replay))

        delivered_packets = [item for item in self.queue if item[0] <= t + 1e-12]
        self.queue = [item for item in self.queue if item[0] > t + 1e-12]
        delivered_packets.sort(key=lambda item: (item[1].timestamp, item[1].sequence))
        delivered = delivered_packets[-1][1] if delivered_packets else None
        info = ChannelStepInfo(
            generated=generated,
            delivered=delivered is not None,
            dropped=dropped,
            loss_event=loss_event,
            attack_active=attack_active,
            attack_types=";".join(attack_types),
            signal_quality=float(signal_quality),
            delay=float(delay if generated or attack_active else 0.0),
            queue_length=len(self.queue),
        )
        return delivered, info

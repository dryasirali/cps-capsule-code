from __future__ import annotations

from simulation.attacks import AttackScenario


def test_dos_attack_marks_drop_and_active_interval() -> None:
    attack = AttackScenario([{"type": "dos", "start_s": 1.0, "end_s": 2.0}])
    inactive = attack.effects(0.5)
    active = attack.effects(1.5)
    assert inactive.drop is False
    assert active.drop is True
    assert active.loss_prob == 1.0
    assert "dos" in active.attack_labels


def test_mixed_attack_aggregates_link_effects() -> None:
    attack = AttackScenario(
        [
            {"type": "jamming", "start_s": 0.0, "end_s": 10.0, "loss_prob": 0.5, "signal_quality": 0.2},
            {"type": "delay", "start_s": 0.0, "end_s": 10.0, "extra_delay_s": 1.0},
        ]
    )
    effects = attack.effects(5.0)
    assert effects.loss_prob == 0.5
    assert effects.extra_delay_s == 1.0
    assert effects.signal_quality == 0.2
    assert set(effects.attack_labels) == {"jamming", "delay"}

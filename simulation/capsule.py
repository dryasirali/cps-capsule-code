"""CPS-Capsule and baseline control policies."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from simulation.communication import CommandPacket
from simulation.cusum_detector import CUSUMDetector
from simulation.dynamics import UAVLimits
from simulation.local_controller import LocalController
from simulation.recovery import RecoveryManager, RecoveryPlan
from simulation.rehandover import RehandoverStatus, SecureRehandoverManager
from simulation.safety_shield import SafetyShield, ShieldResult
from simulation.trust_verifier import TrustResult, TrustVerifier
from simulation.utils import Environment


METHOD_LABELS = {
    "cloud_only": "Cloud-only",
    "conventional_failsafe": "Conventional failsafe",
    "auth_only": "Authentication/freshness only",
    "obstacle_aware_failsafe": "Failsafe + local avoidance",
    "shield_only": "Safety shield only",
    "trust_only": "Trust verification only",
    "simplex_backup": "Simplex-style backup",
    "robust_local_fallback": "Robust local fallback",
    "emergency_landing_no_rehandover": "Emergency landing planner",
    "cusum_baseline": "CUSUM anomaly detector (Pasqualetti et al., 2013)",
    "cps_capsule": "CPS-Capsule",
    "ablation_no_trust": "CPS no trust",
    "ablation_no_shield": "CPS no shield",
    "ablation_no_recovery": "CPS no recovery",
    "ablation_no_rehandover": "CPS no re-handover",
}


@dataclass
class CapsuleOutput:
    """Control output and module diagnostics for one simulator step."""

    command: np.ndarray
    mode: str
    trust: TrustResult
    shield: ShieldResult
    recovery_plan: RecoveryPlan | None = None
    rehandover: RehandoverStatus = field(default_factory=RehandoverStatus)
    safety_status: str = "nominal"
    recovery_status: str = "inactive"
    module_times: dict[str, float] = field(default_factory=dict)


class CPSCapsulePolicy:
    """Implements baselines, ablations, and the full CPS-Capsule."""

    def __init__(
        self,
        method: str,
        default_cfg: dict,
        env: Environment,
        limits: UAVLimits,
        dt: float,
    ) -> None:
        self.method = method
        self.cfg = default_cfg
        self.env = env
        self.limits = limits
        self.dt = float(dt)
        lc_cfg = default_cfg["local_controller"]
        self.local = LocalController(
            limits=limits,
            kp=lc_cfg["kp"],
            kd=lc_cfg["kd"],
            hover_kp=lc_cfg["hover_kp"],
            hover_kd=lc_cfg["hover_kd"],
            waypoint_tolerance=lc_cfg["waypoint_tolerance"],
        )
        self.trust = TrustVerifier(default_cfg["trust"], dt=dt, max_speed=limits.max_speed)
        self.shield = SafetyShield(default_cfg["safety_shield"], limits, env, dt)
        self.recovery = RecoveryManager(default_cfg["recovery"], env, limits, self.local)
        self.rehandover = SecureRehandoverManager(default_cfg["rehandover"])
        cusum_cfg = default_cfg.get("cusum_baseline", {})
        self.cusum = CUSUMDetector(
            threshold=float(cusum_cfg.get("threshold", 6.0)),
            sigma=float(cusum_cfg.get("sigma", 1.8)),
            k_slack=float(cusum_cfg.get("k_slack", 0.5)),
            dt=dt,
            max_speed=limits.max_speed,
        )
        self.last_command = np.zeros(2)
        self.last_packet_time = -float("inf")
        self.auth_last_sequence = -1
        self.hold_position: np.ndarray | None = None
        self.local_mission_index = 1 if len(env.mission_waypoints) > 1 else 0
        self.degraded = False

    def reset(self) -> None:
        self.trust.reset()
        self.recovery.reset()
        self.rehandover.reset()
        self.cusum.reset()
        self.last_command = np.zeros(2)
        self.last_packet_time = -float("inf")
        self.auth_last_sequence = -1
        self.hold_position = None
        self.local_mission_index = 1 if len(self.env.mission_waypoints) > 1 else 0
        self.degraded = False

    def step(
        self,
        packet: CommandPacket | None,
        t: float,
        state: np.ndarray,
        battery: float,
    ) -> CapsuleOutput:
        if self.method == "cloud_only":
            return self._cloud_only(packet, t)
        if self.method == "conventional_failsafe":
            return self._conventional_failsafe(packet, t, state)
        if self.method == "auth_only":
            return self._auth_only(packet, t, state)
        if self.method == "obstacle_aware_failsafe":
            return self._obstacle_aware_failsafe(packet, t, state)
        if self.method == "shield_only":
            return self._shield_only(packet, t, state)
        if self.method == "trust_only":
            return self._trust_only(packet, t, state)
        if self.method == "simplex_backup":
            return self._simplex_backup(packet, t, state, battery)
        if self.method == "robust_local_fallback":
            return self._robust_local_fallback(packet, t, state)
        if self.method == "emergency_landing_no_rehandover":
            return self._emergency_landing_no_rehandover(packet, t, state)
        if self.method == "cusum_baseline":
            return self._cusum_baseline(packet, t, state)
        return self._capsule_family(packet, t, state, battery)

    def _cusum_baseline(
        self,
        packet: CommandPacket | None,
        t: float,
        state: np.ndarray,
    ) -> CapsuleOutput:
        """CUSUM residual-based attack detector (Pasqualetti et al., IEEE TAC 2013).

        Monitors the chi-squared normalised mismatch between the cloud predicted
        state and the onboard one-step prediction.  When the CUSUM statistic
        exceeds the threshold an alarm is raised and the cloud command is
        discarded in favour of a local hover command.  The detector auto-resets
        its accumulator on alarm, allowing it to recover when the channel clears.
        """
        tic = perf_counter()
        alarm = self.cusum.update(packet, state)
        cusum_time = perf_counter() - tic

        timeout = float(self.cfg["baselines"]["failsafe_loss_timeout_s"])
        trust = self._not_evaluated_trust(packet, trusted_if_packet=(packet is not None and not alarm))

        if not alarm and packet is not None:
            self.last_command = packet.command.copy()
            self.last_packet_time = t
            self.hold_position = None
            self.degraded = False
            shield = self.shield.filter(state, packet.command)
            mode = "CLOUD_NORMAL"
            command = shield.command
        else:
            self.degraded = True
            if self.hold_position is None:
                self.hold_position = state[:2].copy()
            if packet is not None and not alarm and t - self.last_packet_time <= timeout:
                command = self.last_command.copy()
                shield = self.shield.filter(state, command)
                mode = "CLOUD_SUSPICIOUS"
            else:
                command = self.local.hover(state, self.hold_position)
                shield = self.shield.filter(state, command)
                command = shield.command
                mode = "LOCAL_BACKUP"

        return CapsuleOutput(
            command=command,
            mode=mode,
            trust=trust,
            shield=shield,
            safety_status=f"cusum_alarm={alarm}",
            module_times={"cusum_time_s": cusum_time},
        )

    def _cloud_only(self, packet: CommandPacket | None, t: float) -> CapsuleOutput:
        trust = self._not_evaluated_trust(packet)
        if packet is not None:
            self.last_command = packet.command.copy()
            self.last_packet_time = t
        shield = self._pass_through_shield(self.last_command)
        mode = "CLOUD_NORMAL" if packet is not None else "LOCAL_BACKUP"
        return CapsuleOutput(command=self.last_command.copy(), mode=mode, trust=trust, shield=shield)

    def _conventional_failsafe(self, packet: CommandPacket | None, t: float, state: np.ndarray) -> CapsuleOutput:
        trust = self._not_evaluated_trust(packet)
        timeout = float(self.cfg["baselines"]["failsafe_loss_timeout_s"])
        if packet is not None:
            self.last_command = packet.command.copy()
            self.last_packet_time = t
            self.hold_position = None
            mode = "CLOUD_NORMAL"
            command = self.last_command.copy()
        elif t - self.last_packet_time > timeout:
            if self.hold_position is None:
                self.hold_position = state[:2].copy()
            command = self.local.hover(state, self.hold_position)
            mode = "LOCAL_BACKUP"
        else:
            command = self.last_command.copy()
            mode = "CLOUD_SUSPICIOUS"
        return CapsuleOutput(command=command, mode=mode, trust=trust, shield=self._pass_through_shield(command))

    def _obstacle_aware_failsafe(self, packet: CommandPacket | None, t: float, state: np.ndarray) -> CapsuleOutput:
        base = self._conventional_failsafe(packet, t, state)
        shield = self.shield.filter(state, base.command)
        mode = base.mode
        if shield.rejected and base.mode != "CLOUD_NORMAL":
            mode = "LOCAL_BACKUP"
        return CapsuleOutput(
            command=shield.command,
            mode=mode,
            trust=base.trust,
            shield=shield,
            safety_status="failsafe_with_local_avoidance",
        )

    def _shield_only(self, packet: CommandPacket | None, t: float, state: np.ndarray) -> CapsuleOutput:
        trust = self._not_evaluated_trust(packet, trusted_if_packet=packet is not None)
        timeout = float(self.cfg["baselines"]["failsafe_loss_timeout_s"])
        if packet is not None:
            self.last_packet_time = t
            self.last_command = packet.command.copy()
            nominal = packet.command
            mode = "CLOUD_NORMAL"
        elif t - self.last_packet_time > timeout:
            if self.hold_position is None:
                self.hold_position = state[:2].copy()
            nominal = self.local.hover(state, self.hold_position)
            mode = "LOCAL_BACKUP"
        else:
            nominal = self.last_command
            mode = "CLOUD_SUSPICIOUS"
        shield = self.shield.filter(state, nominal)
        if shield.rejected:
            if self.hold_position is None:
                self.hold_position = state[:2].copy()
            backup = self.local.hover(state, self.hold_position)
            shield = self.shield.filter(state, backup)
            mode = "LOCAL_BACKUP"
        return CapsuleOutput(command=shield.command, mode=mode, trust=trust, shield=shield, safety_status="shield_only")

    def _trust_only(self, packet: CommandPacket | None, t: float, state: np.ndarray) -> CapsuleOutput:
        tic = perf_counter()
        trust = self.trust.evaluate(packet, t, state, self.limits.max_accel)
        trust_time = perf_counter() - tic
        timeout = float(self.cfg["baselines"]["auth_loss_timeout_s"])
        if packet is not None and trust.label in {"trusted", "suspicious"}:
            self.last_packet_time = t
            self.last_command = packet.command.copy()
            command = packet.command.copy()
            mode = "CLOUD_NORMAL" if trust.label == "trusted" else "CLOUD_SUSPICIOUS"
        elif t - self.last_packet_time > timeout:
            if self.hold_position is None:
                self.hold_position = state[:2].copy()
            command = self.local.hover(state, self.hold_position)
            mode = "LOCAL_BACKUP"
        else:
            command = self.last_command.copy()
            mode = "CLOUD_SUSPICIOUS"
        return CapsuleOutput(
            command=command,
            mode=mode,
            trust=trust,
            shield=self._pass_through_shield(command),
            safety_status="trust_only",
            module_times={"trust_time_s": trust_time},
        )

    def _simplex_backup(
        self,
        packet: CommandPacket | None,
        t: float,
        state: np.ndarray,
        battery: float,
    ) -> CapsuleOutput:
        trust = self._not_evaluated_trust(packet, trusted_if_packet=packet is not None)
        timeout = float(self.cfg["baselines"]["failsafe_loss_timeout_s"])
        if packet is not None:
            self.last_packet_time = t
            self.last_command = packet.command.copy()
            cloud_shield = self.shield.filter(state, packet.command)
            if not cloud_shield.rejected:
                self.degraded = False
                return CapsuleOutput(
                    command=cloud_shield.command,
                    mode="CLOUD_NORMAL",
                    trust=trust,
                    shield=cloud_shield,
                    safety_status="simplex_primary",
                )
        if packet is None and t - self.last_packet_time <= timeout and not self.degraded:
            shield = self.shield.filter(state, self.last_command)
            return CapsuleOutput(command=shield.command, mode="CLOUD_SUSPICIOUS", trust=trust, shield=shield)
        self.degraded = True
        command, plan = self._recovery_command(state, battery, disable_recovery=False)
        shield = self.shield.filter(state, command)
        return CapsuleOutput(
            command=shield.command,
            mode="CERTIFIED_RECOVERY" if plan is not None else "LOCAL_BACKUP",
            trust=trust,
            shield=shield,
            recovery_plan=plan,
            safety_status="simplex_backup",
            recovery_status="certified" if plan is not None and plan.certificate.certified else "backup",
        )

    def _robust_local_fallback(self, packet: CommandPacket | None, t: float, state: np.ndarray) -> CapsuleOutput:
        trust = self._not_evaluated_trust(packet, trusted_if_packet=packet is not None)
        timeout = float(self.cfg["baselines"]["failsafe_loss_timeout_s"])
        if packet is not None:
            self.last_packet_time = t
            self.last_command = packet.command.copy()
            command = packet.command.copy()
            mode = "CLOUD_NORMAL"
            shield = self._pass_through_shield(command)
        elif t - self.last_packet_time > timeout:
            command = self._local_mission_command(state)
            shield = self.shield.filter(state, command)
            command = shield.command
            mode = "LOCAL_BACKUP"
        else:
            command = self.last_command.copy()
            shield = self._pass_through_shield(command)
            mode = "CLOUD_SUSPICIOUS"
        return CapsuleOutput(command=command, mode=mode, trust=trust, shield=shield, safety_status="robust_local_fallback")

    def _emergency_landing_no_rehandover(
        self,
        packet: CommandPacket | None,
        t: float,
        state: np.ndarray,
    ) -> CapsuleOutput:
        trust = self.trust.evaluate(packet, t, state, self.limits.max_accel)
        cloud_shield = self._shield_packet(state, packet, disable_shield=False)
        if packet is not None and trust.label == "trusted" and not cloud_shield.rejected and not self.degraded:
            self.last_packet_time = t
            return CapsuleOutput(command=cloud_shield.command, mode="CLOUD_NORMAL", trust=trust, shield=cloud_shield)
        self.degraded = True
        command, plan = self.recovery.command(state, battery=0.0, low_battery_threshold=1.0)
        shield = self.shield.filter(state, command)
        return CapsuleOutput(
            command=shield.command,
            mode="EMERGENCY_LAND",
            trust=trust,
            shield=shield,
            recovery_plan=plan,
            safety_status="emergency_landing_no_rehandover",
            recovery_status="landing_plan",
        )

    def _auth_only(self, packet: CommandPacket | None, t: float, state: np.ndarray) -> CapsuleOutput:
        timeout = float(self.cfg["baselines"]["auth_loss_timeout_s"])
        max_age = float(self.cfg["communication"]["max_accepted_age_s"])
        valid = False
        if packet is not None:
            valid = (
                packet.auth_valid
                and not packet.corrupted
                and t - packet.timestamp <= max_age
                and packet.sequence > self.auth_last_sequence
            )
        trust = TrustResult(
            score=1.0 if valid else 0.0,
            label="trusted" if valid else ("unavailable" if packet is None else "untrusted"),
            components={
                "authentication": 1.0 if packet is not None and packet.auth_valid else 0.0,
                "freshness": 1.0 if packet is not None and t - packet.timestamp <= max_age else 0.0,
                "sequence": 1.0 if packet is not None and packet.sequence > self.auth_last_sequence else 0.0,
                "delay": 0.0,
                "loss_history": 0.0,
                "magnitude": 0.0,
                "dynamics": 0.0,
                "signal_quality": 0.0,
            },
            reason_codes=[] if valid else ["auth_or_freshness_reject"],
        )
        if valid and packet is not None:
            self.last_command = packet.command.copy()
            self.last_packet_time = t
            self.auth_last_sequence = max(self.auth_last_sequence, packet.sequence)
            self.hold_position = None
            command = self.last_command.copy()
            mode = "CLOUD_NORMAL"
        elif t - self.last_packet_time > timeout:
            if self.hold_position is None:
                self.hold_position = state[:2].copy()
            command = self.local.hover(state, self.hold_position)
            mode = "LOCAL_BACKUP"
        else:
            command = self.last_command.copy()
            mode = "CLOUD_SUSPICIOUS"
        return CapsuleOutput(command=command, mode=mode, trust=trust, shield=self._pass_through_shield(command))

    def _capsule_family(
        self,
        packet: CommandPacket | None,
        t: float,
        state: np.ndarray,
        battery: float,
    ) -> CapsuleOutput:
        disable_trust = self.method == "ablation_no_trust"
        disable_shield = self.method == "ablation_no_shield"
        disable_recovery = self.method == "ablation_no_recovery"
        disable_rehandover = self.method == "ablation_no_rehandover"

        times: dict[str, float] = {}
        tic = perf_counter()
        if disable_trust:
            trust = self._not_evaluated_trust(packet, trusted_if_packet=True)
        else:
            trust = self.trust.evaluate(packet, t, state, self.limits.max_accel)
        times["trust_time_s"] = perf_counter() - tic

        tic = perf_counter()
        cloud_shield = self._shield_packet(state, packet, disable_shield)
        times["shield_time_s"] = perf_counter() - tic
        cloud_usable = (
            packet is not None
            and trust.label in {"trusted", "suspicious"}
            and (disable_shield or not cloud_shield.rejected)
        )
        if cloud_usable:
            self.last_packet_time = t
            self.last_command = cloud_shield.command.copy()

        loss_timeout = float(self.cfg["baselines"].get("capsule_loss_timeout_s", 0.7))
        startup_grace = packet is None and self.last_packet_time == -float("inf") and t <= loss_timeout
        if startup_grace:
            command = self.local.stop(state)
            grace_shield = self._pass_through_shield(command)
            if not disable_shield:
                grace_shield = self.shield.filter(state, command)
                command = grace_shield.command
            return CapsuleOutput(
                command=command,
                mode="CLOUD_SUSPICIOUS",
                trust=trust,
                shield=grace_shield,
                safety_status="startup_wait_for_first_packet",
                module_times=times,
            )

        brief_loss = packet is None and not self.degraded and (t - self.last_packet_time) <= loss_timeout
        if brief_loss:
            hold_shield = self._pass_through_shield(self.last_command)
            command = self.last_command.copy()
            if not disable_shield:
                hold_shield = self.shield.filter(state, command)
                command = hold_shield.command
            return CapsuleOutput(
                command=command,
                mode="CLOUD_SUSPICIOUS",
                trust=trust,
                shield=hold_shield,
                safety_status="brief_packet_loss_hold",
                module_times=times,
            )

        critical_battery = battery <= float(self.cfg["uav"]["critical_battery_threshold"])
        must_recover = (
            trust.label in {"untrusted", "unavailable"}
            or (packet is None and (self.degraded or (t - self.last_packet_time) > loss_timeout))
            or cloud_shield.rejected
            or critical_battery
        )

        if must_recover:
            self.degraded = True
            return self._recover_or_backup(
                state,
                battery,
                trust,
                cloud_shield,
                disable_recovery,
                safety_status="cloud_untrusted_or_unsafe",
                module_times=times,
            )

        if trust.label == "suspicious" and cloud_usable and not self.degraded:
            self.degraded = True
            if self.hold_position is None:
                self.hold_position = state[:2].copy()
            local_cmd = self.local.hover(state, self.hold_position)
            if not disable_shield:
                local_cmd = self.shield.filter(state, local_cmd).command
            command = 0.55 * cloud_shield.command + 0.45 * local_cmd
            return CapsuleOutput(
                command=command,
                mode="CLOUD_SUSPICIOUS",
                trust=trust,
                shield=cloud_shield,
                safety_status="suspicious_blend",
                module_times=times,
            )

        if self.degraded and cloud_usable:
            if disable_rehandover:
                self.degraded = False
                self.recovery.reset()
                return CapsuleOutput(
                    command=cloud_shield.command,
                    mode="CLOUD_NORMAL",
                    trust=trust,
                    shield=cloud_shield,
                    safety_status="immediate_rehandover_ablation",
                    rehandover=RehandoverStatus(state="COMPLETE", success=True),
                    module_times=times,
                )
            tic = perf_counter()
            recovery_cmd, plan = self._recovery_command(state, battery, disable_recovery)
            times["recovery_time_s"] = perf_counter() - tic
            tic = perf_counter()
            status = self.rehandover.update(
                t=t,
                state=state,
                packet=packet,
                trust=trust,
                shield_ok=not cloud_shield.rejected,
                in_degraded_mode=True,
            )
            times["rehandover_time_s"] = perf_counter() - tic
            if status.success:
                self.degraded = False
                self.recovery.reset()
                return CapsuleOutput(
                    command=cloud_shield.command,
                    mode="CLOUD_NORMAL",
                    trust=trust,
                    shield=cloud_shield,
                    recovery_plan=plan,
                    rehandover=status,
                    safety_status="rehandover_complete",
                    recovery_status="completed",
                    module_times=times,
                )
            w = self.rehandover.blend_weight()
            command = (1.0 - w) * recovery_cmd + w * cloud_shield.command
            if not disable_shield:
                blend_shield = self.shield.filter(state, command)
                command = blend_shield.command
                cloud_shield = blend_shield
            return CapsuleOutput(
                command=command,
                mode="SECURE_REHANDOVER",
                trust=trust,
                shield=cloud_shield,
                recovery_plan=plan,
                rehandover=status,
                safety_status="rehandover_blending",
                recovery_status="active",
                module_times=times,
            )

        self.degraded = False
        self.rehandover.update(t, state, packet, trust, not cloud_shield.rejected, in_degraded_mode=False)
        return CapsuleOutput(
            command=cloud_shield.command,
            mode="CLOUD_NORMAL",
            trust=trust,
            shield=cloud_shield,
            safety_status="cloud_safe",
            module_times=times,
        )

    def _recover_or_backup(
        self,
        state: np.ndarray,
        battery: float,
        trust: TrustResult,
        cloud_shield: ShieldResult,
        disable_recovery: bool,
        safety_status: str,
        module_times: dict[str, float] | None = None,
    ) -> CapsuleOutput:
        module_times = module_times or {}
        tic = perf_counter()
        command, plan = self._recovery_command(state, battery, disable_recovery)
        module_times["recovery_time_s"] = module_times.get("recovery_time_s", 0.0) + (perf_counter() - tic)
        if self.method != "ablation_no_shield":
            tic = perf_counter()
            local_shield = self.shield.filter(state, command)
            module_times["shield_time_s"] = module_times.get("shield_time_s", 0.0) + (perf_counter() - tic)
            command = local_shield.command
        else:
            local_shield = self._pass_through_shield(command)
        mode = "LOCAL_BACKUP"
        recovery_status = "backup_hover"
        if plan is not None and not disable_recovery:
            mode = "EMERGENCY_LAND" if plan.emergency_land else "CERTIFIED_RECOVERY"
            recovery_status = "certified" if plan.certificate.certified else plan.certificate.reason
        return CapsuleOutput(
            command=command,
            mode=mode,
            trust=trust,
            shield=local_shield if local_shield.intervention else cloud_shield,
            recovery_plan=plan,
            rehandover=self.rehandover.status,
            safety_status=safety_status,
            recovery_status=recovery_status,
            module_times=module_times,
        )

    def _recovery_command(
        self,
        state: np.ndarray,
        battery: float,
        disable_recovery: bool,
    ) -> tuple[np.ndarray, RecoveryPlan | None]:
        if disable_recovery:
            if self.hold_position is None:
                self.hold_position = state[:2].copy()
            return self.local.hover(state, self.hold_position), None
        low_threshold = float(self.cfg["uav"]["low_battery_threshold"])
        return self.recovery.command(state, battery, low_threshold)

    def _local_mission_command(self, state: np.ndarray) -> np.ndarray:
        """Track the mission locally without cloud trust logic."""

        waypoints = self.env.mission_waypoints
        if len(waypoints) == 0:
            return self.local.stop(state)
        self.local_mission_index = min(self.local_mission_index, len(waypoints) - 1)
        while (
            self.local_mission_index < len(waypoints) - 1
            and np.linalg.norm(state[:2] - waypoints[self.local_mission_index]) < self.local.waypoint_tolerance
        ):
            self.local_mission_index += 1
        return self.local.track_waypoint(state, waypoints[self.local_mission_index])

    def _shield_packet(self, state: np.ndarray, packet: CommandPacket | None, disable_shield: bool) -> ShieldResult:
        if packet is None:
            return self._pass_through_shield(np.zeros(2))
        if disable_shield:
            return self._pass_through_shield(packet.command)
        return self.shield.filter(state, packet.command)

    def _pass_through_shield(self, command: np.ndarray) -> ShieldResult:
        return ShieldResult(
            command=np.asarray(command, dtype=float).copy(),
            intervention=False,
            correction_norm=0.0,
            violated_constraints=[],
            rejected=False,
        )

    def _not_evaluated_trust(self, packet: CommandPacket | None, trusted_if_packet: bool = False) -> TrustResult:
        if packet is None:
            score = 0.0
            label = "unavailable"
        else:
            score = 1.0 if trusted_if_packet else float("nan")
            label = "trusted" if trusted_if_packet else "not_evaluated"
        return TrustResult(
            score=score,
            label=label,
            components={
                "authentication": float(packet.auth_valid) if packet is not None else 0.0,
                "freshness": 1.0 if packet is not None else 0.0,
                "sequence": 1.0 if packet is not None else 0.0,
                "delay": 1.0 if packet is not None else 0.0,
                "loss_history": 1.0 if packet is not None else 0.0,
                "magnitude": 1.0 if packet is not None else 0.0,
                "dynamics": 1.0 if packet is not None else 0.0,
                "signal_quality": float(packet.signal_quality) if packet is not None else 0.0,
            },
            reason_codes=[] if packet is not None else ["no_packet"],
        )

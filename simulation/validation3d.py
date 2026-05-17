"""Lightweight 3D validation simulator for CPS-Capsule behavior.

The main paper experiments use a 2D double-integrator abstraction for high-volume
paired Monte Carlo evaluation. This module adds a second, explicitly scoped 3D
double-integrator validation layer with altitude bounds and cylindrical building
obstacles. It is not a nonlinear quadrotor, SITL, or hardware-in-the-loop model.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd

from simulation.communication import CommandPacket
from simulation.trust_verifier import TrustVerifier
from simulation.utils import ensure_dirs, load_yaml, mode_to_code, rng_from_seed


MODE_LABELS = {
    "cloud_only": "Cloud-only",
    "safety_filter_only": "Safety filter only",
    "cps_capsule_3d": "3D CPS-Capsule",
}


@dataclass(frozen=True)
class CylinderObstacle:
    """Vertical cylindrical no-fly volume used to approximate an urban building."""

    name: str
    center: np.ndarray
    radius: float
    z_min: float
    z_max: float


@dataclass
class Shield3DResult:
    """3D safety-filter command and diagnostics."""

    command: np.ndarray
    intervention: bool
    correction_norm: float
    obstacle_correction: bool
    geofence_correction: bool
    velocity_clip: bool
    rejected: bool
    predicted_clearance: float


@dataclass
class RecoveryCertificate3D:
    """Geometric recovery-path certificate for the 3D validation layer."""

    certified: bool
    minimum_clearance: float
    geofence_margin: float
    feasibility_margin: float
    reason: str


class ThreeDValidationSimulator:
    """Run one 3D validation scenario, method, and seed."""

    def __init__(self, cfg: dict, scenario: str, method: str, seed: int) -> None:
        self.cfg = cfg
        self.scenario = scenario
        self.scenario_cfg = cfg["scenarios"][scenario]
        self.method = method
        self.seed = int(seed)
        self.rng = rng_from_seed(seed + 10007)
        self.dt = float(cfg["simulation"]["dt"])
        self.horizon_s = float(cfg["simulation"]["horizon_s"])
        self.max_speed = float(cfg["uav"]["max_speed"])
        self.max_accel = float(cfg["uav"]["max_accel"])
        self.clearance = float(cfg["environment"]["clearance"])
        self.tracking_error_bound = float(cfg["environment"]["tracking_error_bound"])
        self.geofence = tuple(float(x) for x in cfg["environment"]["geofence"])
        self.obstacles = [
            CylinderObstacle(
                name=str(o["name"]),
                center=np.asarray(o["center"], dtype=float),
                radius=float(o["radius"]),
                z_min=float(o["z_min"]),
                z_max=float(o["z_max"]),
            )
            for o in cfg["environment"]["obstacles"]
        ]
        self.waypoints = np.asarray(cfg["environment"]["mission_waypoints"], dtype=float)
        self.recovery_path_template = np.asarray(cfg["environment"]["recovery_path"], dtype=float)
        self.landing_zone = np.asarray(cfg["environment"]["landing_zone"], dtype=float)
        self.trust = TrustVerifier(cfg["trust"])
        self.rehandover_cfg = cfg["rehandover"]
        self.reset()

    def reset(self) -> None:
        self.trust.reset()
        self.sequence = 0
        self.queue: list[tuple[float, CommandPacket]] = []
        self.history: list[CommandPacket] = []
        self.last_command = np.zeros(3)
        self.last_packet_time = -float("inf")
        self.waypoint_index = 1
        self.recovery_index = 1
        self.degraded = False
        self.consecutive_trusted = 0
        self.rehandover_steps = 0
        self.rehandover_success_seen = False
        self.current_mode = "CLOUD_NORMAL"

    def run(self) -> tuple[pd.DataFrame, dict]:
        self.reset()
        p0 = np.asarray(self.cfg["uav"]["start"], dtype=float)
        v0 = np.asarray(self.cfg["uav"]["initial_velocity"], dtype=float)
        state = np.r_[p0, v0]
        rows: list[dict] = []
        crashed = False
        cert = self.certify_recovery_path(np.vstack([p0, self.recovery_path_template[1:]]))
        steps = int(round(self.horizon_s / self.dt))
        for k in range(steps + 1):
            t = k * self.dt
            cloud_cmd, target = self.cloud_command(state)
            packet, channel_info = self.channel_step(t, state, cloud_cmd, target)
            tic = perf_counter()
            command, mode, trust_score, trust_label, shield, blend = self.policy_step(packet, t, state, cert)
            compute_time = perf_counter() - tic
            next_state = self.step_dynamics(state, command)
            min_clearance = self.nearest_clearance(next_state[:3])
            geo_margin = self.geofence_margin(next_state[:3])
            altitude_margin = min(next_state[2] - self.geofence[4], self.geofence[5] - next_state[2])
            safety_violation = min_clearance < self.clearance or geo_margin < 0.0
            crash_now = min_clearance < 0.0 or geo_margin < 0.0
            crashed = crashed or crash_now
            recovery_distance = float(np.linalg.norm(next_state[:3] - self.landing_zone))
            rows.append(
                {
                    "scenario": self.scenario,
                    "method": self.method,
                    "seed": self.seed,
                    "step": k,
                    "time": t,
                    "px": next_state[0],
                    "py": next_state[1],
                    "pz": next_state[2],
                    "vx": next_state[3],
                    "vy": next_state[4],
                    "vz": next_state[5],
                    "u_x": command[0],
                    "u_y": command[1],
                    "u_z": command[2],
                    "target_x": target[0],
                    "target_y": target[1],
                    "target_z": target[2],
                    "distance_to_goal": float(np.linalg.norm(next_state[:3] - self.waypoints[-1])),
                    "nearest_obstacle_distance": min_clearance,
                    "geofence_margin": geo_margin,
                    "altitude_margin": altitude_margin,
                    "recovery_distance": recovery_distance,
                    "safety_violation": int(safety_violation),
                    "crash": int(crashed),
                    "mode": mode,
                    "mode_code": mode_to_code(mode),
                    "trust_score": trust_score,
                    "trust_label": trust_label,
                    "attack_active": int(channel_info["attack_active"]),
                    "attack_types": channel_info["attack_types"],
                    "packet_source": "none" if packet is None else packet.source,
                    "packet_attack_labels": "" if packet is None else ";".join(packet.attack_labels),
                    "channel_loss_event": int(channel_info["loss_event"]),
                    "channel_delay": channel_info["delay"],
                    "channel_signal_quality": channel_info["signal_quality"],
                    "shield_intervention": int(shield.intervention),
                    "shield_obstacle_correction": int(shield.obstacle_correction),
                    "shield_geofence_correction": int(shield.geofence_correction),
                    "shield_velocity_clip": int(shield.velocity_clip),
                    "shield_rejected": int(shield.rejected),
                    "shield_correction_norm": shield.correction_norm,
                    "recovery_certified": int(cert.certified),
                    "recovery_clearance": cert.minimum_clearance,
                    "blend_lambda": blend,
                    "rehandover_success": int(self.rehandover_success_seen),
                    "compute_time_s": compute_time,
                }
            )
            state = next_state
            if crashed:
                break

        timeseries = pd.DataFrame(rows)
        metrics = self.metrics(timeseries, cert)
        return timeseries, metrics

    def cloud_command(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        while (
            self.waypoint_index < len(self.waypoints) - 1
            and np.linalg.norm(state[:3] - self.waypoints[self.waypoint_index]) < float(self.cfg["controller"]["waypoint_tolerance"])
        ):
            self.waypoint_index += 1
        target = self.waypoints[self.waypoint_index]
        kp = float(self.cfg["controller"]["kp"])
        kd = float(self.cfg["controller"]["kd"])
        command = kp * (target - state[:3]) - kd * state[3:6]
        return self.clip_norm(command, self.max_accel), target

    def channel_step(
        self,
        t: float,
        state: np.ndarray,
        cloud_cmd: np.ndarray,
        target: np.ndarray,
    ) -> tuple[CommandPacket | None, dict]:
        effects = self.attack_effects(t)
        signal_quality = effects["signal_quality"]
        delay = max(
            0.0,
            float(self.cfg["communication"]["base_delay_s"])
            + effects["extra_delay_s"]
            + self.rng.normal(0.0, float(self.cfg["communication"]["jitter_s"])),
        )
        loss_prob = max(float(self.cfg["communication"]["packet_loss_prob"]), effects["loss_prob"])
        attack_active = bool(effects["attack_types"])
        generated = not effects["drop"]
        loss_event = False
        packet: CommandPacket | None = None
        if generated:
            packet = CommandPacket(
                command=cloud_cmd.copy(),
                timestamp=t,
                sequence=self.sequence,
                auth_valid=True,
                signal_quality=signal_quality,
                generated_delay=delay,
                predicted_state=self.predict(state, cloud_cmd),
                target=target.copy(),
                attack_labels=list(effects["attack_types"]),
            )
            self.sequence += 1
            if self.rng.random() < effects["false_command_probability"]:
                packet.command = self.false_command(state)
                packet.predicted_state = self.predict(state, packet.command)
                packet.source = "attacker_false_command"
                packet.attack_labels.append("false_command")
            self.history.append(packet.copy_with())
            if self.rng.random() < loss_prob:
                loss_event = True
            else:
                self.queue.append((t + delay, packet))
        else:
            loss_event = True

        if self.history and self.rng.random() < effects["replay_probability"]:
            replay = self.history[max(0, len(self.history) - 30)].copy_with(
                source="attacker_replay",
                signal_quality=signal_quality,
                generated_delay=delay,
            )
            replay.attack_labels.append("replay")
            self.queue.append((t + delay, replay))

        delivered = [item for item in self.queue if item[0] <= t + 1e-12]
        self.queue = [item for item in self.queue if item[0] > t + 1e-12]
        delivered.sort(key=lambda item: (item[1].timestamp, item[1].sequence))
        packet_out = delivered[-1][1] if delivered else None
        return packet_out, {
            "attack_active": attack_active,
            "attack_types": ";".join(effects["attack_types"]),
            "loss_event": loss_event,
            "delay": delay if generated or attack_active else 0.0,
            "signal_quality": signal_quality,
        }

    def policy_step(
        self,
        packet: CommandPacket | None,
        t: float,
        state: np.ndarray,
        certificate: RecoveryCertificate3D,
    ) -> tuple[np.ndarray, str, float, str, Shield3DResult, float]:
        pass_shield = Shield3DResult(self.last_command.copy(), False, 0.0, False, False, False, False, float("inf"))
        if self.method == "cloud_only":
            if packet is not None:
                self.last_command = packet.command.copy()
                self.last_packet_time = t
            command = self.last_command.copy()
            return command, "CLOUD_NORMAL" if packet is not None else "LOCAL_BACKUP", float("nan"), "not_evaluated", pass_shield, 1.0

        if self.method == "safety_filter_only":
            if packet is not None:
                self.last_command = packet.command.copy()
                self.last_packet_time = t
            nominal = self.last_command.copy()
            shield = self.shield_3d(state, nominal)
            if shield.rejected:
                nominal = self.hover_command(state)
                shield = self.shield_3d(state, nominal)
                return shield.command, "LOCAL_BACKUP", float("nan"), "not_evaluated", shield, 0.0
            return shield.command, "CLOUD_NORMAL" if packet is not None else "CLOUD_SUSPICIOUS", float("nan"), "not_evaluated", shield, 1.0

        trust = self.trust.evaluate(packet, t, state, self.max_accel)
        candidate = packet.command.copy() if packet is not None else self.last_command.copy()
        shield = self.shield_3d(state, candidate)
        cloud_usable = packet is not None and trust.label in {"trusted", "suspicious"} and not shield.rejected
        if cloud_usable:
            self.last_command = shield.command.copy()
            self.last_packet_time = t

        loss_timeout = 0.7
        startup_grace = packet is None and self.last_packet_time == -float("inf") and t <= loss_timeout
        brief_loss = packet is None and not self.degraded and (t - self.last_packet_time) <= loss_timeout
        if startup_grace or brief_loss:
            hold = self.shield_3d(state, self.last_command)
            return hold.command, "CLOUD_SUSPICIOUS", trust.score, trust.label, hold, 1.0

        if self.degraded and cloud_usable and trust.label == "trusted":
            mismatch = np.linalg.norm(packet.predicted_state[:3] - state[:3]) if packet and packet.predicted_state is not None else 0.0
            if mismatch <= float(self.rehandover_cfg["max_state_mismatch"]):
                self.consecutive_trusted += 1
            else:
                self.consecutive_trusted = 0
            required = int(self.rehandover_cfg["consecutive_trusted_packets"])
            if self.consecutive_trusted >= required:
                self.rehandover_steps += 1
                transition = int(self.rehandover_cfg["transition_steps"])
                blend = min(1.0, self.rehandover_steps / max(transition, 1))
                recovery_cmd = self.recovery_command(state, certificate)
                command = (1.0 - blend) * recovery_cmd + blend * shield.command
                command = self.shield_3d(state, command).command
                if blend >= 1.0:
                    self.degraded = False
                    self.rehandover_success_seen = True
                    self.consecutive_trusted = 0
                    self.rehandover_steps = 0
                    return command, "CLOUD_NORMAL", trust.score, trust.label, shield, blend
                return command, "SECURE_REHANDOVER", trust.score, trust.label, shield, blend
            recovery_cmd = self.recovery_command(state, certificate)
            local_shield = self.shield_3d(state, recovery_cmd)
            return local_shield.command, "SECURE_REHANDOVER", trust.score, trust.label, local_shield, 0.0

        must_recover = (
            (packet is None and (self.degraded or (t - self.last_packet_time) > loss_timeout))
            or trust.label in {"untrusted", "unavailable"}
            or shield.rejected
            or (trust.label == "suspicious" and self.degraded)
        )
        if must_recover:
            self.degraded = True
            command = self.recovery_command(state, certificate)
            local_shield = self.shield_3d(state, command)
            mode = "CERTIFIED_RECOVERY" if certificate.certified else "EMERGENCY_LAND"
            return local_shield.command, mode, trust.score, trust.label, local_shield, 0.0

        if trust.label == "suspicious":
            self.degraded = True
            recovery_cmd = self.recovery_command(state, certificate)
            command = 0.55 * shield.command + 0.45 * recovery_cmd
            local_shield = self.shield_3d(state, command)
            return local_shield.command, "CLOUD_SUSPICIOUS", trust.score, trust.label, local_shield, 0.45

        self.degraded = False
        self.consecutive_trusted = 0
        self.rehandover_steps = 0
        return shield.command, "CLOUD_NORMAL", trust.score, trust.label, shield, 1.0

    def recovery_command(self, state: np.ndarray, certificate: RecoveryCertificate3D) -> np.ndarray:
        if not certificate.certified:
            target = self.landing_zone.copy()
            target[2] = max(float(self.cfg["uav"]["landing_altitude"]), state[2] - 1.0)
        else:
            recovery_altitude = float(self.cfg["uav"]["recovery_altitude"])
            high_landing = self.landing_zone.copy()
            high_landing[2] = recovery_altitude
            if state[2] < recovery_altitude - 1.2:
                target = np.array([state[0], state[1], recovery_altitude])
            elif np.linalg.norm(state[:2] - self.landing_zone[:2]) > 2.2:
                target = high_landing
            else:
                target = self.landing_zone.copy()
        kp = float(self.cfg["controller"]["hover_kp"])
        kd = float(self.cfg["controller"]["hover_kd"])
        return self.clip_norm(kp * (target - state[:3]) - kd * state[3:6], self.max_accel)

    def hover_command(self, state: np.ndarray) -> np.ndarray:
        target = state[:3].copy()
        return self.clip_norm(float(self.cfg["controller"]["hover_kp"]) * (target - state[:3]) - 1.2 * state[3:6], self.max_accel)

    def shield_3d(self, state: np.ndarray, u_nominal: np.ndarray) -> Shield3DResult:
        u0 = np.asarray(u_nominal, dtype=float).reshape(3)
        u = self.clip_norm(u0, self.max_accel)
        accel_clip = bool(np.linalg.norm(u - u0) > 1e-8)
        v_next = state[3:6] + self.dt * u
        velocity_clip = False
        if np.linalg.norm(v_next) > self.max_speed:
            v_next = self.clip_norm(v_next, self.max_speed)
            u = (v_next - state[3:6]) / self.dt
            velocity_clip = True

        p_next = state[:3] + self.dt * v_next
        obstacle_correction = False
        geofence_correction = False
        for obs in self.obstacles:
            safe_radius = obs.radius + self.clearance
            rel_xy = p_next[:2] - obs.center
            horiz = float(np.linalg.norm(rel_xy))
            z_near = obs.z_min - self.clearance <= p_next[2] <= obs.z_max + self.clearance
            if z_near and horiz < safe_radius + 1.5:
                direction_xy = rel_xy / (horiz + 1e-9) if horiz > 1e-9 else np.array([1.0, 0.0])
                repulse = (safe_radius + 1.5 - horiz) / max(safe_radius, 1e-6)
                u[:2] += direction_xy * repulse * self.max_accel
                if p_next[2] < obs.z_max + self.clearance + 1.0:
                    u[2] += 0.65 * self.max_accel
                obstacle_correction = True

        xmin, xmax, ymin, ymax, zmin, zmax = self.geofence
        p_next = self.predict(state, u)[:3]
        margins = np.array([p_next[0] - xmin, xmax - p_next[0], p_next[1] - ymin, ymax - p_next[1], p_next[2] - zmin, zmax - p_next[2]])
        if np.any(margins < self.clearance):
            if p_next[0] < xmin + self.clearance:
                u[0] += self.max_accel * 0.5
            if p_next[0] > xmax - self.clearance:
                u[0] -= self.max_accel * 0.5
            if p_next[1] < ymin + self.clearance:
                u[1] += self.max_accel * 0.5
            if p_next[1] > ymax - self.clearance:
                u[1] -= self.max_accel * 0.5
            if p_next[2] < zmin + self.clearance:
                u[2] += self.max_accel * 0.7
            if p_next[2] > zmax - self.clearance:
                u[2] -= self.max_accel * 0.7
            geofence_correction = True

        u = self.clip_norm(u, self.max_accel)
        predicted = self.predict(state, u)
        predicted_clearance = self.nearest_clearance(predicted[:3])
        rejected = predicted_clearance < 0.25 or self.geofence_margin(predicted[:3]) < -1e-6
        intervention = accel_clip or obstacle_correction or geofence_correction
        return Shield3DResult(
            command=u,
            intervention=intervention,
            correction_norm=float(np.linalg.norm(u - u0)),
            obstacle_correction=obstacle_correction,
            geofence_correction=geofence_correction,
            velocity_clip=velocity_clip,
            rejected=rejected,
            predicted_clearance=predicted_clearance,
        )

    def attack_effects(self, t: float) -> dict:
        effects = {
            "drop": False,
            "loss_prob": 0.0,
            "extra_delay_s": 0.0,
            "signal_quality": float(self.cfg["communication"]["nominal_signal_quality"]),
            "false_command_probability": 0.0,
            "replay_probability": 0.0,
            "attack_types": [],
        }
        for attack in self.scenario_cfg.get("attacks", []):
            if not (float(attack["start"]) <= t <= float(attack["end"])):
                continue
            kind = attack["type"]
            effects["attack_types"].append(kind)
            if kind == "dos":
                effects["drop"] = True
                effects["signal_quality"] = 0.05
            elif kind == "mixed":
                effects["loss_prob"] = float(attack.get("loss_prob", 0.45))
                effects["extra_delay_s"] = float(attack.get("extra_delay_s", 0.55))
                effects["signal_quality"] = float(attack.get("signal_quality", 0.25))
                effects["false_command_probability"] = float(attack.get("false_command_probability", 0.35))
                effects["replay_probability"] = float(attack.get("replay_probability", 0.25))
        return effects

    def false_command(self, state: np.ndarray) -> np.ndarray:
        target_obs = min(self.obstacles, key=lambda obs: np.linalg.norm(state[:2] - obs.center))
        target = np.array([target_obs.center[0], target_obs.center[1], min(state[2], target_obs.z_max - 1.0)])
        direction = target - state[:3]
        return self.clip_norm(direction, 1.0) * self.max_accel

    def certify_recovery_path(self, path: np.ndarray) -> RecoveryCertificate3D:
        min_clearance = float("inf")
        min_geofence = float("inf")
        # The 3D recovery waypoints are tracked over multiple control steps; the
        # feasibility check bounds the time required for a segment rather than
        # treating a segment as one discrete-time jump.
        max_step = max(12.0 * self.max_speed, 1e-6)
        feasible_margin = float("inf")
        for i in range(len(path) - 1):
            p0 = path[i]
            p1 = path[i + 1]
            seg_len = float(np.linalg.norm(p1 - p0))
            feasible_margin = min(feasible_margin, max_step - seg_len)
            samples = max(12, int(np.ceil(seg_len / 0.75)))
            for alpha in np.linspace(0.0, 1.0, samples):
                p = (1.0 - alpha) * p0 + alpha * p1
                min_clearance = min(min_clearance, self.nearest_clearance(p))
                min_geofence = min(min_geofence, self.geofence_margin(p))
        margin = min(min_clearance - self.clearance - self.tracking_error_bound, min_geofence)
        certified = bool(margin >= 0.0 and feasible_margin >= 0.0)
        reason = "certified" if certified else "clearance_or_dynamic_margin"
        return RecoveryCertificate3D(certified, min_clearance, min_geofence, feasible_margin, reason)

    def step_dynamics(self, state: np.ndarray, command: np.ndarray) -> np.ndarray:
        u = self.clip_norm(command, self.max_accel)
        v_next = self.clip_norm(state[3:6] + self.dt * u, self.max_speed)
        p_next = state[:3] + self.dt * v_next
        return np.r_[p_next, v_next]

    def predict(self, state: np.ndarray, command: np.ndarray) -> np.ndarray:
        return self.step_dynamics(state, command)

    def nearest_clearance(self, point: np.ndarray) -> float:
        return min(self.cylinder_clearance(point, obs) for obs in self.obstacles)

    def cylinder_clearance(self, point: np.ndarray, obs: CylinderObstacle) -> float:
        horiz_surface = float(np.linalg.norm(point[:2] - obs.center) - obs.radius)
        if obs.z_min <= point[2] <= obs.z_max:
            return horiz_surface
        dz = obs.z_min - point[2] if point[2] < obs.z_min else point[2] - obs.z_max
        if horiz_surface < 0.0:
            return float(dz)
        return float(np.sqrt(horiz_surface**2 + dz**2))

    def geofence_margin(self, point: np.ndarray) -> float:
        xmin, xmax, ymin, ymax, zmin, zmax = self.geofence
        return float(min(point[0] - xmin, xmax - point[0], point[1] - ymin, ymax - point[1], point[2] - zmin, zmax - point[2]))

    def metrics(self, df: pd.DataFrame, cert: RecoveryCertificate3D) -> dict:
        mission_success = int(bool((df["distance_to_goal"] <= 3.0).any()) and not bool(df["crash"].any()))
        crash = int(bool(df["crash"].any()))
        safe_landing = int(
            (not crash)
            and not mission_success
            and bool((df["recovery_distance"] <= 4.0).any())
            and bool((df["mode"] == "CERTIFIED_RECOVERY").any())
        )
        safe_recovery = int(
            (not crash)
            and not mission_success
            and bool(df["mode"].isin(["CERTIFIED_RECOVERY", "SECURE_REHANDOVER"]).any())
        )
        safe_timeout = int((not crash) and not mission_success and not safe_landing and not safe_recovery)
        rehandover_attempted = int(bool(df["mode"].isin(["SECURE_REHANDOVER"]).any()))
        return {
            "scenario": self.scenario,
            "method": self.method,
            "seed": self.seed,
            "mission_success": mission_success,
            "safe_recovery": safe_recovery,
            "safe_landing": safe_landing,
            "safe_timeout": safe_timeout,
            "crash": crash,
            "minimum_obstacle_distance": float(df["nearest_obstacle_distance"].min()),
            "minimum_altitude_margin": float(df["altitude_margin"].min()),
            "safety_violation_count": int(df["safety_violation"].sum()),
            "shield_interventions": int(df["shield_intervention"].sum()),
            "obstacle_corrections": int(df["shield_obstacle_correction"].sum()),
            "geofence_corrections": int(df["shield_geofence_correction"].sum()),
            "rehandover_attempted": rehandover_attempted,
            "rehandover_success": int(bool(df["rehandover_success"].max())),
            "recovery_certified": int(cert.certified),
            "recovery_certificate_clearance": cert.minimum_clearance,
            "computation_time_per_step": float(df["compute_time_s"].mean()),
            "computation_time_p95": float(df["compute_time_s"].quantile(0.95)),
            "computation_time_p99": float(df["compute_time_s"].quantile(0.99)),
            "max_computation_time_per_step": float(df["compute_time_s"].max()),
        }

    @staticmethod
    def clip_norm(vector: np.ndarray, limit: float) -> np.ndarray:
        norm = float(np.linalg.norm(vector))
        if norm > limit:
            return np.asarray(vector, dtype=float) / (norm + 1e-12) * limit
        return np.asarray(vector, dtype=float).copy()


def summarize_validation3d(metrics: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 3D validation metrics across seeds."""

    rows: list[dict] = []
    for (scenario, method), group in metrics.groupby(["scenario", "method"], as_index=False):
        row: dict[str, float | str] = {"scenario": scenario, "method": method, "n": len(group)}
        for col in group.columns:
            if col in {"scenario", "method", "seed"}:
                continue
            vals = pd.to_numeric(group[col], errors="coerce")
            row[f"{col}_mean"] = float(vals.mean(skipna=True))
            row[f"{col}_std"] = float(vals.std(skipna=True))
            clean = vals.dropna()
            if len(clean) > 1:
                se = float(clean.std(ddof=1) / np.sqrt(len(clean)))
                row[f"{col}_ci95_low"] = float(clean.mean() - 1.96 * se)
                row[f"{col}_ci95_high"] = float(clean.mean() + 1.96 * se)
        rows.append(row)
    return pd.DataFrame(rows)


def run_validation3d() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the configured 3D validation grid and save CSV outputs."""

    cfg = load_yaml("config/validation3d.yaml")
    ensure_dirs(["results/csv"])
    timeseries_frames: list[pd.DataFrame] = []
    metric_rows: list[dict] = []
    scenarios = list(cfg["scenarios"].keys())
    methods = list(cfg["methods"])
    seeds = [int(s) for s in cfg["simulation"]["seeds"]]
    total = len(scenarios) * len(methods) * len(seeds)
    counter = 0
    for scenario in scenarios:
        for method in methods:
            for seed in seeds:
                counter += 1
                print(f"[3D {counter:03d}/{total:03d}] {scenario} / {method} / seed={seed}", flush=True)
                sim = ThreeDValidationSimulator(cfg, scenario, method, seed)
                ts, metrics = sim.run()
                timeseries_frames.append(ts)
                metric_rows.append(metrics)
    timeseries = pd.concat(timeseries_frames, ignore_index=True)
    metrics_df = pd.DataFrame(metric_rows)
    summary = summarize_validation3d(metrics_df)
    out_dir = "results/csv"
    timeseries.to_csv(f"{out_dir}/validation3d_timeseries.csv", index=False)
    metrics_df.to_csv(f"{out_dir}/validation3d_metrics.csv", index=False)
    summary.to_csv(f"{out_dir}/validation3d_summary.csv", index=False)
    return timeseries, metrics_df, summary

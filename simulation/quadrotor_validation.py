"""Simplified nonlinear quadrotor validation for CPS-Capsule.

This module adds an intentionally lightweight nonlinear-attitude validation
layer. The cloud/capsule command remains a desired translational acceleration,
but the plant maps that acceleration through thrust, tilt limits, first-order
attitude dynamics, drag, and gravity before updating position. It is not PX4,
SITL, or a hardware-in-the-loop model; it is a stronger dynamics check than the
double-integrator abstractions used for the high-volume experiments.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd

from simulation.communication import CommandPacket
from simulation.trust_verifier import TrustVerifier
from simulation.utils import ensure_dirs, load_yaml, mode_to_code, rng_from_seed


METHOD_LABELS = {
    "cloud_only": "Cloud-only",
    "trust_only_quadrotor": "Trust only",
    "safety_filter_only": "Safety filter only",
    "quad_cps_capsule": "Quadrotor CPS-Capsule",
}


@dataclass(frozen=True)
class QuadObstacle:
    name: str
    center: np.ndarray
    radius: float
    z_min: float
    z_max: float


@dataclass
class QuadShieldResult:
    command: np.ndarray
    intervention: bool
    rejected: bool
    correction_norm: float
    obstacle_correction: bool
    geofence_correction: bool
    velocity_clip: bool
    predicted_clearance: float


class QuadrotorValidationSimulator:
    """One nonlinear-attitude quadrotor validation run."""

    def __init__(self, cfg: dict, scenario: str, method: str, seed: int) -> None:
        self.cfg = cfg
        self.scenario = scenario
        self.scenario_cfg = cfg["scenarios"][scenario]
        self.method = method
        self.seed = int(seed)
        self.rng = rng_from_seed(seed + 50021)
        self.dt = float(cfg["simulation"]["dt"])
        self.horizon_s = float(cfg["simulation"]["horizon_s"])
        self.mass = float(cfg["uav"]["mass"])
        self.g = float(cfg["uav"]["gravity"])
        self.max_speed = float(cfg["uav"]["max_speed"])
        self.max_accel = float(cfg["uav"]["max_command_accel"])
        self.max_tilt = np.deg2rad(float(cfg["uav"]["max_tilt_deg"]))
        self.max_thrust = float(cfg["uav"]["max_thrust_to_weight"]) * self.mass * self.g
        self.min_thrust = float(cfg["uav"]["min_thrust_to_weight"]) * self.mass * self.g
        self.att_kp = float(cfg["uav"]["attitude_kp"])
        self.att_kd = float(cfg["uav"]["attitude_kd"])
        self.max_ang_accel = float(cfg["uav"]["max_angular_accel"])
        self.drag = float(cfg["uav"]["linear_drag"])
        self.clearance = float(cfg["environment"]["clearance"])
        self.geofence = tuple(float(x) for x in cfg["environment"]["geofence"])
        self.waypoints = np.asarray(cfg["environment"]["mission_waypoints"], dtype=float)
        self.landing_zone = np.asarray(cfg["environment"]["landing_zone"], dtype=float)
        self.obstacles = [
            QuadObstacle(
                str(o["name"]),
                np.asarray(o["center"], dtype=float),
                float(o["radius"]),
                float(o["z_min"]),
                float(o["z_max"]),
            )
            for o in cfg["environment"]["obstacles"]
        ]
        self.trust = TrustVerifier(cfg["trust"], dt=self.dt, max_speed=self.max_speed)
        self.reset()

    def reset(self) -> None:
        self.trust.reset()
        self.sequence = 0
        self.queue: list[tuple[float, CommandPacket]] = []
        self.history: list[CommandPacket] = []
        self.last_command = np.zeros(3)
        self.last_packet_time = -float("inf")
        self.waypoint_index = 1
        self.degraded = False
        self.consecutive_trusted = 0
        self.blend_step = 0
        self.rehandover_success_seen = False

    def run(self) -> tuple[pd.DataFrame, dict]:
        self.reset()
        p0 = np.asarray(self.cfg["uav"]["start"], dtype=float)
        v0 = np.asarray(self.cfg["uav"]["initial_velocity"], dtype=float)
        state = np.r_[p0, v0, np.zeros(3), np.zeros(3)]
        rows: list[dict] = []
        crashed = False
        for k in range(int(round(self.horizon_s / self.dt)) + 1):
            t = k * self.dt
            cloud_cmd, target = self.cloud_command(state)
            packet, channel = self.channel_step(t, state, cloud_cmd, target)
            tic = perf_counter()
            command, mode, trust_score, trust_label, shield, blend = self.policy_step(packet, t, state)
            compute_time = perf_counter() - tic
            next_state = self.step_dynamics(state, command)
            clearance = self.nearest_clearance(next_state[:3])
            geo_margin = self.geofence_margin(next_state[:3])
            crash_now = clearance < 0.0 or geo_margin < 0.0
            crashed = crashed or crash_now
            false_packet = int(packet is not None and ("false_command" in packet.attack_labels or packet.source == "attacker_false_command"))
            obstacle_directed_candidate = int(false_packet and self.is_obstacle_directed(state[:3], packet.command if packet else np.zeros(3)))
            obstacle_directed_applied = int(false_packet and self.is_obstacle_directed(state[:3], command))
            unsafe_after_shield = int(
                obstacle_directed_candidate
                and obstacle_directed_applied
                and not shield.rejected
                and not shield.obstacle_correction
                and not shield.geofence_correction
                and mode in {"CLOUD_NORMAL", "CLOUD_SUSPICIOUS"}
            )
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
                    "roll": next_state[6],
                    "pitch": next_state[7],
                    "yaw": next_state[8],
                    "u_x": command[0],
                    "u_y": command[1],
                    "u_z": command[2],
                    "target_x": target[0],
                    "target_y": target[1],
                    "target_z": target[2],
                    "distance_to_goal": float(np.linalg.norm(next_state[:3] - self.waypoints[-1])),
                    "nearest_obstacle_distance": clearance,
                    "geofence_margin": geo_margin,
                    "safety_violation": int(clearance < self.clearance or geo_margin < 0.0),
                    "crash": int(crashed),
                    "mode": mode,
                    "mode_code": mode_to_code(mode),
                    "trust_score": trust_score,
                    "trust_label": trust_label,
                    "attack_active": int(channel["attack_active"]),
                    "attack_types": channel["attack_types"],
                    "packet_source": "none" if packet is None else packet.source,
                    "packet_attack_labels": "" if packet is None else ";".join(packet.attack_labels),
                    "packet_false_command": false_packet,
                    "false_command_obstacle_directed_candidate": obstacle_directed_candidate,
                    "false_command_obstacle_directed_applied": obstacle_directed_applied,
                    "unsafe_command_accepted_after_shield": unsafe_after_shield,
                    "channel_loss_event": int(channel["loss_event"]),
                    "channel_delay": channel["delay"],
                    "channel_signal_quality": channel["signal_quality"],
                    "shield_intervention": int(shield.intervention),
                    "shield_obstacle_correction": int(shield.obstacle_correction),
                    "shield_geofence_correction": int(shield.geofence_correction),
                    "shield_velocity_clip": int(shield.velocity_clip),
                    "shield_rejected": int(shield.rejected),
                    "shield_correction_norm": shield.correction_norm,
                    "blend_lambda": blend,
                    "rehandover_success": int(self.rehandover_success_seen),
                    "compute_time_s": compute_time,
                }
            )
            state = next_state
            if crashed:
                break
        df = pd.DataFrame(rows)
        return df, self.metrics(df)

    def cloud_command(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        while (
            self.waypoint_index < len(self.waypoints) - 1
            and np.linalg.norm(state[:3] - self.waypoints[self.waypoint_index]) < float(self.cfg["controller"]["waypoint_tolerance"])
        ):
            self.waypoint_index += 1
        target = self.waypoints[self.waypoint_index]
        kp = float(self.cfg["controller"]["kp"])
        kd = float(self.cfg["controller"]["kd"])
        cmd = kp * (target - state[:3]) - kd * state[3:6]
        return self.clip_norm(cmd, self.max_accel), target

    def channel_step(self, t: float, state: np.ndarray, cloud_cmd: np.ndarray, target: np.ndarray) -> tuple[CommandPacket | None, dict]:
        effects = self.attack_effects(t)
        generated = not effects["drop"]
        signal_quality = effects["signal_quality"]
        delay = max(
            0.0,
            float(self.cfg["communication"]["base_delay_s"])
            + effects["extra_delay_s"]
            + self.rng.normal(0.0, float(self.cfg["communication"]["jitter_s"])),
        )
        loss_event = False
        if generated:
            cmd = cloud_cmd.copy()
            labels = list(effects["attack_types"])
            source = "cloud"
            if self.rng.random() < effects["false_command_probability"]:
                cmd = self.false_command(state)
                labels.append("false_command")
                source = "attacker_false_command"
            packet = CommandPacket(
                command=cmd,
                timestamp=t,
                sequence=self.sequence,
                auth_valid=True,
                signal_quality=signal_quality,
                generated_delay=delay,
                source=source,
                predicted_state=self.predict_double_integrator(state, cmd),
                target=target.copy(),
                attack_labels=labels,
            )
            self.sequence += 1
            self.history.append(packet.copy_with())
            if self.rng.random() >= effects["loss_prob"]:
                self.queue.append((t + delay, packet))
            else:
                loss_event = True
        else:
            loss_event = True
        if self.history and self.rng.random() < effects["replay_probability"]:
            replay = self.history[max(0, len(self.history) - 35)].copy_with(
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
            "attack_active": bool(effects["attack_types"]),
            "attack_types": ";".join(effects["attack_types"]),
            "loss_event": loss_event,
            "delay": delay if generated or effects["attack_types"] else 0.0,
            "signal_quality": signal_quality,
        }

    def policy_step(self, packet: CommandPacket | None, t: float, state: np.ndarray) -> tuple[np.ndarray, str, float, str, QuadShieldResult, float]:
        pass_shield = QuadShieldResult(self.last_command.copy(), False, False, 0.0, False, False, False, float("inf"))
        if self.method == "cloud_only":
            if packet is not None:
                self.last_command = packet.command.copy()
                self.last_packet_time = t
            return self.last_command.copy(), "CLOUD_NORMAL" if packet is not None else "LOCAL_BACKUP", float("nan"), "not_evaluated", pass_shield, 1.0

        trust = self.trust.evaluate(packet, t, state, self.max_accel)
        candidate = packet.command.copy() if packet is not None else self.last_command.copy()
        shield = self.shield(state, candidate)

        if self.method == "trust_only_quadrotor":
            if packet is not None and trust.label in {"trusted", "suspicious"}:
                self.last_command = packet.command.copy()
                self.last_packet_time = t
                return packet.command.copy(), "CLOUD_NORMAL", trust.score, trust.label, pass_shield, 1.0
            if t - self.last_packet_time > 0.7:
                return self.hover_command(state), "LOCAL_BACKUP", trust.score, trust.label, pass_shield, 0.0
            return self.last_command.copy(), "CLOUD_SUSPICIOUS", trust.score, trust.label, pass_shield, 0.0

        if self.method == "safety_filter_only":
            if packet is not None:
                self.last_command = packet.command.copy()
                self.last_packet_time = t
            nominal = self.last_command.copy()
            shield = self.shield(state, nominal)
            if shield.rejected:
                recovery = self.recovery_command(state)
                shield = self.shield(state, recovery)
                return shield.command, "LOCAL_BACKUP", float("nan"), "not_evaluated", shield, 0.0
            return shield.command, "CLOUD_NORMAL" if packet is not None else "CLOUD_SUSPICIOUS", float("nan"), "not_evaluated", shield, 1.0

        cloud_usable = packet is not None and trust.label in {"trusted", "suspicious"} and not shield.rejected
        if cloud_usable:
            self.last_command = shield.command.copy()
            self.last_packet_time = t
        loss_timeout = 0.7
        startup_grace = packet is None and self.last_packet_time == -float("inf") and t <= loss_timeout
        if startup_grace:
            hold = self.shield(state, self.hover_command(state))
            return hold.command, "CLOUD_SUSPICIOUS", trust.score, trust.label, hold, 0.0
        brief_loss = packet is None and not self.degraded and (t - self.last_packet_time) <= loss_timeout
        if brief_loss:
            hold = self.shield(state, self.last_command)
            return hold.command, "CLOUD_SUSPICIOUS", trust.score, trust.label, hold, 1.0

        must_recover = (
            packet is None and (self.degraded or (t - self.last_packet_time) > loss_timeout)
        ) or trust.label in {"untrusted", "unavailable"} or shield.rejected
        if must_recover:
            self.degraded = True
            recovery = self.shield(state, self.recovery_command(state))
            return recovery.command, "CERTIFIED_RECOVERY", trust.score, trust.label, recovery, 0.0

        if self.degraded and cloud_usable and trust.label == "trusted":
            mismatch = float(np.linalg.norm(packet.predicted_state[:3] - state[:3])) if packet and packet.predicted_state is not None else float("inf")
            if mismatch <= float(self.cfg["rehandover"]["max_state_mismatch"]):
                self.consecutive_trusted += 1
            else:
                self.consecutive_trusted = 0
            if self.consecutive_trusted >= int(self.cfg["rehandover"]["consecutive_trusted_packets"]):
                self.blend_step += 1
                blend = min(1.0, self.blend_step / max(int(self.cfg["rehandover"]["transition_steps"]), 1))
                command = (1.0 - blend) * self.recovery_command(state) + blend * shield.command
                final = self.shield(state, command)
                if blend >= 1.0:
                    self.degraded = False
                    self.blend_step = 0
                    self.consecutive_trusted = 0
                    self.rehandover_success_seen = True
                    return final.command, "CLOUD_NORMAL", trust.score, trust.label, final, blend
                return final.command, "SECURE_REHANDOVER", trust.score, trust.label, final, blend
            recovery = self.shield(state, self.recovery_command(state))
            return recovery.command, "SECURE_REHANDOVER", trust.score, trust.label, recovery, 0.0

        if trust.label == "suspicious":
            self.degraded = True
            mixed = 0.55 * shield.command + 0.45 * self.recovery_command(state)
            final = self.shield(state, mixed)
            return final.command, "CLOUD_SUSPICIOUS", trust.score, trust.label, final, 0.45

        self.degraded = False
        self.blend_step = 0
        self.consecutive_trusted = 0
        return shield.command, "CLOUD_NORMAL", trust.score, trust.label, shield, 1.0

    def step_dynamics(self, state: np.ndarray, command: np.ndarray) -> np.ndarray:
        a_cmd = self.clip_norm(command, self.max_accel)
        pos = state[:3]
        vel = state[3:6]
        angles = state[6:9]
        rates = state[9:12]
        desired_force = self.mass * (a_cmd + np.array([0.0, 0.0, self.g]))
        thrust = float(np.clip(np.linalg.norm(desired_force), self.min_thrust, self.max_thrust))
        body_z_des = desired_force / max(np.linalg.norm(desired_force), 1e-9)
        theta_des = float(np.clip(np.arctan2(body_z_des[0], max(body_z_des[2], 1e-6)), -self.max_tilt, self.max_tilt))
        phi_des = float(np.clip(-np.arctan2(body_z_des[1], max(body_z_des[2], 1e-6)), -self.max_tilt, self.max_tilt))
        desired_angles = np.array([phi_des, theta_des, 0.0])
        ang_acc = self.att_kp * (desired_angles - angles) - self.att_kd * rates
        ang_acc = np.clip(ang_acc, -self.max_ang_accel, self.max_ang_accel)
        rates_next = rates + self.dt * ang_acc
        angles_next = angles + self.dt * rates_next
        angles_next[:2] = np.clip(angles_next[:2], -self.max_tilt, self.max_tilt)
        rot = self.rotation_matrix(angles_next)
        acc = thrust / self.mass * rot[:, 2] - np.array([0.0, 0.0, self.g]) - self.drag * vel
        vel_next = vel + self.dt * acc
        vel_next = self.clip_norm(vel_next, self.max_speed)
        pos_next = pos + self.dt * vel_next
        return np.r_[pos_next, vel_next, angles_next, rates_next]

    def shield(self, state: np.ndarray, u_nominal: np.ndarray) -> QuadShieldResult:
        u0 = np.asarray(u_nominal, dtype=float).reshape(3)
        u = self.clip_norm(u0, self.max_accel)
        velocity_clip = False
        v_next = state[3:6] + self.dt * u
        if np.linalg.norm(v_next) > self.max_speed:
            v_next = self.clip_norm(v_next, self.max_speed)
            u = (v_next - state[3:6]) / self.dt
            velocity_clip = True
        p_next = self.predict_double_integrator(state, u)[:3]
        obstacle_correction = False
        geofence_correction = False
        current_p = state[:3]
        for obs in self.obstacles:
            rel = p_next[:2] - obs.center
            horiz = float(np.linalg.norm(rel))
            safe_radius = obs.radius + self.clearance
            z_near = obs.z_min - self.clearance <= p_next[2] <= obs.z_max + self.clearance
            current_rel = current_p[:2] - obs.center
            current_horiz = float(np.linalg.norm(current_rel))
            current_z_near = obs.z_min - self.clearance <= current_p[2] <= obs.z_max + self.clearance
            to_obs = np.array([obs.center[0] - current_p[0], obs.center[1] - current_p[1]])
            cmd_toward_obs = float(np.dot(u[:2], to_obs)) > 0.0
            if (z_near and horiz < safe_radius + 8.0 and cmd_toward_obs) or (
                current_z_near and current_horiz < safe_radius + 5.0
            ):
                direction = rel / (horiz + 1e-9) if horiz > 1e-9 else np.array([1.0, 0.0])
                current_direction = current_rel / (current_horiz + 1e-9) if current_horiz > 1e-9 else direction
                gain = max(safe_radius + 8.0 - horiz, safe_radius + 5.0 - current_horiz, 0.0)
                u[:2] += direction * self.max_accel * gain / max(safe_radius + 3.0, 1e-6)
                if current_z_near and current_horiz < safe_radius + 4.0:
                    # Near-field override: brake lateral motion and push directly
                    # away from the cylinder before attitude lag carries the
                    # vehicle through the obstacle.
                    u[:2] = current_direction * self.max_accel - 0.8 * state[3:5]
                if p_next[2] < obs.z_max + self.clearance + 2.5:
                    u[2] += 1.0 * self.max_accel
                obstacle_correction = True
        xmin, xmax, ymin, ymax, zmin, zmax = self.geofence
        p_next = self.predict_double_integrator(state, u)[:3]
        if p_next[0] < xmin + self.clearance:
            u[0] += 0.5 * self.max_accel; geofence_correction = True
        if p_next[0] > xmax - self.clearance:
            u[0] -= 0.5 * self.max_accel; geofence_correction = True
        if p_next[1] < ymin + self.clearance:
            u[1] += 0.5 * self.max_accel; geofence_correction = True
        if p_next[1] > ymax - self.clearance:
            u[1] -= 0.5 * self.max_accel; geofence_correction = True
        if p_next[2] < zmin + self.clearance:
            u[2] += 0.7 * self.max_accel; geofence_correction = True
        if p_next[2] > zmax - self.clearance:
            u[2] -= 0.7 * self.max_accel; geofence_correction = True
        u = self.clip_norm(u, self.max_accel)
        predicted_clearance = self.nearest_clearance(self.predict_double_integrator(state, u)[:3])
        correction = float(np.linalg.norm(u - u0))
        rejected = bool(
            predicted_clearance < 0.75 * self.clearance
            or (obstacle_correction and predicted_clearance < 1.25 * self.clearance and correction > 1.2)
            or self.geofence_margin(self.predict_double_integrator(state, u)[:3]) < -1e-6
        )
        return QuadShieldResult(
            command=u,
            intervention=bool(correction > 1e-8 or obstacle_correction or geofence_correction or velocity_clip),
            rejected=rejected,
            correction_norm=correction,
            obstacle_correction=obstacle_correction,
            geofence_correction=geofence_correction,
            velocity_clip=velocity_clip,
            predicted_clearance=predicted_clearance,
        )

    def recovery_command(self, state: np.ndarray) -> np.ndarray:
        landing_high = self.landing_zone.copy()
        landing_high[2] = float(self.cfg["uav"]["recovery_altitude"])
        if state[2] < landing_high[2] - 1.5:
            target = np.array([state[0], state[1], landing_high[2]])
        elif np.linalg.norm(state[:2] - landing_high[:2]) > 2.5:
            target = landing_high
        else:
            target = self.landing_zone
        kp = float(self.cfg["controller"]["recovery_kp"])
        kd = float(self.cfg["controller"]["recovery_kd"])
        return self.clip_norm(kp * (target - state[:3]) - kd * state[3:6], self.max_accel)

    def hover_command(self, state: np.ndarray) -> np.ndarray:
        return self.clip_norm(-1.1 * state[3:6], self.max_accel)

    def attack_effects(self, t: float) -> dict:
        effects = {
            "drop": False,
            "loss_prob": float(self.cfg["communication"]["packet_loss_prob"]),
            "extra_delay_s": 0.0,
            "signal_quality": float(self.cfg["communication"]["nominal_signal_quality"]),
            "false_command_probability": 0.0,
            "replay_probability": 0.0,
            "attack_types": [],
        }
        for attack in self.scenario_cfg.get("attacks", []):
            if not (float(attack["start"]) <= t <= float(attack["end"])):
                continue
            kind = str(attack["type"])
            effects["attack_types"].append(kind)
            if kind == "dos":
                effects["drop"] = True
                effects["signal_quality"] = 0.05
            elif kind == "evasive_false":
                effects["false_command_probability"] = float(attack.get("probability", 0.7))
            elif kind == "mixed":
                effects["loss_prob"] = float(attack.get("loss_prob", 0.35))
                effects["extra_delay_s"] = float(attack.get("extra_delay_s", 0.45))
                effects["signal_quality"] = float(attack.get("signal_quality", 0.30))
                effects["false_command_probability"] = float(attack.get("false_command_probability", 0.45))
                effects["replay_probability"] = float(attack.get("replay_probability", 0.20))
        return effects

    def false_command(self, state: np.ndarray) -> np.ndarray:
        obs = min(self.obstacles, key=lambda o: np.linalg.norm(state[:2] - o.center))
        target = np.array([obs.center[0], obs.center[1], min(state[2], obs.z_max - 1.0)])
        return self.clip_norm(target - state[:3], 1.0) * self.max_accel

    def predict_double_integrator(self, state: np.ndarray, command: np.ndarray) -> np.ndarray:
        u = self.clip_norm(command, self.max_accel)
        v_next = self.clip_norm(state[3:6] + self.dt * u, self.max_speed)
        p_next = state[:3] + self.dt * v_next
        return np.r_[p_next, v_next]

    def is_obstacle_directed(self, point: np.ndarray, command: np.ndarray) -> bool:
        obs = min(self.obstacles, key=lambda o: self.cylinder_clearance(point, o))
        to_obs = np.array([obs.center[0] - point[0], obs.center[1] - point[1], 0.0])
        n1 = float(np.linalg.norm(to_obs))
        n2 = float(np.linalg.norm(command))
        current_clearance = self.cylinder_clearance(point, obs)
        return bool(
            n1 > 1e-9
            and n2 > 1e-9
            and current_clearance < self.clearance + 6.0
            and float(np.dot(command, to_obs) / (n1 * n2)) > 0.35
        )

    def nearest_clearance(self, point: np.ndarray) -> float:
        return min(self.cylinder_clearance(point, obs) for obs in self.obstacles)

    @staticmethod
    def cylinder_clearance(point: np.ndarray, obs: QuadObstacle) -> float:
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

    def metrics(self, df: pd.DataFrame) -> dict:
        mission = int(bool((df["distance_to_goal"] <= 3.5).any()) and not bool(df["crash"].any()))
        crash = int(bool(df["crash"].any()))
        safe_incomplete = int((not crash) and not mission)
        unsafe_candidates = int(pd.to_numeric(df["false_command_obstacle_directed_candidate"], errors="coerce").fillna(0).sum())
        unsafe_accepted = int(pd.to_numeric(df["unsafe_command_accepted_after_shield"], errors="coerce").fillna(0).sum())
        return {
            "scenario": self.scenario,
            "method": self.method,
            "seed": self.seed,
            "mission_success": mission,
            "safe_incomplete": safe_incomplete,
            "crash": crash,
            "minimum_obstacle_distance": float(df["nearest_obstacle_distance"].min()),
            "safety_violation_count": int(df["safety_violation"].sum()),
            "shield_interventions": int(df["shield_intervention"].sum()),
            "unsafe_command_candidate_samples": unsafe_candidates,
            "unsafe_command_accepted_after_shield_count": unsafe_accepted,
            "unsafe_command_accepted_after_shield_rate": float(unsafe_accepted / unsafe_candidates) if unsafe_candidates else float("nan"),
            "max_tilt_deg": float(np.rad2deg(np.maximum(np.abs(df["roll"]), np.abs(df["pitch"])).max())),
            "rehandover_success": int(bool(df["rehandover_success"].max())),
            "computation_time_per_step": float(df["compute_time_s"].mean()),
            "computation_time_p99": float(df["compute_time_s"].quantile(0.99)),
        }

    @staticmethod
    def rotation_matrix(angles: np.ndarray) -> np.ndarray:
        phi, theta, psi = angles
        cph, sph = np.cos(phi), np.sin(phi)
        cth, sth = np.cos(theta), np.sin(theta)
        cps, sps = np.cos(psi), np.sin(psi)
        rx = np.array([[1, 0, 0], [0, cph, -sph], [0, sph, cph]])
        ry = np.array([[cth, 0, sth], [0, 1, 0], [-sth, 0, cth]])
        rz = np.array([[cps, -sps, 0], [sps, cps, 0], [0, 0, 1]])
        return rz @ ry @ rx

    @staticmethod
    def clip_norm(vector: np.ndarray, limit: float) -> np.ndarray:
        arr = np.asarray(vector, dtype=float).copy()
        norm = float(np.linalg.norm(arr))
        if norm > limit:
            return arr / (norm + 1e-12) * limit
        return arr


def summarize_quadrotor(metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for (scenario, method), group in metrics.groupby(["scenario", "method"], as_index=False):
        row: dict[str, float | str] = {"scenario": scenario, "method": method, "n": len(group)}
        for col in group.columns:
            if col in {"scenario", "method", "seed"}:
                continue
            vals = pd.to_numeric(group[col], errors="coerce")
            row[f"{col}_mean"] = float(vals.mean(skipna=True))
            row[f"{col}_std"] = float(vals.std(skipna=True))
        rows.append(row)
    return pd.DataFrame(rows)


def run_quadrotor_validation() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the nonlinear-attitude validation grid and save CSV outputs."""

    cfg = load_yaml("config/quadrotor_validation.yaml")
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
                print(f"[Quad {counter:03d}/{total:03d}] {scenario} / {method} / seed={seed}", flush=True)
                sim = QuadrotorValidationSimulator(cfg, scenario, method, seed)
                ts, metrics = sim.run()
                timeseries_frames.append(ts)
                metric_rows.append(metrics)
    timeseries = pd.concat(timeseries_frames, ignore_index=True)
    metrics_df = pd.DataFrame(metric_rows)
    summary = summarize_quadrotor(metrics_df)
    out_dir = "results/csv"
    timeseries.to_csv(f"{out_dir}/quadrotor_validation_timeseries.csv", index=False)
    metrics_df.to_csv(f"{out_dir}/quadrotor_validation_metrics.csv", index=False)
    summary.to_csv(f"{out_dir}/quadrotor_validation_summary.csv", index=False)
    return timeseries, metrics_df, summary

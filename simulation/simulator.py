"""End-to-end simulator tying together dynamics, channel, attacks, and policies."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd

from simulation.attacks import AttackScenario
from simulation.capsule import CPSCapsulePolicy
from simulation.cloud_controller import CloudController
from simulation.communication import CommunicationChannel
from simulation.dynamics import PointMassUAV, UAVLimits, UAVState
from simulation.metrics import compute_run_metrics
from simulation.utils import (
    Environment,
    make_environment,
    mode_to_code,
    nearest_obstacle,
    nearest_obstacle_distance,
    point_in_geofence,
    polyline_distance,
    rng_from_seed,
)


@dataclass
class SimulationResult:
    """Data and scalar metrics for a simulator run."""

    timeseries: pd.DataFrame
    metrics: dict


class Simulator:
    """Single-run Monte Carlo simulator for one scenario, method, and seed."""

    def __init__(
        self,
        default_cfg: dict,
        scenario_name: str,
        scenario_cfg: dict,
        method: str,
        seed: int,
    ) -> None:
        self.default_cfg = default_cfg
        self.scenario_name = scenario_name
        self.scenario_cfg = scenario_cfg
        self.method = method
        self.seed = int(seed)
        self.rng = rng_from_seed(seed)
        self.dt = float(default_cfg["simulation"]["dt"])
        self.horizon_s = float(default_cfg["simulation"]["horizon_s"])
        self.env: Environment = make_environment(default_cfg, scenario_cfg)
        self.limits = UAVLimits(
            max_speed=float(default_cfg["uav"]["max_speed"]),
            max_accel=float(default_cfg["uav"]["max_accel"]),
        )
        uav_cfg = default_cfg["uav"]
        self.dynamics = PointMassUAV(
            dt=self.dt,
            limits=self.limits,
            battery_base_drain=uav_cfg["battery_base_drain"],
            battery_speed_coeff=uav_cfg["battery_speed_coeff"],
            battery_accel_coeff=uav_cfg["battery_accel_coeff"],
        )
        cc_cfg = default_cfg["cloud_controller"]
        self.cloud = CloudController(
            waypoints=self.env.mission_waypoints,
            limits=self.limits,
            kp=cc_cfg["kp"],
            kd=cc_cfg["kd"],
            waypoint_tolerance=cc_cfg["waypoint_tolerance"],
            lookahead=cc_cfg["lookahead"],
        )
        ch_cfg = default_cfg["communication"]
        self.channel = CommunicationChannel(
            base_delay_s=ch_cfg["base_delay_s"],
            jitter_s=ch_cfg["jitter_s"],
            packet_loss_prob=ch_cfg["packet_loss_prob"],
            corruption_prob=ch_cfg["corruption_prob"],
            nominal_signal_quality=ch_cfg["nominal_signal_quality"],
            dt=self.dt,
        )
        self.attack = AttackScenario(scenario_cfg.get("attacks", []))
        self.policy = CPSCapsulePolicy(method, default_cfg, self.env, self.limits, self.dt)

    def run(self) -> SimulationResult:
        self.cloud.reset()
        self.channel.reset()
        self.policy.reset()
        start = np.asarray(self.default_cfg["uav"]["start"], dtype=float)
        if "start" in self.scenario_cfg:
            start = np.asarray(self.scenario_cfg["start"], dtype=float)
        v0 = np.asarray(self.default_cfg["uav"]["initial_velocity"], dtype=float)
        initial_battery = float(self.scenario_cfg.get("initial_battery", self.default_cfg["uav"]["initial_battery"]))
        state = UAVState(vector=np.r_[start, v0], battery=initial_battery)
        goal = np.asarray(self.default_cfg["uav"]["goal"], dtype=float)
        rows: list[dict] = []
        crashed = False
        n_steps = int(round(self.horizon_s / self.dt))

        for k in range(n_steps + 1):
            t = k * self.dt
            active_types = self.attack.active_types(t)
            state_noise = float(self.default_cfg["simulation"].get("state_estimation_noise_std", 0.0))
            estimated_state = state.vector.copy()
            if state_noise > 0.0:
                estimated_state[:2] += self.rng.normal(0.0, state_noise, size=2)
                estimated_state[2:4] += self.rng.normal(0.0, state_noise * 0.25, size=2)
            cloud_command, target = self.cloud.command(estimated_state, t)
            packet, channel_info = self.channel.step(
                t=t,
                cloud_command=cloud_command,
                target=target,
                actual_state=state.vector,
                attack=self.attack,
                rng=self.rng,
                dynamics=self.dynamics,
                env=self.env,
            )
            tic = perf_counter()
            output = self.policy.step(packet, t, estimated_state, state.battery)
            compute_time = perf_counter() - tic
            next_state, applied_u, energy_step = self.dynamics.step(state, output.command)

            obs_dist = nearest_obstacle_distance(next_state.p, self.env)
            geofence_ok = point_in_geofence(next_state.p, self.env, margin=0.0)
            safety_violation = bool(obs_dist < self.env.clearance or not geofence_ok)
            crash_now = bool(obs_dist < 0.0 or not geofence_ok)
            crashed = crashed or crash_now
            nearest_landing = min(float(np.linalg.norm(next_state.p - z.center)) for z in self.env.landing_zones)
            recovery_certified = 0
            recovery_clearance = float("nan")
            recovery_margin = float("nan")
            recovery_target = ""
            if output.recovery_plan is not None:
                recovery_certified = int(output.recovery_plan.certificate.certified)
                recovery_clearance = output.recovery_plan.certificate.minimum_clearance
                recovery_margin = output.recovery_plan.certificate.feasibility_margin
                recovery_target = output.recovery_plan.target_name
            violations = output.shield.violated_constraints
            shield_accel = int("acceleration_limit" in violations)
            shield_velocity = int("velocity_limit" in violations)
            shield_obstacle = int(
                any(v.startswith("obstacle:") or v == "predicted_obstacle_clearance" for v in violations)
            )
            shield_geofence = int(any(v.startswith("geofence") or v == "predicted_geofence" for v in violations))
            module_times = output.module_times
            packet_labels = [] if packet is None else list(packet.attack_labels)
            packet_false_command = int(
                packet is not None
                and (packet.source == "attacker_false_command" or "false_command" in packet_labels)
            )
            nearest = nearest_obstacle(state.p, self.env)
            obstacle_directed_candidate = 0
            obstacle_directed_applied = 0
            if packet_false_command and nearest is not None:
                to_obstacle = nearest.center - state.p
                to_norm = float(np.linalg.norm(to_obstacle))
                current_clearance = nearest_obstacle_distance(state.p, self.env)
                if to_norm > 1e-9:
                    candidate_norm = float(np.linalg.norm(packet.command))
                    applied_norm = float(np.linalg.norm(applied_u))
                    if candidate_norm > 1e-9:
                        obstacle_directed_candidate = int(
                            float(np.dot(packet.command, to_obstacle) / (candidate_norm * to_norm)) > 0.35
                            and current_clearance < self.env.clearance + 6.0
                        )
                    if applied_norm > 1e-9:
                        obstacle_directed_applied = int(
                            float(np.dot(applied_u, to_obstacle) / (applied_norm * to_norm)) > 0.35
                        )
            unsafe_after_shield = int(
                bool(obstacle_directed_candidate)
                and bool(obstacle_directed_applied)
                and not bool(output.shield.rejected)
                and not bool(shield_obstacle)
                and not bool(shield_geofence)
                and output.mode in {"CLOUD_NORMAL", "CLOUD_SUSPICIOUS"}
            )

            components = output.trust.components
            row = {
                "scenario": self.scenario_name,
                "method": self.method,
                "seed": self.seed,
                "step": k,
                "time": t,
                "px": next_state.p[0],
                "py": next_state.p[1],
                "vx": next_state.v[0],
                "vy": next_state.v[1],
                "battery": next_state.battery,
                "u_x": applied_u[0],
                "u_y": applied_u[1],
                "u_norm": float(np.linalg.norm(applied_u)),
                "cloud_u_x": cloud_command[0],
                "cloud_u_y": cloud_command[1],
                "target_x": target[0],
                "target_y": target[1],
                "distance_to_goal": float(np.linalg.norm(next_state.p - goal)),
                "tracking_error": float(np.linalg.norm(next_state.p - target)),
                "mission_path_error": polyline_distance(next_state.p, self.env.mission_waypoints),
                "nearest_obstacle_distance": obs_dist,
                "nearest_landing_distance": nearest_landing,
                "geofence_ok": int(geofence_ok),
                "safety_violation": int(safety_violation),
                "crash": int(crashed),
                "mode": output.mode,
                "mode_code": mode_to_code(output.mode),
                "trust_score": output.trust.score,
                "trust_label": output.trust.label,
                "trust_reasons": ";".join(output.trust.reason_codes),
                "trust_authentication": components.get("authentication", np.nan),
                "trust_freshness": components.get("freshness", np.nan),
                "trust_sequence": components.get("sequence", np.nan),
                "trust_delay": components.get("delay", np.nan),
                "trust_loss_history": components.get("loss_history", np.nan),
                "trust_magnitude": components.get("magnitude", np.nan),
                "trust_dynamics": components.get("dynamics", np.nan),
                "trust_signal_quality": components.get("signal_quality", np.nan),
                "shield_intervention": int(output.shield.intervention),
                "shield_correction_norm": output.shield.correction_norm,
                "shield_rejected": int(output.shield.rejected),
                "shield_violations": ";".join(violations),
                "shield_accel_clip": shield_accel,
                "shield_velocity_clip": shield_velocity,
                "shield_obstacle_correction": shield_obstacle,
                "shield_geofence_correction": shield_geofence,
                "recovery_certified": recovery_certified,
                "recovery_clearance": recovery_clearance,
                "recovery_margin": recovery_margin,
                "recovery_target": recovery_target,
                "recovery_status": output.recovery_status,
                "rehandover_state": output.rehandover.state,
                "rehandover_consecutive_trusted": output.rehandover.consecutive_trusted,
                "rehandover_failures": output.rehandover.failures,
                "rehandover_success": int(output.rehandover.success),
                "rehandover_duration_steps": output.rehandover.duration,
                "state_mismatch": output.rehandover.state_mismatch,
                "channel_generated": int(channel_info.generated),
                "channel_delivered": int(channel_info.delivered),
                "channel_dropped": int(channel_info.dropped),
                "channel_loss_event": int(channel_info.loss_event),
                "channel_signal_quality": channel_info.signal_quality,
                "channel_delay": channel_info.delay,
                "channel_queue_length": channel_info.queue_length,
                "packet_source": "none" if packet is None else packet.source,
                "packet_sequence": -1 if packet is None else packet.sequence,
                "packet_age": float("nan") if packet is None else t - packet.timestamp,
                "packet_attack_labels": "" if packet is None else ";".join(packet_labels),
                "packet_false_command": packet_false_command,
                "false_command_obstacle_directed_candidate": obstacle_directed_candidate,
                "false_command_obstacle_directed_applied": obstacle_directed_applied,
                "unsafe_command_accepted_after_shield": unsafe_after_shield,
                "attack_active": int(bool(active_types)),
                "attack_types": ";".join(active_types),
                "energy_step": energy_step,
                "compute_time_s": compute_time,
                "trust_time_s": module_times.get("trust_time_s", 0.0),
                "shield_time_s": module_times.get("shield_time_s", 0.0),
                "recovery_time_s": module_times.get("recovery_time_s", 0.0),
                "rehandover_time_s": module_times.get("rehandover_time_s", 0.0),
            }
            rows.append(row)
            state = next_state
            if crashed:
                break

        timeseries = pd.DataFrame(rows)
        metrics = compute_run_metrics(timeseries, self.scenario_name, self.method, self.seed)
        return SimulationResult(timeseries=timeseries, metrics=metrics)

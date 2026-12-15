"""50 Hz closed-loop rigid-body simulator for offline GNC evaluation."""

from __future__ import annotations

from pathlib import Path
import json
import os
from typing import Any

import numpy as np

from sobits_intball2_gnc.control.utils.quat_math import quat_exp, quat_mul
from sobits_intball2_gnc.guidance.utils.attitude_reference import (
    compute_attitude_q_des,
)

from eval.headless.adapters import create_adapter, validate_attitude_compatibility
from eval.headless.core.capabilities import get_cpp_capabilities
from eval.headless.core.esdf import JemEsdf
from eval.headless.core.metrics import compute_trial_metrics
from eval.headless.core.occupancy import MeshPerceptionState
from eval.headless.core.scenarios import Scenario
from eval.headless.core.defaults import GncDefaults, JaxaControlChain


def _initial_quat(
    start: np.ndarray,
    goal: np.ndarray,
    attitude_mode: str,
    look_at_target: np.ndarray | None,
    forward_axis: np.ndarray,
) -> np.ndarray:
    q_id = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if attitude_mode == "look_at" and look_at_target is not None:
        return np.asarray(
            compute_attitude_q_des(
                "look_at",
                prev_q_des=q_id,
                own_pos=start,
                target_pos=look_at_target,
                forward_axis=tuple(float(x) for x in forward_axis),
            ),
            dtype=np.float64,
        )
    if attitude_mode == "face_travel":
        d = goal - start
        if float(np.linalg.norm(d)) > 1e-3:
            return np.asarray(
                compute_attitude_q_des(
                    "face_travel",
                    prev_q_des=q_id,
                    v_des=d / float(np.linalg.norm(d)),
                    speed_threshold=0.01,
                    forward_axis=tuple(float(x) for x in forward_axis),
                ),
                dtype=np.float64,
            )
    return q_id


def _resolve_look_at_obstacle(scenario: Scenario):
    """Find obstacle matching ``scenario.look_at_frame`` (by ``tf_frame`` or ``name``)."""
    frame = scenario.look_at_frame
    if not frame:
        return None
    for obs in scenario.obstacles:
        if obs.tf_frame == frame or obs.name == frame:
            return obs
    return None


def resolve_latency_source(
    enable_compute_latency: bool,
    latency_override_ms: float | None,
) -> str:
    """Return the compute-latency source tag: 'disabled', 'override', or 'wall_clock'."""
    if not enable_compute_latency:
        return "disabled"
    if latency_override_ms is not None:
        return "override"
    return "wall_clock"


def run_trial(
    method: str,
    scenario: Scenario,
    ssot: GncDefaults,
    esdf: JemEsdf,
    *,
    out_dir: Path | None = None,
    save_trajectory: bool = True,
    profile: str = "default",
    sfc_backend: str | None = None,
    latency_override_ms: float | None = None,
    eval_workers: int | None = None,
) -> dict[str, Any]:
    """Execute one closed-loop 50 Hz trial and optionally write metrics.json + tracked_trajectory.npz."""
    validate_attitude_compatibility(method, scenario.attitude_mode)
    for obs in scenario.obstacles:
        obs.reset_motion()

    dt = 1.0 / ssot.control_rate_hz
    n_max = int(np.ceil(scenario.max_time_s / dt)) + 1
    rng = np.random.default_rng(scenario.seed + 1009)

    ctl = JaxaControlChain(ssot, dt=dt)
    perception = MeshPerceptionState(
        ssot=ssot,
        esdf=esdf,
        obstacles=scenario.obstacles,
        perception_mode=scenario.level_spec.perception_mode,
        depth_noise_std_m=scenario.level_spec.depth_noise_std_m,
        seed=scenario.seed,
    )
    adapter_kwargs: dict[str, Any] = {}
    if sfc_backend is not None:
        adapter_kwargs["sfc_backend"] = sfc_backend
    if latency_override_ms is not None:
        adapter_kwargs["latency_override_ms"] = float(latency_override_ms)
    adapter = create_adapter(
        method, ssot, esdf, scenario, profile=profile, **adapter_kwargs
    )

    pos = scenario.start.copy()
    vel = np.zeros(3, dtype=np.float64)
    look_at_obs = (
        _resolve_look_at_obstacle(scenario)
        if scenario.attitude_mode == "look_at"
        else None
    )
    init_look_at_target = (
        look_at_obs.center_at(0.0, robot_pos=pos)
        if look_at_obs is not None
        else scenario.look_at_target
    )
    quat = _initial_quat(
        scenario.start,
        scenario.goal,
        scenario.attitude_mode,
        init_look_at_target,
        ssot.main_camera.forward_axis,
    )
    omega = np.zeros(3, dtype=np.float64)
    q_des = quat.copy()

    # Initial perception & planner initialization
    snap0 = perception.update(0.0, pos, quat)
    adapter.initialize(snap0)

    # Pre-allocate logs
    t_log = np.zeros(n_max, dtype=np.float64)
    pos_log = np.zeros((n_max, 3), dtype=np.float64)
    vel_log = np.zeros((n_max, 3), dtype=np.float64)
    quat_log = np.zeros((n_max, 4), dtype=np.float64)
    omega_log = np.zeros((n_max, 3), dtype=np.float64)
    pos_des_log = np.zeros((n_max, 3), dtype=np.float64)
    q_des_log = np.zeros((n_max, 4), dtype=np.float64)
    f_cmd_log = np.zeros((n_max, 3), dtype=np.float64)
    tau_cmd_log = np.zeros((n_max, 3), dtype=np.float64)
    duties_log = np.zeros((n_max, ssot.n_fans), dtype=np.float64)
    target_pos_log = np.zeros((n_max, 3), dtype=np.float64) if look_at_obs is not None else None

    solve_times_ms: list[float] = []
    adopted_solve_times_ms: list[float] = []
    plan_lags_ms: list[float] = []
    replan_count = 0
    replan_failures = 0
    plan_times: list[float] = []
    plan_paths: list[np.ndarray] = []

    dwell_steps = 0
    dwell_required = int(round(1.0 / dt))  # 1.0 s stable arrival hold
    max_omega_rad = float(np.radians(ssot.max_angular_rate_deg))
    fwd_tuple = tuple(float(x) for x in ssot.main_camera.forward_axis)
    inv_inertia = 1.0 / np.maximum(ssot.inertia_diag, 1e-9)

    steps_recorded = 0
    for k in range(n_max):
        t = k * dt
        snap = perception.update(t, pos, quat)

        pos_meas = pos
        vel_meas = vel
        if scenario.level_spec.pos_noise_std_m > 0.0:
            pos_meas = pos + rng.normal(0.0, scenario.level_spec.pos_noise_std_m, size=3)
        if scenario.level_spec.vel_noise_std_mps > 0.0:
            vel_meas = vel + rng.normal(0.0, scenario.level_spec.vel_noise_std_mps, size=3)

        cmd = adapter.step(t, pos_meas, vel_meas, quat, snap)
        if cmd.replanned:
            replan_count += 1
            if cmd.plan_waypoints is not None and len(cmd.plan_waypoints) > 0:
                plan_times.append(t)
                plan_paths.append(np.asarray(cmd.plan_waypoints, dtype=np.float64))
        if cmd.replan_failed:
            replan_failures += 1
        if cmd.solve_time_ms > 0.0:
            solve_times_ms.append(float(cmd.solve_time_ms))
        if cmd.adopted_solve_time_ms is not None:
            adopted_solve_times_ms.append(float(cmd.adopted_solve_time_ms))
        if cmd.plan_lag_ms is not None:
            plan_lags_ms.append(float(cmd.plan_lag_ms))

        if look_at_obs is not None:
            target_pos_t = look_at_obs.center_at(t, robot_pos=pos)
            assert target_pos_log is not None
            target_pos_log[k] = target_pos_t
        else:
            target_pos_t = scenario.look_at_target

        if cmd.q_des_override is not None:
            q_des = np.asarray(cmd.q_des_override, dtype=np.float64)
        else:
            q_des = np.asarray(
                compute_attitude_q_des(
                    scenario.attitude_mode,
                    prev_q_des=q_des,
                    v_des=cmd.vel_des,
                    own_pos=pos_meas,
                    target_pos=target_pos_t,
                    speed_threshold=ssot.attitude_speed_threshold_mps,
                    forward_axis=fwd_tuple,
                    dt=dt,
                    max_angular_rate=max_omega_rad,
                ),
                dtype=np.float64,
            )

        out = ctl.step(
            t,
            pos_meas,
            vel_meas,
            quat,
            omega,
            cmd.pos_des,
            cmd.vel_des,
            q_des,
            acc_des_world=cmd.acc_des if cmd.direct_force_world is None else None,
            direct_force_world=cmd.direct_force_world,
            force_scale=scenario.level_spec.force_scale,
        )

        # Record step
        t_log[k] = t
        pos_log[k] = pos
        vel_log[k] = vel
        quat_log[k] = quat
        omega_log[k] = omega
        pos_des_log[k] = cmd.pos_des
        q_des_log[k] = q_des
        f_cmd_log[k] = out["force_body_cmd"]
        tau_cmd_log[k] = out["torque_body_cmd"]
        duties_log[k] = out["duties"]
        steps_recorded = k + 1

        # Arrival check
        dist_g = float(np.linalg.norm(pos - scenario.goal))
        spd = float(np.linalg.norm(vel))
        if dist_g <= scenario.arrival_tol_m and spd <= scenario.arrival_vel_tol_mps:
            dwell_steps += 1
            if dwell_steps >= dwell_required:
                break
        else:
            dwell_steps = 0

        # Rigid-body microgravity integration (semi-implicit Euler)
        acc_world = out["force_world_act"] / ssot.mass_kg
        vel = vel + acc_world * dt
        pos = pos + vel * dt

        # Gyroscopic torque: I * w_dot + w x (I * w) = tau
        iw = ssot.inertia_diag * omega
        alpha_body = (out["torque_body_act"] - np.cross(omega, iw)) * inv_inertia
        omega = omega + alpha_body * dt
        dq = quat_exp(omega * dt)
        quat = quat_mul(quat, dq)
        q_norm = float(np.linalg.norm(quat))
        if q_norm > 1e-12:
            quat = quat / q_norm

    s = slice(0, steps_recorded)
    metrics = compute_trial_metrics(
        t=t_log[s],
        pos=pos_log[s],
        vel=vel_log[s],
        quat=quat_log[s],
        omega=omega_log[s],
        pos_des=pos_des_log[s],
        q_des=q_des_log[s],
        force_body_cmd=f_cmd_log[s],
        torque_body_cmd=tau_cmd_log[s],
        duties=duties_log[s],
        goal=scenario.goal,
        ssot=ssot,
        esdf=esdf,
        obstacles=scenario.obstacles,
        arrival_tol_m=scenario.arrival_tol_m,
        arrival_vel_tol_mps=scenario.arrival_vel_tol_mps,
        solve_times_ms=solve_times_ms,
        adopted_solve_times_ms=adopted_solve_times_ms,
        plan_lags_ms=plan_lags_ms,
        replan_count=replan_count,
        replan_failures=replan_failures,
        attitude_mode=scenario.attitude_mode,
        look_at_target=(
            target_pos_log[s]
            if target_pos_log is not None
            else scenario.look_at_target
        ),
    )
    enable_latency = bool(scenario.level_spec.enable_compute_latency)
    eff_override_ms = None if latency_override_ms is None else float(latency_override_ms)
    metrics.update(
        {
            "method": method,
            "pattern": scenario.pattern,
            "level": scenario.level,
            "level_name": scenario.level_spec.name,
            "enable_compute_latency": enable_latency,
            "latency_source": resolve_latency_source(enable_latency, eff_override_ms),
            "latency_override_ms": eff_override_ms,
            "eval_workers": int(eval_workers) if eval_workers is not None else None,
            "host_cpu_count": os.cpu_count(),
            "max_vel_mps": float(ssot.max_vel_mps),
            "seed": scenario.seed,
            "profile": profile,
            "capabilities": get_cpp_capabilities(),
            "human_mesh_modes": sorted({o.source_mode for o in scenario.obstacles}),
        }
    )
    if sfc_backend is not None:
        metrics["sfc_backend"] = sfc_backend

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        if save_trajectory:
            payload: dict[str, Any] = {
                "t": t_log[s],
                "pos": pos_log[s],
                "vel": vel_log[s],
                "quat": quat_log[s],
                "omega": omega_log[s],
                "pos_des": pos_des_log[s],
                "q_des": q_des_log[s],
                "force_body_cmd": f_cmd_log[s],
                "torque_body_cmd": tau_cmd_log[s],
                "duties": duties_log[s],
                "start": scenario.start,
                "goal": scenario.goal,
                "global_route": adapter.global_route,
                "pattern": np.array(scenario.pattern),
                "level": np.array(scenario.level),
                "method": np.array(method),
                "attitude_mode": np.array(scenario.attitude_mode),
            }
            if scenario.look_at_target is not None:
                payload["look_at_target"] = scenario.look_at_target
            if target_pos_log is not None:
                payload["look_at_target_traj"] = target_pos_log[s]
            if plan_times:
                payload["plan_times"] = np.asarray(plan_times, dtype=np.float64)
                # Store flattened variable-length plan paths with offsets
                lengths = np.asarray([p.shape[0] for p in plan_paths], dtype=np.int64)
                payload["plan_lengths"] = lengths
                payload["plan_points"] = np.vstack(plan_paths)
            np.savez_compressed(out_dir / "tracked_trajectory.npz", **payload)

    return metrics

"""50 Hz closed-loop rigid-body simulator for offline GNC evaluation."""

from __future__ import annotations

from pathlib import Path
import inspect
import json
import os
from typing import Any

import numpy as np

from sobits_intball2_gnc.control.utils.quat_math import quat_exp, quat_mul
from sobits_intball2_gnc.guidance.utils.attitude_reference import (
    compute_attitude_q_des,
)

from eval.headless.adapters import (
    ADAPTER_REGISTRY,
    create_adapter,
    validate_attitude_compatibility,
)
from eval.common.batch_control import atomic_write_json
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


def _adapter_accepts_explicit_param(method: str, param_name: str) -> bool:
    """Return True iff the adapter registered for ``method`` explicitly accepts ``param_name``."""
    factory = ADAPTER_REGISTRY.get(method)
    if factory is None:
        return False
    if inspect.isclass(factory):
        for cls in factory.__mro__:
            if cls is object or "__init__" not in cls.__dict__:
                continue
            try:
                sig = inspect.signature(cls.__init__)
            except (TypeError, ValueError):
                continue
            if param_name in sig.parameters:
                return True
            if not any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in sig.parameters.values()
            ):
                return False
        return False
    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        return False
    return param_name in sig.parameters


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

    adapter_kwargs: dict[str, Any] = {}
    if sfc_backend is not None and _adapter_accepts_explicit_param(method, "sfc_backend"):
        adapter_kwargs["sfc_backend"] = sfc_backend
    if latency_override_ms is not None:
        adapter_kwargs["latency_override_ms"] = float(latency_override_ms)
    adapter = create_adapter(
        method, ssot, esdf, scenario, profile=profile, **adapter_kwargs
    )
    perception_kwargs: dict[str, Any] = {}
    if bool(getattr(adapter, "eager_esdf", False)):
        perception_kwargs["eager_esdf"] = True
    if getattr(adapter, "static_inflation", None) is not None:
        perception_kwargs["static_inflation"] = float(adapter.static_inflation)
    if getattr(adapter, "depth_inflation", None) is not None:
        perception_kwargs["depth_inflation"] = float(adapter.depth_inflation)
    if getattr(adapter, "wall_gate_config", None) is not None:
        perception_kwargs["wall_gate_config"] = dict(adapter.wall_gate_config)
    if getattr(adapter, "depth_ttl_s", None) is not None:
        perception_kwargs["depth_ttl_s"] = float(adapter.depth_ttl_s)
    if getattr(adapter, "depth_max_range_m", None) is not None:
        perception_kwargs["depth_max_range_m"] = float(adapter.depth_max_range_m)
    if getattr(adapter, "depth_init_unknown", None) is not None:
        perception_kwargs["init_unknown"] = bool(adapter.depth_init_unknown)
    perception = MeshPerceptionState(
        ssot=ssot,
        esdf=esdf,
        obstacles=scenario.obstacles,
        perception_mode=scenario.level_spec.perception_mode,
        depth_noise_std_m=scenario.level_spec.depth_noise_std_m,
        seed=scenario.seed,
        **perception_kwargs,
    )
    ctl = JaxaControlChain(
        ssot,
        dt=dt,
        trajectory_envelope_projection=bool(
            getattr(adapter, "control_envelope_projection", False)
        ),
        trajectory_envelope_rho=float(
            getattr(adapter, "control_envelope_rho", 0.98)
        ),
        trajectory_envelope_torque_rho=float(
            getattr(adapter, "control_envelope_torque_rho", 0.0)
        ),
        trajectory_envelope_allocator_aware=bool(
            getattr(adapter, "control_envelope_allocator_aware", False)
        ),
        optimal_thrust_allocation=bool(
            getattr(adapter, "optimal_thrust_allocation", False)
        ),
        so3_attitude_enabled=bool(getattr(adapter, "so3_attitude_enabled", False)),
        so3_max_torque=float(getattr(adapter, "so3_max_torque", 0.0)),
        delay_compensation_s=float(getattr(adapter, "delay_compensation_s", 0.0)),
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
    f_act_log = np.zeros((n_max, 3), dtype=np.float64)
    tau_act_log = np.zeros((n_max, 3), dtype=np.float64)
    duties_log = np.zeros((n_max, ssot.n_fans), dtype=np.float64)
    target_pos_log = np.zeros((n_max, 3), dtype=np.float64) if look_at_obs is not None else None

    solve_times_ms: list[float] = []
    adopted_solve_times_ms: list[float] = []
    plan_lags_ms: list[float] = []
    replan_count = 0
    replan_failures = 0
    proj_alpha_lt1_count = 0
    proj_step_count = 0
    alloc_power_l2_sum = 0.0
    alloc_saturated_steps = 0
    alloc_step_count = 0
    emergency_brake_steps = 0
    gatekeeper_emergency_brake_steps = 0
    backup_stop_steps = 0
    yield_steps = 0
    n_relaxed_total = 0
    n_relaxed_by_layer: dict[str, int] = {}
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
            if cmd.info:
                if "n_relaxed" in cmd.info:
                    n_relaxed_total += int(cmd.info["n_relaxed"])
                if isinstance(cmd.info.get("n_relaxed_by_layer"), dict):
                    for layer_name, cnt in cmd.info["n_relaxed_by_layer"].items():
                        key = str(layer_name)
                        n_relaxed_by_layer[key] = n_relaxed_by_layer.get(key, 0) + int(cnt)
        if cmd.info:
            if bool(cmd.info.get("emergency_brake", False)):
                emergency_brake_steps += 1
            if bool(cmd.info.get("gatekeeper_emergency_brake_active", False)):
                gatekeeper_emergency_brake_steps += 1
            if bool(cmd.info.get("backup_stop_active", False)):
                backup_stop_steps += 1
            if bool(cmd.info.get("yield_active", False)):
                yield_steps += 1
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
                    smooth_low_speed_heading=bool(
                        getattr(adapter, "smooth_low_speed_heading", False)
                    ),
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
        f_act_log[k] = out["force_body_act"]
        tau_act_log[k] = out["torque_body_act"]
        duties_log[k] = out["duties"]
        if cmd.direct_force_world is None:
            proj_step_count += 1
            if bool(out.get("proj_triggered", False)):
                proj_alpha_lt1_count += 1
        if out.get("alloc_power_l2") is not None:
            alloc_step_count += 1
            alloc_power_l2_sum += float(out["alloc_power_l2"])
            if bool(out.get("alloc_saturated", False)):
                alloc_saturated_steps += 1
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
    wall_gate_blocked = 0
    wall_gate_total = 0
    grid_obj = getattr(perception, "grid", None)
    wg_fn = getattr(grid_obj, "wall_gate_stats", None) or getattr(
        grid_obj, "last_wall_gate_stats", None
    )
    if callable(wg_fn):
        try:
            wg = wg_fn()
            if isinstance(wg, dict):
                wall_gate_blocked = int(
                    wg.get("blocked_wall_hits", wg.get("blocked", 0))
                )
                wall_gate_total = int(
                    wg.get("total_rays", wg.get("total", 0))
                )
            elif isinstance(wg, (tuple, list)) and len(wg) >= 2:
                wall_gate_blocked = int(wg[0])
                wall_gate_total = int(wg[1])
        except Exception:
            pass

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
        force_body_act=f_act_log[s],
        torque_body_act=tau_act_log[s],
        proj_alpha_lt1_count=proj_alpha_lt1_count,
        proj_step_count=proj_step_count,
        n_relaxed_total=n_relaxed_total,
        n_relaxed_by_layer=n_relaxed_by_layer,
        wall_gate_blocked=wall_gate_blocked,
        wall_gate_total=wall_gate_total,
        emergency_brake_dwell_s=float(emergency_brake_steps) * dt,
        gatekeeper_emergency_brake_dwell_s=float(gatekeeper_emergency_brake_steps) * dt,
        backup_stop_dwell_s=float(backup_stop_steps) * dt,
        yield_dwell_s=float(yield_steps) * dt,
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
            "optimal_thrust_allocation": bool(ctl.optimal_thrust_allocation),
        }
    )
    if ctl.so3_attitude_enabled or ctl.delay_compensation_s > 0.0:
        metrics["so3_attitude_enabled"] = bool(ctl.so3_attitude_enabled)
        metrics["delay_compensation_s"] = float(ctl.delay_compensation_s)
    if alloc_step_count > 0:
        metrics["alloc_power_l2_mean"] = float(alloc_power_l2_sum / alloc_step_count)
        metrics["alloc_power_l2_integral"] = float(alloc_power_l2_sum * dt)
        metrics["alloc_saturated_frac"] = float(alloc_saturated_steps / alloc_step_count)
    if sfc_backend is not None:
        metrics["sfc_backend"] = sfc_backend

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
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
            traj_target = out_dir / "tracked_trajectory.npz"
            traj_tmp = out_dir / f".tracked_trajectory.{os.getpid()}.tmp"
            try:
                with traj_tmp.open("wb") as f:
                    np.savez_compressed(f, **payload)
                    f.flush()
                    try:
                        os.fsync(f.fileno())
                    except OSError:
                        pass
                os.replace(traj_tmp, traj_target)
            except BaseException:
                if traj_tmp.exists():
                    try:
                        traj_tmp.unlink()
                    except OSError:
                        pass
                raise
        atomic_write_json(out_dir / "metrics.json", metrics, indent=2)

    return metrics

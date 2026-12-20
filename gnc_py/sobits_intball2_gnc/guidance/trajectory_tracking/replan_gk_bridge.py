#!/usr/bin/env python3
"""Gatekeeper bridge, depth-TTL leases, sensor-stale handling, and StaticEscape steps.

Strictly independent of :mod:`replan_async` and :mod:`replan_trajectory_tracker`.
"""
import numpy as np

from sobits_intball2_gnc.guidance.align.heading_aligner import (
    body_angular_rate as _body_angular_rate,
    rate_limit_quat as _rate_limit_quat,
)
from sobits_intball2_gnc.guidance.safety import (
    GatekeeperState,
    clip_eval_accel,
    select_conservative_velocity,
)

_ZERO3 = np.zeros(3)


def acquire_gk_depth_ttl_hold(tracker, owner: str = "gk_non_nominal") -> None:
    owner_key = str(owner or "gk_non_nominal")
    acquire_fn = getattr(tracker._map, "acquire_depth_ttl_lease", None)
    if callable(acquire_fn):
        acquire_fn(owner_key)
        tracker._depth_ttl_owners.add(owner_key)
        return
    tracker._depth_ttl_owners.add(owner_key)
    if tracker._gk_depth_ttl_cm is not None:
        return
    hold_fn = getattr(tracker._map, "hold_depth_ttl", None)
    if callable(hold_fn):
        cm = hold_fn()
        cm.__enter__()
        tracker._gk_depth_ttl_cm = cm
        return
    grid = getattr(tracker._map, "grid", None)
    g_hold = getattr(grid, "hold_depth_ttl", None)
    g_resume = getattr(grid, "resume_depth_ttl", None)
    if callable(g_hold) and callable(g_resume):
        g_hold()
        tracker._gk_depth_ttl_cm = (grid, g_resume)


def release_gk_depth_ttl_hold(tracker,
    owner: str = None,
    *,
    include_sensor_stale: bool = False,
) -> None:
    release_fn = getattr(tracker._map, "release_depth_ttl_lease", None)
    if owner is not None:
        owner_key = str(owner)
        tracker._depth_ttl_owners.discard(owner_key)
        if callable(release_fn):
            release_fn(owner_key)
        if not tracker._depth_ttl_owners and tracker._gk_depth_ttl_cm is not None:
            tracker._exit_fallback_ttl_cm()
        return

    if include_sensor_stale:
        to_release = list(tracker._depth_ttl_owners)
        tracker._depth_ttl_owners.clear()
    else:
        to_release = [o for o in tracker._depth_ttl_owners if o != "sensor_stale"]
        for o in to_release:
            tracker._depth_ttl_owners.discard(o)

    if callable(release_fn):
        for o in to_release:
            release_fn(o)

    if not tracker._depth_ttl_owners:
        tracker._exit_fallback_ttl_cm()


def exit_fallback_ttl_cm(tracker) -> None:
    cm = tracker._gk_depth_ttl_cm
    if cm is None:
        return
    tracker._gk_depth_ttl_cm = None
    if isinstance(cm, tuple):
        _grid, g_resume = cm
        g_resume()
    else:
        cm.__exit__(None, None, None)


def current_depth_obs_token(tracker):
    stamp = getattr(tracker._map, "last_depth_stamp", None)
    fc_fn = getattr(tracker._map, "depth_source_frame_count", None)
    fc = None
    if callable(fc_fn):
        try:
            fc = int(fc_fn())
        except Exception:
            fc = None
    return (stamp, fc)


def current_escape_depth_obs_token(tracker):
    stamp, fc = tracker._current_depth_obs_token()
    grid = getattr(tracker._map, "grid", None)
    g_count = getattr(grid, "depth_update_count", None)
    if callable(g_count):
        try:
            g_count = int(g_count())
        except Exception:
            g_count = None
    g_fc = getattr(grid, "depth_frame_count", None)
    if callable(g_fc):
        try:
            g_fc = int(g_fc())
        except Exception:
            g_fc = None
    return (stamp, fc, g_count, g_fc)


def read_depth_for_gk(tracker, t, replan_failed: bool):
    if not (
        tracker._gatekeeper.is_monitor_due(t, replan_failed=replan_failed)
        or tracker._gatekeeper.state != GatekeeperState.NOMINAL
    ):
        return None, None
    with_masks_fn = getattr(tracker._map, "depth_occupied_cells_with_source_masks", None)
    if callable(with_masks_fn):
        raw_pts, raw_masks = with_masks_fn()
        depth_pts = np.asarray(raw_pts, dtype=float).reshape(-1, 3)
        depth_masks = (
            None if raw_masks is None else np.asarray(raw_masks, dtype=np.uint8).reshape(-1)
        )
        return depth_pts, depth_masks
    return np.asarray(tracker._map.depth_occupied_cells(), dtype=float).reshape(-1, 3), None


def read_velocity_for_gk(tracker, pose, t, v_eval):
    vel_fn = tracker._velocity_fn
    if vel_fn is None and tracker._gatekeeper is not None:
        vel_fn = getattr(tracker._gatekeeper, "_velocity_fn", None)
    if vel_fn is None or not callable(vel_fn):
        v_gk = np.asarray(v_eval, dtype=float).reshape(3)
        if not np.all(np.isfinite(v_gk)):
            v_gk = np.zeros(3, dtype=float)
        return None, False, v_gk
    vel_est = vel_fn()
    # Time-axis separation: sensor_stamp_s MUST NOT fall back to goal_t.
    raw_stamp = pose[2] if (pose is not None and len(pose) >= 3) else None
    if raw_stamp is None:
        v_meas_stale = True
        v_meas_vec = None
    elif vel_est is not None:
        now_stamp = float(raw_stamp)
        is_stale_fn = getattr(vel_est, "is_stale", None)
        if callable(is_stale_fn):
            v_meas_stale = bool(is_stale_fn(now_stamp, timeout=tracker._tf_staleness_timeout))
        else:
            v_meas_stale = (
                getattr(vel_est, "pos", None) is None
                or getattr(vel_est, "stamp", None) is None
            )
        v_meas_raw = getattr(vel_est, "vel", None)
        v_meas_vec = (
            np.asarray(v_meas_raw, dtype=float).reshape(3) if v_meas_raw is not None else None
        )
    else:
        v_meas_stale = True
        v_meas_vec = None
    v_gk, v_meas_stale = select_conservative_velocity(
        v_meas_vec, v_eval, v_meas_stale=v_meas_stale
    )
    return v_meas_vec, v_meas_stale, v_gk


def handle_sensor_stale(tracker, t, dt, pose):
    v_meas_raw, v_meas_stale, _ = tracker._read_velocity_for_gk(pose, t, _ZERO3)
    tracker._recovery_supervisor.on_sensor_stale_tick(
        acquire_lease_fn=lambda owner: tracker._acquire_gk_depth_ttl_hold(owner=owner),
        v_meas_vec=v_meas_raw,
        v_meas_stale=v_meas_stale,
    )
    tracker._release_gk_depth_ttl_hold(owner="gk_non_nominal")
    if tracker._gatekeeper is not None and tracker._gatekeeper.config.enabled:
        tracker._t_active += dt
        p_meas = np.asarray(pose[0], dtype=float)
        v_meas = v_meas_raw if v_meas_raw is not None else _ZERO3.copy()
        if tracker._gatekeeper.state not in (
            GatekeeperState.BACKUP_STOP, GatekeeperState.EMERGENCY_BRAKE
        ):
            with tracker._gen_lock:
                tracker._recovery_gen += 1
            tracker._gatekeeper.trigger_sensor_stale_stop(
                t, p_meas, v_meas, _ZERO3.copy(),
                depth_points=np.asarray(tracker._map.depth_occupied_cells(), dtype=float).reshape(-1, 3),
                static_points=getattr(tracker._map, "static_points", None),
                static_esdf=getattr(tracker._map, "static_esdf", None),
                quat_xyzw=np.asarray(pose[1], dtype=float),
                grid=getattr(tracker._map, "grid", None),
                esdf_storage=tracker._cpp_esdf_view,
            )
        if (
            tracker._gatekeeper.state == GatekeeperState.BACKUP_STOP
            and tracker._gatekeeper.active_aux_trajectory is not None
        ):
            aux_traj = tracker._gatekeeper.active_aux_trajectory
            aux_tau = max(0.0, float(t - tracker._gatekeeper.aux_start_t))
            p_s, v_s, a_s = aux_traj.sample(aux_tau)
            if aux_tau >= aux_traj.duration:
                tracker._p_hold = np.asarray(p_s, dtype=float)
                v_s, a_s = _ZERO3.copy(), _ZERO3.copy()
            tracker.last_body_angular = (_ZERO3.copy(), _ZERO3.copy())
            return (
                np.asarray(p_s, dtype=float),
                np.asarray(v_s, dtype=float),
                np.asarray(a_s, dtype=float),
                tracker._q.copy(),
            )
        tracker._p_hold = p_meas
    return tracker._hold_output()


def run_gk_evaluate(tracker, t, pose, pos_now, v_eval, a_eval, active_traj, t_active,
                     replan_failed: bool):
    depth_pts, depth_masks = tracker._read_depth_for_gk(t, replan_failed=replan_failed)
    v_meas_vec, v_meas_stale, v_gk = tracker._read_velocity_for_gk(pose, t, v_eval)
    if (
        tracker._goal_reached_t is None
        and tracker._goal_checker.is_goal_reached(
            pos_meas=pos_now,
            goal_pos=tracker._goal,
            vel_meas=v_meas_vec,
            vel_meas_stale=v_meas_stale,
            gatekeeper_state=tracker._gatekeeper.state,
        )
    ):
        tracker._goal_reached_t = float(t)
    a_gk = clip_eval_accel(a_eval, v_gk)
    progress_stalled_arg = None
    update_progress_fn = getattr(tracker._gatekeeper, "update_progress", None)
    if (
        callable(update_progress_fn)
        and tracker._gatekeeper.config.enabled
        and tracker._gatekeeper.state != GatekeeperState.ABORT
        and tracker._gatekeeper.is_monitor_due(t, replan_failed=replan_failed)
    ):
        progress_stalled_arg = update_progress_fn(
            t,
            np.asarray(pos_now, dtype=float),
            np.asarray(pose[1], dtype=float),
            tracker._goal,
            goal_reached=(tracker._goal_reached_t is not None),
        )
    hc_violated = bool(tracker._hold_clearance_violated_pending)
    tracker._hold_clearance_violated_pending = False
    gk_dec = tracker._gatekeeper.evaluate(
        t=t,
        pos=np.asarray(pos_now, dtype=float),
        vel=v_gk,
        acc=a_gk,
        active_trajectory=active_traj,
        t_active=float(t_active),
        depth_points=depth_pts,
        static_points=getattr(tracker._map, "static_points", None),
        static_esdf=getattr(tracker._map, "static_esdf", None),
        replan_failed=replan_failed,
        quat_xyzw=np.asarray(pose[1], dtype=float),
        grid=getattr(tracker._map, "grid", None),
        esdf_storage=tracker._cpp_esdf_view,
        vel_meas=v_meas_vec,
        vel_meas_stale=v_meas_stale,
        goal_pos=tracker._goal,
        goal_reached=(tracker._goal_reached_t is not None),
        depth_source_masks=depth_masks,
        progress_stalled=progress_stalled_arg,
        hold_clearance_violated=hc_violated,
    )
    tracker._last_gatekeeper_decision = gk_dec
    if getattr(gk_dec, "transitioned", False) and gk_dec.state != GatekeeperState.NOMINAL:
        with tracker._gen_lock:
            tracker._recovery_gen += 1
    return gk_dec


def gk_non_nominal_escape_output(tracker, t, pos_now, gk_dec):
    if gk_dec.state == GatekeeperState.ABORT or getattr(gk_dec, "abort_requested", False):
        tracker._release_gk_depth_ttl_hold()
        tracker._static_escape.clear_active()
        tracker.failed = f"gatekeeper_abort: {gk_dec.reason}"
        return tracker._hold_output(pos_now)
    if (
        gk_dec.state == GatekeeperState.BACKUP_STOP
        and gk_dec.trajectory is not None
    ):
        aux_tau = max(0.0, float(t - gk_dec.traj_start_t))
        p_s, v_s, a_s = gk_dec.trajectory.sample(aux_tau)
        if aux_tau >= gk_dec.trajectory.duration:
            v_s, a_s = _ZERO3.copy(), _ZERO3.copy()
        tracker._p_hold = np.asarray(p_s, dtype=float)
        tracker.last_body_angular = (_ZERO3.copy(), _ZERO3.copy())
        return tracker._p_hold.copy(), np.asarray(v_s, dtype=float), np.asarray(a_s, dtype=float), tracker._q.copy()
    return tracker._hold_output(pos_now)


def step_static_escape(tracker, t, dt, pose, gk_enabled, gk_non_nominal):
    pos_now = np.asarray(pose[0], dtype=float).reshape(3)
    esc = tracker._static_escape
    gk_evaluated_this_tick = False
    if esc.should_check_start(
        goal_reached=(tracker._goal_reached_t is not None),
        gk_non_nominal=gk_non_nominal,
        awaiting_post_recovery_replan=tracker._awaiting_post_recovery_replan,
    ):
        esc.goal_start_checked = True
        if esc.is_triggered(pos_now):
            fail_msg, new_p_hold = esc.enter_select(t, pos_now)
            if fail_msg is not None:
                tracker.failed = fail_msg
            if new_p_hold is not None:
                tracker._p_hold = new_p_hold

    if esc.state == "IDLE":
        return False, None
    if esc.state == "ABORT":
        if tracker.failed is None:
            tracker.failed = "static_escape_infeasible"
        tracker._release_gk_depth_ttl_hold()
        return True, tracker._hold_output(pos_now)
    if tracker._t_active is not None:
        tracker._t_active += dt

    if esc.state == "LOOK":
        if float(t) - float(esc.look_start_t) >= esc.look_timeout_s - 1e-9:
            esc.state = "ABORT"
            tracker.failed = "static_escape_look_timeout"
            tracker._release_gk_depth_ttl_hold()
            return True, tracker._hold_output(pos_now)
        if gk_enabled:
            gk_evaluated_this_tick = True
            gk_dec = tracker._run_gk_evaluate(
                t, pose, pos_now, _ZERO3.copy(), _ZERO3.copy(), None, 0.0,
                replan_failed=False,
            )
            if gk_dec.state != GatekeeperState.NOMINAL:
                return True, tracker._gk_non_nominal_escape_output(t, pos_now, gk_dec)
        sel = esc.select_look_camera(tracker._q)
        if sel.rotation_angle_deg > esc.align_tol_deg:
            esc.aligned_t = None
            esc.aligned_obs_token = None
            q_prev = tracker._q.copy()
            q_next = _rate_limit_quat(q_prev, sel.target_quat, dt, tracker._max_rate)
            with tracker._state_lock:
                tracker._q = q_next
            tracker.last_body_angular = (_body_angular_rate(q_prev, tracker._q, dt, tracker._max_rate), _ZERO3.copy())
        else:
            tracker.last_body_angular = (_ZERO3.copy(), _ZERO3.copy())
            q_raw = pose[1] if (pose is not None and len(pose) >= 2) else None
            esc.check_look_alignment_and_transition(t, q_raw, sel, tracker._current_escape_depth_obs_token)
        if esc.state == "LOOK":
            return True, (tracker._p_hold.copy(), _ZERO3.copy(), _ZERO3.copy(), tracker._q.copy())

    if esc.state == "PUSH":
        verified_limit = min(esc.dist, esc.max_dist_m)
        measured_dist = float(np.dot(pos_now - esc.p0, esc.direction))
        if (
            (float(t) - float(esc.push_start_t) >= esc.push_timeout_s - 1e-9)
            or (measured_dist > verified_limit + 1e-6)
        ):
            esc.state = "ABORT"
            tracker.failed = "static_escape_push_timeout"
            tracker._release_gk_depth_ttl_hold()
            return True, tracker._hold_output(pos_now)
        d_stat_now = esc.static_clearance_at(pos_now)
        if np.isfinite(d_stat_now) and d_stat_now >= esc.exit_m:
            esc.state = "SETTLE"
            tracker._p_hold = pos_now.copy()
        elif measured_dist >= verified_limit - 1e-6:
            esc.state = "ABORT"
            tracker.failed = "static_escape_push_timeout"
            tracker._release_gk_depth_ttl_hold()
            return True, tracker._hold_output(pos_now)
        else:
            at_ref_limit = esc.push_s >= verified_limit - 1e-9
            v_cmd = _ZERO3.copy() if at_ref_limit else (esc.speed_mps * esc.direction)
            if tracker._velocity_fn is not None:
                _, v_meas_stale, _ = tracker._read_velocity_for_gk(pose, t, v_cmd)
                if v_meas_stale:
                    return True, tracker._hold_output()
            if gk_enabled and not gk_evaluated_this_tick:
                t_act = esc.push_s / esc.speed_mps
                gk_evaluated_this_tick = True
                gk_dec = tracker._run_gk_evaluate(
                    t, pose, pos_now, v_cmd, _ZERO3.copy(), esc.traj, t_act,
                    replan_failed=False,
                )
                if gk_dec.state != GatekeeperState.NOMINAL:
                    return True, tracker._gk_non_nominal_escape_output(t, pos_now, gk_dec)
            if not at_ref_limit:
                esc.push_s = min(verified_limit, esc.push_s + esc.speed_mps * dt)
                if esc.push_s >= verified_limit - 1e-9:
                    v_cmd = _ZERO3.copy()
            tracker._p_hold = (esc.p0 + esc.push_s * esc.direction).copy()
            tracker.last_body_angular = (_ZERO3.copy(), _ZERO3.copy())
            return True, (tracker._p_hold.copy(), v_cmd, _ZERO3.copy(), tracker._q.copy())

    if esc.state == "SETTLE":
        if tracker._velocity_fn is not None:
            v_meas_vec, v_meas_stale, _ = tracker._read_velocity_for_gk(pose, t, _ZERO3.copy())
            settled = (
                (not v_meas_stale)
                and (v_meas_vec is not None)
                and float(np.linalg.norm(v_meas_vec)) <= 0.02
            )
        else:
            settled = True
        if not settled:
            return True, tracker._hold_output()
        esc.clear_active()
        tracker._clear_post_recovery_hold()
        tracker._fov_aligner.arm_departure_look()
        tracker._braking_limiter.force_replan_no_reuse = True
        tracker.replan_requested = True
        tracker._since_replan = tracker._period
        return False, None

    return False, None


def compute_eval_kinematics(tracker, t, gk_non_nominal, p_ref, v_ref, a_ref, played_out):
    if gk_non_nominal:
        if tracker._gatekeeper.state == GatekeeperState.EMERGENCY_BRAKE:
            return _ZERO3.copy(), _ZERO3.copy()
        if (
            tracker._gatekeeper.state == GatekeeperState.BACKUP_STOP
            and tracker._gatekeeper.active_aux_trajectory is not None
        ):
            aux_traj_prev = tracker._gatekeeper.active_aux_trajectory
            aux_tau_prev = max(0.0, float(t - tracker._gatekeeper.aux_start_t))
            if aux_tau_prev >= aux_traj_prev.duration:
                return _ZERO3.copy(), _ZERO3.copy()
            _, v_aux_prev, a_aux_prev = aux_traj_prev.sample(aux_tau_prev)
            return np.asarray(v_aux_prev, dtype=float), np.asarray(a_aux_prev, dtype=float)
        return (
            _ZERO3.copy() if played_out else np.asarray(v_ref, dtype=float),
            _ZERO3.copy() if played_out else np.asarray(a_ref, dtype=float),
        )
    if tracker._awaiting_post_recovery_replan or tracker._fov_aligner.departure_look_active:
        return _ZERO3.copy(), _ZERO3.copy()
    return (
        _ZERO3.copy() if played_out else np.asarray(v_ref, dtype=float),
        _ZERO3.copy() if played_out else np.asarray(a_ref, dtype=float),
    )


def evaluate_gatekeeper_stage(tracker, t, dt, pose, traj, tau, v_eval, a_eval, p_ref, v_ref, a_ref, played_out):
    can_retreat_or_vb = (
        (
            hasattr(tracker._gatekeeper, "can_trigger_vision_backup")
            and tracker._gatekeeper.can_trigger_vision_backup(t)
        )
        or (
            hasattr(tracker._gatekeeper, "can_trigger_retreat")
            and tracker._gatekeeper.can_trigger_retreat(t)
        )
    )
    hf_elapsed = None if tracker._post_recovery_t is None else float(t) - float(tracker._post_recovery_t)
    if tracker._post_recovery_hard_floor_wait:
        stuck_cond = (
            hf_elapsed is not None
            and hf_elapsed
            >= tracker._post_recovery_hard_floor_ttl_grace_s + tracker._post_recovery_reobserve_s - 1e-9
        )
    else:
        stuck_cond = tracker._post_recovery_failures >= 2
    post_recovery_stuck = tracker._awaiting_post_recovery_replan and stuck_cond and can_retreat_or_vb
    gk_replan_failed = (
        bool(post_recovery_stuck) if tracker._awaiting_post_recovery_replan else bool(tracker._last_replan_failed)
    )
    gk_dec = tracker._run_gk_evaluate(
        t, pose, pose[0], v_eval, a_eval,
        (None if tracker._awaiting_post_recovery_replan else traj),
        tau,
        replan_failed=gk_replan_failed,
    )
    preserve_heading = bool(getattr(gk_dec, "preserve_heading", False))
    if gk_dec.state != GatekeeperState.NOMINAL:
        tracker._acquire_gk_depth_ttl_hold(owner="gk_non_nominal")
        tracker._clear_post_recovery_hold()
        tracker._fov_aligner.clear_departure_look()
        if gk_dec.state in (
            GatekeeperState.SAFE_HOLD,
            GatekeeperState.BACKUP_STOP,
            GatekeeperState.EMERGENCY_BRAKE,
        ):
            tracker._fov_aligner.arm_departure_look()
    if gk_dec.state == GatekeeperState.ABORT or getattr(gk_dec, "abort_requested", False):
        tracker._release_gk_depth_ttl_hold(include_sensor_stale=True)
        tracker._fov_aligner.clear_departure_look()
        tracker.failed = f"gatekeeper_abort: {gk_dec.reason}"
        return True, tracker._hold_output(pose[0]), preserve_heading, p_ref, v_ref, a_ref, played_out
    if gk_dec.state == GatekeeperState.SAFE_HOLD:
        tracker._p_hold = np.asarray(pose[0], dtype=float)
        known_free_sh, look_dir_sh = tracker._fov_aligner.check_leading_known_free(
            getattr(tracker._map, "grid", None), tracker._p_hold, traj, tau
        )
        if (not known_free_sh) and look_dir_sh is not None:
            omega_sh = tracker._rotate_toward(look_dir_sh, tracker._p_hold, dt, force_full_rate=True)
            tracker.last_body_angular = (omega_sh, _ZERO3.copy())
        else:
            tracker.last_body_angular = (_ZERO3.copy(), _ZERO3.copy())
        return True, (tracker._p_hold.copy(), _ZERO3.copy(), _ZERO3.copy(), tracker._q.copy()), preserve_heading, p_ref, v_ref, a_ref, played_out
    if (
        gk_dec.transitioned
        and gk_dec.state == GatekeeperState.NOMINAL
        and tracker._goal_reached_t is None
    ):
        # Hold current position (and keep depth TTL hold) until a fresh replan
        # completes and departure Look-before-moving passes.
        tracker._awaiting_post_recovery_replan = True
        tracker._post_recovery_t = float(t)
        tracker._post_recovery_failures = 0
        tracker._post_recovery_hard_floor_wait = False
        tracker._since_replan = tracker._period
    if gk_dec.state == GatekeeperState.EMERGENCY_BRAKE:
        return True, tracker._hold_output(pose[0]), preserve_heading, p_ref, v_ref, a_ref, played_out
    if gk_dec.state == GatekeeperState.NOMINAL and tracker._awaiting_post_recovery_replan:
        if (
            tracker._post_recovery_hard_floor_wait
            and tracker._post_recovery_t is not None
            and (float(t) - float(tracker._post_recovery_t))
            >= tracker._post_recovery_hard_floor_ttl_grace_s - 1e-9
        ):
            tracker._release_gk_depth_ttl_hold()
        if tracker._post_recovery_hard_floor_wait and float(np.linalg.norm(tracker._goal - tracker._p_hold)) > 0.05:
            omega_pr = tracker._rotate_toward(tracker._goal - tracker._p_hold, tracker._p_hold, dt, force_full_rate=True)
            tracker.last_body_angular = (omega_pr, _ZERO3.copy())
        else:
            tracker.last_body_angular = (_ZERO3.copy(), _ZERO3.copy())
        return True, (tracker._p_hold.copy(), _ZERO3.copy(), _ZERO3.copy(), tracker._q.copy()), preserve_heading, p_ref, v_ref, a_ref, played_out
    if (
        gk_dec.state == GatekeeperState.BACKUP_STOP
        and gk_dec.trajectory is not None
    ):
        aux_tau = max(0.0, float(t - gk_dec.traj_start_t))
        p_ref, v_ref, a_ref = gk_dec.trajectory.sample(aux_tau)
        if aux_tau >= gk_dec.trajectory.duration:
            v_ref, a_ref = _ZERO3.copy(), _ZERO3.copy()
        played_out = False
    elif gk_dec.state == GatekeeperState.NOMINAL and played_out:
        v_ref, a_ref = _ZERO3.copy(), _ZERO3.copy()
        if tracker._active is not None and tracker._active.reaches_goal:
            vel_fn = tracker._velocity_fn or getattr(tracker._gatekeeper, "_velocity_fn", None)
            if vel_fn is None:
                if tracker._goal_reached_t is None:
                    tracker._goal_reached_t = t
            elif tracker._goal_reached_t is None and tracker._played_out_since_t is None:
                tracker._played_out_since_t = float(t)
    return False, None, preserve_heading, p_ref, v_ref, a_ref, played_out

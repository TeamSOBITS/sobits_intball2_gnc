#!/usr/bin/env python3
"""Telemetry, RViz visualization, stamp conversion, and GK summary logging helpers.

Purely observational helpers for :class:`GuidanceExecutor` (ROS-agnostic).
Control-output paths (``_publish_safe_setpoint`` / ``_publish_stop_setpoint``)
intentionally remain in ``guidance_executor.py``.
"""
import numpy as np

_NS_PER_SEC = 1_000_000_000


class _ClockStamp:
    """Lightweight ROS-free ``Time``-like stamp ``(sec, nanosec)`` fallback."""

    __slots__ = ("sec", "nanosec")

    def __init__(self, sec: int, nanosec: int) -> None:
        self.sec = int(sec)
        self.nanosec = int(nanosec)


def _is_nonzero_stamp(stamp) -> bool:
    if stamp is None:
        return False
    ns = int(getattr(stamp, "sec", 0)) * _NS_PER_SEC + int(getattr(stamp, "nanosec", 0))
    return ns > 0


def _seconds_to_stamp(seconds: float):
    ns = int(round(float(seconds) * _NS_PER_SEC))
    if ns <= 0:
        return None
    return _ClockStamp(ns // _NS_PER_SEC, ns % _NS_PER_SEC)


def has_local_speed_visualization(tracker) -> bool:
    return (
        getattr(tracker, "local_trajectory", None) is not None
        or getattr(tracker, "local_speed_samples", None) is not None
        or getattr(tracker, "predicted_positions", None) is not None
    )


def publish_local_speed_path_preview(executor, tracker):
    if executor._local_speed_path_pub is None:
        return
    local_traj = getattr(tracker, "local_trajectory", None)
    if local_traj is not None:
        publish_speed_path_preview(executor, local_traj, executor._local_speed_path_pub)
        return
    speed_samples = getattr(tracker, "local_speed_samples", None)
    if speed_samples is not None:
        if len(speed_samples) >= 2:
            executor._local_speed_path_pub.publish(speed_samples)
        return
    pred_pos = getattr(tracker, "predicted_positions", None)
    if pred_pos is None:
        return
    pos_arr = np.asarray(pred_pos, dtype=float)
    if pos_arr.ndim != 2 or pos_arr.shape[1] != 3 or len(pos_arr) < 2:
        return
    pred_spd = getattr(tracker, "predicted_speeds", None)
    if pred_spd is not None:
        spd_arr = np.asarray(pred_spd, dtype=float).reshape(-1)
        if len(spd_arr) != len(pos_arr):
            spd_arr = np.zeros(len(pos_arr), dtype=float)
    else:
        spd_arr = np.zeros(len(pos_arr), dtype=float)
    executor._local_speed_path_pub.publish(
        [(pos.tolist(), float(spd)) for pos, spd in zip(pos_arr, spd_arr)]
    )


def publish_local_plan_path(executor, tracker):
    # Velocity-bearing local trajectories and MPC rollouts publish to
    # /gnc/trajectory_path_speed_local instead to avoid overlapping lines.
    if executor._local_plan_path_pub is None or has_local_speed_visualization(tracker):
        return
    path = getattr(tracker, "path", None)
    if path is None:
        return
    executor._local_plan_path_pub.publish([(point, (0.0, 0.0, 0.0, 1.0)) for point in path])


def publish_sfc_markers(executor, tracker):
    if executor._sfc_marker_pub is None:
        return
    has_sfc = (
        hasattr(type(tracker), "sfc_halfspaces")
        or "sfc_halfspaces" in getattr(tracker, "__dict__", {})
    )
    if not has_sfc:
        return
    sfc = getattr(tracker, "sfc_halfspaces", None)
    if not sfc:
        executor._sfc_marker_pub.clear()
        return
    version = getattr(tracker, "sfc_version", None)
    executor._sfc_marker_pub.publish(sfc, version=version)


def publish_look_at_markers(executor, attitude_mode, look_at_target_fn, forward_axis, pos, quat):
    if executor._look_at_marker_pub is None:
        return
    if attitude_mode != "look_at" or look_at_target_fn is None:
        executor._look_at_marker_pub.clear()
        return
    target_pos = look_at_target_fn()
    if target_pos is None:
        executor._look_at_marker_pub.clear()
        return
    executor._look_at_marker_pub.publish(
        pos,
        quat,
        target_pos,
        camera_forward_axis=forward_axis,
    )


def publish_backup_trajectory_marker(executor, tracker, pos=None) -> None:
    if executor._backup_trajectory_pub is None:
        return
    try:
        gk_state = getattr(tracker, "gatekeeper_state", None)
        gk_state_key = (
            str(gk_state.value if hasattr(gk_state, "value") else gk_state)
            if gk_state is not None
            else ""
        )
        if gk_state_key == "EMERGENCY_BRAKE":
            brake_pos = pos
            if brake_pos is None and hasattr(executor, "_tf") and executor._tf is not None:
                live_pose = executor._tf.get_pose()
                if live_pose is not None:
                    brake_pos = live_pose[0]
            if brake_pos is not None:
                executor._backup_trajectory_pub.publish(None, gk_state, position=brake_pos)
                return
            executor._backup_trajectory_pub.clear()
            return
        aux_traj = getattr(tracker, "active_aux_trajectory", None)
        if aux_traj is None:
            executor._backup_trajectory_pub.clear()
            return
        executor._backup_trajectory_pub.publish(aux_traj, gk_state)
    except Exception as exc:
        try:
            now = float(executor._clock_seconds())
        except Exception:
            now = None
        if (
            now is None
            or executor._backup_marker_warn_last_t is None
            or (now - executor._backup_marker_warn_last_t) >= 5.0
        ):
            if now is not None:
                executor._backup_marker_warn_last_t = now
            executor._log.warn(
                "[GuidanceExecutor] backup trajectory marker publish failed (%s); "
                "clearing marker" % exc
            )
        try:
            executor._backup_trajectory_pub.clear()
        except Exception:
            pass


def log_gatekeeper_summary(executor, metrics, *, transitioned: bool = False) -> None:
    if not isinstance(metrics, dict):
        return
    executor.last_gatekeeper_metrics = dict(metrics)
    state = str(metrics.get("state", "NOMINAL"))
    backup_dwell = float(metrics.get("backup_stop_dwell_s", 0.0))
    ebrake_dwell = float(metrics.get("emergency_brake_dwell_s", 0.0))
    safe_hold_dwell = float(metrics.get("safe_hold_dwell_s", 0.0))
    transitions = int(metrics.get("transition_count", 0))
    esc_level = int(metrics.get("escalation_level", 0))
    collides = bool(metrics.get("collides", False))
    suppress_reason = str(metrics.get("suppress_reason", "none") or "none")
    abort_triggered = bool(metrics.get("abort_triggered", False))
    reason = str(metrics.get("last_transition_reason", "") or "").strip()
    msg = (
        "[GuidanceExecutor] gatekeeper: summary (state=%s, "
        "backup_stop_dwell_s=%.3f, emergency_brake_dwell_s=%.3f, transition_count=%d, "
        "escalation_level=%d, safe_hold_dwell_s=%.3f, "
        "collides=%s, suppress_reason=%s, abort_triggered=%s)"
        % (
            state,
            backup_dwell,
            ebrake_dwell,
            transitions,
            esc_level,
            safe_hold_dwell,
            collides,
            suppress_reason,
            abort_triggered,
        )
    )
    if reason:
        msg = "%s [reason=%s]" % (msg, reason)
    if state in ("EMERGENCY_BRAKE", "ABORT"):
        gk_level = "ERROR"
        executor._log.error(msg)
    elif state != "NOMINAL" or transitioned:
        gk_level = "WARN"
        executor._log.warn(msg)
    else:
        gk_level = "INFO"
        executor._log.info(msg)
    if executor._event_logger.enabled:
        executor._event_logger.emit(
            "gatekeeper_summary",
            goal_id=executor._active_goal_id,
            sim_t=executor._clock_seconds(),
            level=gk_level,
            state=state,
            backup_stop_dwell_s=backup_dwell,
            emergency_brake_dwell_s=ebrake_dwell,
            safe_hold_dwell_s=safe_hold_dwell,
            transition_count=transitions,
            escalation_level=esc_level,
            collides=collides,
            suppress_reason=suppress_reason,
            abort_triggered=abort_triggered,
            reason=reason,
            transitioned=bool(transitioned),
            msg=msg,
        )


def publish_speed_path_preview(executor, traj, publisher=None):
    """Publish ``traj``'s current shape to ``executor._speed_path_pub``, for
    RViz-only visualization -- called once at goal start, and again on
    every re-plan (see ``_run_trajectory``).

    ``MincoTrajectory.sample()``/``MinSnapTrajectory.sample()`` is a pure lookup
    (no per-call mutable state), so sampling ``traj`` out of order here
    is safe.
    """
    n = max(2, executor._path_preview_points)
    duration = traj.global_total_duration
    samples = [traj.sample(duration * i / (n - 1)) for i in range(n)]
    (publisher or executor._speed_path_pub).publish(
        [(p, np.linalg.norm(v)) for p, v, _a, _q in samples]
    )

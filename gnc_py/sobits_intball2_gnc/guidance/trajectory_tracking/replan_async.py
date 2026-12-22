#!/usr/bin/env python3
"""Async/sync replan execution, polling, adoption, and failure accounting.

Strictly independent of :mod:`replan_gk_bridge` and :mod:`replan_trajectory_tracker`.
"""
import inspect
import threading
import time

import numpy as np

from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlanError
from sobits_intball2_gnc.guidance.safety import ReplanFailureReason


def _solve_plan_stateless(planner, accepts_t_now, p, v, static, depth, active, t_active, t_now):
    """Run ``planner.plan`` strictly from pre-captured snapshots without reading tracker state."""
    if accepts_t_now:
        return planner.plan(
            p, v, static, depth, active=active, t_active=t_active, t_now=t_now
        )
    return planner.plan(p, v, static, depth, active=active, t_active=t_active)


def is_hard_floor_replan_failure(detail) -> bool:
    return "hard_floor_m" in str(detail or "").lower()


def detect_t_now_support(planner):
    try:
        sig = inspect.signature(planner.plan)
    except (TypeError, ValueError):
        return False
    return (
        "t_now" in sig.parameters
        or any(param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values())
    )


def solve(tracker, p, v, active, t_active, t_now=None):
    static = tracker._map.static_points
    depth = np.asarray(tracker._map.depth_occupied_cells(), dtype=float).reshape(-1, 3)
    return _solve_plan_stateless(
        tracker._planner,
        tracker._planner_accepts_t_now,
        p,
        v,
        static,
        depth,
        active,
        t_active,
        t_now,
    )


def record_fallback(tracker, reason: str, detail: str = "") -> None:
    tracker.fallback_event_count += 1
    detail_clean = str(detail).strip() if detail else ""
    entry = (str(reason), detail_clean) if detail_clean else str(reason)
    tracker.fallback_events.append(entry)
    if (
        tracker._max_fallback_events is not None
        and len(tracker.fallback_events) > tracker._max_fallback_events
    ):
        del tracker.fallback_events[:-tracker._max_fallback_events]


def solve_in_background(tracker,
    p,
    v,
    active,
    t_active,
    t_now,
    goal_gen=None,
    req_seq=None,
    planner=None,
    accepts_t_now=None,
    static_snapshot=None,
    depth_snapshot=None,
):
    try:
        if static_snapshot is not None and depth_snapshot is not None:
            result = _solve_plan_stateless(
                planner if planner is not None else tracker._planner,
                tracker._planner_accepts_t_now if accepts_t_now is None else accepts_t_now,
                p,
                v,
                static_snapshot,
                depth_snapshot,
                active,
                t_active,
                t_now,
            )
        else:
            result = tracker._solve(p, v, active, t_active, t_now=t_now)
    except Exception as error:  # noqa: BLE001 - never leave _pending_result=None
        result = error
    with tracker._gen_lock:
        if tracker._closed:
            return
        if goal_gen is not None and goal_gen != tracker._goal_gen:
            return
        if req_seq is not None and req_seq != tracker._pending_seq:
            return
        tracker._pending_result = result


def poll_pending_replan(tracker, dt: float, scheduler=None) -> None:
    if scheduler is not None:
        job = scheduler.poll(dt)
        if job is None:
            return
        pending_result, pending_lag = job.result, job.lag_s
        pending_start_t, pending_force_no_reuse, pending_gen, pending_recovery_gen = job.meta
    else:
        if tracker._pending_thread is None:
            return
        tracker._pending_lag += dt
        if tracker._pending_thread.is_alive():
            return
    with tracker._gen_lock:
        if scheduler is None:
            tracker._pending_thread = None
            pending_result = tracker._pending_result
            pending_start_t = tracker._pending_start_t
            pending_lag = tracker._pending_lag
            pending_force_no_reuse = tracker._pending_force_no_reuse
            pending_gen = tracker._pending_gen
            pending_recovery_gen = tracker._pending_recovery_gen
            tracker._pending_result = None
            tracker._pending_force_no_reuse = False
        should_adopt = (not tracker._closed) and (pending_gen == tracker._goal_gen)
    if should_adopt:
        tracker._adopt(
            pending_result, pending_start_t, pending_lag, "async",
            force_no_reuse=pending_force_no_reuse, recovery_gen=pending_recovery_gen,
            scheduler=scheduler,
        )


def start_replan(tracker, t, p, v_ref, scheduler=None):
    with tracker._gen_lock:
        if tracker._closed:
            return
        goal_gen = tracker._goal_gen
        recovery_gen = tracker._recovery_gen
    tracker.replan_requested = False
    v = np.asarray(v_ref, dtype=float)
    if tracker._awaiting_post_recovery_replan:
        p_plan = tracker._p_hold.copy()
        active_arg = None
        t_active = 0.0
        force_no_reuse = False
    else:
        p_plan = np.asarray(p, dtype=float)
        force_no_reuse = tracker._braking_limiter.force_replan_no_reuse
        if force_no_reuse:
            tracker._braking_limiter.force_replan_no_reuse = False
            tracker._braking_limiter.freeze_replan_attempted = True
            active_arg = None
            t_active = 0.0
        else:
            active_arg = tracker._active
            t_active = t - tracker._t_active
    if not tracker._async and scheduler is None:
        t0 = time.perf_counter()
        try:
            result = tracker._solve(p_plan, v, active_arg, t_active, t_now=t)
        except Exception as error:  # noqa: BLE001 - convert to structured failure
            result = error
        tracker._adopt(
            result, t, 0.0, "sync", time.perf_counter() - t0,
            force_no_reuse=force_no_reuse, recovery_gen=recovery_gen,
        )
        return
    # Capture immutable map snapshots on the caller thread so background solve is stateless.
    static_snapshot = tracker._map.static_points
    depth_snapshot = np.asarray(tracker._map.depth_occupied_cells(), dtype=float).reshape(-1, 3)
    planner_ref = tracker._planner
    accepts_t_now = tracker._planner_accepts_t_now
    with tracker._gen_lock:
        if tracker._closed or goal_gen != tracker._goal_gen:
            return
        if scheduler is not None:
            solve_fn = lambda: _solve_plan_stateless(
                planner_ref, accepts_t_now, p_plan, v, static_snapshot, depth_snapshot, active_arg, t_active, t,
            )
            submitted = scheduler.submit(solve_fn, (t, force_no_reuse, goal_gen, recovery_gen))
        else:
            tracker._pending_seq += 1
            req_seq = tracker._pending_seq
            tracker._pending_start_t = t
            tracker._pending_lag = 0.0
            tracker._pending_result = None
            tracker._pending_force_no_reuse = force_no_reuse
            tracker._pending_gen = goal_gen
            tracker._pending_recovery_gen = recovery_gen
            thread = threading.Thread(
                target=tracker._solve_in_background,
                args=(p_plan, v, active_arg, t_active, t, goal_gen, req_seq, planner_ref, accepts_t_now, static_snapshot, depth_snapshot),
                daemon=True,
            )
            tracker._pending_thread = thread
    if scheduler is not None:
        if submitted:
            poll_pending_replan(tracker, 0.0, scheduler=scheduler)
        return
    thread.start()


def post_recovery_eff_timeout_s(tracker) -> float:
    if tracker._post_recovery_hard_floor_wait:
        reobserve_floor = (
            tracker._post_recovery_hard_floor_ttl_grace_s
            + tracker._post_recovery_reobserve_s
            + max(tracker._period, 1.0)
        )
        return max(
            tracker._post_recovery_timeout_s,
            tracker._post_recovery_hard_floor_wait_s,
            reobserve_floor,
        )
    return tracker._post_recovery_timeout_s


def record_post_recovery_failure(tracker, start_t, detail, fallback_label):
    if (
        tracker._post_recovery_t is not None
        and float(start_t) < float(tracker._post_recovery_t) - 1e-9
    ):
        return
    tracker._last_replan_failed = True
    tracker._post_recovery_failures += 1
    if tracker._is_hard_floor_replan_failure(detail):
        tracker._post_recovery_hard_floor_wait = True
    elapsed_hold = (
        0.0
        if tracker._post_recovery_t is None
        else max(0.0, float(start_t) - float(tracker._post_recovery_t))
    )
    eff_timeout_s = tracker._post_recovery_eff_timeout_s()
    count_exceeded = (
        (not tracker._post_recovery_hard_floor_wait)
        and tracker._post_recovery_failures >= tracker._post_recovery_max_failures
    )
    if count_exceeded or elapsed_hold >= eff_timeout_s - 1e-9:
        n_fail = tracker._post_recovery_failures
        tracker._clear_post_recovery_hold()
        tracker.failed = detail or (
            f"post-recovery {fallback_label} limit reached "
            f"(count={n_fail}, elapsed={elapsed_hold:.2f}s)"
        )


def record_replan_failure_limit(tracker, start_t, detail):
    tracker._last_replan_failed = True
    tracker._recovery_supervisor.record_replan_failure(ReplanFailureReason.REPLAN_FAILURE)
    if tracker._recovery_supervisor.is_non_nominal_protected(tracker.gatekeeper_state):
        return False
    tracker._consecutive_replan_failures += 1
    if tracker._first_replan_failure_t is None:
        tracker._first_replan_failure_t = float(start_t)
    elapsed_fail = float(start_t) - tracker._first_replan_failure_t
    too_many = (
        tracker._max_consecutive_failures is not None
        and tracker._consecutive_replan_failures >= tracker._max_consecutive_failures
    )
    timed_out = (
        tracker._replan_failure_timeout_s is not None
        and elapsed_fail >= tracker._replan_failure_timeout_s
    )
    if too_many or timed_out:
        tracker.failed = detail or (
            f"replan_failure limit reached "
            f"(count={tracker._consecutive_replan_failures}, elapsed={elapsed_fail:.2f}s)"
        )
        return True
    return False


def adopt(tracker,
    result,
    start_t,
    lag,
    source,
    wall_s=None,
    force_no_reuse=False,
    recovery_gen=None,
    scheduler=None,
):
    with tracker._gen_lock:
        if tracker._closed:
            return
        current_recovery_gen = tracker._recovery_gen
    if recovery_gen is not None and int(recovery_gen) < current_recovery_gen:
        tracker._recovery_supervisor.record_replan_failure(ReplanFailureReason.STALE_RECOVERY_GEN)
        tracker._record_fallback(
            "stale_recovery_gen",
            f"plan_gen={int(recovery_gen)} < current_gen={current_recovery_gen}",
        )
        return
    if result is None:
        detail = "background replan exited without a result"
        tracker._last_replan_failed = True
        tracker._recovery_supervisor.record_replan_failure(ReplanFailureReason.PLAN_ERROR)
        tracker._clear_post_recovery_hold()
        tracker.failed = detail
        tracker._record_fallback("plan_error", detail)
        return
    if isinstance(result, LocalPlanError):
        detail = str(result).strip()
        tracker._recovery_supervisor.record_replan_failure(ReplanFailureReason.PLAN_ERROR)
        tracker._record_fallback("plan_error", detail)
        if tracker._awaiting_post_recovery_replan:
            tracker._record_post_recovery_failure(start_t, detail, "plan_error")
            return
        if force_no_reuse and tracker._active is not None:
            # Forced no-reuse replan passed active=None, so keep the existing
            # active trajectory and degrade to replan_failure fallback.
            tracker._record_replan_failure_limit(start_t, detail)
            return
        tracker._last_replan_failed = True
        if tracker._recovery_supervisor.is_non_nominal_protected(tracker.gatekeeper_state):
            return
        tracker.failed = detail or type(result).__name__
        return
    if isinstance(result, Exception):
        detail = "%s: %s" % (type(result).__name__, result)
        tracker._last_replan_failed = True
        tracker._recovery_supervisor.record_replan_failure(ReplanFailureReason.PLAN_ERROR)
        tracker._clear_post_recovery_hold()
        tracker.failed = detail
        tracker._record_fallback("plan_error", detail)
        return
    if result.replan_failure:
        info = getattr(result, "info", None) or {}
        detail = str(info.get("primary_failure", "") or info.get("error", "") or "").strip()
        failure_kind = getattr(result, "failure_kind", None) or info.get("failure_kind")
        if failure_kind == "HOLD_CLEARANCE_VIOLATED":
            gk_enabled = tracker._gatekeeper is not None and bool(
                getattr(getattr(tracker._gatekeeper, "config", None), "enabled", True)
            )
            tracker._last_replan_failed = True
            tracker._recovery_supervisor.record_replan_failure(ReplanFailureReason.REPLAN_FAILURE)
            tracker._record_fallback("hold_clearance_violated", detail)
            if gk_enabled:
                tracker._hold_clearance_violated_pending = True
                if getattr(result, "trajectory", None) is None:
                    if tracker._awaiting_post_recovery_replan:
                        tracker._record_post_recovery_failure(start_t, detail, "hold_clearance_violated")
                        return
                    tracker._record_replan_failure_limit(start_t, detail)
                    return
            elif getattr(result, "trajectory", None) is None:
                if tracker._awaiting_post_recovery_replan:
                    tracker._record_post_recovery_failure(start_t, detail, "replan_failure")
                    return
                tracker._record_replan_failure_limit(start_t, detail)
                return
        tracker._recovery_supervisor.record_replan_failure(ReplanFailureReason.REPLAN_FAILURE)
        tracker._record_fallback("replan_failure", detail)
        if tracker._awaiting_post_recovery_replan:
            tracker._record_post_recovery_failure(start_t, detail, "replan_failure")
            return
        if info.get("has_valid_tail") is True:
            tracker._consecutive_replan_failures = 0
            tracker._first_replan_failure_t = None
            tracker._last_replan_failed = False
            tracker._recovery_supervisor.clear_replan_failure()
        elif tracker._record_replan_failure_limit(start_t, detail):
            return
    else:
        prev_failure_state = (
            tracker._last_replan_failed,
            tracker._consecutive_replan_failures,
            tracker._first_replan_failure_t,
            tracker._recovery_supervisor.replan_failure_reason,
        )
        tracker._consecutive_replan_failures = 0
        tracker._first_replan_failure_t = None
        tracker._last_replan_failed = False
        tracker._hold_clearance_violated_pending = False
        tracker._recovery_supervisor.clear_replan_failure()
    tracker.plans.append(result.info)
    # Why: plans with an older recovery_gen were already rejected above. A valid,
    # non-reused, same-generation async replan started just before backup_stop_resume
    # (start_t < _post_recovery_t) belongs to the current recovery epoch and must clear
    # the post-recovery hold on adoption; untagged calls (recovery_gen is None) keep
    # the start_t >= _post_recovery_t guard.
    same_gen_or_after_resume = (
        (recovery_gen is not None and int(recovery_gen) == current_recovery_gen)
        or tracker._post_recovery_t is None
        or float(start_t) >= float(tracker._post_recovery_t) - 1e-9
    )
    post_recovery_ready = (
        tracker._awaiting_post_recovery_replan
        and not result.replan_failure
        and same_gen_or_after_resume
    )
    if result.reused or result is tracker._active:
        return
    res_info = getattr(result, "info", None) or {}
    if (
        not result.replan_failure
        and tracker._recovery_supervisor.sensor_stale_stage in (1, 2, 3)
    ):
        # Why: do not adopt a forward replan or update _committed_ts_WT / recovery tracking
        # before Stage 4 confirms post-recovery / post-reset observations.
        return
    if tracker._active is not None and not result.replan_failure:
        # Time-axis separation: compare sim-time pending lag (goal_t axis),
        # never wall-clock perf_counter() solve_s, against overrun_limit.
        pending_lag_sim_s = float(lag) if (lag is not None and np.isfinite(float(lag))) else 0.0
        if tracker._replan_solve_overrun_s is not None:
            overrun_limit = float(tracker._replan_solve_overrun_s)
        elif tracker._replan_forward_dt is not None and tracker._replan_forward_dt > 0.0:
            is_async = tracker._async or (scheduler is not None and bool(scheduler.is_async_like))
            overrun_limit = (
                max(float(tracker._replan_forward_dt), 3.0)
                if is_async
                else float(tracker._replan_forward_dt)
            )
        else:
            overrun_limit = None
        if (
            overrun_limit is not None
            and overrun_limit > 0.0
            and not post_recovery_ready
            and not tracker._awaiting_post_recovery_replan
            and pending_lag_sim_s > overrun_limit
        ):
            tracker._record_fallback(
                "solve_overrun",
                f"pending_lag_sim_s={pending_lag_sim_s:.3f}s > overrun_limit={overrun_limit:.3f}s",
            )
            (
                tracker._last_replan_failed,
                tracker._consecutive_replan_failures,
                tracker._first_replan_failure_t,
                prev_reason,
            ) = prev_failure_state
            tracker._recovery_supervisor.record_replan_failure(prev_reason)
            return
        raw_ts_wt = res_info.get("ts_WT", getattr(result, "ts_WT", None))
        new_ts_wt = float(start_t) if raw_ts_wt is None else float(raw_ts_wt)
        committed_ref = tracker._committed_ts_WT
        if committed_ref is not None and new_ts_wt < committed_ref - 1e-9:
            tracker._recovery_supervisor.record_replan_failure(ReplanFailureReason.TS_WT_REGRESSION)
            tracker._record_fallback(
                "ts_wt_regression",
                f"new_ts_WT={new_ts_wt:.3f} < committed_ts_WT={committed_ref:.3f}",
            )
            return
        tracker._committed_ts_WT = new_ts_wt
    elif not result.replan_failure:
        raw_ts_wt = res_info.get("ts_WT", getattr(result, "ts_WT", None))
        tracker._committed_ts_WT = float(start_t) if raw_ts_wt is None else float(raw_ts_wt)
    tracker._active = result
    tracker._t_active = start_t
    tracker._played_out_since_t = None
    if not result.replan_failure:
        tracker._recovery_supervisor.on_forward_replan_adopted()
    if post_recovery_ready:
        tracker._clear_post_recovery_hold()
        tracker._fov_aligner.arm_departure_look()
    if getattr(result, "sfc_halfspaces", None):
        tracker._sfc_version += 1
    if not result.replan_failure:
        tracker.last_replan_occurred = True
    tracker.last_replan_collides = bool(
        res_info.get("collides", getattr(result, "collides", False))
    )
    tracker.last_replan_solve_seconds = res_info.get("solve_s", wall_s)
    tracker.last_replan_lag_seconds = lag
    tracker.last_replan_source = source

#!/usr/bin/env python3
"""Gatekeeper FSM state handlers and dwell timer update (ROS-agnostic).

Strict DAG: ``risk_signals -> recovery_actions -> state_handlers -> gatekeeper``.
"""

from __future__ import annotations

from typing import Any, List, Tuple

import numpy as np

from sobits_intball2_gnc.guidance.safety.recovery_actions import (
    can_trigger_retreat,
    can_trigger_vision_backup,
    enter_backup_stop_or_brake,
    enter_safe_hold,
    safe_hold_forward_progress_opened,
    try_enter_retreat_along_history,
    try_enter_vision_backup,
)
from sobits_intball2_gnc.guidance.safety.risk_signals import _EvalContext
from sobits_intball2_gnc.guidance.safety.types import (
    EscalationLevel,
    GatekeeperState,
)


def handle_safe_hold(gk, ctx: _EvalContext) -> Tuple[bool, bool, str]:
    used_cpp = gk._last_used_cpp
    if ctx.goal_reached:
        gk._aux_traj = None
        gk._clear_since_t = None
        gk._transition(ctx.t_now, GatekeeperState.NOMINAL, "goal_reached")
        gk.reset_escalation()
        return True, used_cpp, "goal_reached"

    safe_hold_can_resume = (
        safe_hold_forward_progress_opened(gk, 
            ctx.pos_arr,
            ctx.active_trajectory,
            ctx.t_active,
            ctx.goal_pos,
            ctx.depth_arr,
            ctx.static_arr,
            ctx.static_esdf,
            ctx.effective_safe_hold_resume,
            ctx.clear_for_resume,
            grid=ctx.grid,
        )
        if gk._safe_hold_requires_progress
        else ctx.clear_for_resume
    )
    if safe_hold_can_resume:
        if gk._clear_since_t is None:
            gk._clear_since_t = ctx.t_now
        if (ctx.t_now - gk._clear_since_t) >= float(gk.config.backup_stop_resume_s) - 1e-9:
            gk._aux_traj = None
            gk._transition(ctx.t_now, GatekeeperState.NOMINAL, "safe_hold_resume")
            gk.reset_escalation()
            return True, used_cpp, "safe_hold_resume"
        return False, used_cpp, "safe_hold_resume_wait"

    gk._clear_since_t = None
    if (ctx.t_now - gk._state_enter_t) >= float(gk.config.safe_hold_max_duration_s) - 1e-9:
        gk._aux_traj = None
        gk._transition(ctx.t_now, GatekeeperState.ABORT, "safe_hold_timeout_abort")
        return True, used_cpp, "safe_hold_timeout_abort"
    return False, used_cpp, "safe_hold_active"


def nominal_handle_imminent_danger(gk, ctx: _EvalContext) -> Tuple[bool, bool, str]:
    cfg = gk.config
    gk._static_floor_hold_since_t = None
    if ctx.replan_failed and (not ctx.imminent_dyn) and (not ctx.imminent_stat):
        vb_ok, vb_reason = try_enter_vision_backup(gk, 
            ctx.t_now, ctx.pos_arr, ctx.vel_arr, ctx.acc_arr,
            ctx.depth_arr, ctx.static_arr, ctx.static_esdf,
            ctx.min_dyn_now, quat_xyzw=ctx.quat_xyzw,
        )
        if vb_ok:
            gk._last_used_cpp = False
            return True, False, vb_reason
        can_retreat_on_fail = (
            can_trigger_vision_backup(gk, ctx.t_now)
            and can_trigger_retreat(gk, ctx.t_now)
        )
        if can_retreat_on_fail:
            rt_ok, rt_reason = try_enter_retreat_along_history(gk, 
                ctx.t_now, ctx.pos_arr, ctx.vel_arr, ctx.acc_arr,
                ctx.depth_arr, ctx.static_arr, ctx.static_esdf,
                ctx.min_dyn_now, quat_xyzw=ctx.quat_xyzw, grid=ctx.grid,
                reason_prefix="replan_failed_retreat",
            )
            if rt_ok:
                gk._last_used_cpp = False
                return True, False, rt_reason
        return enter_backup_stop_or_brake(gk, 
            ctx.t_now, ctx.pos_arr, ctx.vel_arr, ctx.acc_arr,
            ctx.depth_arr, ctx.static_arr, ctx.static_esdf,
            "replan_failed", quat_xyzw=ctx.quat_xyzw, grid=ctx.grid, esdf_storage=ctx.esdf_storage,
        )

    why = (
        "replan_failed"
        if ctx.replan_failed
        else (
            f"human_hard_floor ({ctx.min_dyn:.3f}m < {cfg.human_hard_floor_m:.3f}m)"
            if ctx.imminent_dyn
            else f"static_hard_floor ({ctx.min_stat:.3f}m < {cfg.static_hard_floor_m:.3f}m)"
        )
    )
    if (
        ctx.post_stall_or_retreat
        and ctx.rem_traj_dyn < cfg.human_hard_floor_m
        and gk._retreat_attempts >= int(cfg.max_retreat_attempts)
    ):
        transitioned, reason = enter_safe_hold(gk, 
            ctx.t_now, "post_retreat_hard_floor_safe_hold",
            requires_progress=True, pos_arr=ctx.pos_arr, goal_pos=ctx.goal_pos,
        )
        return transitioned, gk._last_used_cpp, reason
    return enter_backup_stop_or_brake(gk, 
        ctx.t_now, ctx.pos_arr, ctx.vel_arr, ctx.acc_arr,
        ctx.depth_arr, ctx.static_arr, ctx.static_esdf,
        why, quat_xyzw=ctx.quat_xyzw, grid=ctx.grid, esdf_storage=ctx.esdf_storage,
    )


def handle_nominal(gk, ctx: _EvalContext) -> Tuple[bool, bool, str]:
    cfg = gk.config
    used_cpp = gk._last_used_cpp
    if not ctx.awaiting_static_escape:
        gk._static_floor_hold_since_t = None

    if ctx.hard_progress_stalled and float(cfg.progress_hard_window_s) > 0.0:
        gk._static_floor_hold_since_t = None
        if gk._hard_progress_tracker.fired:
            gk._aux_traj = None
            gk._transition(ctx.t_now, GatekeeperState.ABORT, "progress_hard_stall_abort")
            return True, used_cpp, "progress_hard_stall_abort"
        gk._hard_progress_tracker.fired = True
        gk._hard_progress_tracker.fire_count += 1
        gk._hard_progress_tracker.active_s = max(
            0.0,
            float(cfg.progress_hard_window_s) - float(cfg.progress_hard_regrace_s),
        )
        gk._hard_progress_tracker.stalled = False
        transitioned, reason = enter_safe_hold(gk, 
            ctx.t_now, "progress_hard_stall_safe_hold",
            requires_progress=True, pos_arr=ctx.pos_arr, goal_pos=ctx.goal_pos,
        )
        return transitioned, used_cpp, reason

    if ctx.progress_stalled:
        rt_ok, rt_reason = try_enter_retreat_along_history(gk, 
            ctx.t_now, ctx.pos_arr, ctx.vel_arr, ctx.acc_arr,
            ctx.depth_arr, ctx.static_arr, ctx.static_esdf,
            ctx.min_dyn_now, quat_xyzw=ctx.quat_xyzw, grid=ctx.grid,
            reason_prefix="progress_stalled_retreat",
        )
        if rt_ok:
            gk._last_used_cpp = False
            return True, False, rt_reason
        transitioned, reason = enter_safe_hold(gk, 
            ctx.t_now, "progress_stalled_safe_hold",
            requires_progress=True, pos_arr=ctx.pos_arr, goal_pos=ctx.goal_pos,
        )
        return transitioned, used_cpp, reason

    if ctx.imminent_danger:
        return nominal_handle_imminent_danger(gk, ctx)

    if ctx.awaiting_static_escape:
        if gk._static_floor_hold_since_t is None:
            gk._static_floor_hold_since_t = ctx.t_now
        if (ctx.t_now - gk._static_floor_hold_since_t) >= float(cfg.static_escape_wait_s) - 1e-9:
            gk._static_floor_hold_since_t = None
            transitioned, reason = enter_safe_hold(gk, 
                ctx.t_now, "static_floor_hold_timeout_safe_hold",
                requires_progress=True, pos_arr=ctx.pos_arr, goal_pos=ctx.goal_pos,
            )
            return transitioned, used_cpp, reason
        return False, used_cpp, "static_floor_hold_await_escape"

    return False, used_cpp, "nominal"


def backup_stop_handle_settle_timeout(gk, ctx: _EvalContext) -> Tuple[bool, bool, str]:
    cfg = gk.config
    used_cpp = gk._last_used_cpp
    gk._aux_traj = None
    if gk._vision_backup_active:
        transitioned, reason = enter_safe_hold(gk, 
            ctx.t_now, "retreat_settled_safe_hold",
            requires_progress=True, pos_arr=ctx.pos_arr, goal_pos=ctx.goal_pos,
        )
        return transitioned, used_cpp, reason
    rt_ok, rt_reason = try_enter_retreat_along_history(gk, 
        ctx.t_now, ctx.pos_arr, ctx.vel_arr, ctx.acc_arr,
        ctx.depth_arr, ctx.static_arr, ctx.static_esdf,
        ctx.min_dyn_now, quat_xyzw=ctx.quat_xyzw, grid=ctx.grid,
        reason_prefix="backup_stop_retreat",
    )
    if rt_ok:
        gk._last_used_cpp = False
        return True, False, rt_reason
    if gk._retreat_attempts >= int(cfg.max_retreat_attempts):
        transitioned, reason = enter_safe_hold(gk, 
            ctx.t_now, "max_retreat_attempts_safe_hold",
            requires_progress=True, pos_arr=ctx.pos_arr, goal_pos=ctx.goal_pos,
        )
        return transitioned, used_cpp, reason
    if ctx.rem_traj_dyn < cfg.human_hard_floor_m:
        transitioned, reason = enter_safe_hold(gk, 
            ctx.t_now, "post_retreat_hard_floor_safe_hold",
            requires_progress=True, pos_arr=ctx.pos_arr, goal_pos=ctx.goal_pos,
        )
        return transitioned, used_cpp, reason
    max_settle = int(cfg.max_stop_settled_replans)
    if max_settle > 0 and gk._stop_settled_replan_count >= max_settle:
        transitioned, reason = enter_safe_hold(gk, 
            ctx.t_now, "stop_settled_replan_limit_safe_hold",
            requires_progress=True, pos_arr=ctx.pos_arr, goal_pos=ctx.goal_pos,
        )
        return transitioned, used_cpp, reason
    gk._stop_settled_replan_count += 1
    gk._transition(ctx.t_now, GatekeeperState.NOMINAL, "stop_settled_replan")
    return True, used_cpp, "stop_settled_replan"


def backup_stop_handle_stopped(gk, ctx: _EvalContext) -> Tuple[bool, bool, str]:
    cfg = gk.config
    used_cpp = gk._last_used_cpp
    if ctx.min_dyn_now < cfg.human_hard_floor_m:
        gk._clear_since_t = None
        gk._stopped_since_t = None
        return False, used_cpp, "backup_stop_human_hold"
    if gk._stopped_since_t is None:
        gk._stopped_since_t = ctx.t_now
    if ctx.clear_for_resume:
        if gk._clear_since_t is None:
            gk._clear_since_t = ctx.t_now
        if (ctx.t_now - gk._clear_since_t) < cfg.backup_stop_resume_s - 1e-9:
            return False, used_cpp, "backup_stop_resume_wait"
        gk._aux_traj = None
        gk._escalation_level = (
            EscalationLevel.RETREAT if gk._retreat_attempts > 0 else EscalationLevel.NOMINAL
        )
        gk._stop_settled_replan_count = 0
        gk._transition(ctx.t_now, GatekeeperState.NOMINAL, "backup_stop_resume")
        return True, used_cpp, "backup_stop_resume"
    gk._clear_since_t = None
    if (ctx.t_now - gk._stopped_since_t) >= (cfg.backup_stop_resume_s + 0.5) - 1e-9:
        return backup_stop_handle_settle_timeout(gk, ctx)
    return False, used_cpp, "backup_stop_settle_wait"


def handle_backup_stop(gk, ctx: _EvalContext) -> Tuple[bool, bool, str]:
    cfg = gk.config
    aux_done = (
        gk._aux_traj is None
        or (ctx.t_now - gk._aux_start_t) >= gk._aux_traj.duration - 1e-9
    )
    if ctx.vel_meas_stale:
        stopped = False
    elif ctx.vel_meas is not None:
        speed_ok = float(np.linalg.norm(ctx.v_stop_check)) <= cfg.stop_speed_tol_mps
        stopped = (aux_done and speed_ok) if gk._vision_backup_active else speed_ok
    else:
        stopped = (
            aux_done
            if gk._vision_backup_active
            else (float(np.linalg.norm(ctx.vel_arr)) <= cfg.stop_speed_tol_mps or aux_done)
        )
    if (not stopped) and (ctx.imminent_dyn or ctx.imminent_stat):
        why = (
            f"backup_stop_intrusion ({ctx.min_dyn:.3f}m)"
            if ctx.imminent_dyn
            else f"backup_stop_static_intrusion ({ctx.min_stat:.3f}m)"
        )
        return enter_backup_stop_or_brake(gk, 
            ctx.t_now, ctx.pos_arr, ctx.vel_arr, ctx.acc_arr,
            ctx.depth_arr, ctx.static_arr, ctx.static_esdf,
            why, quat_xyzw=ctx.quat_xyzw, grid=ctx.grid, esdf_storage=ctx.esdf_storage,
        )
    if stopped:
        return backup_stop_handle_stopped(gk, ctx)
    if (
        float(cfg.max_stop_wait_s) > 0.0
        and aux_done
        and (ctx.t_now - gk._state_enter_t) >= float(cfg.max_stop_wait_s) - 1e-9
    ):
        transitioned, reason = enter_safe_hold(gk, 
            ctx.t_now, "backup_stop_wait_timeout_safe_hold"
        )
        return transitioned, gk._last_used_cpp, reason
    gk._clear_since_t = None
    gk._stopped_since_t = None
    reason = "vision_backup_active" if gk._vision_backup_active else "backup_stop_active"
    return False, gk._last_used_cpp, reason


def emergency_brake_handle_stopped(gk, ctx: _EvalContext) -> Tuple[bool, bool, str]:
    cfg = gk.config
    used_cpp = gk._last_used_cpp
    if ctx.min_dyn_now < cfg.human_hard_floor_m:
        gk._clear_since_t = None
        gk._stopped_since_t = None
        return False, used_cpp, "emergency_brake_human_hold"
    if gk._stopped_since_t is None:
        gk._stopped_since_t = ctx.t_now
    if ctx.clear_for_resume:
        if gk._clear_since_t is None:
            gk._clear_since_t = ctx.t_now
        if (ctx.t_now - gk._clear_since_t) < cfg.backup_stop_resume_s - 1e-9:
            return False, used_cpp, "emergency_brake_resume_wait"
        gk._aux_traj = None
        gk._escalation_level = (
            EscalationLevel.RETREAT if gk._retreat_attempts > 0 else EscalationLevel.NOMINAL
        )
        gk._stop_settled_replan_count = 0
        gk._transition(ctx.t_now, GatekeeperState.NOMINAL, "emergency_brake_resume")
        return True, used_cpp, "emergency_brake_resume"
    gk._clear_since_t = None
    if (ctx.t_now - gk._stopped_since_t) >= (cfg.backup_stop_resume_s + 0.5) - 1e-9:
        gk._aux_traj = None
        gk._transition(ctx.t_now, GatekeeperState.NOMINAL, "stop_settled_replan")
        return True, used_cpp, "stop_settled_replan"
    return False, used_cpp, "emergency_brake_settle_wait"


def handle_emergency_brake(gk, ctx: _EvalContext) -> Tuple[bool, bool, str]:
    cfg = gk.config
    stopped = (
        False
        if ctx.vel_meas_stale
        else float(np.linalg.norm(ctx.v_stop_check)) <= cfg.stop_speed_tol_mps
    )
    if stopped:
        return emergency_brake_handle_stopped(gk, ctx)
    if (
        float(cfg.max_stop_wait_s) > 0.0
        and (ctx.t_now - gk._state_enter_t) >= float(cfg.max_stop_wait_s) - 1e-9
    ):
        transitioned, reason = enter_safe_hold(gk, 
            ctx.t_now, "emergency_brake_wait_timeout_safe_hold"
        )
        return transitioned, gk._last_used_cpp, reason
    gk._clear_since_t = None
    gk._stopped_since_t = None
    return False, gk._last_used_cpp, "emergency_brake_active"


def update_dwell_timers(gk, dt_step: float) -> None:
    if gk._state == GatekeeperState.BACKUP_STOP:
        gk.backup_stop_dwell_s += dt_step
    elif gk._state == GatekeeperState.EMERGENCY_BRAKE:
        gk.emergency_brake_dwell_s += dt_step
    elif gk._state == GatekeeperState.SAFE_HOLD:
        gk.safe_hold_dwell_s += dt_step


_STATE_HANDLERS = {
    GatekeeperState.SAFE_HOLD: handle_safe_hold,
    GatekeeperState.NOMINAL: handle_nominal,
    GatekeeperState.BACKUP_STOP: handle_backup_stop,
    GatekeeperState.EMERGENCY_BRAKE: handle_emergency_brake,
}


def dispatch_state_handler(gk: Any, ctx: _EvalContext) -> Tuple[bool, bool, str]:
    """Dispatch the active Gatekeeper state handler via a module-level constant table."""
    handler = _STATE_HANDLERS.get(gk._state)
    if handler is not None:
        return handler(gk, ctx)
    return False, gk._last_used_cpp, "nominal"

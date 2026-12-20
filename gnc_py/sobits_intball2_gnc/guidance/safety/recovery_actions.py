#!/usr/bin/env python3
"""Recovery trajectory candidate selection and transition helpers (ROS-agnostic).

Depends only on :mod:`risk_signals`, :mod:`backup_generator`, and :mod:`types`.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np

from sobits_intball2_gnc.guidance.safety.backup_generator import (
    _min_clearance_to_points,
    _min_static_clearance,
    generate_backoff_trajectory,
    generate_stop_trajectory,
    generate_vision_backup_trajectory,
)
from sobits_intball2_gnc.guidance.safety.risk_signals import (
    check_visible_free_commit,
    sample_remaining_trajectory_points,
)
from sobits_intball2_gnc.guidance.safety.types import (
    EscalationLevel,
    GatekeeperState,
)


def can_trigger_vision_backup(gk, t_now: float) -> bool:
    cfg = gk.config
    if not cfg.vision_backup_enabled or cfg.vision_backup_max_count <= 0:
        return False
    win = float(cfg.vision_backup_window_s)
    while gk._vision_backup_times and (float(t_now) - gk._vision_backup_times[0]) > win + 1e-9:
        gk._vision_backup_times.popleft()
    if len(gk._vision_backup_times) >= int(cfg.vision_backup_max_count):
        return False
    return len(gk._pos_history) >= 2


def select_vision_backup_candidates(gk, t_now: float, pos_arr: np.ndarray) -> List[Tuple[float, np.ndarray]]:
    cfg = gk.config
    win = float(cfg.vision_backup_history_s)
    d_min = float(cfg.vision_backup_min_dist_m)
    d_max = float(cfg.vision_backup_max_dist_m)
    d_target = 0.5 * (d_min + d_max)
    recent = [(th, ph) for (th, ph) in gk._pos_history if (t_now - th) <= win + 1e-9]
    cands: List[Tuple[float, np.ndarray]] = []
    for _, ph in recent:
        d = float(np.linalg.norm(ph - pos_arr))
        if d_min - 1e-6 <= d <= d_max + 1e-6:
            cands.append((d, ph))
    if not cands and len(recent) >= 2:
        cands = interpolate_vision_backup_candidate(recent, pos_arr, d_min, d_max, d_target)
    cands.sort(key=lambda item: abs(item[0] - d_target))
    return cands


def interpolate_vision_backup_candidate(
    recent: List[Tuple[float, np.ndarray]],
    pos_arr: np.ndarray,
    d_min: float,
    d_max: float,
    d_target: float,
) -> List[Tuple[float, np.ndarray]]:
    for i in range(len(recent) - 1, 0, -1):
        p_new = recent[i][1]
        p_old = recent[i - 1][1]
        seg = p_old - p_new
        seg_len = float(np.linalg.norm(seg))
        if seg_len <= 1e-6 or seg_len > 0.25:
            continue
        d_new = float(np.linalg.norm(p_new - pos_arr))
        d_old = float(np.linalg.norm(p_old - pos_arr))
        if not (d_new < d_min and d_old > d_min):
            continue
        frac = float(np.clip((d_target - d_new) / max(d_old - d_new, 1e-6), 0.0, 1.0))
        p_interp = p_new + frac * seg
        d_interp = float(np.linalg.norm(p_interp - pos_arr))
        if d_min - 1e-6 <= d_interp <= d_max + 1e-6:
            return [(d_interp, p_interp)]
    return []


def try_enter_vision_backup(gk,
    t_now: float,
    pos_arr: np.ndarray,
    vel_arr: np.ndarray,
    acc_arr: np.ndarray,
    depth_arr: np.ndarray,
    static_arr: np.ndarray,
    static_esdf: Any,
    current_dyn_dist: float,
    *,
    quat_xyzw: Optional[np.ndarray] = None,
) -> Tuple[bool, str]:
    if not can_trigger_vision_backup(gk, t_now):
        return False, ""
    cands = gk._select_vision_backup_candidates(t_now, pos_arr)
    for dist, p_back in cands:
        traj = generate_vision_backup_trajectory(
            pos_arr,
            vel_arr,
            acc_arr,
            p_back,
            config=gk.config,
            depth_points=depth_arr,
            static_points=static_arr,
            static_esdf=static_esdf,
            current_dyn_dist=current_dyn_dist,
            mass=gk._mass,
            quat_xyzw=quat_xyzw,
            wrench_envelope=gk._wrench_envelope,
        )
        if traj is not None:
            gk._vision_backup_times.append(float(t_now))
            gk._vision_backup_count += 1
            gk._aux_traj = traj
            gk._aux_start_t = float(t_now)
            gk._vision_backup_active = True
            why = (
                f"vision_backup ({dist:.3f}m, "
                f"count={len(gk._vision_backup_times)}/{int(gk.config.vision_backup_max_count)})"
            )
            gk._transition(t_now, GatekeeperState.BACKUP_STOP, why)
            return True, why
    return False, ""


def collect_retreat_candidates(
    history_seq: List[Tuple[float, np.ndarray]],
    pos_arr: np.ndarray,
    d_min: float,
    d_max: float,
    d_target: float,
) -> List[Tuple[float, np.ndarray]]:
    cands: List[Tuple[float, np.ndarray]] = []
    for _, ph in history_seq:
        d = float(np.linalg.norm(ph - pos_arr))
        if d_min - 1e-6 <= d <= d_max + 1e-6:
            cands.append((d, ph))
    if not cands and len(history_seq) >= 2:
        cands = interpolate_retreat_candidate(
            history_seq, pos_arr, d_min, d_max, d_target
        )
    cands.sort(key=lambda item: abs(item[0] - d_target))
    return cands


def interpolate_retreat_candidate(
    history_seq: List[Tuple[float, np.ndarray]],
    pos_arr: np.ndarray,
    d_min: float,
    d_max: float,
    d_target: float,
) -> List[Tuple[float, np.ndarray]]:
    for i in range(len(history_seq) - 1, 0, -1):
        p_new = history_seq[i][1]
        p_old = history_seq[i - 1][1]
        seg = p_old - p_new
        seg_len = float(np.linalg.norm(seg))
        if seg_len <= 1e-6 or seg_len > 0.35:
            continue
        d_new = float(np.linalg.norm(p_new - pos_arr))
        d_old = float(np.linalg.norm(p_old - pos_arr))
        if not (d_new <= d_min and d_old >= d_min):
            continue
        frac = float(np.clip((d_target - d_new) / max(d_old - d_new, 1e-6), 0.0, 1.0))
        p_interp = p_new + frac * seg
        d_interp = float(np.linalg.norm(p_interp - pos_arr))
        if d_min - 1e-6 <= d_interp <= d_max + 1e-6:
            return [(d_interp, p_interp)]
    return []


def select_retreat_candidates(gk, t_now: float, pos_arr: np.ndarray) -> List[Tuple[float, np.ndarray]]:
    """Select traversed history candidates in [retreat_min_dist_m, retreat_max_dist_m]."""
    cfg = gk.config
    win = float(cfg.vision_backup_history_s)
    d_min = float(cfg.retreat_min_dist_m)
    d_max = float(cfg.retreat_max_dist_m)
    d_target = 0.5 * (d_min + d_max)
    recent = [(th, ph) for (th, ph) in gk._pos_history if (t_now - th) <= win + 1e-9]
    cands = collect_retreat_candidates(recent, pos_arr, d_min, d_max, d_target)
    if not cands and len(gk._spatial_pos_history) >= 2:
        cands = collect_retreat_candidates(
            list(gk._spatial_pos_history), pos_arr, d_min, d_max, d_target
        )
    return cands


def try_enter_retreat_along_history(gk,
    t_now: float,
    pos_arr: np.ndarray,
    vel_arr: np.ndarray,
    acc_arr: np.ndarray,
    depth_arr: np.ndarray,
    static_arr: np.ndarray,
    static_esdf: Any,
    current_dyn_dist: float,
    *,
    quat_xyzw: Optional[np.ndarray] = None,
    grid: Any = None,
    reason_prefix: str = "retreat_along_history",
) -> Tuple[bool, str]:
    """Level 2: RetreatAlongHistory over known-free traversed points (0.05-0.15 m, v <= 0.05 m/s)."""
    cfg = gk.config
    if gk._retreat_attempts >= int(cfg.max_retreat_attempts):
        return False, "max_retreat_attempts_reached"
    if len(gk._pos_history) < 2 and len(gk._spatial_pos_history) < 2:
        return False, ""
    cands = select_retreat_candidates(gk, t_now, pos_arr)
    traj, dist = generate_backoff_trajectory(
        pos_arr,
        vel_arr,
        acc_arr,
        cands,
        config=cfg,
        depth_points=depth_arr,
        static_points=static_arr,
        static_esdf=static_esdf,
        current_dyn_dist=current_dyn_dist,
        mass=gk._mass,
        quat_xyzw=quat_xyzw,
        wrench_envelope=gk._wrench_envelope,
        grid=grid,
        max_speed_mps=float(cfg.retreat_max_speed_mps),
    )
    if traj is not None:
        gk._aux_traj = traj
        gk._aux_start_t = float(t_now)
        gk._vision_backup_active = True
        gk._retreat_attempts += 1
        gk._escalation_level = EscalationLevel.RETREAT
        why = f"{reason_prefix} ({dist:.3f}m, attempt={gk._retreat_attempts})"
        gk._transition(t_now, GatekeeperState.BACKUP_STOP, why)
        return True, why
    return False, ""


def can_trigger_retreat(gk, t_now: float) -> bool:
    """Return True if Level 2 RetreatAlongHistory can still be attempted."""
    _ = t_now
    if gk._retreat_attempts >= int(gk.config.max_retreat_attempts):
        return False
    return len(gk._pos_history) >= 2 or len(gk._spatial_pos_history) >= 2


def enter_safe_hold(gk,
    t_now: float,
    reason: str,
    *,
    requires_progress: bool = False,
    pos_arr: Optional[np.ndarray] = None,
    goal_pos: Optional[np.ndarray] = None,
) -> Tuple[bool, str]:
    """Level 3: Enter SAFE_HOLD (position hold before ABORT)."""
    prev = gk._state
    gk._aux_traj = None
    gk._aux_start_t = float(t_now)
    gk._clear_since_t = None
    gk._vision_backup_active = False
    if prev != GatekeeperState.SAFE_HOLD:
        gk._safe_hold_entries += 1
    max_entries = int(gk.config.max_safe_hold_entries)
    if max_entries > 0 and gk._safe_hold_entries >= max_entries:
        gk._escalation_level = EscalationLevel.SAFE_HOLD
        gk._transition(t_now, GatekeeperState.ABORT, "safe_hold_repeat_abort")
        return gk._state != prev, "safe_hold_repeat_abort"
    gk._safe_hold_requires_progress = bool(requires_progress)
    gk._safe_hold_pos = (
        None if pos_arr is None else np.asarray(pos_arr, dtype=float).reshape(3).copy()
    )
    gk._safe_hold_goal_pos = (
        None if goal_pos is None else np.asarray(goal_pos, dtype=float).reshape(3).copy()
    )
    gk._escalation_level = EscalationLevel.SAFE_HOLD
    gk._transition(t_now, GatekeeperState.SAFE_HOLD, reason)
    return gk._state != prev, reason


def safe_hold_forward_progress_opened(gk,
    pos_arr: np.ndarray,
    active_trajectory: Any,
    t_active: float,
    goal_pos: Optional[np.ndarray],
    depth_arr: np.ndarray,
    static_arr: np.ndarray,
    static_esdf: Any,
    effective_safe_hold_resume: float,
    clear_for_resume: bool,
    *,
    grid: Any = None,
) -> bool:
    cfg = gk.config
    if goal_pos is not None and gk._safe_hold_goal_pos is not None:
        g_now = np.asarray(goal_pos, dtype=float).reshape(3)
        if np.all(np.isfinite(g_now)) and float(np.linalg.norm(g_now - gk._safe_hold_goal_pos)) > 0.05:
            gk._safe_hold_requires_progress = False
            return bool(clear_for_resume)
    if (not clear_for_resume) or (active_trajectory is None) or (goal_pos is None):
        return False
    g_now = np.asarray(goal_pos, dtype=float).reshape(3)
    if not np.all(np.isfinite(g_now)):
        return False
    rem_pts = sample_remaining_trajectory_points(gk, pos_arr, active_trajectory, float(t_active))
    if len(rem_pts) < 2:
        return False
    rem_dyn = _min_clearance_to_points(
        rem_pts, depth_arr, cfg.voxel_half_res_m, robot_radius_m=cfg.robot_radius_m
    )
    rem_stat = _min_static_clearance(
        rem_pts, static_arr, static_esdf, cfg.voxel_half_res_m, robot_radius_m=cfg.robot_radius_m
    )
    if rem_dyn < effective_safe_hold_resume or rem_stat < (cfg.static_hard_floor_m + cfg.static_resume_margin_m):
        return False
    if not check_visible_free_commit(gk, rem_pts, grid):
        return False
    ref_pos = gk._safe_hold_pos if gk._safe_hold_pos is not None else pos_arr
    dist_ref = min(
        float(np.linalg.norm(g_now - pos_arr)),
        float(np.linalg.norm(g_now - ref_pos)),
    )
    dist_end = float(np.linalg.norm(g_now - rem_pts[-1]))
    base_min_prog = max(0.05, float(cfg.progress_min_net_dist_m))
    if dist_ref <= 1e-3:
        return True
    if dist_ref <= base_min_prog:
        clamped_min_prog = 0.5 * dist_ref
        return dist_end <= dist_ref - clamped_min_prog + 1e-6 or dist_end <= 0.01
    if dist_end <= dist_ref - base_min_prog:
        return True
    if grid is not None and float(cfg.safe_hold_commit_dist_m) > 0.0:
        rem_arc_len = float(np.sum(np.linalg.norm(np.diff(rem_pts, axis=0), axis=1)))
        arc_req = min(base_min_prog, float(cfg.safe_hold_commit_dist_m))
        return rem_arc_len >= arc_req - 1e-6 and dist_end < dist_ref - 1e-3
    return False


def should_preserve_heading(gk) -> bool:
    """Keep camera front pointed at oncoming obstacles during π_backoff."""
    return gk._state == GatekeeperState.BACKUP_STOP and gk._vision_backup_active


def enter_backup_stop_or_brake(gk,
    t: float,
    pos: np.ndarray,
    vel: np.ndarray,
    acc: np.ndarray,
    depth_arr: np.ndarray,
    static_arr: np.ndarray,
    static_esdf: Any,
    reason: str,
    *,
    quat_xyzw: Optional[np.ndarray] = None,
    grid: Any = None,
    esdf_storage: Any = None,
) -> Tuple[bool, bool, str]:
    fail_reasons: List[str] = []
    traj, used_cpp = generate_stop_trajectory(
        pos,
        vel,
        acc,
        config=gk.config,
        depth_points=depth_arr,
        static_points=static_arr,
        static_esdf=static_esdf,
        mass=gk._mass,
        quat_xyzw=quat_xyzw,
        wrench_envelope=gk._wrench_envelope,
        physical_wrench_envelope=gk._physical_wrench_envelope,
        grid=grid,
        esdf_storage=esdf_storage,
        cpp_module=gk._cpp_module,
        failure_reason_out=fail_reasons,
    )
    gk._last_used_cpp = used_cpp
    gk._vision_backup_active = False
    if traj is not None:
        prev = gk._state
        gk._aux_traj = traj
        gk._aux_start_t = float(t)
        gk._transition(t, GatekeeperState.BACKUP_STOP, reason)
        return gk._state != prev, used_cpp, reason

    prev = gk._state
    gk._aux_traj = None
    gk._aux_start_t = float(t)
    detail = f": {fail_reasons[0]}" if fail_reasons else ""
    full_reason = f"{reason} (pi_stop failed{detail})"
    gk._transition(t, GatekeeperState.EMERGENCY_BRAKE, full_reason)
    return gk._state != prev, used_cpp, full_reason

#!/usr/bin/env python3
"""Risk signals, cluster tracking, delay margins, and trajectory sampling (ROS-agnostic).

Strictly independent of Gatekeeper FSM transition handlers and ``rclpy`` so
clearance/risk primitives can be reused by future filters (e.g. CBF filters).
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Optional, Tuple

import numpy as np

from sobits_intball2_gnc.guidance.safety.backup_generator import (
    _as_points_3d,
    _min_clearance_to_points,
    _min_static_clearance,
    _nearest_dyn_clearance_point_and_idx,
    _static_clearance_per_point,
    generate_stop_trajectory,
)
from sobits_intball2_gnc.guidance.safety.types import (
    EscalationLevel,
    GatekeeperState,
    ObstacleCluster,
    source_from_mask,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _EvalContext:
    """Internal per-cycle monitor snapshot shared with state handlers."""

    t_now: float
    pos_arr: np.ndarray
    vel_arr: np.ndarray
    acc_arr: np.ndarray
    active_trajectory: Any
    t_active: float
    depth_arr: np.ndarray
    static_arr: np.ndarray
    static_esdf: Any
    replan_failed: bool
    quat_xyzw: Optional[np.ndarray]
    grid: Any
    esdf_storage: Any
    vel_meas: Optional[np.ndarray]
    vel_meas_stale: bool
    v_stop_check: np.ndarray
    goal_pos: Optional[np.ndarray]
    goal_reached: bool
    min_dyn: float
    min_dyn_now: float
    min_stat: float
    active_cluster: Optional[ObstacleCluster]
    has_prev_dyn: bool
    applied_delay_margin: float
    effective_safe_hold_resume: float
    imminent_dyn: bool
    imminent_stat: bool
    imminent_danger: bool
    awaiting_static_escape: bool
    post_stall_or_retreat: bool
    rem_traj_dyn: float
    clear_for_resume: bool
    progress_stalled: bool
    hard_progress_stalled: bool


def record_pos_history(gk, t_now: float, pos_arr: np.ndarray) -> None:
    if not np.isfinite(t_now) or not np.all(np.isfinite(pos_arr)):
        return
    win = float(gk.config.vision_backup_history_s)
    while gk._pos_history and (t_now - gk._pos_history[0][0]) > win + 1e-9:
        gk._pos_history.popleft()
    if (
        not gk._pos_history
        or float(np.linalg.norm(pos_arr - gk._pos_history[-1][1]))
        >= float(gk.config.vision_backup_history_min_step_m)
    ):
        gk._pos_history.append((float(t_now), pos_arr.copy()))
    spatial_step = max(0.03, float(gk.config.vision_backup_history_min_step_m))
    if (
        not gk._spatial_pos_history
        or float(np.linalg.norm(pos_arr - gk._spatial_pos_history[-1][1])) >= spatial_step
    ):
        gk._spatial_pos_history.append((float(t_now), pos_arr.copy()))


def depth_delay_margin_for_source(gk,
    source: Optional[str] = None,
    v_close: float = 0.0,
    *,
    source_mask: Optional[int] = None,
) -> float:
    """Compute source-specific perception delay margin ``tau_sense * v_close``.

    At reference closing speed (``depth_delay_ref_speed_mps = 0.24 m/s``),
    Stereo adds ``0.31 m`` and GT adds ``0.13 m`` (DA3 ``0.22 m``).
    Static obstacles (``v_close <= 0``) add ``0.0 m``.
    When ``source`` is ``None`` and ``source_mask`` is non-zero, selects the
    minimum-margin source present in ``source_mask`` (GT < DA3 < Stereo).
    """
    vc = max(0.0, float(v_close))
    if vc <= 0.0:
        return 0.0
    cfg = gk.config
    resolved_from_mask = source_from_mask(source_mask) if source is None else None
    src = str(
        (resolved_from_mask if resolved_from_mask is not None else cfg.active_depth_source)
        if source is None
        else source or "gt"
    ).strip().lower()
    if src == "stereo":
        base_m = float(cfg.depth_delay_margin_stereo_m)
    elif src == "da3":
        base_m = float(cfg.depth_delay_margin_da3_m)
    else:
        base_m = float(cfg.depth_delay_margin_gt_m)
    ref_v = max(1e-3, float(cfg.depth_delay_ref_speed_mps))
    tau_sense = base_m / ref_v
    return float(tau_sense * vc)


def prune_expired_clusters(gk, t_now: float) -> None:
    ttl = float(gk.config.cluster_ttl_s)
    if ttl <= 0.0 or not gk._clusters:
        return
    expired = [
        cid
        for cid, cl in gk._clusters.items()
        if (t_now - float(cl.last_seen_t)) > ttl + 1e-9
    ]
    for cid in expired:
        del gk._clusters[cid]
    if gk._active_cluster_id in expired:
        gk._active_cluster_id = -1


def find_matching_cluster_id(gk,
    t_now: float,
    centroid: np.ndarray,
    nearest_dyn_pt: np.ndarray,
) -> int:
    cfg = gk.config
    r_cluster = float(cfg.cluster_radius_m)
    reappear_win = float(cfg.cluster_reappear_window_s)
    move_range = float(cfg.cluster_move_range_m)
    best_cid = -1
    best_dist = float("inf")
    for cid, cl in gk._clusters.items():
        dc = float(np.linalg.norm(centroid - cl.centroid))
        dn = float(np.linalg.norm(nearest_dyn_pt - cl.nearest_point))
        in_spatial = dc <= r_cluster
        in_reappear = (
            (t_now - cl.last_seen_t) <= reappear_win + 1e-9
            and min(dc, dn) <= move_range + 1e-9
        )
        if not (in_spatial or in_reappear):
            continue
        score = min(dc, dn)
        if score < best_dist:
            best_dist = score
            best_cid = cid
    return best_cid


def update_cluster_dist_dot(gk, cl: ObstacleCluster, t_now: float, min_dyn_now: float) -> None:
    if (
        cl.prev_dist is None
        and gk._prev_dyn_point is None
        and gk._prev_dyn_dist is not None
        and gk._prev_dyn_t is not None
        and np.isfinite(gk._prev_dyn_dist)
    ):
        cl.prev_dist = float(gk._prev_dyn_dist)
        cl.prev_t = float(gk._prev_dyn_t)

    if cl.prev_dist is not None and cl.prev_t is not None and np.isfinite(cl.prev_dist):
        dt_dyn = t_now - float(cl.prev_t)
        if dt_dyn > 1e-4:
            dt_clamped = float(np.clip(dt_dyn, 0.02, 1.0))
            raw_dot = (float(min_dyn_now) - float(cl.prev_dist)) / dt_clamped
            alpha = float(np.clip(gk.config.approach_rate_alpha, 0.0, 1.0))
            if cl.dist_dot is None or not np.isfinite(cl.dist_dot):
                cl.dist_dot = raw_dot
            else:
                cl.dist_dot = alpha * raw_dot + (1.0 - alpha) * cl.dist_dot
    cl.prev_dist = float(min_dyn_now)
    cl.prev_t = t_now


def update_cluster_and_dist_dot(gk,
    t_now: float,
    min_dyn_now: float,
    nearest_dyn_pt: Optional[np.ndarray],
    depth_arr: np.ndarray,
) -> Optional[ObstacleCluster]:
    """Track obstacle cluster across frames (0.35 m centroid / 10 s 0.60 m reappear)."""
    prune_expired_clusters(gk, t_now)

    if not np.isfinite(min_dyn_now) or nearest_dyn_pt is None:
        gk._active_cluster_id = -1
        gk._prev_dyn_dist = None
        gk._prev_dyn_t = None
        gk._prev_dyn_point = None
        gk._dyn_dist_dot = None
        return None

    r_cluster = float(gk.config.cluster_radius_m)
    if len(depth_arr) > 0:
        d_seed = np.linalg.norm(depth_arr - nearest_dyn_pt[None, :], axis=1)
        near_mask = d_seed <= r_cluster
        centroid = (
            np.mean(depth_arr[near_mask], axis=0)
            if np.any(near_mask)
            else nearest_dyn_pt.copy()
        )
    else:
        centroid = nearest_dyn_pt.copy()

    # Match existing cluster: within 0.35 m centroid OR within 10 s last_seen & 0.60 m move range
    best_cid = find_matching_cluster_id(gk, t_now, centroid, nearest_dyn_pt)
    if best_cid < 0:
        best_cid = gk._next_cluster_id
        gk._next_cluster_id += 1
        cl = ObstacleCluster(
            cluster_id=best_cid,
            centroid=centroid.copy(),
            nearest_point=nearest_dyn_pt.copy(),
            last_seen_t=t_now,
        )
        gk._clusters[best_cid] = cl
    else:
        cl = gk._clusters[best_cid]
        cl.centroid = centroid.copy()
        cl.nearest_point = nearest_dyn_pt.copy()
        cl.last_seen_t = t_now

    update_cluster_dist_dot(gk, cl, t_now, min_dyn_now)

    gk._active_cluster_id = best_cid
    gk._prev_dyn_dist = float(min_dyn_now)
    gk._prev_dyn_t = t_now
    gk._prev_dyn_point = nearest_dyn_pt.copy()
    gk._dyn_dist_dot = cl.dist_dot
    return cl


def update_verified_safe_traj(gk,
    t_now: float,
    pos_arr: np.ndarray,
    vel_arr: np.ndarray,
    acc_arr: np.ndarray,
    depth_arr: np.ndarray,
    static_arr: np.ndarray,
    static_esdf: Any,
    *,
    quat_xyzw: Optional[np.ndarray] = None,
    grid: Any = None,
    esdf_storage: Any = None,
) -> None:
    """Continuously maintain a verified BackupTraj (pi_stop) during NOMINAL."""
    traj, _ = generate_stop_trajectory(
        pos_arr,
        vel_arr,
        acc_arr,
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
    )
    if traj is not None:
        gk._verified_safe_traj = traj
        gk._verified_safe_traj_start_t = float(t_now)
    else:
        gk._verified_safe_traj = None
        gk._verified_safe_traj_start_t = 0.0


def sample_lookahead_points(gk,
    pos: np.ndarray,
    active_trajectory: Any,
    t_active: float,
) -> np.ndarray:
    pts_list = [np.asarray(pos, dtype=float).reshape(1, 3)]
    if active_trajectory is not None:
        dur = float(getattr(active_trajectory, "duration", 0.0))
        if np.isfinite(dur) and dur > 0.0:
            t0 = float(np.clip(t_active, 0.0, dur))
            t1 = float(min(dur, t0 + gk.config.lookahead_s))
            n_s = max(2, int(np.ceil((t1 - t0) / gk.config.sample_dt_s)) + 1)
            ts = np.linspace(t0, t1, n_s)
            pts_list.append(sample_traj_at(active_trajectory, ts))
    return np.vstack(pts_list)


def sample_traj_at(active_trajectory: Any, ts: np.ndarray) -> np.ndarray:
    sample_many = getattr(active_trajectory, "sample_many", None)
    if callable(sample_many):
        p_arr, _, _ = sample_many(ts)
        return np.asarray(p_arr, dtype=float).reshape(-1, 3)
    return np.asarray(
        [active_trajectory.sample(float(ti))[0] for ti in ts],
        dtype=float,
    ).reshape(-1, 3)


def sample_remaining_trajectory_points(gk,
    pos: np.ndarray,
    active_trajectory: Any,
    t_active: float,
    *,
    max_horizon_s: Optional[float] = None,
) -> np.ndarray:
    pts_list = [np.asarray(pos, dtype=float).reshape(1, 3)]
    if active_trajectory is not None:
        dur = float(getattr(active_trajectory, "duration", 0.0))
        if np.isfinite(dur) and dur > 0.0:
            t0 = float(np.clip(t_active, 0.0, dur))
            t1 = dur if max_horizon_s is None else min(dur, t0 + float(max_horizon_s))
            if t1 > t0 + 1e-9:
                n_s = max(
                    2,
                    min(200, int(np.ceil((t1 - t0) / max(gk.config.sample_dt_s, 1e-3))) + 1),
                )
                ts = np.linspace(t0, t1, n_s)
                pts_list.append(sample_traj_at(active_trajectory, ts))
    return np.vstack(pts_list)


def check_visible_free_commit(gk, rem_pts: np.ndarray, grid: Any) -> bool:
    cfg = gk.config
    if grid is None or float(cfg.safe_hold_commit_dist_m) <= 0.0:
        return True
    from sobits_intball2_gnc.guidance.utils.braking_cap import (
        compute_visible_free_distance,
    )
    remaining_commit = float(cfg.safe_hold_commit_dist_m)
    gap_tol = max(0, int(cfg.unknown_gap_tolerance_cells))
    for idx in range(len(rem_pts) - 1):
        if remaining_commit <= 1e-6:
            break
        p_a = rem_pts[idx]
        seg_vec = rem_pts[idx + 1] - p_a
        seg_len = float(np.linalg.norm(seg_vec))
        if seg_len <= 1e-9:
            continue
        check_len = min(seg_len, remaining_commit)
        d_vis = compute_visible_free_distance(
            p_a,
            seg_vec / seg_len,
            check_len,
            grid,
            traversed_history=None,
            unknown_gap_tolerance_cells=gap_tol,
        )
        if d_vis < check_len - 1e-3:
            return False
        remaining_commit -= check_len
    return True


def select_source_mask(gk,
    t_now: float,
    depth_source_masks: Optional[np.ndarray],
    depth_arr: np.ndarray,
    nearest_dyn_idx: Optional[int],
) -> Optional[int]:
    if depth_source_masks is None or len(depth_arr) == 0:
        return None
    masks_arr = np.asarray(depth_source_masks, dtype=np.uint8).reshape(-1)
    if len(masks_arr) == len(depth_arr):
        # Prefer the nearest dynamic cell's source_mask so a distant DA3 cell
        # in the same cluster cannot shrink the delay margin of a closer Stereo cell.
        return int(masks_arr[nearest_dyn_idx]) if nearest_dyn_idx is not None else None
    if (t_now - gk._last_mask_mismatch_warn_t) >= 5.0:
        gk._last_mask_mismatch_warn_t = t_now
        logger.warning(
            "SafetyGatekeeper: depth_source_masks length (%d) != depth_points length (%d); "
            "falling back to active_depth_source=%r",
            len(masks_arr),
            len(depth_arr),
            gk.config.active_depth_source,
        )
    return None


def check_extended_static_escape(gk,
    pos_arr: np.ndarray,
    vel_arr: np.ndarray,
    active_trajectory: Any,
    t_active: float,
    static_arr: np.ndarray,
    static_esdf: Any,
    d_stat_now: float,
) -> bool:
    cfg = gk.config
    ext_pts = sample_remaining_trajectory_points(gk, 
        pos_arr,
        active_trajectory,
        float(t_active),
        max_horizon_s=float(cfg.static_escape_horizon_s),
    )
    rem_ext = ext_pts[1:]
    if len(rem_ext) == 0:
        return False
    diffs = np.linalg.norm(np.diff(np.vstack([pos_arr[None, :], rem_ext]), axis=0), axis=1)
    cum_disp = np.cumsum(diffs)
    reached = cum_disp >= float(cfg.static_escape_disp_m) - 1e-9
    seg_pts = rem_ext[: int(np.argmax(reached)) + 1] if np.any(reached) else rem_ext
    ds = _static_clearance_per_point(
        seg_pts, static_arr, static_esdf, cfg.voxel_half_res_m, robot_radius_m=cfg.robot_radius_m
    )
    d_coast = float(
        _static_clearance_per_point(
            (pos_arr + vel_arr * 0.5)[None, :],
            static_arr,
            static_esdf,
            cfg.voxel_half_res_m,
            robot_radius_m=cfg.robot_radius_m,
        )[0]
    )
    return bool(
        float(np.linalg.norm(vel_arr)) <= float(cfg.static_escape_max_speed_mps) + 1e-9
        and d_coast >= d_stat_now - float(cfg.static_escape_tol_m)
        and len(ds) > 0
        and float(np.min(ds)) >= d_stat_now - float(cfg.static_escape_tol_m)
        and float(ds[-1]) >= d_stat_now + float(cfg.static_escape_gain_m)
    )


def update_goal_tracking(gk,
    pos_arr: np.ndarray,
    goal_pos: Optional[np.ndarray],
    goal_reached: bool,
) -> None:
    if goal_reached:
        gk._safe_hold_entries = 0
        gk._goal_best_dist_m = None
        gk._tracked_goal_pos = None
        gk._hard_progress_tracker.reset()
        gk._static_floor_hold_since_t = None
        return
    if goal_pos is None:
        return
    g_eval = np.asarray(goal_pos, dtype=float).reshape(3)
    if not np.all(np.isfinite(g_eval)):
        return
    if (
        gk._tracked_goal_pos is not None
        and float(np.linalg.norm(g_eval - gk._tracked_goal_pos)) > 0.05
    ):
        gk._safe_hold_entries = 0
        gk._goal_best_dist_m = None
        gk._hard_progress_tracker.reset()
        gk._static_floor_hold_since_t = None
    gk._tracked_goal_pos = g_eval.copy()
    d_goal_now = float(np.linalg.norm(g_eval - pos_arr))
    if np.isfinite(d_goal_now):
        gk._goal_best_dist_m = (
            d_goal_now
            if gk._goal_best_dist_m is None
            else min(gk._goal_best_dist_m, d_goal_now)
        )


def update_progress_signals(gk,
    t_now: float,
    pos_arr: np.ndarray,
    quat_xyzw: Optional[np.ndarray],
    goal_pos: Optional[np.ndarray],
    goal_reached: bool,
    external_progress_stalled: Optional[bool],
) -> Tuple[bool, bool]:
    if goal_reached:
        gk._progress_checker.stalled = False
        gk._hard_progress_tracker.stalled = False
        return False, False
    if goal_pos is None:
        return False, False
    cfg = gk.config
    progress_stalled = False
    if external_progress_stalled is not None:
        progress_stalled = bool(external_progress_stalled)
        gk._progress_checker.stalled = progress_stalled
    elif cfg.progress_check_enabled:
        progress_stalled = gk._progress_checker.update(
            t_now,
            pos_arr,
            quat_xyzw,
            goal_pos,
            paused=False,
            goal_reached=bool(goal_reached),
        )
    hard_progress_stalled = False
    if float(cfg.progress_hard_window_s) > 0.0:
        hard_paused = gk._state in {
            GatekeeperState.BACKUP_STOP,
            GatekeeperState.EMERGENCY_BRAKE,
            GatekeeperState.SAFE_HOLD,
        }
        hard_progress_stalled = gk._hard_progress_tracker.update(
            t_now,
            pos_arr,
            goal_pos,
            paused=hard_paused,
        )
    return progress_stalled, hard_progress_stalled


def build_eval_context(gk,
    t_now: float,
    pos_arr: np.ndarray,
    vel: np.ndarray,
    acc: Optional[np.ndarray],
    *,
    active_trajectory: Any,
    t_active: float,
    depth_points: Optional[np.ndarray],
    static_points: Optional[np.ndarray],
    static_esdf: Any,
    replan_failed: bool,
    quat_xyzw: Optional[np.ndarray],
    grid: Any,
    esdf_storage: Any,
    vel_meas: Optional[np.ndarray],
    vel_meas_stale: bool,
    goal_pos: Optional[np.ndarray],
    goal_reached: bool,
    depth_source_masks: Optional[np.ndarray],
    external_progress_stalled: Optional[bool],
) -> _EvalContext:
    vel_arr = np.asarray(vel, dtype=float).reshape(3)
    acc_arr = np.zeros(3, dtype=float) if acc is None else np.asarray(acc, dtype=float).reshape(3)
    depth_arr = _as_points_3d(depth_points)
    static_arr = _as_points_3d(static_points)
    cfg = gk.config

    # Evaluate clearance along active trajectory (or active aux trajectory in BACKUP_STOP).
    traj_to_check = (
        gk._aux_traj
        if gk._state == GatekeeperState.BACKUP_STOP and gk._aux_traj is not None
        else active_trajectory
    )
    tau_check = (
        max(0.0, t_now - gk._aux_start_t)
        if traj_to_check is gk._aux_traj and gk._aux_traj is not None
        else float(t_active)
    )
    look_pts = sample_lookahead_points(gk, pos_arr, traj_to_check, tau_check)

    r_robot = cfg.robot_radius_m
    min_dyn = _min_clearance_to_points(look_pts, depth_arr, cfg.voxel_half_res_m, robot_radius_m=r_robot)
    min_dyn_now, nearest_dyn_pt, nearest_dyn_idx = _nearest_dyn_clearance_point_and_idx(
        pos_arr, depth_arr, cfg.voxel_half_res_m, robot_radius_m=r_robot
    )
    d_stat_now = _min_static_clearance(
        look_pts[0:1], static_arr, static_esdf, cfg.voxel_half_res_m, robot_radius_m=r_robot
    )
    # look_pts[0] is pos_arr; look_pts[1] is traj(t0) (~pos_arr); strictly future points start at [2:].
    future_pts = look_pts[2:] if len(look_pts) > 2 else look_pts[1:]
    if len(future_pts) > 0:
        d_stat_future = _min_static_clearance(
            future_pts, static_arr, static_esdf, cfg.voxel_half_res_m, robot_radius_m=r_robot
        )
        d_stat_future_end = _min_static_clearance(
            future_pts[-1:], static_arr, static_esdf, cfg.voxel_half_res_m, robot_radius_m=r_robot
        )
        min_stat = min(d_stat_now, d_stat_future)
    else:
        d_stat_future = d_stat_now
        d_stat_future_end = d_stat_now
        min_stat = d_stat_now
    gk._last_min_dyn = min_dyn
    gk._last_min_static = min_stat

    active_cluster = update_cluster_and_dist_dot(gk, 
        t_now, min_dyn_now, nearest_dyn_pt, depth_arr
    )
    has_prev_dyn = (
        active_cluster is not None
        and active_cluster.dist_dot is not None
        and np.isfinite(active_cluster.dist_dot)
    )
    v_close = (
        max(0.0, -float(gk._dyn_dist_dot))
        if (has_prev_dyn and gk._dyn_dist_dot is not None and gk._dyn_dist_dot < -float(cfg.approach_rate_eps_mps))
        else 0.0
    )
    selected_source_mask = select_source_mask(gk, 
        t_now, depth_source_masks, depth_arr, nearest_dyn_idx
    )
    raw_delay_margin = depth_delay_margin_for_source(gk, 
        v_close=v_close, source_mask=selected_source_mask
    )
    applied_delay_margin = min(raw_delay_margin, float(cfg.delay_margin_cap_m))
    if cfg.plan_target_m is not None:
        max_allowed_margin = max(0.0, float(cfg.plan_target_m) - float(cfg.human_hard_floor_m))
        applied_delay_margin = min(applied_delay_margin, max_allowed_margin)
    gk._last_depth_delay_margin_m = applied_delay_margin
    effective_safe_hold_resume = float(cfg.safe_hold_resume_m) + applied_delay_margin

    imminent_dyn = min_dyn < cfg.human_hard_floor_m
    escaping_static = (
        d_stat_now < cfg.static_hard_floor_m
        and len(future_pts) > 0
        and (
            d_stat_future > d_stat_now + 0.005
            or (
                d_stat_future >= d_stat_now - 0.002
                and d_stat_future_end > d_stat_now + 0.005
            )
        )
    )
    if (
        not escaping_static
        and d_stat_now < cfg.static_hard_floor_m
        and gk._state == GatekeeperState.NOMINAL
        and active_trajectory is not None
    ):
        escaping_static = check_extended_static_escape(gk, 
            pos_arr, vel_arr, active_trajectory, t_active,
            static_arr, static_esdf, d_stat_now,
        )

    v_stop_check = vel_arr if vel_meas is None else np.asarray(vel_meas, dtype=float).reshape(3)
    if not np.all(np.isfinite(v_stop_check)):
        v_stop_check = vel_arr
    awaiting_static_escape = (
        gk._state == GatekeeperState.NOMINAL
        and active_trajectory is None
        and (not vel_meas_stale)
        and float(np.linalg.norm(v_stop_check)) <= float(cfg.stop_speed_tol_mps)
        and np.isfinite(d_stat_now)
        and d_stat_now < cfg.static_hard_floor_m
    )
    imminent_stat = (
        (min_stat < cfg.static_hard_floor_m)
        and (not escaping_static)
        and (not awaiting_static_escape)
    )
    imminent_danger = imminent_dyn or imminent_stat or bool(replan_failed)
    gk._last_collides = bool(imminent_dyn or imminent_stat)

    # Also evaluate nominal trajectory clearance when considering RESUME.
    if gk._state != GatekeeperState.NOMINAL and active_trajectory is not None:
        nom_pts = sample_lookahead_points(gk, pos_arr, active_trajectory, float(t_active))
        nom_dyn = _min_clearance_to_points(nom_pts, depth_arr, cfg.voxel_half_res_m, robot_radius_m=cfg.robot_radius_m)
        nom_stat = _min_static_clearance(
            nom_pts, static_arr, static_esdf, cfg.voxel_half_res_m, robot_radius_m=cfg.robot_radius_m
        )
    else:
        nom_dyn = min_dyn
        nom_stat = min_stat

    # Guard close-proximity replans after progress stall/retreat: even if external
    # collides=False or the short lookahead is clear, block any trajectory whose
    # remaining path dips below human_hard_floor_m.
    post_stall_or_retreat = bool(
        gk._retreat_attempts > 0
        or gk._progress_checker.stalled
        or gk._escalation_level >= EscalationLevel.RETREAT
        or gk._state in (GatekeeperState.BACKUP_STOP, GatekeeperState.SAFE_HOLD)
    )
    rem_traj_dyn = float("inf")
    if post_stall_or_retreat and active_trajectory is not None and len(depth_arr) > 0:
        rem_pts = sample_remaining_trajectory_points(gk, 
            pos_arr, active_trajectory, float(t_active),
            max_horizon_s=max(float(cfg.lookahead_s), 6.0),
        )
        rem_traj_dyn = _min_clearance_to_points(
            rem_pts, depth_arr, cfg.voxel_half_res_m, robot_radius_m=r_robot
        )
        if rem_traj_dyn < cfg.human_hard_floor_m:
            min_dyn = min(min_dyn, rem_traj_dyn)
            nom_dyn = min(nom_dyn, rem_traj_dyn)
            imminent_dyn = True
            imminent_danger = True
            gk._last_min_dyn = min_dyn
            gk._last_collides = True

    clear_for_resume = (
        nom_dyn >= effective_safe_hold_resume
        and nom_stat >= (cfg.static_hard_floor_m + cfg.static_resume_margin_m)
        and not bool(replan_failed)
    )

    if gk._state == GatekeeperState.NOMINAL:
        update_verified_safe_traj(gk, 
            t_now, pos_arr, vel_arr, acc_arr, depth_arr, static_arr, static_esdf,
            quat_xyzw=quat_xyzw, grid=grid, esdf_storage=esdf_storage,
        )

    update_goal_tracking(gk, pos_arr, goal_pos, bool(goal_reached))
    progress_stalled, hard_progress_stalled = update_progress_signals(gk, 
        t_now, pos_arr, quat_xyzw, goal_pos, bool(goal_reached), external_progress_stalled
    )

    return _EvalContext(
        t_now=t_now,
        pos_arr=pos_arr,
        vel_arr=vel_arr,
        acc_arr=acc_arr,
        active_trajectory=active_trajectory,
        t_active=float(t_active),
        depth_arr=depth_arr,
        static_arr=static_arr,
        static_esdf=static_esdf,
        replan_failed=bool(replan_failed),
        quat_xyzw=quat_xyzw,
        grid=grid,
        esdf_storage=esdf_storage,
        vel_meas=vel_meas,
        vel_meas_stale=bool(vel_meas_stale),
        v_stop_check=v_stop_check,
        goal_pos=goal_pos,
        goal_reached=bool(goal_reached),
        min_dyn=min_dyn,
        min_dyn_now=min_dyn_now,
        min_stat=min_stat,
        active_cluster=active_cluster,
        has_prev_dyn=has_prev_dyn,
        applied_delay_margin=applied_delay_margin,
        effective_safe_hold_resume=effective_safe_hold_resume,
        imminent_dyn=imminent_dyn,
        imminent_stat=imminent_stat,
        imminent_danger=imminent_danger,
        awaiting_static_escape=awaiting_static_escape,
        post_stall_or_retreat=post_stall_or_retreat,
        rem_traj_dyn=rem_traj_dyn,
        clear_for_resume=clear_for_resume,
        progress_stalled=progress_stalled,
        hard_progress_stalled=hard_progress_stalled,
    )

#!/usr/bin/env python3
"""Clearance queries and closed-form quintic Hermite auxiliary trajectory generators."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from sobits_intball2_gnc.common.dynamics.wrench_envelope import wrench_usage
from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_trajectory import (
    GcopterTrajectory,
)
from sobits_intball2_gnc.guidance.safety.types import SafetyGatekeeperConfig
from sobits_intball2_gnc.guidance.utils.quintic_hermite import (
    solve_quintic_hermite_coeffs,
)

try:
    import sobits_intball2_gnc_cpp as _cpp
except ImportError:
    _cpp = None


def _as_points_3d(pts: Any) -> np.ndarray:
    if pts is None:
        return np.zeros((0, 3), dtype=float)
    arr = np.asarray(pts, dtype=float)
    if arr.size == 0:
        return np.zeros((0, 3), dtype=float)
    return arr.reshape(-1, 3)


def _min_clearance_to_points(
    query_pts: np.ndarray,
    obs_pts: np.ndarray,
    half_res: float = 0.0,
    robot_radius_m: float = 0.0,
) -> float:
    if len(query_pts) == 0 or len(obs_pts) == 0:
        return float("inf")
    tree = cKDTree(obs_pts)
    dists, _ = tree.query(query_pts)
    return float(np.min(dists)) - float(half_res) - float(robot_radius_m)


def _nearest_dyn_clearance_point_and_idx(
    query_pt: np.ndarray, obs_pts: np.ndarray, half_res: float = 0.0, robot_radius_m: float = 0.0,
) -> Tuple[float, Optional[np.ndarray], Optional[int]]:
    if len(obs_pts) == 0:
        return float("inf"), None, None
    tree = cKDTree(obs_pts)
    dist, idx = tree.query(query_pt.reshape(3))
    idx_int = int(idx)
    return (
        float(dist) - float(half_res) - float(robot_radius_m),
        np.asarray(obs_pts[idx_int], dtype=float).copy(),
        idx_int,
    )


def _nearest_dyn_clearance_and_point(
    query_pt: np.ndarray, obs_pts: np.ndarray, half_res: float = 0.0, robot_radius_m: float = 0.0,
) -> Tuple[float, Optional[np.ndarray]]:
    dist, pt, _ = _nearest_dyn_clearance_point_and_idx(
        query_pt, obs_pts, half_res=half_res, robot_radius_m=robot_radius_m
    )
    return dist, pt


def _static_clearance_per_point(
    query_pts: np.ndarray,
    static_points: Optional[np.ndarray] = None,
    static_esdf: Any = None,
    half_res: float = 0.0,
    robot_radius_m: float = 0.0,
) -> np.ndarray:
    """Return signed static clearance [m] for each row of ``query_pts``."""
    if len(query_pts) == 0:
        return np.zeros((0,), dtype=float)
    r_robot = float(robot_radius_m)
    if static_esdf is not None:
        query_batch = getattr(static_esdf, "query_batch", None)
        if callable(query_batch):
            vals = np.asarray(query_batch(query_pts), dtype=float).reshape(-1)
            if vals.size > 0:
                if not np.all(np.isfinite(vals)):
                    return np.full((len(query_pts),), -float("inf"), dtype=float)
                return vals - r_robot
        else:
            query_one = getattr(static_esdf, "query_trilinear", None) or getattr(
                static_esdf, "distance", None
            )
            if callable(query_one):
                vals = np.asarray([float(query_one(p.tolist())) for p in query_pts], dtype=float)
                if vals.size > 0:
                    if not np.all(np.isfinite(vals)):
                        return np.full((len(query_pts),), -float("inf"), dtype=float)
                    return vals - r_robot
    static_arr = _as_points_3d(static_points)
    if len(static_arr) > 0:
        tree = cKDTree(static_arr)
        dists, _ = tree.query(query_pts)
        return np.asarray(dists, dtype=float) - float(half_res) - r_robot
    return np.full((len(query_pts),), float("inf"), dtype=float)


def _min_static_clearance(
    query_pts: np.ndarray,
    static_points: Optional[np.ndarray] = None,
    static_esdf: Any = None,
    half_res: float = 0.0,
    robot_radius_m: float = 0.0,
) -> float:
    vals = _static_clearance_per_point(
        query_pts,
        static_points=static_points,
        static_esdf=static_esdf,
        half_res=half_res,
        robot_radius_m=robot_radius_m,
    )
    if vals.size == 0:
        return float("inf")
    return float(np.min(vals))


def _resolve_cpp_grid_and_esdf(
    mod: Any,
    grid: Any,
    esdf_storage: Any,
    static_esdf: Any,
) -> Tuple[Any, Any]:
    """Normalize grid and ESDF handles for pybind11 C++ calls without TypeError fallback."""
    cpp_grid_cls = getattr(mod, "OccupancyGrid", None)
    cpp_grid = grid
    if cpp_grid_cls is not None and grid is not None and not isinstance(grid, cpp_grid_cls):
        cpp_grid = None

    cpp_esdf_cls = getattr(mod, "EsdfView", None)
    cpp_esdf = esdf_storage
    if cpp_esdf is None and cpp_esdf_cls is not None and isinstance(static_esdf, cpp_esdf_cls):
        cpp_esdf = static_esdf
    if cpp_esdf_cls is not None and cpp_esdf is not None and not isinstance(cpp_esdf, cpp_esdf_cls):
        cpp_esdf = None
    return cpp_grid, cpp_esdf


def _parse_cpp_quintic_result_with_status(
    raw: Any,
) -> Tuple[bool, Optional[GcopterTrajectory], str]:
    """Parse C++ ``generate_stop_trajectory`` output.

    Returns ``(ok_flag, trajectory_or_None, reason)``.
    """
    if raw is None:
        return False, None, ""
    ok = False
    coeffs_raw = None
    duration_raw = None
    reason = ""
    if isinstance(raw, tuple):
        if len(raw) >= 3:
            ok = bool(raw[0])
            coeffs_raw = raw[1]
            duration_raw = raw[2]
            if len(raw) >= 4 and raw[3] is not None:
                reason = str(raw[3])
    elif isinstance(raw, dict):
        ok = bool(raw.get("ok", raw.get("feasible", False)))
        coeffs_raw = raw.get("coeffs")
        duration_raw = raw.get("duration")
        reason = str(raw.get("reason", "") or "")
    else:
        ok = bool(getattr(raw, "ok", getattr(raw, "feasible", False)))
        coeffs_raw = getattr(raw, "coeffs", None)
        duration_raw = getattr(raw, "duration", None)
        reason = str(getattr(raw, "reason", "") or "")

    if not ok:
        return False, None, reason or "cpp_infeasible"
    if coeffs_raw is None or duration_raw is None:
        return False, None, reason or "cpp_missing_coeffs"
    dur = float(duration_raw)
    if not np.isfinite(dur) or dur <= 0.0:
        return False, None, reason or "cpp_invalid_duration"
    arr = np.asarray(coeffs_raw, dtype=float)
    if arr.shape == (3, 6):
        arr = arr[None, :, :]
    elif arr.shape == (6, 3):
        arr = arr.T[None, :, :]
    elif arr.shape != (1, 3, 6):
        return False, None, reason or "cpp_invalid_shape"
    if not np.all(np.isfinite(arr)):
        return False, None, reason or "cpp_nonfinite_coeffs"
    return True, GcopterTrajectory(arr, np.array([dur], dtype=float)), reason or "ok"


def _parse_cpp_quintic_result(raw: Any) -> Optional[GcopterTrajectory]:
    ok, traj, _ = _parse_cpp_quintic_result_with_status(raw)
    return traj if ok else None


def _rot_from_quat_xyzw(quat_xyzw: Optional[np.ndarray]) -> np.ndarray:
    """Convert [x, y, z, w] quaternion to 3x3 body-to-world rotation matrix."""
    if quat_xyzw is None:
        return np.eye(3, dtype=float)
    q = np.asarray(quat_xyzw, dtype=float).reshape(-1)
    if q.size != 4 or not np.all(np.isfinite(q)):
        return np.eye(3, dtype=float)
    n = float(np.linalg.norm(q))
    if not np.isfinite(n) or n <= 1e-12:
        return np.eye(3, dtype=float)
    x, y, z, w = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _check_trajectory_envelope(
    traj: GcopterTrajectory,
    mass: float,
    env_F: Optional[np.ndarray],
    env_g: Optional[np.ndarray],
    rho: float = 1.0,
    dt: float = 0.05,
    quat_xyzw: Optional[np.ndarray] = None,
) -> bool:
    """Check translational wrench feasibility of an auxiliary trajectory in body frame."""
    if env_F is None or env_g is None:
        return True
    F = np.asarray(env_F, dtype=float)
    g = np.asarray(env_g, dtype=float) * float(rho)
    n_steps = max(2, int(np.ceil(traj.duration / max(dt, 1e-3))) + 1)
    ts = np.linspace(0.0, traj.duration, n_steps)
    _, _, acc = traj.sample_many(ts)
    R = _rot_from_quat_xyzw(quat_xyzw)
    f_world = float(mass) * acc
    f_body = f_world @ R
    w6 = np.hstack([f_body, np.zeros_like(f_body)])
    usage = float(np.max(wrench_usage(F, g, w6)))
    return bool(np.isfinite(usage) and usage <= 1.02)


def generate_stop_trajectory(
    p0: np.ndarray,
    v0: np.ndarray,
    a0: np.ndarray,
    *,
    config: Optional[SafetyGatekeeperConfig] = None,
    depth_points: Optional[np.ndarray] = None,
    static_points: Optional[np.ndarray] = None,
    static_esdf: Any = None,
    mass: float = 3.216,
    quat_xyzw: Optional[np.ndarray] = None,
    wrench_envelope: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    physical_wrench_envelope: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    grid: Any = None,
    esdf_storage: Any = None,
    cpp_module: Any = None,
    failure_reason_out: Optional[List[str]] = None,
) -> Tuple[Optional[GcopterTrajectory], bool]:
    """Generate closed-form quintic Hermite safe-stop trajectory ``pi_stop``.

    Prefers ``sobits_intball2_gnc_cpp.generate_stop_trajectory`` when present;
    otherwise uses pure-Python closed-form quintic Hermite with clearance and
    wrench-envelope verification.

    Returns ``(trajectory_or_None, used_cpp_backend)``.
    """
    cfg = SafetyGatekeeperConfig() if config is None else config
    p0_arr = np.asarray(p0, dtype=float).reshape(3)
    v0_arr = np.asarray(v0, dtype=float).reshape(3)
    a0_arr = np.asarray(a0, dtype=float).reshape(3)
    if not (
        np.all(np.isfinite(p0_arr))
        and np.all(np.isfinite(v0_arr))
        and np.all(np.isfinite(a0_arr))
    ):
        return None, False

    depth_arr = _as_points_3d(depth_points)
    static_arr = _as_points_3d(static_points)
    d_stat_now = _min_static_clearance(
        p0_arr[None, :], static_arr, static_esdf, cfg.voxel_half_res_m, robot_radius_m=cfg.robot_radius_m
    )
    eff_static_floor = float(cfg.static_hard_floor_m)
    if (
        np.isfinite(d_stat_now)
        and d_stat_now < float(cfg.static_hard_floor_m)
        and float(np.linalg.norm(v0_arr)) <= float(cfg.static_escape_max_speed_mps) + 1e-9
    ):
        eff_static_floor = min(eff_static_floor, d_stat_now - float(cfg.static_escape_tol_m))

    # Select envelope for pi_stop: physical * rho_stop when available, else nominal.
    if physical_wrench_envelope is not None:
        env_F, env_g = physical_wrench_envelope
        env_rho = float(cfg.rho_stop)
    elif wrench_envelope is not None:
        env_F, env_g = wrench_envelope
        env_rho = 1.0
    else:
        env_F, env_g, env_rho = None, None, 1.0

    # 1. Try Phase 3A C++ binding if available.
    mod = _cpp if cpp_module is None else cpp_module
    cpp_fn = getattr(mod, "generate_stop_trajectory", None) if mod is not None else None
    if callable(cpp_fn):
        q_arr = (
            np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
            if quat_xyzw is None
            else np.asarray(quat_xyzw, dtype=float).reshape(4)
        )
        raw = None
        cpp_invoked = False
        if env_F is not None and env_g is not None:
            try:
                cpp_grid, cpp_esdf = _resolve_cpp_grid_and_esdf(
                    mod, grid, esdf_storage, static_esdf
                )
                cfg_cls = getattr(mod, "BackupTrajectoryConfig", None)
                cpp_cfg = None
                if callable(cfg_cls):
                    cpp_cfg = cfg_cls(
                        t_min_s=float(cfg.stop_min_duration_s),
                        t_max_s=float(cfg.stop_max_duration_s),
                        sample_dt_s=float(cfg.sample_dt_s),
                        static_clearance_m=eff_static_floor + float(cfg.robot_radius_m),
                        human_clearance_m=float(cfg.human_hard_floor_m) + float(cfg.robot_radius_m),
                        voxel_half_res_m=float(cfg.voxel_half_res_m),
                        # Explicit C++ depth clearance and Python static/dynamic post-checks
                        # enforce the GK floors (0.09-0.13 m); grid->inflatedOccupied() uses
                        # 0.25 m depth inflation and would falsely reject valid pi_stop plans.
                        check_inflated_occupancy=False,
                        # C1 trap guard: C++ BackupTrajectoryConfig defaults require_known_free=True,
                        # pass cfg.backup_require_known_free and Pillar 4b-1 gap/fallback explicitly.
                        require_known_free=bool(cfg.backup_require_known_free),
                        unknown_gap_tolerance_cells=int(cfg.unknown_gap_tolerance_cells),
                        allow_unknown_fallback=bool(cfg.backup_allow_unknown_fallback),
                    )
                raw = cpp_fn(
                    p0_arr,
                    v0_arr,
                    a0_arr,
                    q_arr,
                    float(mass),
                    np.asarray(env_F, dtype=float),
                    np.asarray(env_g, dtype=float),
                    float(env_rho),
                    cpp_grid,
                    cpp_esdf,
                    cpp_cfg,
                )
                cpp_invoked = True
            except TypeError:
                raw = None
            except Exception:
                raw = None
        if not cpp_invoked:
            try:
                raw = cpp_fn(
                    p0_arr,
                    v0_arr,
                    a0_arr,
                    float(cfg.max_decel_mps2),
                    float(cfg.stop_min_duration_s),
                    float(cfg.stop_max_duration_s),
                    float(cfg.rho_stop),
                )
                cpp_invoked = True
            except Exception:
                raw = None
        if cpp_invoked and raw is not None:
            ok_cpp, traj_cpp, reason_cpp = _parse_cpp_quintic_result_with_status(raw)
            if not ok_cpp or traj_cpp is None:
                # Never fail-open to Python fallback when C++ explicitly rejected pi_stop.
                if failure_reason_out is not None:
                    failure_reason_out.append(reason_cpp)
                return None, True
            n_s = max(2, int(np.ceil(traj_cpp.duration / cfg.sample_dt_s)) + 1)
            pts, _, _ = traj_cpp.sample_many(np.linspace(0.0, traj_cpp.duration, n_s))
            dyn_ok = (
                _min_clearance_to_points(pts, depth_arr, cfg.voxel_half_res_m, robot_radius_m=cfg.robot_radius_m)
                >= cfg.human_hard_floor_m
            )
            stat_ok = (
                _min_static_clearance(
                    pts, static_arr, static_esdf, cfg.voxel_half_res_m, robot_radius_m=cfg.robot_radius_m
                )
                >= cfg.static_hard_floor_m
            )
            if dyn_ok and stat_ok:
                return traj_cpp, True
            if failure_reason_out is not None:
                failure_reason_out.append("dynamic_clearance_violated" if not dyn_ok else "static_clearance_violated")
            return None, True

    # 2. Pure-Python closed-form quintic Hermite fallback.
    v_norm = float(np.linalg.norm(v0_arr))
    a_max = max(float(cfg.max_decel_mps2), 1e-3)
    # Peak acceleration for symmetric rest-end quintic Hermite with d = 0.5 * v0 * T
    # is ~1.5 * |v0| / T, so T_nom = 1.5 * |v0| / a_max.
    if v_norm <= 1e-4:
        candidate_durations = [max(float(cfg.stop_min_duration_s), 0.5)]
    else:
        t_fast = float(np.clip(1.5 * v_norm / a_max, cfg.stop_min_duration_s, cfg.stop_max_duration_s))
        t_slow = float(
            np.clip(
                1.5 * v_norm / max(cfg.min_decel_mps2, 1e-3),
                t_fast,
                cfg.stop_max_duration_s,
            )
        )
        candidate_durations = sorted(
            {
                t_fast,
                min(cfg.stop_max_duration_s, t_fast * 1.25),
                min(cfg.stop_max_duration_s, 0.5 * (t_fast + t_slow)),
                t_slow,
            }
        )

    # Check if current position itself is already inside hard floor (cannot stop
    # inside obstacle without moving out -> EMERGENCY_BRAKE).
    cur_dyn = _min_clearance_to_points(p0_arr[None, :], depth_arr, cfg.voxel_half_res_m, robot_radius_m=cfg.robot_radius_m)
    cur_stat = d_stat_now
    if cur_dyn < cfg.human_hard_floor_m - 1e-6 or cur_stat < eff_static_floor - 1e-6:
        return None, False

    zeros3 = np.zeros(3, dtype=float)
    # Clamp initial acceleration gently so quintic boundary conditions stay smooth.
    a0_norm = float(np.linalg.norm(a0_arr))
    a0_use = a0_arr * (a_max / a0_norm) if a0_norm > a_max else a0_arr

    for dur in candidate_durations:
        p1 = p0_arr + 0.5 * v0_arr * dur
        coeffs = solve_quintic_hermite_coeffs(p0_arr, v0_arr, a0_use, p1, zeros3, zeros3, dur)
        traj = GcopterTrajectory(coeffs[None, :, :], np.array([dur], dtype=float))

        n_s = max(2, int(np.ceil(dur / cfg.sample_dt_s)) + 1)
        ts = np.linspace(0.0, dur, n_s)
        pts, _, accs = traj.sample_many(ts)

        dyn_clear = _min_clearance_to_points(pts, depth_arr, cfg.voxel_half_res_m, robot_radius_m=cfg.robot_radius_m)
        if dyn_clear < cfg.human_hard_floor_m:
            continue
        stat_clear = _min_static_clearance(pts, static_arr, static_esdf, cfg.voxel_half_res_m, robot_radius_m=cfg.robot_radius_m)
        if stat_clear < eff_static_floor:
            continue
        if env_F is not None and env_g is not None:
            if not _check_trajectory_envelope(
                traj, mass, env_F, env_g, rho=env_rho, dt=cfg.sample_dt_s, quat_xyzw=quat_xyzw
            ):
                continue
        else:
            if float(np.max(np.linalg.norm(accs, axis=1))) > a_max * 1.15:
                continue
        return traj, False

    return None, False


def generate_vision_backup_trajectory(
    p0: np.ndarray,
    v0: np.ndarray,
    a0: np.ndarray,
    p_back: np.ndarray,
    *,
    config: Optional[SafetyGatekeeperConfig] = None,
    depth_points: Optional[np.ndarray] = None,
    static_points: Optional[np.ndarray] = None,
    static_esdf: Any = None,
    current_dyn_dist: float = float("inf"),
    current_static_clearance: float = float("inf"),
    mass: float = 3.216,
    quat_xyzw: Optional[np.ndarray] = None,
    wrench_envelope: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    grid: Any = None,
    max_speed_mps: Optional[float] = None,
) -> Optional[GcopterTrajectory]:
    """Generate a smooth yaw-preserving quintic Hermite backup trajectory ``(p0, v0) -> (p_back, 0)``."""
    cfg = SafetyGatekeeperConfig() if config is None else config
    p0_arr = np.asarray(p0, dtype=float).reshape(3)
    v0_arr = np.asarray(v0, dtype=float).reshape(3)
    a0_arr = np.asarray(a0, dtype=float).reshape(3)
    pb_arr = np.asarray(p_back, dtype=float).reshape(3)
    dist = float(np.linalg.norm(pb_arr - p0_arr))
    if not np.isfinite(dist) or dist < 1e-4:
        return None

    depth_arr = _as_points_3d(depth_points)
    static_arr = _as_points_3d(static_points)
    stat_now = (
        float(current_static_clearance)
        if np.isfinite(current_static_clearance)
        else _min_static_clearance(p0_arr[None, :], static_arr, static_esdf, cfg.voxel_half_res_m, robot_radius_m=cfg.robot_radius_m)
    )
    stat_floor = max(float(cfg.static_hard_floor_m), stat_now - 0.02) if np.isfinite(stat_now) else float(cfg.static_hard_floor_m)
    a_avail = max(float(cfg.vision_backup_accel_mps2), 1e-3)
    v_norm = float(np.linalg.norm(v0_arr))

    t_dist = float(np.sqrt(5.7735 * dist / a_avail))
    t_vel = 1.5 * v_norm / a_avail
    t_spd = 0.0
    if max_speed_mps is not None and float(max_speed_mps) > 1e-4:
        # Peak speed of rest-to-rest quintic Hermite is 1.875 * dist / T
        t_spd = 1.875 * dist / float(max_speed_mps)
    t_nom = float(
        np.clip(
            max(float(cfg.stop_min_duration_s), t_dist, t_vel, t_spd),
            float(cfg.stop_min_duration_s),
            float(cfg.stop_max_duration_s),
        )
    )
    candidate_durations = sorted(
        {
            t_nom,
            min(float(cfg.stop_max_duration_s), t_nom * 1.35),
            min(float(cfg.stop_max_duration_s), t_nom * 1.75),
        }
    )

    zeros3 = np.zeros(3, dtype=float)
    a0_norm = float(np.linalg.norm(a0_arr))
    a0_use = a0_arr * (a_avail / a0_norm) if a0_norm > a_avail else a0_arr
    env_F = env_g = None
    if wrench_envelope is not None:
        env_F, env_g = wrench_envelope

    depth_state_fn = getattr(grid, "depth_state", None) if grid is not None else None
    static_occ_fn = getattr(grid, "static_occupied", None) if grid is not None else None

    for dur in candidate_durations:
        coeffs = solve_quintic_hermite_coeffs(p0_arr, v0_arr, a0_use, pb_arr, zeros3, zeros3, dur)
        traj = GcopterTrajectory(coeffs[None, :, :], np.array([dur], dtype=float))
        n_s = max(2, int(np.ceil(dur / cfg.sample_dt_s)) + 1)
        ts = np.linspace(0.0, dur, n_s)
        pts, vels, accs = traj.sample_many(ts)

        if callable(depth_state_fn):
            # RetreatAlongHistory: reject OCCUPIED (2) depth cells; allow UNKNOWN (1)
            # because traversed points behind the camera lie outside the FOV.
            if any(int(depth_state_fn(pt.tolist())) == 2 for pt in pts):
                continue
        if callable(static_occ_fn):
            if any(bool(static_occ_fn(pt.tolist())) for pt in pts):
                continue
        if max_speed_mps is not None and float(max_speed_mps) > 1e-4:
            if v_norm <= float(max_speed_mps) + 1e-4 and float(np.max(np.linalg.norm(vels, axis=1))) > float(max_speed_mps) + 1e-3:
                continue

        stat_clear = _min_static_clearance(
            pts, static_arr, static_esdf, cfg.voxel_half_res_m, robot_radius_m=cfg.robot_radius_m
        )
        if stat_clear < stat_floor:
            continue
        dyn_clear = _min_clearance_to_points(
            pts, depth_arr, cfg.voxel_half_res_m, robot_radius_m=cfg.robot_radius_m
        )
        if dyn_clear < cfg.human_hard_floor_m:
            continue
        # Check non-degradation at the retreat endpoint rather than every sample:
        # a small forward v0 causes an unavoidable braking excursion before reversing.
        end_dyn_clear = _min_clearance_to_points(
            pb_arr[None, :], depth_arr, cfg.voxel_half_res_m, robot_radius_m=cfg.robot_radius_m
        )
        if np.isfinite(current_dyn_dist) and end_dyn_clear < float(current_dyn_dist) - 1e-3:
            continue
        if float(np.max(np.linalg.norm(accs, axis=1))) > a_avail * 1.25:
            continue
        if env_F is not None and env_g is not None:
            if not _check_trajectory_envelope(
                traj, mass, env_F, env_g, rho=cfg.rho_stop, dt=cfg.sample_dt_s, quat_xyzw=quat_xyzw
            ):
                continue
        return traj
    return None


def generate_backoff_trajectory(
    p0: np.ndarray,
    v0: np.ndarray,
    a0: np.ndarray,
    traversed_candidates: List[Tuple[float, np.ndarray]],
    *,
    config: Optional[SafetyGatekeeperConfig] = None,
    depth_points: Optional[np.ndarray] = None,
    static_points: Optional[np.ndarray] = None,
    static_esdf: Any = None,
    current_dyn_dist: float = float("inf"),
    mass: float = 3.216,
    quat_xyzw: Optional[np.ndarray] = None,
    wrench_envelope: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    grid: Any = None,
    max_speed_mps: Optional[float] = None,
) -> Tuple[Optional[GcopterTrajectory], float]:
    """Generate ``pi_backoff`` strictly along traversed known-free history points.

    Never synthesizes targets in the unvisited ``-x_body`` blind spot; returns
    ``(trajectory_or_None, chosen_distance_m)`` so callers preserve camera heading
    (``preserve_heading=True``) while backing off.
    """
    if not traversed_candidates:
        return None, 0.0
    cfg = SafetyGatekeeperConfig() if config is None else config
    eff_max_speed = (
        float(cfg.retreat_max_speed_mps) if max_speed_mps is None else float(max_speed_mps)
    )
    for dist, p_back in traversed_candidates:
        traj = generate_vision_backup_trajectory(
            p0,
            v0,
            a0,
            p_back,
            config=cfg,
            depth_points=depth_points,
            static_points=static_points,
            static_esdf=static_esdf,
            current_dyn_dist=current_dyn_dist,
            mass=mass,
            quat_xyzw=quat_xyzw,
            wrench_envelope=wrench_envelope,
            grid=grid,
            max_speed_mps=eff_max_speed,
        )
        if traj is not None:
            return traj, float(dist)
    return None, 0.0



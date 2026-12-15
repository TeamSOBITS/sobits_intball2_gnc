#!/usr/bin/env python3
"""Pure-Python (rclpy-free) DIAL-MPC local planner backed by C++17 bindings.

Wraps ``sobits_intball2_gnc_cpp.solve_dial_mpc`` for ``direct_dial_mpc``
(multi-stage diffusion-annealed sampling MPC).
"""
from dataclasses import dataclass
import math
import time
from typing import List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from sobits_intball2_gnc.guidance.trajectory_tracking.direct_force_tracker import (
    DEFAULT_DIST_ENVELOPE_CAP,
    DirectForcePlan,
    _body_angular_rate,
    estimate_attitude_pd_torque,
)
from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlanError
from sobits_intball2_gnc.guidance.utils.attitude_reference import compute_q_des

DEFAULT_A_MAX_AXIS = (0.056, 0.031, 0.038)
DEFAULT_A_MAX_SCALAR = 0.031


@dataclass(frozen=True)
class DialMpcConfig:
    """Configuration for :class:`DialMpcLocalPlanner`."""

    mode_name: str = "direct_dial_mpc"
    v_max: float = 0.15
    horizon: int = 25
    h_node: int = 6
    mpc_dt: float = 0.30
    n_sample: int = 256
    n_diffuse: int = 3
    n_diffuse_init: int = 4
    beta1: float = 0.5
    beta2: float = 0.9
    sigma_scale: float = 0.65
    temp_sample: float = 0.05
    envelope_safety: float = 0.58
    input_envelope_safety: float = 0.70
    dist_envelope_cap: float = DEFAULT_DIST_ENVELOPE_CAP
    min_residual_ratio: float = 0.25
    max_obs_points: int = 128
    max_post_check_points: Optional[int] = None
    obs_corridor_radius_m: float = 1.5
    obs_voxel_m: float = 0.10
    v_ref_scale_mps: float = 0.24
    v_ref_cruise_margin: float = 0.97
    w_pos: float = 12.0
    w_vel: float = 6.0
    w_term_pos: float = 30.0
    w_term_vel: float = 15.0
    w_vmax: float = 250.0
    w_acc: float = 4.0
    w_da: float = 25.0
    esdf_safe_dist: float = 0.34
    esdf_hard_dist: float = 0.21
    obs_safe_dist: float = 0.38
    obs_hard_dist: float = 0.22
    w_obs_soft: float = 400.0
    w_obs_hard: float = 5000.0
    brake_decel_ratio: float = 0.55
    stagnation_window_s: float = 3.0
    stagnation_min_progress_m: float = 0.05
    stagnation_progress_window_s: float = 8.0
    stagnation_min_goal_progress_m: float = 0.15
    stagnation_sigma_boost: float = 2.2
    stagnation_sigma_max: float = 1.2
    collided_reset_threshold: int = 3
    collided_sigma_boost: float = 2.0
    collided_sigma_max: float = 1.2
    seed: int = 42

    @classmethod
    def dial_mpc_preset(cls, **overrides) -> "DialMpcConfig":
        """Multi-stage diffusion-annealed DIAL-MPC preset."""
        defaults = dict(
            mode_name="direct_dial_mpc",
            n_sample=256,
            n_diffuse=3,
            n_diffuse_init=4,
            beta1=0.5,
            beta2=0.9,
        )
        defaults.update(overrides)
        return cls(**defaults)


def _row_normalize_envelope(H_world: np.ndarray, h_env: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(H_world, axis=1)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return (
        np.ascontiguousarray(H_world / safe[:, None], dtype=float),
        np.ascontiguousarray(h_env / safe, dtype=float),
    )


def _select_corridor_points(
    pts_all: np.ndarray,
    pos: np.ndarray,
    ref_path: np.ndarray,
    max_points: int,
    corridor_radius_m: float,
    voxel_m: float,
) -> np.ndarray:
    """Select up to ``max_points`` closest voxelized obstacle points near the curved ``ref_path`` polyline."""
    if len(pts_all) == 0 or max_points <= 0:
        return np.zeros((0, 3), dtype=float)

    pos_arr = np.asarray(pos, dtype=float).reshape(3)
    ref_arr = np.asarray(ref_path, dtype=float)
    if ref_arr.ndim == 1:
        poly = np.vstack([pos_arr[None, :], ref_arr.reshape(1, 3)])
    else:
        ref_2d = ref_arr.reshape(-1, 3)
        poly = pos_arr[None, :] if len(ref_2d) == 0 else np.vstack([pos_arr[None, :], ref_2d])

    r = float(corridor_radius_m)
    lo = np.min(poly, axis=0) - r
    hi = np.max(poly, axis=0) + r
    mask = (
        (pts_all[:, 0] >= lo[0]) & (pts_all[:, 0] <= hi[0])
        & (pts_all[:, 1] >= lo[1]) & (pts_all[:, 1] <= hi[1])
        & (pts_all[:, 2] >= lo[2]) & (pts_all[:, 2] <= hi[2])
    )
    pts = pts_all[mask]
    if len(pts) == 0:
        return np.zeros((0, 3), dtype=float)

    if voxel_m > 0.0 and len(pts) > max_points:
        ijk = np.floor(pts / voxel_m).astype(np.int64)
        keys = ((ijk[:, 0] + 524288) << 40) | ((ijk[:, 1] + 524288) << 20) | (ijk[:, 2] + 524288)
        _, uniq_idx = np.unique(keys, return_index=True)
        pts = (ijk[uniq_idx] + 0.5) * voxel_m

    # Score points by exact min distance to the curved reference polyline (plus proximity to pos).
    if len(poly) >= 2:
        seg_a = poly[:-1]
        seg_ab = poly[1:] - seg_a
        seg_len2 = np.sum(seg_ab * seg_ab, axis=1)
        valid_seg = seg_len2 > 1e-12
    else:
        valid_seg = np.zeros(0, dtype=bool)

    if np.any(valid_seg):
        min_d2 = np.full(len(pts), np.inf, dtype=float)
        for a_pt, ab, ab_l2 in zip(seg_a[valid_seg], seg_ab[valid_seg], seg_len2[valid_seg]):
            t_proj = np.clip(((pts - a_pt[None, :]) @ ab) / ab_l2, 0.0, 1.0)
            diff = pts - (a_pt[None, :] + t_proj[:, None] * ab[None, :])
            d2 = np.einsum("ij,ij->i", diff, diff)
            np.minimum(min_d2, d2, out=min_d2)
        d_poly = np.sqrt(min_d2)
        in_corridor = d_poly <= r
        pts = pts[in_corridor]
        if len(pts) == 0:
            return np.zeros((0, 3), dtype=float)
        d_pos = np.linalg.norm(pts - pos_arr[None, :], axis=1)
        score = d_poly[in_corridor] + 0.35 * d_pos
    else:
        d_pos = np.linalg.norm(pts - pos_arr[None, :], axis=1)
        in_corridor = d_pos <= r
        pts = pts[in_corridor]
        if len(pts) == 0:
            return np.zeros((0, 3), dtype=float)
        score = d_pos[in_corridor]

    if len(pts) > max_points:
        keep = np.argpartition(score, max_points)[:max_points]
        keep = keep[np.argsort(score[keep])]
        pts = pts[keep]
    return np.ascontiguousarray(pts, dtype=float)


def _rollout_double_integrator(
    p0: np.ndarray, v0: np.ndarray, a_seq: np.ndarray, dt: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Re-rollout discrete double-integrator positions/velocities matching C++ ``rolloutKnots``."""
    H = len(a_seq)
    p_seq = np.empty((H + 1, 3), dtype=float)
    v_seq = np.empty((H + 1, 3), dtype=float)
    p_seq[0] = p0
    v_seq[0] = v0
    half_dt2 = 0.5 * dt * dt
    p = p0.copy()
    v = v0.copy()
    for k in range(H):
        a_k = a_seq[k]
        p = p + v * dt + a_k * half_dt2
        v = v + a_k * dt
        p_seq[k + 1] = p
        v_seq[k + 1] = v
    return p_seq, v_seq


def _trajectory_check_points(p_seq: np.ndarray) -> np.ndarray:
    """Return ``p_seq[1:]`` plus segment midpoints when step length > 0.05 m (matching C++)."""
    if len(p_seq) <= 1:
        return np.zeros((0, 3), dtype=float)
    p_next = p_seq[1:]
    dp = p_next - p_seq[:-1]
    long_seg = np.einsum("ij,ij->i", dp, dp) > (0.05 * 0.05)
    if np.any(long_seg):
        mids = 0.5 * (p_seq[:-1][long_seg] + p_next[long_seg])
        return np.vstack([p_next, mids])
    return p_next


def _min_distance_to_cloud(
    query_pts: np.ndarray,
    cloud_pts: np.ndarray,
    search_pad: Optional[float] = None,
    max_points: Optional[int] = None,
) -> float:
    """Minimum Euclidean distance from ``query_pts`` to ``cloud_pts`` (AABB + KD-tree)."""
    if len(query_pts) == 0 or len(cloud_pts) == 0:
        return float("inf")
    pts = cloud_pts
    if search_pad is not None and np.isfinite(search_pad):
        lo = np.min(query_pts, axis=0) - search_pad
        hi = np.max(query_pts, axis=0) + search_pad
        mask = (
            (pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0])
            & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1])
            & (pts[:, 2] >= lo[2]) & (pts[:, 2] <= hi[2])
        )
        pts = pts[mask]
        if len(pts) == 0:
            return float("inf")
    if max_points is not None and max_points > 0 and len(pts) > int(max_points):
        # Prioritize points closest to query_pts so the nearest collision point is never dropped.
        d_to_traj, _ = cKDTree(query_pts).query(pts, k=1)
        keep = np.argpartition(d_to_traj, int(max_points))[: int(max_points)]
        pts = pts[keep]
    if len(pts) > 256:
        dists, _ = cKDTree(pts).query(query_pts, k=1)
        return float(np.min(dists))
    diff = query_pts[:, None, :] - pts[None, :, :]
    d2 = np.einsum("ijk,ijk->ij", diff, diff)
    return float(math.sqrt(float(np.min(d2))))


def _filter_dynamic_depth_points(
    depth_pts: np.ndarray,
    static_pts: np.ndarray,
    esdf_obj,
    static_tol_m: float = 0.10,
) -> np.ndarray:
    """Return depth points that are not part of the static map (H-2)."""
    if len(depth_pts) == 0:
        return depth_pts
    if esdf_obj is not None:
        try:
            inside = np.asarray(esdf_obj.inside_grid(depth_pts), dtype=bool)
        except Exception:
            inside = np.zeros(len(depth_pts), dtype=bool)
        keep = np.ones(len(depth_pts), dtype=bool)
        if np.any(inside):
            vals = _query_esdf_trilinear_batch(esdf_obj, depth_pts[inside])
            keep[inside] = vals > float(static_tol_m)
        if np.any(~inside) and len(static_pts) > 0:
            dists, _ = cKDTree(static_pts).query(depth_pts[~inside], k=1, distance_upper_bound=float(static_tol_m))
            oob_keep = (~np.isfinite(dists)) | (dists > float(static_tol_m))
            keep[~inside] = oob_keep
        return depth_pts[keep]
    if len(static_pts) > 0:
        dists, _ = cKDTree(static_pts).query(depth_pts, k=1, distance_upper_bound=float(static_tol_m))
        keep = (~np.isfinite(dists)) | (dists > float(static_tol_m))
        return depth_pts[keep]
    return depth_pts


def _query_esdf_trilinear_batch(esdf_obj, query_pts: np.ndarray) -> np.ndarray:
    """Vectorized trilinear ESDF lookup with boundary clamping matching C++ ``queryEsdfTrilinear``."""
    if len(query_pts) == 0:
        return np.zeros(0, dtype=float)
    values = esdf_obj.values
    origin = esdf_obj.origin
    inv_res = 1.0 / float(esdf_obj.resolution)
    nx, ny, nz = values.shape
    u = (query_pts - origin[None, :]) * inv_res
    if not np.all(np.isfinite(u)):
        raise ValueError("ESDF query coordinates must be finite")
    ux = np.clip(u[:, 0], 0.0, float(nx - 1))
    uy = np.clip(u[:, 1], 0.0, float(ny - 1))
    uz = np.clip(u[:, 2], 0.0, float(nz - 1))
    x0 = np.floor(ux).astype(np.int64)
    y0 = np.floor(uy).astype(np.int64)
    z0 = np.floor(uz).astype(np.int64)
    x1 = np.minimum(x0 + 1, nx - 1)
    y1 = np.minimum(y0 + 1, ny - 1)
    z1 = np.minimum(z0 + 1, nz - 1)
    fx = ux - x0
    fy = uy - y0
    fz = uz - z0
    omx = 1.0 - fx
    omy = 1.0 - fy
    omz = 1.0 - fz
    return (
        values[x0, y0, z0] * omx * omy * omz
        + values[x1, y0, z0] * fx * omy * omz
        + values[x0, y1, z0] * omx * fy * omz
        + values[x1, y1, z0] * fx * fy * omz
        + values[x0, y0, z1] * omx * omy * fz
        + values[x1, y0, z1] * fx * omy * fz
        + values[x0, y1, z1] * omx * fy * fz
        + values[x1, y1, z1] * fx * fy * fz
    )


class DialMpcLocalPlanner:
    """Pure-Python DIAL-MPC local planner calling ``sobits_intball2_gnc_cpp.solve_dial_mpc``."""

    def __init__(
        self,
        route_points,
        goal,
        wrench_envelope: Optional[Tuple[np.ndarray, np.ndarray]],
        mass: float,
        config: Optional[DialMpcConfig] = None,
        static_esdf=None,
        a_max_axis=DEFAULT_A_MAX_AXIS,
    ) -> None:
        import sobits_intball2_gnc_cpp

        self._cpp = sobits_intball2_gnc_cpp
        self._cfg = config if config is not None else DialMpcConfig.dial_mpc_preset()
        if self._cfg.v_max <= 0.0 or not np.isfinite(self._cfg.v_max):
            raise ValueError("v_max must be finite and positive")
        if (
            self._cfg.envelope_safety <= 0.0
            or not np.isfinite(self._cfg.envelope_safety)
            or self._cfg.input_envelope_safety <= 0.0
            or not np.isfinite(self._cfg.input_envelope_safety)
            or self._cfg.dist_envelope_cap <= 0.0
            or not np.isfinite(self._cfg.dist_envelope_cap)
        ):
            raise ValueError(
                "envelope_safety, input_envelope_safety, and dist_envelope_cap must be finite and positive"
            )
        if (
            self._cfg.min_residual_ratio < 0.0
            or self._cfg.min_residual_ratio > 1.0
            or not np.isfinite(self._cfg.min_residual_ratio)
        ):
            raise ValueError("min_residual_ratio must be in [0.0, 1.0]")
        if mass <= 0.0 or not np.isfinite(mass):
            raise ValueError("mass must be finite and positive")

        self._mass = float(mass)
        self._goal = np.asarray(goal, dtype=float).reshape(3)
        self._a_max_axis = np.asarray(a_max_axis, dtype=float).reshape(3)
        self._a_max_scalar = float(np.min(self._a_max_axis))

        # Route polyline & cumulative arclength
        r_pts = (
            np.zeros((0, 3), dtype=float)
            if route_points is None
            else np.asarray(route_points, dtype=float).reshape(-1, 3)
        )
        if len(r_pts) >= 2:
            seg_d = np.linalg.norm(np.diff(r_pts, axis=0), axis=1)
            self._route_pts: Optional[np.ndarray] = r_pts
            self._route_s: Optional[np.ndarray] = np.concatenate([[0.0], np.cumsum(seg_d)])
        else:
            self._route_pts = None
            self._route_s = None

        # Planning wrench envelope: production wrench_envelope is pre-scaled by
        # input_envelope_safety (0.70); homothetic scaling by
        # envelope_safety / input_envelope_safety yields exact envelope_safety
        # without double-scaling. Fallback box is unscaled, so scale once.
        if wrench_envelope is not None:
            H_env, h_env = wrench_envelope
            H_arr = np.asarray(H_env, dtype=float)
            h_true = np.asarray(h_env, dtype=float) / float(self._cfg.input_envelope_safety)
            self._H_body_force = np.ascontiguousarray(H_arr[:, :3], dtype=float)
            self._H_body_torque = (
                np.ascontiguousarray(H_arr[:, 3:6], dtype=float)
                if H_arr.ndim == 2 and H_arr.shape[1] >= 6
                else None
            )
            self._h_true = np.ascontiguousarray(h_true, dtype=float)
            self._h_body = np.ascontiguousarray(
                h_true * float(self._cfg.envelope_safety), dtype=float
            )
            self._h_cap = np.ascontiguousarray(
                h_true * float(self._cfg.dist_envelope_cap), dtype=float
            )
        else:
            H_def = np.vstack([np.eye(3, dtype=float), -np.eye(3, dtype=float)])
            f_def = self._mass * self._a_max_axis
            h_def = np.concatenate([f_def, f_def]).astype(float)
            self._H_body_force = np.ascontiguousarray(H_def, dtype=float)
            self._H_body_torque = None
            self._h_true = np.ascontiguousarray(h_def, dtype=float)
            self._h_body = np.ascontiguousarray(
                h_def * float(self._cfg.envelope_safety), dtype=float
            )
            self._h_cap = np.ascontiguousarray(
                h_def * float(self._cfg.dist_envelope_cap), dtype=float
            )

        # Continuous speed scaling across v_max regimes
        v_scale = max(0.15, min(1.0, self._cfg.v_max / float(self._cfg.v_ref_scale_mps)))
        self._v_scale = float(v_scale)
        self._mpc_dt = float(self._cfg.mpc_dt) * min(2.5, max(1.0, 0.15 / max(self._cfg.v_max, 1e-6)))
        self._sigma_scale_eff = float(self._cfg.sigma_scale) * (v_scale ** 0.65)
        self._w_vel_eff = float(self._cfg.w_vel) / v_scale
        self._w_term_vel_eff = float(self._cfg.w_term_vel) / v_scale
        self._w_vmax_eff = float(self._cfg.w_vmax) / (v_scale * v_scale)
        self._w_acc_eff = float(self._cfg.w_acc) / v_scale
        self._w_da_eff = float(self._cfg.w_da) / v_scale

        # Optional static ESDF
        self._static_esdf = static_esdf

        # Warm-start & stagnation state
        self._last_u_knots: Optional[np.ndarray] = None
        self._last_p_seq: Optional[np.ndarray] = None
        self._last_mpc_dt: float = self._mpc_dt
        self._solve_idx: int = 0
        self._pos_history: List[Tuple[float, np.ndarray]] = []
        self.n_stagnation_boosts: int = 0
        self._consecutive_collided: int = 0
        self.n_collided_resets: int = 0
        self._last_quat: Optional[np.ndarray] = None
        self._last_solve_t: Optional[float] = None
        self._last_q_des: Optional[np.ndarray] = None

    @property
    def predicted_positions(self) -> Optional[np.ndarray]:
        """Latest predicted horizon positions ``(N, 3)`` or ``None``."""
        return None if self._last_p_seq is None else self._last_p_seq.copy()

    @property
    def config(self) -> DialMpcConfig:
        return self._cfg

    def _resolve_esdf(
        self,
        obs_snapshot,
        pos: np.ndarray,
        p_ref: Optional[np.ndarray] = None,
    ):
        esdf = self._static_esdf
        if esdf is None and obs_snapshot is not None:
            esdf = getattr(obs_snapshot, "static_esdf", None)
        if esdf is None:
            return None, None, 0.05
        try:
            inside = bool(esdf.inside_grid(pos)) and bool(esdf.inside_grid(self._goal))
            if inside and p_ref is not None and len(p_ref) > 0:
                inside = bool(np.all(esdf.inside_grid(p_ref)))
        except Exception:
            inside = False
        if not inside:
            return None, None, 0.05
        return esdf.values, esdf.origin, float(esdf.resolution)

    def _world_envelope(
        self,
        quat: np.ndarray,
        *,
        outer: bool = False,
        tau_est_body: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if len(self._h_body) == 0:
            return None, None
        R = Rotation.from_quat(quat).as_matrix()
        h_e = self._h_cap.copy() if outer else self._h_body.copy()
        if tau_est_body is not None and self._H_body_torque is not None:
            tau = np.asarray(tau_est_body, dtype=float).reshape(3)
            if np.all(np.isfinite(tau)):
                h_tau = self._H_body_torque @ tau
                h_res_cap = np.maximum(0.0, self._h_cap - h_tau)
                min_ratio = float(self._cfg.min_residual_ratio)
                if min_ratio > 0.0:
                    h_res_cap = np.maximum(min_ratio * self._h_cap, h_res_cap)
                if outer:
                    h_e = h_res_cap
                else:
                    h_e = np.minimum(np.maximum(0.0, h_e - 0.5 * h_tau), h_res_cap)
                    if min_ratio > 0.0:
                        h_e = np.maximum(min_ratio * self._h_body, h_e)
        return _row_normalize_envelope(self._H_body_force @ R.T, h_e)

    def _estimate_tau_body(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        quat: np.ndarray,
        v_ref_hint: np.ndarray,
        t_now: float,
        initial: bool,
    ) -> Optional[np.ndarray]:
        if self._H_body_torque is None:
            return None
        q_norm = float(np.linalg.norm(quat))
        if not np.isfinite(q_norm) or q_norm < 1e-12:
            return None
        q = quat / q_norm
        dt_q = 0.0
        if not initial and self._last_quat is not None and self._last_solve_t is not None:
            dt_q = max(0.0, float(t_now) - self._last_solve_t)
        omega_est = (
            _body_angular_rate(self._last_quat, q, dt_q, max_rate=2.0)
            if (dt_q > 1e-6 and self._last_quat is not None)
            else np.zeros(3, dtype=float)
        )
        if initial or self._last_q_des is None:
            q_des = q.copy()
        else:
            if float(np.linalg.norm(v_ref_hint)) >= 0.02 and dt_q > 1e-6:
                q_des = np.asarray(
                    compute_q_des(
                        v_ref_hint,
                        self._last_q_des,
                        0.02,
                        dt=dt_q,
                        max_angular_rate=math.radians(90.0),
                    ),
                    dtype=float,
                )
            else:
                q_des = self._last_q_des.copy()
        self._last_q_des = q_des.copy()
        self._last_quat = q.copy()
        self._last_solve_t = float(t_now)
        return estimate_attitude_pd_torque(q, omega_est, q_des)

    def _shift_knots(self, shift_s: float) -> np.ndarray:
        M = int(self._cfg.h_node) + 1
        if self._last_u_knots is None or self._last_u_knots.shape != (M, 3):
            return np.zeros((M, 3), dtype=float)
        dt_prev = self._last_mpc_dt
        total_t = max(float(self._cfg.horizon - 1) * dt_prev, dt_prev)
        t_knots = np.linspace(0.0, total_t, M)
        t_query = t_knots + max(0.0, float(shift_s))
        shifted = np.zeros((M, 3), dtype=float)
        for j in range(3):
            shifted[:, j] = np.interp(t_query, t_knots, self._last_u_knots[:, j], right=0.0)
        return np.clip(shifted, -1.0, 1.0)

    def _route_point_at(self, s_vals: np.ndarray) -> np.ndarray:
        out = np.empty((len(s_vals), 3), dtype=float)
        for j in range(3):
            out[:, j] = np.interp(s_vals, self._route_s, self._route_pts[:, j])
        return out

    def _project_route_s(self, pos: np.ndarray) -> float:
        seg_start = self._route_pts[:-1]
        seg_vec = self._route_pts[1:] - seg_start
        seg_len2 = np.sum(seg_vec * seg_vec, axis=1)
        safe_len2 = np.where(seg_len2 > 1e-12, seg_len2, 1.0)
        t_proj = np.clip(
            np.sum((pos[None, :] - seg_start) * seg_vec, axis=1) / safe_len2, 0.0, 1.0
        )
        proj = seg_start + t_proj[:, None] * seg_vec
        best_i = int(np.argmin(np.sum((proj - pos[None, :]) ** 2, axis=1)))
        return float(self._route_s[best_i] + t_proj[best_i] * math.sqrt(float(seg_len2[best_i])))

    def _build_reference(
        self,
        pos: np.ndarray,
        dt_step: float,
        v_cruise_override: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        H = int(self._cfg.horizon)
        p_ref = np.zeros((H + 1, 3), dtype=float)
        v_ref = np.zeros((H + 1, 3), dtype=float)
        s_seq = np.zeros(H + 1, dtype=float)

        v_cruise = float(self._cfg.v_ref_cruise_margin) * self._cfg.v_max
        if v_cruise_override is not None:
            v_cruise = min(v_cruise, float(v_cruise_override))
        a_brake = max(
            1e-4,
            float(self._cfg.brake_decel_ratio)
            * float(self._cfg.envelope_safety)
            * self._a_max_scalar,
        )

        if (
            self._route_pts is None
            or self._route_s is None
            or len(self._route_s) < 2
            or self._route_s[-1] < 1e-6
        ):
            diff = self._goal - pos
            dist = float(np.linalg.norm(diff))
            direction = diff / dist if dist > 1e-6 else np.zeros(3)
            s = 0.0
            for k in range(H + 1):
                s_seq[k] = s
                s_rem = max(0.0, dist - s)
                v_mag = min(v_cruise, math.sqrt(2.0 * a_brake * s_rem))
                p_ref[k] = pos + direction * min(s, dist)
                v_ref[k] = direction * v_mag if s_rem > 1e-3 else np.zeros(3)
                s = min(dist, s + v_mag * dt_step)
            return p_ref, v_ref, s_seq

        L = float(self._route_s[-1])
        s = self._project_route_s(pos)

        v_mags = np.zeros(H + 1, dtype=float)
        for k in range(H + 1):
            s_seq[k] = s
            s_rem = max(0.0, L - s)
            v_mag = min(v_cruise, math.sqrt(2.0 * a_brake * s_rem))
            v_mags[k] = v_mag if s_rem > 1e-3 else 0.0
            s = min(L, s + v_mag * dt_step)

        p_ref = self._route_point_at(s_seq)
        p_ahead = self._route_point_at(np.minimum(L, s_seq + 0.10))
        tang = p_ahead - p_ref
        tn = np.linalg.norm(tang, axis=1)
        small = (tn < 1e-9) & (v_mags > 1e-6)
        if np.any(small):
            tang[small] = self._goal[None, :] - p_ref[small]
            tn[small] = np.linalg.norm(tang[small], axis=1)
        valid_v = (tn > 1e-9) & (v_mags > 1e-6)
        v_ref[valid_v] = (tang[valid_v] / tn[valid_v, None]) * v_mags[valid_v, None]
        return p_ref, v_ref, s_seq

    def _adjust_reference_for_obstacles(
        self,
        p_ref: np.ndarray,
        v_ref: np.ndarray,
        s_seq: np.ndarray,
        obs_pts: np.ndarray,
        esdf_obj,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if len(obs_pts) == 0:
            return p_ref, v_ref
        obs_safe = float(self._cfg.obs_safe_dist)
        diffs = p_ref[:, None, :] - obs_pts[None, :, :]
        min_d = np.min(np.linalg.norm(diffs, axis=2), axis=1)
        H = len(p_ref) - 1
        late_start = max(1, H // 2)
        blocked_late = [int(k) for k in range(late_start, H + 1) if min_d[k] < obs_safe]
        if not blocked_late:
            return p_ref, v_ref

        p_adj = p_ref.copy()
        v_adj = v_ref.copy()

        if self._route_s is not None and len(self._route_s) >= 2:
            L = float(self._route_s[-1])
            s_start = float(s_seq[blocked_late[0]])
            s_probe = np.arange(s_start + 0.10, min(L, s_start + 2.00) + 1e-6, 0.10)
            if len(s_probe) > 0:
                pts_probe = self._route_point_at(s_probe)
                d_probe = np.min(
                    np.linalg.norm(pts_probe[:, None, :] - obs_pts[None, :, :], axis=2),
                    axis=1,
                )
                clear_idx = np.where(d_probe >= obs_safe)[0]
                if len(clear_idx) > 0:
                    p_exit = pts_probe[int(clear_idx[0])]
                    for k in blocked_late:
                        delta = p_exit - p_ref[k]
                        dn = float(np.linalg.norm(delta))
                        if dn > 1e-6:
                            step_cap = 0.50 * (
                                float(k - late_start + 1) / float(H - late_start + 1)
                            )
                            p_adj[k] = p_ref[k] + delta * min(1.0, step_cap / dn)
                    return p_adj, v_adj

        esdf_min_ok = float(self._cfg.esdf_safe_dist)
        for k in blocked_late:
            near_idx = int(np.argmin(np.linalg.norm(obs_pts - p_ref[k][None, :], axis=1)))
            away = p_ref[k] - obs_pts[near_idx]
            an = float(np.linalg.norm(away))
            if an < 1e-6:
                continue
            push = min(0.30, (obs_safe - float(min_d[k])) + 0.05)
            cand = p_ref[k] + (away / an) * push
            esdf_ok = True if esdf_obj is None else (esdf_obj.query_nearest(cand) >= esdf_min_ok)
            if esdf_ok:
                d_cand = float(np.min(np.linalg.norm(obs_pts - cand[None, :], axis=1)))
                if d_cand > float(min_d[k]):
                    p_adj[k] = cand
        return p_adj, v_adj

    def _check_stagnation(
        self,
        t_now: float,
        pos: np.ndarray,
        *,
        suppress_long_window: bool = False,
    ) -> bool:
        self._pos_history.append((float(t_now), pos.copy()))
        max_win = max(
            float(self._cfg.stagnation_window_s),
            float(self._cfg.stagnation_progress_window_s),
        )
        cutoff = float(t_now) - (max_win + 0.5)
        while len(self._pos_history) > 2 and self._pos_history[0][0] < cutoff:
            self._pos_history.pop(0)
        dist_goal_now = float(np.linalg.norm(self._goal - pos))
        if dist_goal_now <= 0.10:
            return False
        ref_pos = None
        for t_h, p_h in reversed(self._pos_history):
            if float(t_now) - t_h >= float(self._cfg.stagnation_window_s) - 1e-6:
                ref_pos = p_h
                break
        if ref_pos is not None:
            if float(np.linalg.norm(pos - ref_pos)) < float(self._cfg.stagnation_min_progress_m):
                return True
        prog_win = float(self._cfg.stagnation_progress_window_s)
        if prog_win > 0.0 and not suppress_long_window:
            prog_ref_pos = None
            for t_h, p_h in reversed(self._pos_history):
                if float(t_now) - t_h >= prog_win - 1e-6:
                    prog_ref_pos = p_h
                    break
            if prog_ref_pos is not None:
                goal_progress = float(np.linalg.norm(self._goal - prog_ref_pos)) - dist_goal_now
                if (
                    self._route_pts is not None
                    and self._route_s is not None
                    and len(self._route_s) >= 2
                    and self._route_s[-1] >= 1e-6
                ):
                    route_progress = self._project_route_s(pos) - self._project_route_s(
                        prog_ref_pos
                    )
                    net_progress = max(goal_progress, route_progress)
                else:
                    net_progress = goal_progress
                min_goal_prog = min(
                    float(self._cfg.stagnation_min_goal_progress_m),
                    0.30 * max(float(self._cfg.v_max), 0.0) * prog_win,
                )
                if net_progress < min_goal_prog:
                    return True
        return False

    def _check_horizon_clearance(self, p_seq: np.ndarray, obs_snapshot) -> None:
        """Raise LocalPlanError if ``p_seq`` violates hard clearance against ``obs_snapshot``."""
        if obs_snapshot is None:
            return
        p_arr = np.asarray(p_seq, dtype=float).reshape(-1, 3)
        if len(p_arr) == 0:
            return
        check_pts = _trajectory_check_points(p_arr) if len(p_arr) > 1 else p_arr
        obs_hard = float(self._cfg.obs_hard_dist)
        esdf_hard = float(self._cfg.esdf_hard_dist)
        search_pad = max(float(self._cfg.obs_safe_dist), obs_hard) + 1e-6

        depth_pts = np.zeros((0, 3), dtype=float)
        static_pts = np.zeros((0, 3), dtype=float)
        raw_depth = getattr(obs_snapshot, "depth_points", None)
        if raw_depth is None and hasattr(obs_snapshot, "depth_occupied_cells"):
            raw_depth = obs_snapshot.depth_occupied_cells()
        if raw_depth is not None and len(raw_depth) > 0:
            depth_pts = np.asarray(raw_depth, dtype=float).reshape(-1, 3)
        raw_static = getattr(obs_snapshot, "static_points", None)
        if raw_static is not None and len(raw_static) > 0:
            static_pts = np.asarray(raw_static, dtype=float).reshape(-1, 3)

        esdf_obj = (
            self._static_esdf
            if self._static_esdf is not None
            else getattr(obs_snapshot, "static_esdf", None)
        )
        if esdf_obj is not None:
            try:
                inside_mask = np.asarray(esdf_obj.inside_grid(check_pts), dtype=bool)
            except Exception:
                inside_mask = np.zeros(len(check_pts), dtype=bool)
            if np.any(inside_mask):
                d_esdf = float(
                    np.min(_query_esdf_trilinear_batch(esdf_obj, check_pts[inside_mask]))
                )
                if d_esdf < esdf_hard:
                    raise LocalPlanError(
                        "static_esdf clearance %.3f m below %.3f m" % (d_esdf, esdf_hard)
                    )
            if not np.all(inside_mask) and len(static_pts) > 0:
                d_oob_static = _min_distance_to_cloud(
                    check_pts[~inside_mask],
                    static_pts,
                    search_pad,
                    max_points=self._cfg.max_post_check_points,
                )
                if d_oob_static < obs_hard:
                    raise LocalPlanError(
                        "static_points clearance %.3f m below %.3f m" % (d_oob_static, obs_hard)
                    )
        elif len(static_pts) > 0:
            d_static = _min_distance_to_cloud(
                check_pts,
                static_pts,
                search_pad,
                max_points=self._cfg.max_post_check_points,
            )
            if d_static < obs_hard:
                raise LocalPlanError(
                    "static_points clearance %.3f m below %.3f m" % (d_static, obs_hard)
                )

        if len(depth_pts) > 0:
            d_depth = _min_distance_to_cloud(
                check_pts,
                depth_pts,
                search_pad,
                max_points=self._cfg.max_post_check_points,
            )
            if d_depth < obs_hard:
                raise LocalPlanError(
                    "depth_points clearance %.3f m below %.3f m" % (d_depth, obs_hard)
                )

    def solve(
        self,
        pos,
        vel,
        quat,
        a_prev,
        obs_snapshot=None,
        *,
        shift_s: float = 0.10,
        t_now: float = 0.0,
        initial: bool = False,
        tau_est_body: Optional[np.ndarray] = None,
    ) -> DirectForcePlan:
        """Solve one DIAL-MPC step and return a :class:`DirectForcePlan`.

        When ``info["a0_projected"]`` is ``True``, ``p_seq``, ``v_seq``,
        ``collided``, ``min_esdf``, and ``min_obs_dist`` are recomputed from
        the projected ``a_seq``, whereas ``info["cost"]`` and the warm-start
        ``u_knots`` (``_last_u_knots``) retain the pre-projection solver values.
        """
        t_solve_start = time.perf_counter()
        pos_arr = np.asarray(pos, dtype=float).reshape(3)
        vel_arr = np.asarray(vel, dtype=float).reshape(3)
        quat_arr = np.asarray(quat, dtype=float).reshape(4)
        a_prev_arr = np.asarray(a_prev, dtype=float).reshape(3)

        dist_goal = float(np.linalg.norm(self._goal - pos_arr))
        base_dt = float(self._cfg.mpc_dt)
        if self._mpc_dt > base_dt + 1e-6 and dist_goal < 1.20:
            blend = max(0.0, min(1.0, (dist_goal - 0.40) / 0.80))
            dt_solve = base_dt + blend * (self._mpc_dt - base_dt)
        else:
            dt_solve = self._mpc_dt

        p_ref, v_ref, s_seq = self._build_reference(pos_arr, dt_step=dt_solve)

        depth_pts = np.zeros((0, 3), dtype=float)
        static_pts = np.zeros((0, 3), dtype=float)
        if obs_snapshot is not None:
            raw_depth = getattr(obs_snapshot, "depth_points", None)
            if raw_depth is None and hasattr(obs_snapshot, "depth_occupied_cells"):
                raw_depth = obs_snapshot.depth_occupied_cells()
            if raw_depth is not None and len(raw_depth) > 0:
                depth_pts = np.asarray(raw_depth, dtype=float).reshape(-1, 3)
            raw_static = getattr(obs_snapshot, "static_points", None)
            if raw_static is not None and len(raw_static) > 0:
                static_pts = np.asarray(raw_static, dtype=float).reshape(-1, 3)

        esdf_values, esdf_origin, esdf_res = self._resolve_esdf(obs_snapshot, pos_arr, p_ref=p_ref)
        esdf_obj = (
            None
            if esdf_values is None
            else (
                self._static_esdf
                if self._static_esdf is not None
                else (None if obs_snapshot is None else getattr(obs_snapshot, "static_esdf", None))
            )
        )

        # DI-M1: when ESDF is None or out-of-bounds, merge static_points into obstacle cloud.
        used_static_fallback = esdf_values is None and len(static_pts) > 0
        if used_static_fallback:
            solver_cloud_pts = (
                np.vstack([depth_pts, static_pts]) if len(depth_pts) > 0 else static_pts
            )
        else:
            solver_cloud_pts = depth_pts

        # DI-M2: select corridor points relative to the curved p_ref polyline.
        obs_pts = _select_corridor_points(
            solver_cloud_pts,
            pos_arr,
            p_ref,
            int(self._cfg.max_obs_points),
            float(self._cfg.obs_corridor_radius_m),
            float(self._cfg.obs_voxel_m),
        )

        if self._cfg.v_max > 0.15 and len(depth_pts) > 0:
            dyn_depth_pts = _filter_dynamic_depth_points(depth_pts, static_pts, esdf_obj)
            if len(dyn_depth_pts) > 0:
                dyn_obs_pts = _select_corridor_points(
                    dyn_depth_pts,
                    pos_arr,
                    p_ref,
                    int(self._cfg.max_obs_points),
                    float(self._cfg.obs_corridor_radius_m),
                    float(self._cfg.obs_voxel_m),
                )
                if len(dyn_obs_pts) > 0:
                    min_d_ahead = float(
                        np.min(np.linalg.norm(p_ref[1:, None, :] - dyn_obs_pts[None, :, :], axis=2))
                    )
                    if min_d_ahead < float(self._cfg.obs_safe_dist) + 0.10:
                        v_override = min(
                            float(self._cfg.v_max),
                            max(0.14, 0.70 * float(self._cfg.v_max)),
                        )
                        p_ref, v_ref, s_seq = self._build_reference(
                            pos_arr, dt_step=dt_solve, v_cruise_override=v_override
                        )
                        obs_pts = _select_corridor_points(
                            solver_cloud_pts,
                            pos_arr,
                            p_ref,
                            int(self._cfg.max_obs_points),
                            float(self._cfg.obs_corridor_radius_m),
                            float(self._cfg.obs_voxel_m),
                        )

        obs_ref_adjusted = False
        if len(obs_pts) > 0:
            p_ref_adj, v_ref_adj = self._adjust_reference_for_obstacles(
                p_ref, v_ref, s_seq, obs_pts, esdf_obj
            )
            obs_ref_adjusted = not np.array_equal(p_ref_adj, p_ref)
            p_ref, v_ref = p_ref_adj, v_ref_adj

        near_obstacle = obs_ref_adjusted
        if not near_obstacle and len(obs_pts) > 0:
            min_obs_d_now = float(np.min(np.linalg.norm(obs_pts - pos_arr[None, :], axis=1)))
            if min_obs_d_now < float(self._cfg.obs_safe_dist):
                near_obstacle = True
        if not near_obstacle and esdf_obj is not None:
            try:
                if bool(np.asarray(esdf_obj.inside_grid(pos_arr.reshape(1, 3)), dtype=bool)[0]):
                    if float(esdf_obj.query_nearest(pos_arr)) < float(self._cfg.esdf_safe_dist):
                        near_obstacle = True
            except Exception:
                pass

        if initial:
            self._consecutive_collided = 0
        sigma_solve = self._sigma_scale_eff
        stagnated = not initial and self._check_stagnation(
            t_now, pos_arr, suppress_long_window=near_obstacle
        )
        if stagnated:
            sigma_solve = min(
                float(self._cfg.stagnation_sigma_max),
                self._sigma_scale_eff * float(self._cfg.stagnation_sigma_boost),
            )
            self.n_stagnation_boosts += 1

        collided_reset = (
            not initial
            and int(self._cfg.collided_reset_threshold) > 0
            and self._consecutive_collided >= int(self._cfg.collided_reset_threshold)
        )
        if collided_reset:
            sigma_solve = max(
                sigma_solve,
                min(
                    float(self._cfg.collided_sigma_max),
                    self._sigma_scale_eff * float(self._cfg.collided_sigma_boost),
                ),
            )
            self.n_collided_resets += 1

        R = Rotation.from_quat(quat_arr).as_matrix()
        a_max_world = np.abs(R) @ self._a_max_axis
        # Keep the multi-second rollout horizon on the un-subtracted inner envelope
        # (matching bench _solve_once); apply instantaneous 6-DoF torque coupling to a_seq[0].
        H_w, h_e = self._world_envelope(quat_arr, outer=False, tau_est_body=None)
        u_init = (
            np.zeros((int(self._cfg.h_node) + 1, 3), dtype=float)
            if (initial or collided_reset)
            else self._shift_knots(shift_s)
        )
        n_diffuse = int(
            self._cfg.n_diffuse_init if (initial or collided_reset) else self._cfg.n_diffuse
        )

        # H-3: taper soft obstacle weight smoothly near the goal while keeping hard constraints.
        if dist_goal < 0.35:
            goal_obs_taper = max(0.0, min(1.0, (dist_goal - 0.10) / 0.25))
            w_obs_soft_eff = float(self._cfg.w_obs_soft) * goal_obs_taper
        else:
            w_obs_soft_eff = float(self._cfg.w_obs_soft)

        res = self._cpp.solve_dial_mpc(
            p0=pos_arr,
            v0=vel_arr,
            a_prev=a_prev_arr,
            p_ref=p_ref,
            v_ref=v_ref,
            u_init=u_init,
            a_max_axis=a_max_world,
            wrench_H_world=H_w,
            wrench_h=h_e,
            obs_points=obs_pts if len(obs_pts) > 0 else None,
            esdf_values=esdf_values,
            esdf_origin=esdf_origin,
            esdf_resolution=esdf_res,
            horizon=int(self._cfg.horizon),
            h_node=int(self._cfg.h_node),
            dt=float(dt_solve),
            mass=self._mass,
            v_max=float(self._cfg.v_max),
            n_sample=int(self._cfg.n_sample),
            n_diffuse=n_diffuse,
            beta1=float(self._cfg.beta1),
            beta2=float(self._cfg.beta2),
            sigma_scale=float(sigma_solve),
            temp_sample=float(self._cfg.temp_sample),
            w_pos=float(self._cfg.w_pos),
            w_vel=float(self._w_vel_eff),
            w_term_pos=float(self._cfg.w_term_pos),
            w_term_vel=float(self._w_term_vel_eff),
            w_vmax=float(self._w_vmax_eff),
            w_acc=float(self._w_acc_eff),
            w_da=float(self._w_da_eff),
            esdf_safe_dist=float(self._cfg.esdf_safe_dist),
            esdf_hard_dist=float(self._cfg.esdf_hard_dist),
            obs_safe_dist=float(self._cfg.obs_safe_dist),
            obs_hard_dist=float(self._cfg.obs_hard_dist),
            w_obs_soft=float(w_obs_soft_eff),
            w_obs_hard=float(self._cfg.w_obs_hard),
            seed=int(self._cfg.seed),
            solve_idx=int(self._solve_idx),
        )
        self._solve_idx += 1

        u_knots = np.asarray(res["u_knots"], dtype=float)
        a_seq = np.asarray(res["a_seq"], dtype=float)
        p_seq = np.asarray(res["p_seq"], dtype=float)
        v_seq = np.asarray(res["v_seq"], dtype=float)
        cost = float(res["cost"])
        if not (
            np.isfinite(cost)
            and np.all(np.isfinite(u_knots))
            and np.all(np.isfinite(a_seq))
            and np.all(np.isfinite(p_seq))
            and np.all(np.isfinite(v_seq))
        ):
            raise LocalPlanError("solve_dial_mpc returned non-finite trajectory")

        a0_projected = False
        if len(a_seq) > 0:
            v_des_hint = v_seq[min(1, len(v_seq) - 1)] if len(v_seq) > 0 else vel_arr
            tau_body = (
                tau_est_body
                if tau_est_body is not None
                else self._estimate_tau_body(
                    pos_arr, vel_arr, quat_arr, v_des_hint, t_now, initial
                )
            )
            if tau_body is not None:
                H_c, h_c = self._world_envelope(
                    quat_arr, outer=True, tau_est_body=tau_body
                )
                if H_c is not None and h_c is not None and len(h_c) > 0:
                    f0 = self._mass * a_seq[0]
                    dots = H_c @ f0
                    pos_mask = h_c > 1e-12
                    if np.any((~pos_mask) & (dots > h_c)):
                        a_new = np.zeros(3, dtype=float)
                        if not np.array_equal(a_seq[0], a_new):
                            a_seq[0] = a_new
                            a0_projected = True
                    else:
                        ratios = np.where(pos_mask, dots / np.where(pos_mask, h_c, 1.0), 0.0)
                        max_ratio = float(np.max(ratios))
                        if max_ratio > 1.0:
                            a_seq[0] = (f0 / (max_ratio * (1.0 + 1e-12))) / self._mass
                            a0_projected = True

        # DI-M3: re-rollout p_seq/v_seq when a_seq[0] was projected so downstream state matches.
        # Note: info["cost"] and warm-start u_knots intentionally retain pre-projection values.
        if a0_projected:
            p_seq, v_seq = _rollout_double_integrator(
                pos_arr, vel_arr, a_seq, float(dt_solve)
            )

        # DI-05 / DI-M1 / DI-M3: verify final p_seq against ESDF (in-bounds) and depth/static
        # obstacle clouds (full by default, or nearest max_post_check_points when configured) so
        # 33rd+ points, ESDF OOB, or post-projection shifts are caught.
        check_pts = _trajectory_check_points(p_seq)
        obs_hard = float(self._cfg.obs_hard_dist)
        esdf_hard = float(self._cfg.esdf_hard_dist)
        search_pad = max(float(self._cfg.obs_safe_dist), obs_hard) + 1e-6

        if a0_projected:
            collided = False
            min_esdf = float("inf")
            min_obs_dist = float("inf")
        else:
            collided = bool(res["collided"])
            min_esdf = float(res["min_esdf"])
            min_obs_dist = float(res["min_obs_dist"])

        if len(check_pts) > 0:
            if esdf_obj is not None:
                try:
                    inside_mask = np.asarray(esdf_obj.inside_grid(check_pts), dtype=bool)
                except Exception:
                    inside_mask = np.zeros(len(check_pts), dtype=bool)
                if np.any(inside_mask):
                    esdf_vals = _query_esdf_trilinear_batch(esdf_obj, check_pts[inside_mask])
                    d_esdf = float(np.min(esdf_vals))
                    min_esdf = d_esdf if a0_projected else min(min_esdf, d_esdf)
                    if d_esdf < esdf_hard:
                        collided = True
                if not np.all(inside_mask):
                    oob_pts = check_pts[~inside_mask]
                    if len(static_pts) > 0:
                        d_oob_static = _min_distance_to_cloud(
                            oob_pts, static_pts, search_pad, max_points=self._cfg.max_post_check_points
                        )
                        min_obs_dist = min(min_obs_dist, d_oob_static)
                        if d_oob_static < obs_hard:
                            collided = True
                    else:
                        esdf_vals_oob = _query_esdf_trilinear_batch(esdf_obj, oob_pts)
                        d_esdf_oob = float(np.min(esdf_vals_oob))
                        min_esdf = min(min_esdf, d_esdf_oob)
                        if d_esdf_oob < esdf_hard:
                            collided = True
            elif len(static_pts) > 0:
                d_static = _min_distance_to_cloud(
                    check_pts, static_pts, search_pad, max_points=self._cfg.max_post_check_points
                )
                min_obs_dist = min(min_obs_dist, d_static)
                if d_static < obs_hard:
                    collided = True

            if len(depth_pts) > 0:
                d_depth = _min_distance_to_cloud(
                    check_pts, depth_pts, search_pad, max_points=self._cfg.max_post_check_points
                )
                min_obs_dist = min(min_obs_dist, d_depth)
                if d_depth < obs_hard:
                    collided = True

        if collided:
            self._consecutive_collided += 1
        else:
            self._consecutive_collided = 0

        self._last_u_knots = u_knots.copy()
        self._last_p_seq = p_seq.copy()
        self._last_mpc_dt = float(dt_solve)
        solve_s = time.perf_counter() - t_solve_start

        return DirectForcePlan(
            p_seq=p_seq,
            v_seq=v_seq,
            a_seq=a_seq,
            dt=float(dt_solve),
            t_solve=float(t_now),
            collided=bool(collided),
            info={
                "mode": self._cfg.mode_name,
                "solve_s": solve_s,
                "cost": cost,
                "collided": bool(collided),
                "collided_reset": bool(collided_reset),
                "consecutive_collided": int(self._consecutive_collided),
                "stagnated": bool(stagnated),
                "used_best_sample": bool(res["used_best_sample"]),
                "min_esdf": float(min_esdf),
                "min_obs_dist": float(min_obs_dist),
                "n_colliding_final": int(res["n_colliding_final"]),
                "n_obs_points": int(len(obs_pts)),
                "a0_projected": bool(a0_projected),
                "used_static_fallback": bool(used_static_fallback),
            },
        )

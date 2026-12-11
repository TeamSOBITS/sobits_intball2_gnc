#!/usr/bin/env python3
"""Pure-Python (rclpy-free) DIAL-MPC / MPPI local planner backed by C++17 bindings.

Wraps ``sobits_intball2_gnc_cpp.solve_dial_mpc`` for both:
- ``direct_dial_mpc``: multi-stage diffusion-annealed sampling MPC.
- ``direct_mppi``: single-stage MPPI preset (``n_diffuse=1, n_diffuse_init=1, beta2=1.0``).
"""
from dataclasses import dataclass
import math
import time
from typing import List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from sobits_intball2_gnc.guidance.trajectory_tracking.direct_force_tracker import DirectForcePlan
from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlanError

DEFAULT_A_MAX_AXIS = (0.056, 0.031, 0.038)
DEFAULT_A_MAX_SCALAR = 0.031


@dataclass(frozen=True)
class DialMpcConfig:
    """Configuration for :class:`DialMpcLocalPlanner` (supports DIAL-MPC and MPPI presets)."""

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
    max_obs_points: int = 32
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
    stagnation_sigma_boost: float = 2.2
    stagnation_sigma_max: float = 1.2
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

    @classmethod
    def mppi_preset(cls, **overrides) -> "DialMpcConfig":
        """Single-stage MPPI preset (``n_diffuse=1``, ``n_diffuse_init=1``, ``beta2=1.0``)."""
        defaults = dict(
            mode_name="direct_mppi",
            n_sample=512,
            n_diffuse=1,
            n_diffuse_init=1,
            beta1=0.5,
            beta2=1.0,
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
    target: np.ndarray,
    max_points: int,
    corridor_radius_m: float,
    voxel_m: float,
) -> np.ndarray:
    """Select up to ``max_points`` closest voxelized obstacle points near the ``pos -> target`` corridor."""
    if len(pts_all) == 0 or max_points <= 0:
        return np.zeros((0, 3), dtype=float)

    r = float(corridor_radius_m)
    lo = np.minimum(pos, target) - r
    hi = np.maximum(pos, target) + r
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

    # Score points by distance to the pos -> target segment (plus proximity to pos).
    seg = target - pos
    seg_len2 = float(np.dot(seg, seg))
    if seg_len2 > 1e-9:
        t_proj = np.clip(((pts - pos[None, :]) @ seg) / seg_len2, 0.0, 1.0)
        closest = pos[None, :] + t_proj[:, None] * seg[None, :]
        d_seg = np.linalg.norm(pts - closest, axis=1)
        in_corridor = d_seg <= r
        pts = pts[in_corridor]
        if len(pts) == 0:
            return np.zeros((0, 3), dtype=float)
        d_pos = np.linalg.norm(pts - pos[None, :], axis=1)
        score = d_seg[in_corridor] + 0.35 * d_pos
    else:
        score = np.linalg.norm(pts - pos[None, :], axis=1)

    if len(pts) > max_points:
        keep = np.argpartition(score, max_points)[:max_points]
        keep = keep[np.argsort(score[keep])]
        pts = pts[keep]
    return np.ascontiguousarray(pts, dtype=float)


class DialMpcLocalPlanner:
    """Pure-Python DIAL-MPC / MPPI local planner calling ``sobits_intball2_gnc_cpp.solve_dial_mpc``."""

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
        ):
            raise ValueError(
                "envelope_safety and input_envelope_safety must be finite and positive"
            )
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
            safety_scale = float(self._cfg.envelope_safety) / float(
                self._cfg.input_envelope_safety
            )
            self._H_body_force = np.ascontiguousarray(H_arr[:, :3], dtype=float)
            self._h_body = np.ascontiguousarray(
                np.asarray(h_env, dtype=float) * safety_scale
            )
        else:
            H_def = np.vstack([np.eye(3, dtype=float), -np.eye(3, dtype=float)])
            f_def = self._mass * self._a_max_axis
            h_def = np.concatenate([f_def, f_def]).astype(float)
            self._H_body_force = np.ascontiguousarray(H_def, dtype=float)
            self._h_body = np.ascontiguousarray(
                h_def * float(self._cfg.envelope_safety), dtype=float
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

    @property
    def predicted_positions(self) -> Optional[np.ndarray]:
        """Latest predicted horizon positions ``(N, 3)`` or ``None``."""
        return None if self._last_p_seq is None else self._last_p_seq.copy()

    @property
    def config(self) -> DialMpcConfig:
        return self._cfg

    def _resolve_esdf(self, obs_snapshot, pos: np.ndarray):
        esdf = self._static_esdf
        if esdf is None and obs_snapshot is not None:
            esdf = getattr(obs_snapshot, "static_esdf", None)
        if esdf is None:
            return None, None, 0.05
        try:
            inside = bool(esdf.inside_grid(pos)) and bool(esdf.inside_grid(self._goal))
        except Exception:
            inside = False
        if not inside:
            return None, None, 0.05
        return esdf.values, esdf.origin, float(esdf.resolution)

    def _world_envelope(self, quat: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if len(self._h_body) == 0:
            return None, None
        R = Rotation.from_quat(quat).as_matrix()
        return _row_normalize_envelope(self._H_body_force @ R.T, self._h_body)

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
        seg_start = self._route_pts[:-1]
        seg_vec = self._route_pts[1:] - seg_start
        seg_len2 = np.sum(seg_vec * seg_vec, axis=1)
        safe_len2 = np.where(seg_len2 > 1e-12, seg_len2, 1.0)
        t_proj = np.clip(
            np.sum((pos[None, :] - seg_start) * seg_vec, axis=1) / safe_len2, 0.0, 1.0
        )
        proj = seg_start + t_proj[:, None] * seg_vec
        best_i = int(np.argmin(np.sum((proj - pos[None, :]) ** 2, axis=1)))
        s = float(self._route_s[best_i] + t_proj[best_i] * math.sqrt(float(seg_len2[best_i])))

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

    def _check_stagnation(self, t_now: float, pos: np.ndarray) -> bool:
        self._pos_history.append((float(t_now), pos.copy()))
        cutoff = float(t_now) - (float(self._cfg.stagnation_window_s) + 0.5)
        while len(self._pos_history) > 2 and self._pos_history[0][0] < cutoff:
            self._pos_history.pop(0)
        if float(np.linalg.norm(self._goal - pos)) <= 0.35:
            return False
        ref_pos = None
        for t_h, p_h in reversed(self._pos_history):
            if float(t_now) - t_h >= float(self._cfg.stagnation_window_s) - 1e-6:
                ref_pos = p_h
                break
        if ref_pos is None:
            return False
        return float(np.linalg.norm(pos - ref_pos)) < float(self._cfg.stagnation_min_progress_m)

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
    ) -> DirectForcePlan:
        """Solve one DIAL-MPC / MPPI step and return a :class:`DirectForcePlan`."""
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
        if obs_snapshot is not None:
            raw_depth = getattr(obs_snapshot, "depth_points", None)
            if raw_depth is None and hasattr(obs_snapshot, "depth_occupied_cells"):
                raw_depth = obs_snapshot.depth_occupied_cells()
            if raw_depth is not None and len(raw_depth) > 0:
                depth_pts = np.asarray(raw_depth, dtype=float).reshape(-1, 3)

        obs_pts = _select_corridor_points(
            depth_pts,
            pos_arr,
            p_ref[-1],
            int(self._cfg.max_obs_points),
            float(self._cfg.obs_corridor_radius_m),
            float(self._cfg.obs_voxel_m),
        )

        esdf_values, esdf_origin, esdf_res = self._resolve_esdf(obs_snapshot, pos_arr)
        esdf_obj = (
            None
            if esdf_values is None
            else (
                self._static_esdf
                if self._static_esdf is not None
                else (None if obs_snapshot is None else getattr(obs_snapshot, "static_esdf", None))
            )
        )

        if len(obs_pts) > 0:
            if self._cfg.v_max > 0.15:
                min_d_ahead = float(
                    np.min(np.linalg.norm(p_ref[1:, None, :] - obs_pts[None, :, :], axis=2))
                )
                if min_d_ahead < float(self._cfg.obs_safe_dist) + 0.10:
                    p_ref, v_ref, s_seq = self._build_reference(
                        pos_arr, dt_step=dt_solve, v_cruise_override=0.14
                    )
            p_ref, v_ref = self._adjust_reference_for_obstacles(
                p_ref, v_ref, s_seq, obs_pts, esdf_obj
            )

        sigma_solve = self._sigma_scale_eff
        if not initial and self._check_stagnation(t_now, pos_arr):
            sigma_solve = min(
                float(self._cfg.stagnation_sigma_max),
                self._sigma_scale_eff * float(self._cfg.stagnation_sigma_boost),
            )
            self.n_stagnation_boosts += 1

        R = Rotation.from_quat(quat_arr).as_matrix()
        a_max_world = np.abs(R) @ self._a_max_axis
        H_w, h_e = self._world_envelope(quat_arr)
        u_init = np.zeros((int(self._cfg.h_node) + 1, 3), dtype=float) if initial else self._shift_knots(shift_s)
        n_diffuse = int(self._cfg.n_diffuse_init if initial else self._cfg.n_diffuse)

        t0 = time.perf_counter()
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
            w_obs_soft=float(self._cfg.w_obs_soft),
            w_obs_hard=float(self._cfg.w_obs_hard),
            seed=int(self._cfg.seed),
            solve_idx=int(self._solve_idx),
        )
        solve_s = time.perf_counter() - t0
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

        self._last_u_knots = u_knots.copy()
        self._last_p_seq = p_seq.copy()
        self._last_mpc_dt = float(dt_solve)

        return DirectForcePlan(
            p_seq=p_seq,
            v_seq=v_seq,
            a_seq=a_seq,
            dt=float(dt_solve),
            t_solve=float(t_now),
            collided=bool(res["collided"]),
            info={
                "mode": self._cfg.mode_name,
                "solve_s": solve_s,
                "cost": cost,
                "collided": bool(res["collided"]),
                "used_best_sample": bool(res["used_best_sample"]),
                "min_esdf": float(res["min_esdf"]),
                "min_obs_dist": float(res["min_obs_dist"]),
                "n_colliding_final": int(res["n_colliding_final"]),
                "n_obs_points": int(len(obs_pts)),
            },
        )

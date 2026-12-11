#!/usr/bin/env python3
"""DYNUS local planner (ST-SFC + MINVO cubic Bezier OSQP + safe/contingency + yaw B-spline)."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import Any, Callable, Optional

import numpy as np
from scipy.spatial.transform import Rotation

try:
    import sobits_intball2_gnc_cpp as _cpp
except ImportError:
    _cpp = None

from sobits_intball2_gnc.guidance.planners.common.local_guide import (
    LocalGuide,
    LocalGuideConfig,
)
from sobits_intball2_gnc.guidance.planners.common.local_plan import (
    LocalPlan,
    LocalPlanError,
    corridor_segments_to_halfspaces,
)
from sobits_intball2_gnc.guidance.planners.dynus.dynamic_cloud_tracker import (
    DynamicCloudTracker,
)
from sobits_intball2_gnc.guidance.planners.dynus.dynus_trajectory import (
    DynusTrajectory,
)
from sobits_intball2_gnc.guidance.utils.attitude_reference import (
    IDENTITY_QUAT,
    compute_q_des,
)


class DynusPlanError(LocalPlanError):
    """Raised when DYNUS local planning and its safe fallback both fail."""


def has_dynus() -> bool:
    """Return True when the C++ DYNUS OSQP bindings are available."""
    return bool(_cpp is not None and getattr(_cpp, "HAS_DYNUS", False))


_LOG = logging.getLogger(__name__)

@dataclass
class DynusConfig:
    """Configuration for DynusLocalPlanner."""

    # Route lookahead, local A* guide, and horizon truncation
    lookahead_m: float = 4.0
    horizon_m: float = 2.5
    n_segments: int = 4
    min_seg_len_m: float = 0.25
    goal_walk_max_m: float = 3.0
    goal_walk_step_m: float = 0.05

    # Spatio-temporal SFC construction
    static_inflation_m: float = 0.15
    dynamic_uncertainty_max_m: float = 0.10
    corridor_expand_m: float = 0.40
    corridor_influence_m: float = 0.90
    corridor_max_planes: int = 16
    corridor_plane_spacing_m: float = 0.15
    static_crop_margin_m: float = 1.5

    # Kinematics, time allocation, and wrench envelope
    # Note: production wrench_envelope is pre-scaled by input_envelope_safety (0.70).
    envelope_safety: float = 0.70
    input_envelope_safety: float = 0.70
    v_target_ratio: float = 0.75
    v_cap_ratio: float = 0.91
    j_max: float = 0.12
    t_seg_min_s: float = 0.8
    a0_cap_ratio: float = 0.70
    replan_dt_nom_s: float = 1.0
    a_max_axis: tuple[float, float, float] = (
        0.181 / 3.216,
        0.0996 / 3.216,
        0.122 / 3.216,
    )

    # MINVO cubic Bezier OSQP settings
    time_factors: tuple[float, ...] = (0.85, 1.0, 1.2, 1.5, 2.0)
    qp_eps: float = 1e-4
    qp_max_iter: int = 4000
    qp_time_limit_s: float = 0.03
    primary_qp_budget_s: float = 0.17
    total_qp_budget_s: float = 0.26
    corridor_relax_m: float = 0.06
    qp_polish: bool = False
    feasibility_tol: float = 2e-3

    # N=3 closed-form Safe Path + 8-direction lateral Contingency
    a_brake: float = 0.020
    contingency_offset_m: float = 0.25
    safe_clearance_m: float = 0.25
    safe_min_stop_dist_m: float = 0.06
    safe_stop_margin_m: float = 0.06
    commit_time_s: float = 1.0
    safe_max_t_stop_s: float = 30.0
    safe_hold_min_s: float = 2.0

    # A* visibility/DOM yaw search + OSQP B-spline yaw optimization
    yaw_cutoff_m: float = 3.0
    yaw_max_dev_deg: float = 15.0
    yaw_w_max: float = 0.18
    yaw_ctrl_pts: int = 9
    attitude_speed_threshold: float = 0.02
    yaw_sample_dt_s: float = 0.05
    max_yaw_sample_time_s: float = 120.0
    max_yaw_sample_steps: int = 4000

    # Tail reuse and goal hold
    enable_reuse: bool = True
    reuse_pos_tol_m: float = 0.15
    reuse_vel_tol_mps: float = 0.02
    reuse_safe_pos_tol_m: float = 0.25
    reuse_safe_vel_tol_mps: float = 0.06
    tail_probe_dt_s: float = 0.20
    reuse_depth_clearance_m: float = 0.20
    reuse_static_clearance_m: float = 0.10
    regen_remaining_m: float = 1.2
    regen_remaining_s: float = 8.0
    goal_hold_tol_m: float = 0.05


DynusPlan = LocalPlan

_SUPPORTED_ATTITUDE_MODES = frozenset({"face_travel", "look_at"})
_FORWARD_X = np.array([1.0, 0.0, 0.0], dtype=float)


def _quat_yaw(q: np.ndarray) -> float:
    """Return world yaw [rad] of body +x axis under quaternion [x, y, z, w]."""
    q_arr = np.asarray(q, dtype=float).reshape(4)
    q_arr = q_arr / max(float(np.linalg.norm(q_arr)), 1e-12)
    rot = Rotation.from_quat(q_arr).as_matrix()
    fwd = rot[:, 0]
    return float(np.arctan2(fwd[1], fwd[0]))


def _truncate_polyline_exact(wps: np.ndarray, horizon_m: float) -> np.ndarray:
    """Truncate polyline to ``horizon_m`` arc length, interpolating the exact cut."""
    pts = np.asarray(wps, dtype=float).reshape(-1, 3)
    if len(pts) < 2:
        return pts
    out = [pts[0]]
    acc = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        seg = float(np.linalg.norm(b - a))
        if acc + seg >= horizon_m:
            rem = max(0.0, float(horizon_m) - acc)
            if seg > 1e-9 and rem > 1e-6:
                out.append(a + (rem / seg) * (b - a))
            elif len(out) < 2:
                out.append(b)
            return np.array(out, dtype=float)
        out.append(b)
        acc += seg
    return np.array(out, dtype=float)


def _resample_polyline(
    wps: np.ndarray,
    n_seg: int,
    fracs: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Resample a polyline ``(M, 3)`` into ``(n_seg + 1, 3)`` by arc-length fractions."""
    pts = np.asarray(wps, dtype=float).reshape(-1, 3)
    if len(pts) < 2:
        return np.tile(pts[0], (n_seg + 1, 1))
    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total = float(cum[-1])
    if total < 1e-9:
        return np.tile(pts[0], (n_seg + 1, 1))
    if fracs is not None:
        targets = np.asarray(fracs, dtype=float) * total
    else:
        targets = np.linspace(0.0, total, n_seg + 1)
    out = np.zeros((n_seg + 1, 3), dtype=float)
    out[0] = pts[0]
    out[-1] = pts[-1]
    for i in range(1, n_seg):
        s = float(targets[i])
        idx = int(np.searchsorted(cum, s, side="right")) - 1
        idx = min(max(idx, 0), len(seg_lens) - 1)
        sl = float(seg_lens[idx])
        alpha = (s - cum[idx]) / sl if sl > 1e-12 else 0.0
        out[i] = pts[idx] + alpha * diffs[idx]
    return out


class DynusLocalPlanner:
    """DYNUS local planner with ST-SFC, MINVO OSQP, Safe/Contingency, and B-spline yaw."""

    supported_attitude_modes = ("face_travel", "look_at")

    def __init__(
        self,
        route,
        grid,
        bounds,
        wrench_envelope,
        mass: float,
        inertia,
        v_max: float = 0.15,
        depth_inflation: float = 0.20,
        attitude_mode: str = "face_travel",
        look_at_target_fn: Optional[Callable[[], Optional[np.ndarray]]] = None,
        forward_axis=(1.0, 0.0, 0.0),
        config: Optional[DynusConfig] = None,
        initial_quat=None,
    ) -> None:
        if not has_dynus():
            raise ImportError(
                "sobits_intball2_gnc_cpp was built without OSQP (dynus unavailable)"
            )
        if attitude_mode not in _SUPPORTED_ATTITUDE_MODES:
            raise ValueError(
                f"replan_dynus supports attitude_mode in {sorted(_SUPPORTED_ATTITUDE_MODES)} "
                f"(got {attitude_mode!r})"
            )
        self.config = DynusConfig() if config is None else config
        cfg = self.config
        if not np.isfinite(mass) or float(mass) <= 0.0:
            raise ValueError("mass must be positive and finite")
        if not np.isfinite(v_max) or float(v_max) <= 0.0:
            raise ValueError("v_max must be positive and finite")
        if not np.isfinite(depth_inflation) or float(depth_inflation) < 0.0:
            raise ValueError("depth_inflation must be non-negative and finite")
        if not np.isfinite(cfg.envelope_safety) or float(cfg.envelope_safety) <= 0.0:
            raise ValueError("config.envelope_safety must be positive and finite")
        if not np.isfinite(cfg.input_envelope_safety) or float(cfg.input_envelope_safety) <= 0.0:
            raise ValueError("config.input_envelope_safety must be positive and finite")

        env_F, env_g = wrench_envelope
        env_F_arr = np.asarray(env_F, dtype=float)
        env_g_arr = np.asarray(env_g, dtype=float)
        if (
            env_F_arr.ndim != 2
            or env_F_arr.shape[0] < 1
            or env_F_arr.shape[1] < 3
            or env_g_arr.ndim != 1
            or env_g_arr.shape[0] != env_F_arr.shape[0]
            or not np.all(np.isfinite(env_F_arr))
            or not np.all(np.isfinite(env_g_arr))
        ):
            raise ValueError(
                "wrench_envelope must be finite (F, g) with F.shape == (M, >=3) and g.shape == (M,)"
            )

        self.mass = float(mass)
        self.inertia = inertia
        self.v_max = float(v_max)
        self.v_target = float(v_max) * float(cfg.v_target_ratio)
        self.depth_inflation = float(depth_inflation)
        self.attitude_mode = str(attitude_mode)
        self._look_at_target_fn = look_at_target_fn
        self._forward_axis = np.asarray(forward_axis, dtype=float)
        self._a_max_axis = np.asarray(cfg.a_max_axis, dtype=float)

        # Avoid double-scaling: production wrench_envelope is already scaled by input_envelope_safety.
        # Keep force-space H_force (NOT pre-multiplied by mass) because C++ dynus_solver multiplies by mass.
        safety_scale = float(cfg.envelope_safety) / float(cfg.input_envelope_safety)
        self._env_H_force = env_F_arr[:, :3].copy()
        self._env_h = env_g_arr * safety_scale

        guide_cfg = LocalGuideConfig(
            lookahead_m=cfg.lookahead_m,
            horizon_m=cfg.horizon_m,
            min_seg_len_m=cfg.min_seg_len_m,
            goal_walk_max_m=cfg.goal_walk_max_m,
            goal_walk_step_m=cfg.goal_walk_step_m,
            reuse_pos_tol_m=cfg.reuse_pos_tol_m,
            reuse_vel_tol_mps=cfg.reuse_vel_tol_mps,
            tail_probe_dt_s=cfg.tail_probe_dt_s,
            reuse_depth_clearance_m=cfg.reuse_depth_clearance_m,
            reuse_static_clearance_m=cfg.reuse_static_clearance_m,
            regen_remaining_m=cfg.regen_remaining_m,
            regen_remaining_s=cfg.regen_remaining_s,
        )
        self._guide = LocalGuide(route, grid, bounds, guide_cfg)
        self.tracker = DynamicCloudTracker(max_uncertainty_m=cfg.dynamic_uncertainty_max_m)

        self._prev_v0: Optional[np.ndarray] = None
        # The attitude reference keeps the previous roll. Seeding it with the current attitude
        # stops the first plan from restarting at roll ~0 (a ~165 deg flip from an inverted start).
        self._prev_q_des: Optional[np.ndarray] = None
        if initial_quat is not None:
            q0 = np.asarray(initial_quat, dtype=float).reshape(4)
            n0 = float(np.linalg.norm(q0))
            if np.all(np.isfinite(q0)) and n0 > 1e-9:
                self._prev_q_des = q0 / n0
        self._prev_psi: Optional[float] = None
        self._prev_yaw_rate: float = 0.0
        self._last_safe_traj: Optional[DynusTrajectory] = None
        # Corridor builds that fell back to a plane-free box (build_corridor_planes ok=False).
        self.n_sfc_builds = 0
        self.n_corridor_fallbacks_total = 0
        self.n_corridor_fallbacks_last = 0
        self._last_fallback_warn_t = float("-inf")
        # Primary QP failures (the plan then falls back to the safe closed-form trajectory).
        self.n_primary_failures = 0
        self.last_primary_failure = ""
        self._last_failure_warn_t = float("-inf")

    def _note_primary_failure(self, reason: str) -> None:
        """Record why the primary QP plan failed (the safe closed-form fallback is used)."""
        self.n_primary_failures += 1
        self.last_primary_failure = reason
        now = time.monotonic()
        if now - self._last_failure_warn_t >= 5.0:
            self._last_failure_warn_t = now
            _LOG.warning(
                "[Dynus] primary plan failed (%s); total %d failures", reason, self.n_primary_failures
            )

    @property
    def grid(self):
        return self._guide.grid

    @grid.setter
    def grid(self, value) -> None:
        self._guide.grid = value

    @property
    def route(self):
        return self._guide.route

    @property
    def bounds(self):
        return self._guide.bounds

    def _resolve_look_at_target(self, goal: np.ndarray) -> np.ndarray:
        if self._look_at_target_fn is not None:
            target = self._look_at_target_fn()
            if target is not None:
                arr = np.asarray(target, dtype=float)
                if arr.shape == (3,) and np.all(np.isfinite(arr)):
                    return arr
        return np.asarray(goal, dtype=float)

    def _envelope_world_force(self, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return force-space ``(H_world_force (R, 3), h (R,))`` where ``H_world_force @ (m * a) <= h``."""
        d = np.asarray(direction, dtype=float)
        if float(np.linalg.norm(d)) < 1e-9:
            q = IDENTITY_QUAT
        else:
            q = compute_q_des(
                d,
                None,
                self.config.attitude_speed_threshold,
                forward_axis=self._forward_axis,
            )
        R = Rotation.from_quat(q).as_matrix()  # body -> world
        H_world_force = self._env_H_force @ R.T
        return H_world_force, self._env_h.copy()

    def _directional_accel_limit(
        self,
        H_world_force: np.ndarray,
        h_env: np.ndarray,
        direction: np.ndarray,
    ) -> float:
        """Max feasible acceleration magnitude along unit ``direction`` under wrench + axis limits."""
        d = np.asarray(direction, dtype=float)
        dn = float(np.linalg.norm(d))
        if dn < 1e-9:
            return float(np.min(self._a_max_axis)) * 0.5
        u = d / dn
        ratios: list[float] = []
        for ax in range(3):
            if abs(u[ax]) > 1e-9 and self._a_max_axis[ax] > 1e-9:
                ratios.append(abs(u[ax]) / float(self._a_max_axis[ax]))
        if len(H_world_force) > 0:
            lhs = H_world_force @ (self.mass * u)
            pos_mask = (lhs > 1e-12) & (h_env > 1e-12)
            if np.any(pos_mask):
                ratios.append(float(np.max(lhs[pos_mask] / h_env[pos_mask])))
        if not ratios:
            return 0.025
        return max(0.010, 1.0 / max(ratios))

    def _build_st_sfc(
        self,
        wps: np.ndarray,
        base_seg_times: np.ndarray,
        depth_points: np.ndarray,
        static_points: np.ndarray,
        p0: np.ndarray,
    ) -> list[tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]]:
        cfg = self.config
        n_seg = len(base_seg_times)
        corridors: list[tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]] = []
        t_cur = 0.0
        n_fallbacks = 0

        wps_lo = wps.min(axis=0) - cfg.static_crop_margin_m
        wps_hi = wps.max(axis=0) + cfg.static_crop_margin_m
        if len(static_points) > 0:
            mask = np.all((static_points >= wps_lo) & (static_points <= wps_hi), axis=1)
            static_near = static_points[mask]
        else:
            static_near = np.zeros((0, 3), dtype=float)

        for i in range(n_seg):
            t_next = t_cur + float(base_seg_times[i])
            seg_wps = wps[i : i + 2]
            point_sets: list[tuple[np.ndarray, float]] = []
            if len(depth_points) > 0:
                point_sets.append((depth_points, self.depth_inflation))
            sweep_pts, unc = self.tracker.predict_sweep_points(t_cur, t_next, n_steps=4)
            if len(sweep_pts) > 0:
                point_sets.append((sweep_pts, self.depth_inflation + unc))
            if len(static_near) > 0:
                point_sets.append((static_near, cfg.static_inflation_m))

            ok, _err, segs, _n_pl, _n_rel = _cpp.build_corridor_planes(
                seg_wps,
                point_sets,
                cfg.corridor_expand_m,
                cfg.corridor_influence_m,
                cfg.corridor_max_planes,
                cfg.corridor_plane_spacing_m,
                "relax_skip",
            )
            if ok and len(segs) == 1:
                lo_c = np.asarray(segs[0][0], dtype=float)
                hi_c = np.asarray(segs[0][1], dtype=float)
                planes = [
                    (np.asarray(pt, dtype=float), np.asarray(nm, dtype=float))
                    for pt, nm in segs[0][2]
                ]
            else:
                lo_c = np.minimum(seg_wps[0], seg_wps[1]) - cfg.corridor_expand_m
                hi_c = np.maximum(seg_wps[0], seg_wps[1]) + cfg.corridor_expand_m
                planes = []
                n_fallbacks += 1

            # Guarantee endpoints (and p0 on seg 0) sit inside box & planes.
            lo_c = np.minimum(lo_c, np.minimum(seg_wps[0], seg_wps[1]) - 0.05)
            hi_c = np.maximum(hi_c, np.maximum(seg_wps[0], seg_wps[1]) + 0.05)
            if i == 0:
                lo_c = np.minimum(lo_c, p0 - 0.05)
                hi_c = np.maximum(hi_c, p0 + 0.05)
                safe_planes = []
                for pt, nm in planes:
                    if float(np.dot(nm, p0 - pt)) < 0.0:
                        safe_planes.append((p0.copy(), nm))
                    else:
                        safe_planes.append((pt, nm))
                planes = safe_planes

            corridors.append((lo_c, hi_c, planes))
            t_cur = t_next

        self.n_sfc_builds += 1
        self.n_corridor_fallbacks_last = n_fallbacks
        self.n_corridor_fallbacks_total += n_fallbacks
        now = time.monotonic()
        if n_fallbacks and now - self._last_fallback_warn_t >= 5.0:
            self._last_fallback_warn_t = now
            _LOG.warning(
                "[Dynus] corridor build failed for %d/%d segments (no obstacle planes); "
                "total %d fallbacks over %d builds",
                n_fallbacks, n_seg, self.n_corridor_fallbacks_total, self.n_sfc_builds,
            )
        return corridors

    def _compute_attitude_quats(
        self,
        t: np.ndarray,
        pos: np.ndarray,
        vel: np.ndarray,
        look_at_target: np.ndarray,
    ) -> np.ndarray:
        cfg = self.config
        if self._prev_psi is not None:
            psi0 = float(self._prev_psi)
        elif self.attitude_mode == "look_at":
            los0 = look_at_target - pos[0]
            psi0 = float(np.arctan2(los0[1], los0[0])) if np.hypot(los0[0], los0[1]) > 1e-4 else 0.0
        else:
            speeds = np.linalg.norm(vel[:, :2], axis=1)
            active = speeds >= cfg.attitude_speed_threshold
            if np.any(active):
                first = int(np.argmax(active))
                psi0 = float(np.arctan2(vel[first, 1], vel[first, 0]))
            else:
                d0 = look_at_target - pos[0]
                psi0 = float(np.arctan2(d0[1], d0[0])) if np.hypot(d0[0], d0[1]) > 1e-4 else 0.0

        dyn_centers = self.tracker.cluster_centers()
        enforce_w0 = self._prev_psi is not None
        w0_init = (
            float(np.clip(self._prev_yaw_rate, -cfg.yaw_w_max, cfg.yaw_w_max))
            if enforce_w0
            else 0.0
        )
        _ok, _st, yaw_samples, yaw_rate_samples, _cpts, _astar = _cpp.solve_dynus_yaw(
            [float(x) for x in t],
            np.asarray(pos, dtype=float),
            np.asarray(vel, dtype=float),
            psi0,
            dyn_centers,
            self.attitude_mode,
            np.asarray(look_at_target, dtype=float),
            float(cfg.yaw_cutoff_m),
            float(cfg.yaw_max_dev_deg),
            float(cfg.yaw_w_max),
            int(cfg.yaw_ctrl_pts),
            speed_threshold=float(cfg.attitude_speed_threshold),
            w0=w0_init,
            enforce_w0=enforce_w0,
        )
        yaws = np.asarray(yaw_samples, dtype=float)
        yaw_rates = np.asarray(yaw_rate_samples, dtype=float)

        n = len(t)
        quats = np.zeros((n, 4), dtype=float)
        prev_q = self._prev_q_des
        if prev_q is not None:
            pq = np.asarray(prev_q, dtype=float)
            pq = pq / max(float(np.linalg.norm(pq)), 1e-12)
            last_pitch_z = float(np.clip(2.0 * (pq[0] * pq[2] - pq[3] * pq[1]), -0.95, 0.95))
        elif self.attitude_mode == "look_at":
            d0 = look_at_target - pos[0]
            d0_n = float(np.linalg.norm(d0))
            last_pitch_z = float(np.clip(d0[2] / d0_n, -0.95, 0.95)) if d0_n > 1e-4 else 0.0
        else:
            v_norms = np.linalg.norm(vel, axis=1)
            active_v = v_norms >= cfg.attitude_speed_threshold
            if np.any(active_v):
                first_v = int(np.argmax(active_v))
                last_pitch_z = float(np.clip(vel[first_v, 2] / v_norms[first_v], -0.95, 0.95))
            else:
                last_pitch_z = 0.0

        last_pitch = float(np.arcsin(np.clip(last_pitch_z, -0.95, 0.95)))
        for k in range(n):
            psi = float(yaws[k])
            target_pitch = last_pitch
            if self.attitude_mode == "look_at":
                d = look_at_target - pos[k]
                d_norm = float(np.linalg.norm(d))
                if d_norm > 1e-4:
                    target_pitch = float(np.arcsin(np.clip(d[2] / d_norm, -0.95, 0.95)))
            else:
                v_norm = float(np.linalg.norm(vel[k]))
                if v_norm >= cfg.attitude_speed_threshold:
                    target_pitch = float(np.arcsin(np.clip(vel[k, 2] / v_norm, -0.95, 0.95)))
            if k > 0:
                dt_k = max(float(t[k] - t[k - 1]), 1e-4)
                max_dp = float(cfg.yaw_w_max) * dt_k
                last_pitch = float(last_pitch + np.clip(target_pitch - last_pitch, -max_dp, max_dp))
            elif self._prev_q_des is None:
                last_pitch = target_pitch
            pitch_z = float(np.sin(last_pitch))
            horiz = float(np.sqrt(max(0.0, 1.0 - pitch_z * pitch_z)))
            fwd = np.array([horiz * np.cos(psi), horiz * np.sin(psi), pitch_z], dtype=float)
            qk = compute_q_des(
                fwd,
                prev_q,
                speed_threshold=0.0,
                forward_axis=self._forward_axis,
            )
            qk = np.asarray(qk, dtype=float)
            qk = qk / max(float(np.linalg.norm(qk)), 1e-12)
            if prev_q is not None and float(np.dot(qk, prev_q)) < 0.0:
                qk = -qk
            quats[k] = qk
            prev_q = qk

        idx_next = min(n - 1, int(np.searchsorted(t, cfg.replan_dt_nom_s, side="left")))
        self._prev_psi = float(yaws[idx_next])
        self._prev_yaw_rate = float(yaw_rates[idx_next]) if len(yaw_rates) > idx_next else 0.0
        self._prev_q_des = quats[idx_next].copy()
        return quats

    def _update_attitude_state_from_tail(self, tail_traj: DynusTrajectory) -> None:
        if not tail_traj.has_quats:
            return
        dt_step = self.config.replan_dt_nom_s
        t_next = min(tail_traj.duration, dt_step)
        q_next = tail_traj.sample_quat(t_next)
        self._prev_q_des = q_next.copy()
        raw_psi = _quat_yaw(q_next)
        if self._prev_psi is not None:
            delta = (raw_psi - self._prev_psi + np.pi) % (2.0 * np.pi) - np.pi
            self._prev_psi = float(self._prev_psi + delta)
        else:
            self._prev_psi = raw_psi
        if tail_traj.duration > 1e-3:
            t0 = max(0.0, t_next - 0.05)
            t1 = min(tail_traj.duration, t0 + 0.05)
            dt_y = t1 - t0
            if dt_y > 1e-4:
                y0 = _quat_yaw(tail_traj.sample_quat(t0))
                y1 = _quat_yaw(tail_traj.sample_quat(t1))
                dy = (y1 - y0 + np.pi) % (2.0 * np.pi) - np.pi
                self._prev_yaw_rate = float(
                    np.clip(dy / dt_y, -self.config.yaw_w_max, self.config.yaw_w_max)
                )
            else:
                self._prev_yaw_rate = 0.0
        else:
            self._prev_yaw_rate = 0.0

    def _try_reuse_tail(
        self,
        p0: np.ndarray,
        v0: np.ndarray,
        static_points,
        depth_points: np.ndarray,
        active: Optional[LocalPlan],
        t_active: float,
    ) -> tuple[Optional[DynusTrajectory], str]:
        if active is None:
            return None, "no-active-plan"
        cfg = self.config
        if t_active < -1e-9:
            return None, "position-mismatch"
        t_clamped = float(np.clip(t_active, 0.0, active.trajectory.duration))
        p_act, v_act, _ = active.trajectory.sample(t_clamped)
        is_safe_fb = bool(active.info.get("is_safe_fallback", False))
        pos_tol = cfg.reuse_safe_pos_tol_m if is_safe_fb else cfg.reuse_pos_tol_m
        vel_tol = cfg.reuse_safe_vel_tol_mps if is_safe_fb else cfg.reuse_vel_tol_mps
        if float(np.linalg.norm(p_act - p0)) > pos_tol:
            return None, "position-mismatch"
        if float(np.linalg.norm(v_act - v0)) > vel_tol:
            return None, "velocity-mismatch"
        rem_s = float(active.trajectory.duration - t_clamped)
        if rem_s < 0.02:
            return None, "tail-exhausted"

        tail_traj = active.trajectory.slice_from(t_clamped)
        end_pos, end_vel, _ = active.trajectory.sample(active.trajectory.duration)
        if not active.reaches_goal:
            rem_m = float(np.linalg.norm(end_pos - p0))
            regen_m = float(active.info.get("regen_remaining_m", cfg.regen_remaining_m))
            regen_s = float(active.info.get("regen_remaining_s", cfg.regen_remaining_s))
            if rem_m < regen_m or rem_s < regen_s:
                return None, "tail-ending"
        elif rem_s < 1.1:
            goal = self.route.points[-1]
            if float(np.linalg.norm(end_vel)) > 0.012 or float(np.linalg.norm(end_pos - goal)) > 0.03:
                return None, "final-tail-incomplete"

        if not self._guide.tail_clearance_ok(tail_traj, static_points, depth_points):
            return None, "tail-clearance"
        return tail_traj, "ok"

    def _estimate_a0(
        self,
        p0: np.ndarray,
        v0: np.ndarray,
        active: Optional[LocalPlan],
        t_active: float,
    ) -> np.ndarray:
        a_cap = self._a_max_axis * float(self.config.a0_cap_ratio)
        if active is not None and active.trajectory.duration > 0.0:
            t_c = float(np.clip(t_active, 0.0, active.trajectory.duration))
            p_act, _, a_act = active.trajectory.sample(t_c)
            if float(np.linalg.norm(p_act - p0)) <= 0.15:
                return np.clip(np.asarray(a_act, dtype=float), -a_cap, a_cap)
        if self._prev_v0 is None:
            return np.zeros(3, dtype=float)
        return np.clip((v0 - self._prev_v0) / max(self.config.replan_dt_nom_s, 1e-3), -a_cap, a_cap)

    def _build_yaw_time_grid(self, duration: float) -> np.ndarray:
        cfg = self.config
        dt = max(float(cfg.yaw_sample_dt_s), 1e-3)
        t_end = min(float(duration), max(dt, float(cfg.max_yaw_sample_time_s)))
        raw_steps = max(2, int(np.ceil(t_end / dt)) + 1)
        n_steps = min(raw_steps, max(2, int(cfg.max_yaw_sample_steps)))
        return np.linspace(0.0, t_end, n_steps)

    def plan(
        self,
        p0,
        v0,
        static_points,
        depth_points,
        active: Optional[LocalPlan] = None,
        t_active: float = 0.0,
        t_now: Optional[float] = None,
    ) -> LocalPlan:
        """Solve one DYNUS replanning cycle and return a :class:`LocalPlan`."""
        cfg = self.config
        t0_wall = time.perf_counter()
        p0_arr = np.asarray(p0, dtype=float)
        v0_arr = np.asarray(v0, dtype=float)
        if p0_arr.shape != (3,) or not np.all(np.isfinite(p0_arr)):
            raise ValueError("p0 must be a finite 3-vector")
        if v0_arr.shape != (3,) or not np.all(np.isfinite(v0_arr)):
            raise ValueError("v0 must be a finite 3-vector")
        static_arr = np.asarray(static_points, dtype=float).reshape(-1, 3)
        depth_arr = np.asarray(depth_points, dtype=float).reshape(-1, 3)
        goal = self.route.points[-1]
        look_at_target = self._resolve_look_at_target(goal)

        # Update dynamic cluster tracker strictly from depth_points.
        self.tracker.update(depth_arr, t_now=t_now)

        # 1) Tail reuse / goal hold.
        if cfg.enable_reuse:
            tail_traj, reuse_reason = self._try_reuse_tail(
                p0_arr, v0_arr, static_points, depth_arr, active, t_active
            )
            if tail_traj is not None:
                self._prev_v0 = v0_arr.copy()
                self._update_attitude_state_from_tail(tail_traj)
                return LocalPlan(
                    trajectory=tail_traj,
                    waypoints=active.waypoints,
                    v_tail=active.v_tail,
                    reaches_goal=active.reaches_goal,
                    reused=True,
                    replan_failure=False,
                    info={
                        "mode": "reuse",
                        "solve_s": float(time.perf_counter() - t0_wall),
                        "duration_s": float(tail_traj.duration),
                        "n_dynamic_clusters": int(len(self.tracker.tracks)),
                        "is_safe_fallback": bool(active.info.get("is_safe_fallback", False)),
                        "regen_remaining_m": float(
                            active.info.get("regen_remaining_m", cfg.regen_remaining_m)
                        ),
                        "regen_remaining_s": float(
                            active.info.get("regen_remaining_s", cfg.regen_remaining_s)
                        ),
                    },
                    sample_quat=tail_traj.sample_quat,
                )
            if (
                reuse_reason == "tail-exhausted"
                and float(np.linalg.norm(p0_arr - goal)) <= cfg.goal_hold_tol_m
            ):
                hold_traj = DynusTrajectory.hold(
                    p0_arr, quat=self._prev_q_des, dt=cfg.yaw_sample_dt_s
                )
                self._prev_v0 = v0_arr.copy()
                return LocalPlan(
                    trajectory=hold_traj,
                    waypoints=np.vstack((p0_arr, goal)),
                    v_tail=np.zeros(3, dtype=float),
                    reaches_goal=True,
                    reused=True,
                    replan_failure=False,
                    info={
                        "mode": "hold",
                        "solve_s": float(time.perf_counter() - t0_wall),
                        "duration_s": float(hold_traj.duration),
                        "n_dynamic_clusters": int(len(self.tracker.tracks)),
                    },
                    sample_quat=hold_traj.sample_quat,
                )

        # 2) Start acceleration estimate & heading/wrench setup.
        a0 = self._estimate_a0(p0_arr, v0_arr, active, t_active)

        try:
            goal_pt, is_final = self._guide.walked_goal(p0_arr)
        except LocalPlanError:
            goal_pt = goal.copy()
            is_final = True

        heading_dir = goal_pt - p0_arr
        if float(np.linalg.norm(heading_dir)) < 1e-6:
            heading_dir = _FORWARD_X.copy()
        if self.attitude_mode == "look_at":
            los_dir = look_at_target - p0_arr
            env_dir = los_dir if float(np.linalg.norm(los_dir)) > 1e-6 else heading_dir
        else:
            env_dir = heading_dir
        H_world_force, h_env = self._envelope_world_force(env_dir)

        # Nearby obstacles for Safe/Contingency clearance check.
        if len(static_arr) > 0:
            near_mask = np.all(np.abs(static_arr - p0_arr[None, :]) <= 1.8, axis=1)
            static_safe = static_arr[near_mask]
            if len(static_safe) > 1500:
                step_sub = max(1, len(static_safe) // 1500)
                static_safe = static_safe[::step_sub]
        else:
            static_safe = np.zeros((0, 3), dtype=float)
        if len(depth_arr) > 0:
            depth_near_mask = np.all(np.abs(depth_arr - p0_arr[None, :]) <= 2.5, axis=1)
            depth_safe = depth_arr[depth_near_mask]
        else:
            depth_safe = np.zeros((0, 3), dtype=float)
        if len(depth_safe) > 0 and len(static_safe) > 0:
            safe_obs_pts = np.vstack([depth_safe, static_safe])
        elif len(depth_safe) > 0:
            safe_obs_pts = depth_safe
        else:
            safe_obs_pts = static_safe

        # 3) Primary ST-SFC + MINVO cubic Bezier OSQP solve.
        n_seg = int(np.clip(cfg.n_segments, 3, 6))
        solved_traj = False
        chosen_factor = 1.0
        mode_tag = "dynus_qp"
        bezier_cps_flat = None
        fin_seg_times = None
        wps_n = None
        v_goal = np.zeros(3, dtype=float)
        is_final_plan = False

        try:
            wps_raw = self._guide.guide_waypoints(p0_arr, goal_pt)
            wps_trunc = _truncate_polyline_exact(wps_raw, cfg.horizon_m)
            total_trunc_len = float(np.sum(np.linalg.norm(np.diff(wps_trunc, axis=0), axis=1)))
            v0_norm = float(np.linalg.norm(v0_arr))
            fracs = None
            if v0_norm < 0.35 * self.v_target and total_trunc_len > 0.60 and n_seg >= 3:
                first_f = min(0.12, 0.28 / total_trunc_len)
                fracs = np.concatenate([[0.0], np.linspace(first_f, 1.0, n_seg)])
            wps_n = _resample_polyline(wps_trunc, n_seg, fracs=fracs)
            seg_lens = np.linalg.norm(np.diff(wps_n, axis=0), axis=1)
            base_seg_times = np.maximum(cfg.t_seg_min_s, seg_lens / max(self.v_target, 0.02))

            is_final_plan = bool(
                is_final and float(np.linalg.norm(wps_n[-1] - goal)) < 0.05
            )
            if is_final_plan and v0_norm > 0.01:
                a_brake_eff = self._directional_accel_limit(
                    H_world_force, h_env, -v0_arr / v0_norm
                )
                t_brake = v0_norm / max(0.60 * a_brake_eff, 0.010)
                total_len = float(np.sum(seg_lens))
                t_need = max(
                    total_len / max(self.v_target, 0.02) + 0.55 * t_brake,
                    1.35 * t_brake,
                    1.5,
                )
                base_seg_times[0] = max(
                    cfg.t_seg_min_s,
                    seg_lens[0] / max(0.85 * v0_norm, self.v_target, 0.02),
                )
                cur_total = float(np.sum(base_seg_times))
                if cur_total < t_need:
                    extra_t = t_need - cur_total
                    weights = np.arange(n_seg, dtype=float)
                    if float(np.sum(weights)) > 0.0:
                        weights = weights / float(np.sum(weights))
                    else:
                        weights = np.full(n_seg, 1.0 / n_seg)
                    base_seg_times = base_seg_times + extra_t * weights

            corridors = self._build_st_sfc(wps_n, base_seg_times, depth_arr, static_arr, p0_arr)

            if is_final_plan:
                v_goal = np.zeros(3, dtype=float)
                tf_list = [1.0, 1.2, 1.5, 2.0, 2.5]
            else:
                d_last = wps_n[-1] - wps_n[-2]
                dn = float(np.linalg.norm(d_last))
                v_goal = (d_last / dn) * (self.v_max * 0.45) if dn > 1e-6 else np.zeros(3)
                tf_list = [float(f) for f in cfg.time_factors]

            t_qp_start = time.perf_counter()

            def _remaining_qp_budget() -> float:
                return float(cfg.total_qp_budget_s - (time.perf_counter() - t_qp_start))

            def _call_traj_qp(
                factors_arg: list[float],
                corridors_arg=None,
                budget_s: Optional[float] = None,
            ):
                rem = _remaining_qp_budget() if budget_s is None else float(budget_s)
                rem = max(0.01, rem)
                return _cpp.solve_dynus_traj(
                    wps_n,
                    [float(x) for x in base_seg_times],
                    corridors if corridors_arg is None else corridors_arg,
                    v0_arr,
                    a0,
                    v_goal,
                    float(self.v_max * cfg.v_cap_ratio),
                    self._a_max_axis,
                    float(cfg.j_max),
                    float(self.mass),
                    H_world_force,
                    h_env,
                    factors_arg,
                    1.0,
                    0.5,
                    500.0 if is_final_plan else 50.0,
                    2000.0 if is_final_plan else 20.0,
                    0.95,
                    0.5,
                    2,
                    float(cfg.qp_eps),
                    int(cfg.qp_max_iter),
                    float(min(cfg.qp_time_limit_s, rem)),
                    bool(cfg.qp_polish),
                    float(cfg.feasibility_tol),
                    float(rem),
                )

            (
                ok,
                st_qp,
                chosen_factor,
                fin_seg_times,
                bezier_cps_flat,
                _minvo_flat,
                _a0_used,
                _decays,
            ) = _call_traj_qp(
                tf_list, budget_s=min(cfg.primary_qp_budget_s, _remaining_qp_budget())
            )
            active_corridors = corridors

            # Single half-space relaxation retry when MINVO QP is primal infeasible.
            if (
                not ok
                and "infeasible" in str(st_qp).lower()
                and _remaining_qp_budget() > 0.02
            ):
                relaxed_corridors = []
                for lo_c, hi_c, pls in corridors:
                    rel_pls = []
                    for pt, nm in pls:
                        nm_norm = float(np.linalg.norm(nm))
                        if nm_norm > 1e-9:
                            rel_pls.append((pt - (cfg.corridor_relax_m / nm_norm) * nm, nm))
                        else:
                            rel_pls.append((pt, nm))
                    relaxed_corridors.append((lo_c, hi_c, rel_pls))
                relax_factors = [1.0, 1.5, 2.0] if not is_final_plan else [1.2, 1.8, 2.5]
                (
                    ok,
                    st_qp,
                    chosen_factor,
                    fin_seg_times,
                    bezier_cps_flat,
                    _minvo_flat,
                    _a0_used,
                    _decays,
                ) = _call_traj_qp(relax_factors, corridors_arg=relaxed_corridors)
                if ok:
                    active_corridors = relaxed_corridors
                    mode_tag = "dynus_qp_relaxed"

            if ok:
                raw_traj = DynusTrajectory(bezier_cps_flat, fin_seg_times)
                if is_final_plan:
                    end_pos, end_vel, _ = raw_traj.sample(raw_traj.duration)
                    end_pos_err = float(np.linalg.norm(end_pos - goal))
                    end_vel_err = float(np.linalg.norm(end_vel))
                    if end_vel_err > 0.015 or end_pos_err > 0.03:
                        for f_try in (1.2, 1.5, 2.0, 2.5, 3.0):
                            if f_try <= chosen_factor + 1e-6:
                                continue
                            if _remaining_qp_budget() <= 0.02:
                                break
                            ok2, _st2, cf2, fst2, bf2, _mv2, _a2, _d2 = _call_traj_qp(
                                [f_try], corridors_arg=active_corridors
                            )
                            if ok2:
                                cand_traj = DynusTrajectory(bf2, fst2)
                                ep2, ev2, _ = cand_traj.sample(cand_traj.duration)
                                pe2 = float(np.linalg.norm(ep2 - goal))
                                ve2 = float(np.linalg.norm(ev2))
                                if ve2 + pe2 < end_vel_err + end_pos_err:
                                    raw_traj = cand_traj
                                    bezier_cps_flat = bf2
                                    fin_seg_times = fst2
                                    chosen_factor = cf2
                                    end_pos_err, end_vel_err = pe2, ve2
                                if end_vel_err <= 0.015 and end_pos_err <= 0.03:
                                    break
                solved_traj = True

                # Precompute commit-interval Safe Path (N=3 closed form).
                t_commit = min(raw_traj.duration, cfg.commit_time_s)
                pc, vc, ac = raw_traj.sample(t_commit)
                s_ok, _s_free, _s_cont, _s_idx, _s_clr, _s_T, _s_pf, s_ts, s_cps = (
                    _cpp.solve_dynus_safe_closed_form(
                        pc,
                        vc,
                        ac,
                        heading_dir,
                        H_world_force,
                        h_env,
                        safe_obs_pts,
                        float(cfg.a_brake),
                        float(cfg.safe_min_stop_dist_m),
                        float(cfg.safe_stop_margin_m),
                        float(self.v_max * cfg.v_cap_ratio),
                        self._a_max_axis,
                        float(self.mass),
                        float(cfg.contingency_offset_m),
                        float(cfg.safe_clearance_m),
                        True,
                        max_T_stop_s=float(cfg.safe_max_t_stop_s),
                    )
                )
                if s_ok:
                    self._last_safe_traj = DynusTrajectory(s_cps, s_ts)
            else:
                self._note_primary_failure(
                    "qp status=%s factor=%.2f budget_left=%.3fs final=%s"
                    % (st_qp, chosen_factor, _remaining_qp_budget(), is_final_plan)
                )
        except (LocalPlanError, RuntimeError) as exc:
            solved_traj = False
            self._note_primary_failure("%s: %s" % (type(exc).__name__, exc))

        # 4) Safe / Contingency N=3 closed-form fallback if primary QP failed.
        if not solved_traj:
            if self._prev_q_des is not None:
                q_cur = np.asarray(self._prev_q_des, dtype=float)
                q_cur = q_cur / max(float(np.linalg.norm(q_cur)), 1e-12)
                H_world_safe = self._env_H_force @ Rotation.from_quat(q_cur).as_matrix().T
            else:
                H_world_safe = H_world_force
            s_ok, _s_free, s_cont, _s_idx, _s_clr, _s_T, s_pf, s_ts, s_cps = (
                _cpp.solve_dynus_safe_closed_form(
                    p0_arr,
                    v0_arr,
                    a0,
                    heading_dir,
                    H_world_safe,
                    h_env,
                    safe_obs_pts,
                    float(cfg.a_brake),
                    float(cfg.safe_min_stop_dist_m),
                    float(cfg.safe_stop_margin_m),
                    float(self.v_max * cfg.v_cap_ratio),
                    self._a_max_axis,
                    float(self.mass),
                    float(cfg.contingency_offset_m),
                    float(cfg.safe_clearance_m),
                    True,
                    max_T_stop_s=float(cfg.safe_max_t_stop_s),
                )
            )
            if not s_ok:
                raise DynusPlanError("DYNUS safe/contingency closed-form fallback failed")
            mode_tag = "contingency_fallback" if s_cont else "safe_fallback"
            bezier_cps_flat = s_cps
            fin_seg_times = s_ts
            is_final_plan = False
            wps_n = np.vstack((p0_arr, np.asarray(s_pf, dtype=float)))
            v_goal = np.zeros(3, dtype=float)

        # 5) Sample trajectory for yaw B-spline optimization and build final DynusTrajectory.
        base_traj = DynusTrajectory(bezier_cps_flat, fin_seg_times)
        t_grid = self._build_yaw_time_grid(base_traj.duration)
        pos_grid, vel_grid, _ = base_traj.sample_many(t_grid)
        quats = self._compute_attitude_quats(t_grid, pos_grid, vel_grid, look_at_target)

        final_traj = DynusTrajectory(
            bezier_cps_flat,
            fin_seg_times,
            quat_times=t_grid,
            quats=quats,
        )

        self._prev_v0 = v0_arr.copy()
        plan_len_m = float(np.sum(np.linalg.norm(np.diff(pos_grid, axis=0), axis=1)))
        if solved_traj:
            regen_m = min(cfg.regen_remaining_m, 0.4 * plan_len_m)
            regen_s = min(cfg.regen_remaining_s, 0.4 * float(final_traj.duration))
        else:
            hold_s = min(cfg.safe_hold_min_s, max(0.5, 0.5 * float(final_traj.duration)))
            regen_m = 0.0
            regen_s = max(0.5, float(final_traj.duration) - hold_s)

        return LocalPlan(
            trajectory=final_traj,
            waypoints=np.asarray(wps_n, dtype=float),
            v_tail=np.asarray(v_goal, dtype=float),
            reaches_goal=bool(is_final_plan),
            reused=False,
            replan_failure=not solved_traj,
            info={
                "mode": mode_tag,
                "chosen_factor": float(chosen_factor),
                "solve_s": float(time.perf_counter() - t0_wall),
                "duration_s": float(final_traj.duration),
                "n_dynamic_clusters": int(len(self.tracker.tracks)),
                "is_safe_fallback": not solved_traj,
                "regen_remaining_m": float(regen_m),
                "regen_remaining_s": float(regen_s),
                "corridor_fallbacks": int(self.n_corridor_fallbacks_last),
                "corridor_fallbacks_total": int(self.n_corridor_fallbacks_total),
                "primary_failure": "" if solved_traj else str(self.last_primary_failure),
            },
            sample_quat=final_traj.sample_quat,
            sfc_halfspaces=corridor_segments_to_halfspaces(active_corridors),
        )

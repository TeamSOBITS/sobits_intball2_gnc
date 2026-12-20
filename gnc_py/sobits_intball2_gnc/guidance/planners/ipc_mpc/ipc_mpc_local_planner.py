#!/usr/bin/env python3
"""Pure-Python (rclpy-free) IPC-MPC local planner backed by C++17 OSQP bindings.

Wraps ``sobits_intball2_gnc_cpp.solve_ipc_mpc`` and
``sobits_intball2_gnc_cpp.build_ipc_corridor_planes`` for ``direct_ipc`` on top of
:class:`~sobits_intball2_gnc.guidance.trajectory_tracking.direct_force_tracker.DirectForceTracker`.
"""
from dataclasses import dataclass
import math
import threading
import time
from typing import Any, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from sobits_intball2_gnc.guidance.trajectory_tracking.direct_force_tracker import (
    DEFAULT_DIST_ENVELOPE_CAP,
    DirectForcePlan,
    _body_angular_rate,
    estimate_attitude_pd_torque,
)
from sobits_intball2_gnc.guidance.utils.attitude_reference import compute_q_des
from sobits_intball2_gnc.guidance.planners.common.local_guide import (
    LocalGuide,
    LocalGuideConfig,
)
from sobits_intball2_gnc.guidance.planners.common.local_plan import (
    LocalPlanError,
    corridor_segments_to_halfspaces,
)
from sobits_intball2_gnc.guidance.search.path_shortcut import segment_is_free

DEFAULT_F_MAX_AXIS_N = (0.181, 0.0996, 0.122)
VALID_SFC_BACKENDS = ("box", "emvp", "firi")


def has_ipc_mpc() -> bool:
    """Return True when ``sobits_intball2_gnc_cpp`` was built with OSQP IPC-MPC support."""
    try:
        import sobits_intball2_gnc_cpp as _cpp
    except ImportError:
        return False
    return bool(getattr(_cpp, "HAS_IPC_MPC", False))


@dataclass(frozen=True)
class IpcMpcConfig:
    """Configuration for :class:`IpcMpcLocalPlanner` (``direct_ipc``)."""

    mode_name: str = "direct_ipc"
    v_max: float = 0.15
    horizon: int = 20
    mpc_dt: float = 0.35
    envelope_safety: float = 0.58
    input_envelope_safety: float = 0.70
    dist_envelope_cap: float = DEFAULT_DIST_ENVELOPE_CAP
    # Cap coupled torque deduction and enforce a strictly positive force-envelope
    # residual floor so attitude PD torque spikes never zero out translational force.
    max_torque_deduction_ratio: float = 0.75
    min_residual_ratio: float = 0.25
    j_max: float = 0.15
    w_p: float = 12.0
    w_v: float = 4.0
    w_a: float = 1.0
    w_u: float = 0.5
    w_du: float = 0.2
    w_pN: float = 40.0
    w_vN: float = 15.0
    w_aN: float = 5.0
    w_s1: float = 1e3
    w_s2: float = 5e3
    # IP-01: Explicit SFC slack acceptance gate (m); reject heavily slacked QP solutions.
    max_accept_sfc_slack_m: float = 0.02
    osqp_eps: float = 5e-4
    osqp_max_iter: int = 4000
    osqp_time_limit_s: float = 0.10
    osqp_polish: bool = False
    horizon_guide_m: float = 3.5
    # IP-00: Pluggable SFC backend ("firi" default, "box", or "emvp") + explicit voxel half-res.
    sfc_backend: str = "firi"
    sfc_voxel_half_res_m: float = 0.025
    sfc_expand_m: float = 0.35
    sfc_influence_m: float = 0.90
    sfc_max_planes: int = 32
    sfc_plane_spacing_m: float = 0.15
    static_inflation_m: float = 0.15
    depth_inflation_m: float = 0.20
    sfc_rebuild_dist_m: float = 1.20
    sfc_boundary_margin_m: float = 0.06
    sfc_boundary_min_move_m: float = 0.15
    sfc_guide_tail_trigger_m: float = 1.00
    a_ref_brake: float = 0.015
    # H-6: Last-resort continuous clearance floors with physical margin
    # (0.100 m body radius + 0.025 m voxel half-res + >=0.055 m depth / >=0.035 m static margin).
    min_depth_clearance_m: float = 0.18
    sfc_interference_min_period_s: float = 0.2
    sfc_depth_min_period_s: float = 0.4
    sfc_depth_min_change: int = 30
    min_static_clearance_m: float = 0.16
    clearance_substep_m: float = 0.02
    # H-7: Subdivide each mpc_dt step into sub-knots for OSQP corridor enforcement.
    corridor_substeps: int = 2
    # v2.0 common platform toggles (all default OFF to preserve v1.0 direct_ipc bit-for-bit)
    clearance_aware_astar: bool = False
    clearance_preserving_shortcut: bool = False
    human_hard_floor_m: float = 0.0


def _default_box_force_envelope(
    f_max_axis=DEFAULT_F_MAX_AXIS_N,
) -> Tuple[np.ndarray, np.ndarray]:
    f = np.asarray(f_max_axis, dtype=float).reshape(3)
    H = np.vstack([np.eye(3, dtype=float), -np.eye(3, dtype=float)])
    h = np.concatenate([f, f]).astype(float)
    return H, h


def _project_accel_to_envelope(
    acc: np.ndarray,
    H_world: np.ndarray,
    h_env: np.ndarray,
    mass: float,
    margin: float = 0.995,
) -> np.ndarray:
    """Radially project acceleration into ``H_world @ (mass * acc) <= margin * h_env``."""
    a = np.asarray(acc, dtype=float).reshape(3)
    if not np.all(np.isfinite(a)):
        return np.zeros(3, dtype=float)
    if H_world is None or len(H_world) == 0 or mass <= 0.0:
        return a.copy()
    f = mass * a
    lhs = H_world @ f
    over = lhs > h_env
    if not np.any(over):
        return a.copy()
    alpha = 1.0
    for lv, rv in zip(lhs[over], h_env[over]):
        if rv <= 0.0:
            alpha = 0.0
        elif lv > 1e-12:
            alpha = min(alpha, margin * float(rv / lv))
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return (alpha * f) / float(mass)


def _truncate_polyline(wps: np.ndarray, max_len: float) -> np.ndarray:
    if len(wps) <= 1 or max_len <= 0.0:
        return wps
    out = [wps[0]]
    acc = 0.0
    for i in range(len(wps) - 1):
        seg = wps[i + 1] - wps[i]
        d = float(np.linalg.norm(seg))
        if d < 1e-9:
            continue
        if acc + d >= max_len:
            frac = (max_len - acc) / d
            out.append(wps[i] + frac * seg)
            break
        out.append(wps[i + 1])
        acc += d
    if len(out) < 2:
        out.append(wps[-1])
    return np.asarray(out, dtype=float)


def _slice_polyline_from(
    wps: np.ndarray, p0: np.ndarray, max_len: float
) -> Tuple[np.ndarray, bool]:
    """Slice ``wps`` starting near ``p0`` and extending forward up to ``max_len``."""
    if len(wps) < 2:
        return wps.copy(), True
    best_d2 = float("inf")
    best_seg = 0
    best_t = 0.0
    for i in range(len(wps) - 1):
        a = wps[i]
        ab = wps[i + 1] - a
        ab2 = float(np.dot(ab, ab))
        t = 0.0 if ab2 < 1e-12 else float(np.clip(np.dot(p0 - a, ab) / ab2, 0.0, 1.0))
        proj = a + t * ab
        d2 = float(np.dot(p0 - proj, p0 - proj))
        if d2 < best_d2:
            best_d2 = d2
            best_seg = i
            best_t = t

    proj = wps[best_seg] + best_t * (wps[best_seg + 1] - wps[best_seg])
    rem_pts: List[np.ndarray] = [p0.copy()]
    if float(np.linalg.norm(proj - p0)) > 0.03:
        rem_pts.append(proj)
    for idx in range(best_seg + 1, len(wps)):
        if float(np.linalg.norm(wps[idx] - rem_pts[-1])) > 1e-4:
            rem_pts.append(wps[idx].copy())
    if len(rem_pts) < 2:
        rem_pts.append(wps[-1].copy())

    rem_arr = np.asarray(rem_pts, dtype=float)
    full_rem_len = float(np.sum(np.linalg.norm(np.diff(rem_arr, axis=0), axis=1)))
    sliced = _truncate_polyline(rem_arr, max_len)
    reaches_end = full_rem_len <= max_len + 1e-4
    return sliced, reaches_end


class IpcMpcLocalPlanner:
    """Pure-Python IPC-MPC local planner calling ``sobits_intball2_gnc_cpp.solve_ipc_mpc``."""

    def __init__(
        self,
        route_points,
        goal,
        wrench_envelope: Optional[Tuple[np.ndarray, np.ndarray]],
        mass: float,
        config: Optional[IpcMpcConfig] = None,
        grid=None,
        bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        require_guide: bool = False,
        static_esdf: Any = None,
    ) -> None:
        import sobits_intball2_gnc_cpp as _cpp

        if not getattr(_cpp, "HAS_IPC_MPC", False):
            raise ImportError(
                "sobits_intball2_gnc_cpp was built without OSQP (HAS_IPC_MPC=False); "
                "rebuild with GNC_ENABLE_OSQP=ON/AUTO to use direct_ipc"
            )

        self._cpp = _cpp
        self._cfg = config if config is not None else IpcMpcConfig()
        self._static_esdf = static_esdf
        if self._cfg.sfc_backend not in VALID_SFC_BACKENDS:
            raise ValueError(
                "sfc_backend must be one of %s, got %r"
                % (VALID_SFC_BACKENDS, self._cfg.sfc_backend)
            )
        if (
            not np.isfinite(self._cfg.sfc_voxel_half_res_m)
            or self._cfg.sfc_voxel_half_res_m < 0.0
        ):
            raise ValueError("sfc_voxel_half_res_m must be finite and non-negative")
        if (
            not np.isfinite(self._cfg.max_accept_sfc_slack_m)
            or self._cfg.max_accept_sfc_slack_m < 0.0
        ):
            raise ValueError("max_accept_sfc_slack_m must be finite and non-negative")
        if (
            not np.isfinite(self._cfg.min_depth_clearance_m)
            or self._cfg.min_depth_clearance_m < 0.0
            or not np.isfinite(self._cfg.min_static_clearance_m)
            or self._cfg.min_static_clearance_m < 0.0
        ):
            raise ValueError(
                "min_depth_clearance_m and min_static_clearance_m must be finite and non-negative"
            )
        if (
            not np.isfinite(self._cfg.human_hard_floor_m)
            or self._cfg.human_hard_floor_m < 0.0
        ):
            raise ValueError("human_hard_floor_m must be finite and non-negative")
        if (
            not np.isfinite(self._cfg.static_inflation_m)
            or self._cfg.static_inflation_m < 0.0
            or not np.isfinite(self._cfg.depth_inflation_m)
            or self._cfg.depth_inflation_m < 0.0
        ):
            raise ValueError(
                "static_inflation_m and depth_inflation_m must be finite and non-negative"
            )
        if (
            not np.isfinite(self._cfg.clearance_substep_m)
            or self._cfg.clearance_substep_m <= 0.0
        ):
            raise ValueError("clearance_substep_m must be finite and positive")
        if self._cfg.v_max <= 0.0 or not np.isfinite(self._cfg.v_max):
            raise ValueError("v_max must be finite and positive")
        if self._cfg.horizon <= 0:
            raise ValueError("horizon must be positive")
        if self._cfg.mpc_dt <= 0.0 or not np.isfinite(self._cfg.mpc_dt):
            raise ValueError("mpc_dt must be finite and positive")
        if int(self._cfg.corridor_substeps) < 1:
            raise ValueError("corridor_substeps must be >= 1")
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
            self._cfg.max_torque_deduction_ratio < 0.0
            or not np.isfinite(self._cfg.max_torque_deduction_ratio)
        ):
            raise ValueError("max_torque_deduction_ratio must be finite and non-negative")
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

        # Global route polyline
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

        # Detour guide: without a grid the straight global route is used as-is,
        # which runs through an obstacle that appeared after the global plan.
        # Fail fast on partial grid/bounds, and when require_guide=True require
        # grid, bounds, and a >=2-point route so LocalGuide cannot stay None silently.
        if (grid is None) != (bounds is None):
            raise ValueError("grid and bounds must both be provided or both be None")
        if require_guide:
            missing = []
            if grid is None:
                missing.append("grid")
            if bounds is None:
                missing.append("bounds")
            if self._route_pts is None:
                missing.append("route_points (>= 2 points)")
            if missing:
                raise ValueError(
                    "IpcMpcLocalPlanner(require_guide=True) requires %s"
                    % ", ".join(missing)
                )
        self._guide: Optional[LocalGuide] = None
        if grid is not None and bounds is not None and self._route_pts is not None:
            self._guide = LocalGuide(
                self._route_pts,
                grid,
                bounds,
                LocalGuideConfig(
                    lookahead_m=float(self._cfg.horizon_guide_m),
                    clearance_aware_astar=bool(self._cfg.clearance_aware_astar),
                    clearance_preserving_shortcut=bool(self._cfg.clearance_preserving_shortcut),
                ),
            )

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
            H_def, h_def = _default_box_force_envelope()
            self._H_body_force = H_def
            self._H_body_torque = None
            self._h_true = np.ascontiguousarray(h_def, dtype=float)
            self._h_body = np.ascontiguousarray(
                h_def * float(self._cfg.envelope_safety), dtype=float
            )
            self._h_cap = np.ascontiguousarray(
                h_def * float(self._cfg.dist_envelope_cap), dtype=float
            )

        # Thread-safe SFC cache
        self._sfc_lock = threading.Lock()
        self._guide_wps: Optional[np.ndarray] = None
        self._guide_cumlen: Optional[np.ndarray] = None
        self._guide_is_final: bool = False
        self._corridors: Optional[List[Any]] = None
        self._sfc_halfspaces: List[Tuple[np.ndarray, np.ndarray]] = []
        self._last_p_seq: Optional[np.ndarray] = None
        self._last_sfc_t: float = -1e9
        self._last_sfc_pos: Optional[np.ndarray] = None
        self._last_sfc_depth_key: Optional[Tuple[Optional[int], Optional[float], int]] = None
        self._last_sfc_static_count: int = 0
        self._last_sfc_depth_count: int = 0
        self._last_point_set_inflations: List[float] = []
        self.n_sfc_builds: int = 0

        # Warm-start & attitude-torque estimation state
        self._last_U: Optional[np.ndarray] = None
        self.max_slack_m: float = 0.0
        self._last_quat: Optional[np.ndarray] = None
        self._last_solve_t: Optional[float] = None
        self._last_q_des: Optional[np.ndarray] = None

    def set_obstacle_grid(self, grid) -> None:
        """Swap the occupancy grid the detour guide reads."""
        if self._guide is not None:
            self._guide.grid = grid

    @property
    def predicted_positions(self) -> Optional[np.ndarray]:
        """Latest predicted horizon positions ``(N, 3)`` or ``None``."""
        return None if self._last_p_seq is None else self._last_p_seq.copy()

    @property
    def sfc_halfspaces(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Latest cached Safe Flight Corridor ``(A, b)`` halfspaces."""
        with self._sfc_lock:
            return list(self._sfc_halfspaces)

    @property
    def config(self) -> IpcMpcConfig:
        return self._cfg

    @property
    def corridors(self) -> List[Any]:
        with self._sfc_lock:
            return [] if self._corridors is None else list(self._corridors)

    @staticmethod
    def _depth_key(obs_snapshot: Any) -> Tuple[Optional[int], Optional[float], int]:
        if obs_snapshot is None:
            return (None, None, 0)
        ver = getattr(obs_snapshot, "version", None)
        ver_key = None if ver is None else int(ver)
        stamp = getattr(obs_snapshot, "depth_stamp", None)
        stamp_key: Optional[float] = None
        if stamp is not None:
            s_val = float(stamp)
            if math.isfinite(s_val):
                stamp_key = s_val
        raw_depth = getattr(obs_snapshot, "depth_points", None)
        n_depth = 0 if raw_depth is None else int(len(raw_depth))
        return (ver_key, stamp_key, n_depth)

    def _envelope_world(
        self,
        quat: np.ndarray,
        *,
        tau_est_body: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        q = np.asarray(quat, dtype=float).reshape(4)
        nq = float(np.linalg.norm(q))
        R = (
            np.eye(3)
            if (not np.isfinite(nq) or nq < 1e-12)
            else Rotation.from_quat(q / nq).as_matrix()
        )
        Hw = self._H_body_force @ R.T
        h = self._h_body.copy()
        if tau_est_body is not None and self._H_body_torque is not None:
            tau = np.asarray(tau_est_body, dtype=float).reshape(3)
            if np.all(np.isfinite(tau)):
                h_tau_raw = self._H_body_torque @ tau
                h_tau = np.minimum(
                    h_tau_raw,
                    float(self._cfg.max_torque_deduction_ratio) * self._h_true,
                )
                h_res_cap = np.maximum(0.0, self._h_cap - h_tau)
                h_floor = float(self._cfg.min_residual_ratio) * self._h_body
                h = np.maximum(h_floor, np.minimum(self._h_body, h_res_cap))
        scale = np.max(np.abs(Hw), axis=1)
        scale = np.where(scale > 1e-12, scale, 1.0)
        return (
            np.ascontiguousarray(Hw / scale[:, None], dtype=float),
            np.ascontiguousarray(h / scale, dtype=float),
        )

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

    def _closest_arclength_on_guide(
        self, p0: np.ndarray, wps: np.ndarray, cum: np.ndarray
    ) -> float:
        best_d2 = float("inf")
        best_s = 0.0
        for i in range(len(wps) - 1):
            a = wps[i]
            ab = wps[i + 1] - a
            ab2 = float(np.dot(ab, ab))
            t = 0.0 if ab2 < 1e-12 else float(np.clip(np.dot(p0 - a, ab) / ab2, 0.0, 1.0))
            proj = a + t * ab
            d2 = float(np.dot(p0 - proj, p0 - proj))
            if d2 < best_d2:
                best_d2 = d2
                best_s = float(cum[i]) + t * math.sqrt(ab2)
        return best_s

    @staticmethod
    def _sample_guide_at(
        s: float, wps: np.ndarray, cum: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        n_seg = len(wps) - 1
        total_len = float(cum[-1])
        if total_len < 1e-9 or n_seg <= 0:
            return wps[-1].copy(), np.zeros(3, dtype=float), 0
        s_c = float(np.clip(s, 0.0, total_len))
        idx = int(np.searchsorted(cum, s_c, side="right") - 1)
        idx = max(0, min(idx, n_seg - 1))
        seg_len = float(cum[idx + 1] - cum[idx])
        if seg_len < 1e-9:
            return wps[idx].copy(), np.zeros(3, dtype=float), idx
        frac = (s_c - float(cum[idx])) / seg_len
        pos = wps[idx] + frac * (wps[idx + 1] - wps[idx])
        tang = (wps[idx + 1] - wps[idx]) / seg_len
        return pos, tang, idx

    @staticmethod
    def _select_best_corridor_for_point(corridors: List[Any], p0: np.ndarray) -> List[Any]:
        """Select the single corridor segment with largest signed margin around ``p0``."""
        if len(corridors) <= 1:
            return list(corridors)
        best_idx = len(corridors) - 1
        best_margin = -float("inf")
        for idx, (lo, hi, planes) in enumerate(corridors):
            lo_arr = np.asarray(lo, dtype=float)
            hi_arr = np.asarray(hi, dtype=float)
            margin = float(min(np.min(p0 - lo_arr), np.min(hi_arr - p0)))
            for pt, normal in planes:
                n = np.asarray(normal, dtype=float)
                n_norm = float(np.linalg.norm(n))
                if n_norm < 1e-9:
                    continue
                sd = float(np.dot(n / n_norm, p0 - np.asarray(pt, dtype=float)))
                if sd < margin:
                    margin = sd
            if margin >= best_margin - 1e-9:
                best_margin = margin
                best_idx = idx
        return [corridors[best_idx]]

    def _near_corridor_boundary_locked(self, p0: np.ndarray) -> bool:
        if not self._corridors or self._guide_wps is None or self._guide_cumlen is None:
            return False
        s_curr = self._closest_arclength_on_guide(p0, self._guide_wps, self._guide_cumlen)
        _, _, seg_idx = self._sample_guide_at(s_curr, self._guide_wps, self._guide_cumlen)
        seg_idx = max(0, min(seg_idx, len(self._corridors) - 1))
        lo, hi, planes = self._corridors[seg_idx]
        lo_arr = np.asarray(lo, dtype=float)
        hi_arr = np.asarray(hi, dtype=float)
        margin = float(self._cfg.sfc_boundary_margin_m)
        if np.any(p0 < lo_arr + margin) or np.any(p0 > hi_arr - margin):
            return True
        for pt, normal in planes:
            n = np.asarray(normal, dtype=float)
            n_norm = float(np.linalg.norm(n))
            if n_norm < 1e-9:
                continue
            signed_dist = float(np.dot(n / n_norm, p0 - np.asarray(pt, dtype=float)))
            if signed_dist < margin:
                return True
        return False

    def _interferes(self, obs_snapshot: Any) -> bool:
        """True when the cached guide or last horizon passes a depth point too closely."""
        raw = getattr(obs_snapshot, "depth_points", None)
        if raw is None or len(raw) == 0 or self._guide_wps is None:
            return False
        probes = [self._guide_wps]
        for a, b in zip(self._guide_wps[:-1], self._guide_wps[1:]):
            n = max(1, int(np.ceil(float(np.linalg.norm(b - a)) / 0.10)))
            probes.append(a + (b - a) * (np.arange(1, n) / n)[:, None])
        if self._last_p_seq is not None:
            probes.append(self._last_p_seq)
        probe = np.vstack(probes)
        floor = float(self._cfg.depth_inflation_m)
        pts = np.asarray(raw, dtype=float).reshape(-1, 3)
        lo = probe.min(axis=0) - floor
        hi = probe.max(axis=0) + floor
        near = pts[np.all((pts >= lo) & (pts <= hi), axis=1)]
        if len(near) == 0:
            return False
        d, _ = cKDTree(near).query(probe)
        return bool(np.min(d) < floor)

    def _should_rebuild_sfc_locked(
        self, t_now: float, p0: np.ndarray, obs_snapshot: Any
    ) -> bool:
        if self._corridors is None or self._guide_wps is None or self._last_sfc_pos is None:
            return True
        key = self._depth_key(obs_snapshot)
        if key != self._last_sfc_depth_key:
            # A new depth frame arrives at camera rate; rebuilding for each one
            # starves the solve thread. Rebuild when the cached guide or the last
            # horizon runs into the new points, or when the cloud has changed a lot.
            since = t_now - self._last_sfc_t
            if since >= float(self._cfg.sfc_interference_min_period_s) and self._interferes(
                obs_snapshot
            ):
                return True
            last_n = 0 if self._last_sfc_depth_key is None else int(self._last_sfc_depth_key[2])
            if since >= float(self._cfg.sfc_depth_min_period_s) and abs(key[2] - last_n) >= max(
                int(self._cfg.sfc_depth_min_change), int(0.2 * last_n)
            ):
                return True
        moved_m = float(np.linalg.norm(p0 - self._last_sfc_pos))
        if moved_m >= float(self._cfg.sfc_rebuild_dist_m):
            return True
        if (
            moved_m >= float(self._cfg.sfc_boundary_min_move_m)
            and self._near_corridor_boundary_locked(p0)
        ):
            return True
        if (
            not self._guide_is_final
            and self._guide_cumlen is not None
            and (t_now - self._last_sfc_t) >= 0.5
        ):
            rem_guide = float(self._guide_cumlen[-1]) - self._closest_arclength_on_guide(
                p0, self._guide_wps, self._guide_cumlen
            )
            if rem_guide < float(self._cfg.sfc_guide_tail_trigger_m):
                return True
        return False

    def _detour_if_blocked(
        self,
        p0: np.ndarray,
        wps: np.ndarray,
        is_final: bool,
        obs_snapshot: Any = None,
    ) -> Tuple[np.ndarray, bool]:
        """Replace ``wps`` by a local A* detour when it crosses inflated occupancy or lacks clearance."""
        guide = self._guide
        clearance_mode = bool(
            self._cfg.clearance_aware_astar or self._cfg.clearance_preserving_shortcut
        )
        all_free = all(
            segment_is_free(a, b, guide.grid, guide.bounds)
            for a, b in zip(wps[:-1], wps[1:])
        )
        if all_free:
            if not clearance_mode:
                return wps, is_final
            depth_pts = getattr(obs_snapshot, "depth_points", None)
            static_pts = getattr(obs_snapshot, "static_points", None)
            depth_tree = guide._resolve_depth_tree(depth_pts)
            req_dyn = max(
                float(guide.config.shortcut_dynamic_margin_m),
                float(self._cfg.human_hard_floor_m),
                float(self._cfg.min_depth_clearance_m),
            )
            req_static = max(
                float(guide.config.shortcut_static_margin_m),
                float(self._cfg.min_static_clearance_m),
            )
            has_static = self._static_esdf is not None or (
                static_pts is not None
                and len(np.asarray(static_pts, dtype=float).reshape(-1, 3)) > 0
            )
            sufficient_clearance = True
            for a, b in zip(wps[:-1], wps[1:]):
                if depth_tree is not None:
                    if guide._segment_dynamic_clearance(a, b, depth_tree) < req_dyn - 1e-9:
                        sufficient_clearance = False
                        break
                if has_static:
                    if (
                        guide._segment_static_clearance(
                            a, b, static_points=static_pts, static_esdf=self._static_esdf
                        )
                        < req_static - 1e-9
                    ):
                        sufficient_clearance = False
                        break
            if sufficient_clearance:
                return wps, is_final
        if clearance_mode:
            try:
                goal_pt, goal_is_final = guide.walked_goal(p0)
                depth_pts = getattr(obs_snapshot, "depth_points", None)
                static_pts = getattr(obs_snapshot, "static_points", None)
                detour = np.asarray(
                    guide.guide_waypoints(
                        p0,
                        goal_pt,
                        depth_points=depth_pts,
                        static_points=static_pts,
                        static_esdf=self._static_esdf,
                    ),
                    dtype=float,
                )
            except Exception:
                return wps, is_final
        else:
            goal_pt, goal_is_final = guide.walked_goal(p0)
            detour = np.asarray(guide.guide_waypoints(p0, goal_pt), dtype=float)
        cut = _truncate_polyline(detour, float(self._cfg.horizon_guide_m))
        full_len = float(np.sum(np.linalg.norm(np.diff(detour, axis=0), axis=1)))
        cut_len = float(np.sum(np.linalg.norm(np.diff(cut, axis=0), axis=1)))
        return cut, bool(goal_is_final and cut_len >= full_len - 1e-4)

    def _densify_horizon_probes(
        self,
        P: np.ndarray,
        *,
        V: Optional[np.ndarray] = None,
        A: Optional[np.ndarray] = None,
        U: Optional[np.ndarray] = None,
        dt_step: Optional[float] = None,
    ) -> np.ndarray:
        """Sub-sample inter-step segments to prevent discrete-knot pass-through (IP-M4)."""
        P_arr = np.asarray(P, dtype=float).reshape(-1, 3)
        if len(P_arr) < 2:
            return P_arr
        substep_m = float(self._cfg.clearance_substep_m)
        dt = float(self._cfg.mpc_dt if dt_step is None else dt_step)
        use_cubic = (
            V is not None
            and A is not None
            and U is not None
            and len(V) == len(P_arr)
            and len(A) == len(P_arr)
            and len(U) == len(P_arr) - 1
        )
        probes: List[np.ndarray] = [P_arr]
        for k in range(len(P_arr) - 1):
            a_pt = P_arr[k]
            b_pt = P_arr[k + 1]
            seg_len = float(np.linalg.norm(b_pt - a_pt))
            n_sub = max(4, int(math.ceil(seg_len / substep_m)))
            fracs = np.arange(1, n_sub, dtype=float) / float(n_sub)
            if use_cubic:
                tau = (dt * fracs)[:, None]
                pts_k = (
                    a_pt[None, :]
                    + tau * V[k][None, :]
                    + 0.5 * (tau ** 2) * A[k][None, :]
                    + (1.0 / 6.0) * (tau ** 3) * U[k][None, :]
                )
            else:
                pts_k = a_pt[None, :] + fracs[:, None] * (b_pt - a_pt)[None, :]
            probes.append(pts_k)
        return np.vstack(probes)

    def _check_horizon_clearance(
        self,
        P: np.ndarray,
        obs_snapshot: Any,
        *,
        V: Optional[np.ndarray] = None,
        A: Optional[np.ndarray] = None,
        U: Optional[np.ndarray] = None,
        dt_step: Optional[float] = None,
    ) -> bool:
        """Stop when the continuous solved horizon is closer to raw points than the minimum.

        Returns True if the nominal corridor margin was violated (even if above hard floor).
        """
        if obs_snapshot is None:
            return False
        probes = self._densify_horizon_probes(P, V=V, A=A, U=U, dt_step=dt_step)
        p_min = probes.min(axis=0)
        p_max = probes.max(axis=0)
        half_res = float(self._cfg.sfc_voxel_half_res_m)
        nominal_violated = False
        for name, floor, nom in (
            ("depth_points", float(self._cfg.min_depth_clearance_m), float(self._cfg.depth_inflation_m) + half_res),
            ("static_points", float(self._cfg.min_static_clearance_m), float(self._cfg.static_inflation_m) + half_res),
        ):
            raw = getattr(obs_snapshot, name, None)
            if raw is None or len(raw) == 0:
                continue
            pts = np.asarray(raw, dtype=float).reshape(-1, 3)
            query_pad = max(floor, nom)
            lo = p_min - query_pad
            hi = p_max + query_pad
            near = pts[np.all((pts >= lo) & (pts <= hi), axis=1)]
            if len(near) == 0:
                continue
            d, _ = cKDTree(near).query(probes)
            min_d = float(np.min(d))
            if min_d < floor:
                raise LocalPlanError(
                    "%s clearance %.3f m below %.3f m" % (name, min_d, floor)
                )
            if min_d < nom:
                nominal_violated = True
        return nominal_violated

    def _crop_obstacle_point_sets(
        self, wps: np.ndarray, obs_snapshot: Any
    ) -> Tuple[List[Tuple[np.ndarray, float]], int, int, List[float]]:
        """Crop depth and static clouds around ``wps`` with EMVP-safe pad >= 1.125 m (IP-00)."""
        max_infl = max(
            float(self._cfg.depth_inflation_m),
            float(self._cfg.static_inflation_m),
        )
        pad = max(
            float(self._cfg.sfc_influence_m)
            + max_infl
            + float(self._cfg.sfc_voxel_half_res_m),
            1.125,
        )
        bb_lo = wps.min(axis=0) - pad
        bb_hi = wps.max(axis=0) + pad
        point_sets: List[Tuple[np.ndarray, float]] = []
        n_depth_used = 0
        n_static_used = 0
        used_inflations: List[float] = []

        raw_depth = getattr(obs_snapshot, "depth_points", None)
        if raw_depth is not None and len(raw_depth) > 0:
            pts_d = np.asarray(raw_depth, dtype=float).reshape(-1, 3)
            mask_d = np.all((pts_d >= bb_lo) & (pts_d <= bb_hi), axis=1)
            if np.any(mask_d):
                sel_d = np.ascontiguousarray(pts_d[mask_d], dtype=float)
                point_sets.append((sel_d, float(self._cfg.depth_inflation_m)))
                n_depth_used = int(len(sel_d))
                used_inflations.append(float(self._cfg.depth_inflation_m))

        raw_static = getattr(obs_snapshot, "static_points", None)
        if raw_static is not None and len(raw_static) > 0:
            pts_s = np.asarray(raw_static, dtype=float).reshape(-1, 3)
            mask_s = np.all((pts_s >= bb_lo) & (pts_s <= bb_hi), axis=1)
            if np.any(mask_s):
                sel_s = np.ascontiguousarray(pts_s[mask_s], dtype=float)
                point_sets.append((sel_s, float(self._cfg.static_inflation_m)))
                n_static_used = int(len(sel_s))
                used_inflations.append(float(self._cfg.static_inflation_m))

        return point_sets, n_depth_used, n_static_used, used_inflations

    def _build_corridor_via_cpp(
        self,
        wps: np.ndarray,
        point_sets: List[Tuple[np.ndarray, float]],
        *,
        has_depth_layer: bool = False,
    ) -> List[Any]:
        if float(self._cfg.human_hard_floor_m) > 0.0 and hasattr(
            self._cpp, "build_corridor_planes"
        ):
            ok, _err, segs, _n_pl, _n_rel = self._cpp.build_corridor_planes(
                wps,
                point_sets,
                corridor_expand_m=float(self._cfg.sfc_expand_m),
                influence_m=float(self._cfg.sfc_influence_m),
                max_planes=int(self._cfg.sfc_max_planes),
                plane_spacing_m=float(self._cfg.sfc_plane_spacing_m),
                inside_policy="relax_skip",
                sfc_backend=str(self._cfg.sfc_backend),
                voxel_half_res_m=float(self._cfg.sfc_voxel_half_res_m),
                human_hard_floor_m=float(self._cfg.human_hard_floor_m),
                human_layer_index=(0 if has_depth_layer else -1),
                min_safe_clearance_m=float(self._cfg.min_static_clearance_m),
            )
        else:
            ok, _err, segs, _n_pl, _n_rel = self._cpp.build_ipc_corridor_planes(
                wps,
                point_sets,
                corridor_expand_m=float(self._cfg.sfc_expand_m),
                influence_m=float(self._cfg.sfc_influence_m),
                max_planes=int(self._cfg.sfc_max_planes),
                plane_spacing_m=float(self._cfg.sfc_plane_spacing_m),
                inside_policy="relax_skip",
                sfc_backend=str(self._cfg.sfc_backend),
                voxel_half_res_m=float(self._cfg.sfc_voxel_half_res_m),
                min_safe_clearance_m=float(self._cfg.min_static_clearance_m),
            )
        if not ok or len(segs) != len(wps) - 1:
            # Solving without corridors would ignore every obstacle.
            raise LocalPlanError("corridor build failed: %s" % (_err,))
        return list(segs)

    def _rebuild_sfc_locked(
        self, t_now: float, p0: np.ndarray, obs_snapshot: Any
    ) -> None:
        if self._route_pts is not None and len(self._route_pts) >= 2:
            wps, reaches_end = _slice_polyline_from(
                self._route_pts, p0, float(self._cfg.horizon_guide_m)
            )
            is_final = bool(
                reaches_end or float(np.linalg.norm(wps[-1] - self._goal)) <= 0.15
            )
        else:
            wps = np.vstack([p0, self._goal])
            is_final = True

        # Deduplicate degenerate segments
        dedup = [wps[0]]
        for pt in wps[1:]:
            if float(np.linalg.norm(pt - dedup[-1])) > 1e-4:
                dedup.append(pt)
        if len(dedup) < 2:
            dedup.append(self._goal.copy())
        wps = np.asarray(dedup, dtype=float)
        if self._guide is not None:
            wps, is_final = self._detour_if_blocked(p0, wps, is_final, obs_snapshot=obs_snapshot)

        corridors: List[Any] = []
        n_static_used = 0
        n_depth_used = 0
        used_inflations: List[float] = []
        has_valid_seg = float(np.linalg.norm(wps[-1] - wps[0])) > 1e-4

        if obs_snapshot is not None:
            if has_valid_seg:
                point_sets, n_depth_used, n_static_used, used_inflations = (
                    self._crop_obstacle_point_sets(wps, obs_snapshot)
                )
                # Always build fresh corridors along the current waypoints (including
                # point_sets == [] in open space, which creates finite AABB bounds
                # around wps instead of staying pinned to a stale cached corridor).
                corridors = self._build_corridor_via_cpp(
                    wps, point_sets, has_depth_layer=(n_depth_used > 0)
                )
                if not corridors and self._corridors:
                    # IP-M2: Preserve best cached corridor only on degenerate empty return.
                    corridors = self._select_best_corridor_for_point(self._corridors, p0)
                    n_static_used = self._last_sfc_static_count
                    n_depth_used = self._last_sfc_depth_count
                    used_inflations = list(self._last_point_set_inflations)
            else:
                # IP-M2: Near goal (degenerate segment <= 1e-4 m), preserve the last valid
                # corridor containing p0 or build a local hold corridor around p0 instead of
                # caching corridors=[] and wiping all SFC constraints.
                if self._corridors:
                    corridors = self._select_best_corridor_for_point(self._corridors, p0)
                    n_static_used = self._last_sfc_static_count
                    n_depth_used = self._last_sfc_depth_count
                    used_inflations = list(self._last_point_set_inflations)
                else:
                    hold_wps = np.vstack(
                        [
                            p0 - np.array([1e-3, 0.0, 0.0], dtype=float),
                            p0 + np.array([1e-3, 0.0, 0.0], dtype=float),
                        ]
                    )
                    point_sets, n_depth_used, n_static_used, used_inflations = (
                        self._crop_obstacle_point_sets(hold_wps, obs_snapshot)
                    )
                    corridors = self._build_corridor_via_cpp(
                        hold_wps, point_sets, has_depth_layer=(n_depth_used > 0)
                    )
        elif not has_valid_seg and self._corridors:
            corridors = self._select_best_corridor_for_point(self._corridors, p0)
            n_static_used = self._last_sfc_static_count
            n_depth_used = self._last_sfc_depth_count
            used_inflations = list(self._last_point_set_inflations)

        diffs = np.diff(wps, axis=0)
        seg_lens = np.linalg.norm(diffs, axis=1)
        cumlen = np.concatenate([[0.0], np.cumsum(seg_lens)])

        self._guide_wps = wps
        self._guide_cumlen = cumlen
        self._guide_is_final = bool(is_final)
        self._corridors = corridors
        self._sfc_halfspaces = corridor_segments_to_halfspaces(corridors)
        self._last_sfc_t = float(t_now)
        self._last_sfc_pos = p0.copy()
        self._last_sfc_depth_key = self._depth_key(obs_snapshot)
        self._last_sfc_static_count = n_static_used
        self._last_sfc_depth_count = n_depth_used
        self._last_point_set_inflations = used_inflations
        self.n_sfc_builds += 1

    def _remaining_global_distance(self, p0: np.ndarray) -> float:
        if self._route_pts is None or self._route_s is None or len(self._route_s) < 2:
            return float(np.linalg.norm(self._goal - p0))
        s_now = self._closest_arclength_on_guide(p0, self._route_pts, self._route_s)
        return max(0.0, float(self._route_s[-1] - s_now))

    def _build_reference(
        self,
        p0: np.ndarray,
        v0: np.ndarray,
        wps: np.ndarray,
        cumlen: np.ndarray,
        guide_is_final: bool,
        n_corridors: int,
        horizon_steps: Optional[int] = None,
        step_dt: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        N = int(self._cfg.horizon if horizon_steps is None else horizon_steps)
        dt = float(self._cfg.mpc_dt if step_dt is None else step_dt)
        total_len = float(cumlen[-1])
        s_curr = self._closest_arclength_on_guide(p0, wps, cumlen)
        rem_global = self._remaining_global_distance(p0)

        p_ref = np.zeros((N, 3), dtype=float)
        v_ref = np.zeros((N, 3), dtype=float)
        seg_indices: List[int] = []

        _, tang0, _ = self._sample_guide_at(s_curr, wps, cumlen)
        v_curr = float(np.clip(np.dot(v0, tang0), 0.0, self._cfg.v_max))
        a_brake = max(1e-4, float(self._cfg.a_ref_brake))

        s_k = s_curr
        for k in range(N):
            rem_guide = max(0.0, total_len - s_k)
            rem_goal = max(0.0, rem_global - (s_k - s_curr))
            v_stop = math.sqrt(2.0 * a_brake * rem_goal)
            v_des_k = min(float(self._cfg.v_max), v_stop)
            max_dv = a_brake * dt
            if v_des_k > v_curr + max_dv:
                v_curr = v_curr + max_dv
            elif v_des_k < v_curr - max_dv:
                v_curr = max(0.0, v_curr - max_dv)
            else:
                v_curr = v_des_k

            s_k = min(total_len, s_k + v_curr * dt)
            pt, tang, seg_idx = self._sample_guide_at(s_k, wps, cumlen)
            if guide_is_final and (total_len - s_k) < 1e-4:
                p_ref[k] = self._goal.copy()
                v_ref[k] = np.zeros(3, dtype=float)
            else:
                p_ref[k] = pt
                v_ref[k] = tang * v_curr if rem_guide > 1e-4 else np.zeros(3, dtype=float)
            if n_corridors > 0:
                seg_indices.append(max(0, min(seg_idx, n_corridors - 1)))

        return p_ref, v_ref, seg_indices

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
        """Solve one IPC-MPC step and return a :class:`DirectForcePlan`."""
        del shift_s
        pos_arr = np.asarray(pos, dtype=float).reshape(3)
        vel_arr = np.asarray(vel, dtype=float).reshape(3)
        quat_arr = np.asarray(quat, dtype=float).reshape(4)
        a_prev_arr = np.asarray(a_prev, dtype=float).reshape(3)

        with self._sfc_lock:
            if initial or self._should_rebuild_sfc_locked(float(t_now), pos_arr, obs_snapshot):
                self._rebuild_sfc_locked(float(t_now), pos_arr, obs_snapshot)
            wps = self._guide_wps.copy()
            cumlen = self._guide_cumlen.copy()
            guide_is_final = bool(self._guide_is_final)
            corridors = list(self._corridors) if self._corridors else []
            sfc_halfspaces = list(self._sfc_halfspaces)
            n_sfc_builds = int(self.n_sfc_builds)
            n_static_pts = int(self._last_sfc_static_count)
            n_depth_pts = int(self._last_sfc_depth_count)

        sub_steps = int(self._cfg.corridor_substeps)
        if sub_steps < 1:
            raise LocalPlanError(f"corridor_substeps must be >= 1, got {sub_steps}")
        N_out = int(self._cfg.horizon)
        N_sub = N_out * sub_steps
        dt_sub = float(self._cfg.mpc_dt) / float(sub_steps)
        w_stage_scale = 1.0 / float(sub_steps)

        p_ref, v_ref, seg_indices = self._build_reference(
            pos_arr,
            vel_arr,
            wps,
            cumlen,
            guide_is_final,
            len(corridors),
            horizon_steps=N_sub,
            step_dt=dt_sub,
        )
        # Keep the multi-second OSQP horizon on the un-subtracted inner envelope
        # (matching bench); apply instantaneous 6-DoF torque coupling + residual floor to a_seq[0].
        H_world, h_env = self._envelope_world(quat_arr, tau_est_body=None)
        a0 = _project_accel_to_envelope(a_prev_arr, H_world, h_env, self._mass)

        if (
            not initial
            and self._last_U is not None
            and len(self._last_U) == N_sub
        ):
            warm_u: Optional[np.ndarray] = np.vstack(
                [self._last_U[sub_steps:], np.zeros((sub_steps, 3), dtype=float)]
            )
        else:
            warm_u = None

        t0 = time.perf_counter()
        res = self._cpp.solve_ipc_mpc(
            p0=pos_arr,
            v0=vel_arr,
            a0=a0,
            p_ref=p_ref,
            v_ref=v_ref,
            corridors=corridors,
            seg_indices=seg_indices if corridors else [],
            wrench_H_world=H_world,
            wrench_h=h_env,
            dt=dt_sub,
            mass=self._mass,
            v_cap=float(self._cfg.v_max),
            j_max=float(self._cfg.j_max),
            w_p=float(self._cfg.w_p) * w_stage_scale,
            w_v=float(self._cfg.w_v) * w_stage_scale,
            w_a=float(self._cfg.w_a) * w_stage_scale,
            w_u=float(self._cfg.w_u) * w_stage_scale,
            w_du=float(self._cfg.w_du),
            w_pN=float(self._cfg.w_pN),
            w_vN=float(self._cfg.w_vN),
            w_aN=float(self._cfg.w_aN),
            w_s1=float(self._cfg.w_s1) * w_stage_scale,
            w_s2=float(self._cfg.w_s2) * w_stage_scale,
            eps=float(self._cfg.osqp_eps),
            max_iter=int(self._cfg.osqp_max_iter),
            time_limit_s=float(self._cfg.osqp_time_limit_s),
            polish=bool(self._cfg.osqp_polish),
            warm_start_u=warm_u,
            max_accept_sfc_slack_m=float(self._cfg.max_accept_sfc_slack_m),
        )
        solve_s = time.perf_counter() - t0

        if not bool(res.get("success", False)):
            self._last_U = None
            raise LocalPlanError(
                "solve_ipc_mpc failed (status=%s)" % res.get("status", "unknown")
            )

        max_sfc_slack = float(res.get("max_sfc_slack", res.get("max_slack", 0.0)))
        if (
            not math.isfinite(max_sfc_slack)
            or max_sfc_slack > float(self._cfg.max_accept_sfc_slack_m)
        ):
            self._last_U = None
            raise LocalPlanError(
                "SFC slack %.4f m exceeds max_accept_sfc_slack_m %.4f m"
                % (max_sfc_slack, float(self._cfg.max_accept_sfc_slack_m))
            )

        P = np.asarray(res["P"], dtype=float)
        V = np.asarray(res["V"], dtype=float)
        A = np.asarray(res["A"], dtype=float)
        U = np.asarray(res["U"], dtype=float)
        if not (
            np.all(np.isfinite(P))
            and np.all(np.isfinite(V))
            and np.all(np.isfinite(A))
            and np.all(np.isfinite(U))
        ):
            self._last_U = None
            raise LocalPlanError("solve_ipc_mpc returned non-finite trajectory")

        if (
            len(P) != N_sub + 1
            or len(V) != N_sub + 1
            or len(A) != N_sub + 1
            or len(U) != N_sub
        ):
            self._last_U = None
            raise LocalPlanError(
                "solve_ipc_mpc returned unexpected trajectory shape "
                "(expected N_sub=%d, got len(P)=%d, len(V)=%d, len(A)=%d, len(U)=%d)"
                % (N_sub, len(P), len(V), len(A), len(U))
            )
        try:
            nominal_violated = self._check_horizon_clearance(
                P, obs_snapshot, V=V, A=A, U=U, dt_step=dt_sub
            )
        except LocalPlanError:
            self._last_U = None
            raise

        # Step-average acceleration matches (V[k+1] - V[k]) / dt identically and
        # remains inside the convex thrust envelope at every step.
        a_sub = 0.5 * (A[:-1] + A[1:])
        if sub_steps > 1:
            P_out = P[::sub_steps]
            V_out = V[::sub_steps]
            a_seq = a_sub.reshape(N_out, sub_steps, 3).mean(axis=1)
        else:
            P_out = P
            V_out = V
            a_seq = a_sub

        if len(a_seq) > 0:
            v_des_hint = V_out[min(1, len(V_out) - 1)] if len(V_out) > 0 else vel_arr
            tau_body = (
                tau_est_body
                if tau_est_body is not None
                else self._estimate_tau_body(
                    pos_arr, vel_arr, quat_arr, v_des_hint, t_now, initial
                )
            )
            if tau_body is not None:
                H_c, h_c = self._envelope_world(quat_arr, tau_est_body=tau_body)
                a_seq[0] = _project_accel_to_envelope(a_seq[0], H_c, h_c, self._mass)

        self._last_U = U.copy()
        self._last_p_seq = P_out.copy()
        max_slack = float(res.get("max_slack", max_sfc_slack))
        self.max_slack_m = max(self.max_slack_m, max_sfc_slack)

        return DirectForcePlan(
            p_seq=P_out,
            v_seq=V_out,
            a_seq=a_seq,
            dt=float(self._cfg.mpc_dt),
            t_solve=float(t_now),
            collided=False,
            sfc_halfspaces=sfc_halfspaces,
            sfc_version=n_sfc_builds,
            info={
                "mode": self._cfg.mode_name,
                "sfc_backend": self._cfg.sfc_backend,
                "solve_s": solve_s,
                "solve_time_ms": float(res.get("solve_time_ms", solve_s * 1e3)),
                "status": str(res.get("status", "")),
                "max_slack": max_slack,
                "max_sfc_slack": max_sfc_slack,
                "nominal_margin_violated": bool(nominal_violated),
                "corridor_substeps": sub_steps,
                "n_corridors": int(len(corridors)),
                "n_sfc_builds": n_sfc_builds,
                "n_static_points": n_static_pts,
                "n_depth_points": n_depth_pts,
            },
        )

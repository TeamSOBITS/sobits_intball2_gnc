#!/usr/bin/env python3
"""Pure-Python (rclpy-free) IPC-MPC local planner backed by C++17 OSQP bindings.

Wraps ``sobits_intball2_gnc_cpp.solve_ipc_mpc`` and
``sobits_intball2_gnc_cpp.build_corridor_planes`` for ``direct_ipc`` on top of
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
    DirectForcePlan,
)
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
    osqp_eps: float = 5e-4
    osqp_max_iter: int = 4000
    osqp_time_limit_s: float = 0.06
    osqp_polish: bool = False
    horizon_guide_m: float = 3.5
    sfc_expand_m: float = 0.35
    sfc_influence_m: float = 0.90
    sfc_max_planes: int = 16
    sfc_plane_spacing_m: float = 0.15
    static_inflation_m: float = 0.15
    depth_inflation_m: float = 0.20
    sfc_rebuild_dist_m: float = 1.20
    sfc_boundary_margin_m: float = 0.06
    sfc_boundary_min_move_m: float = 0.15
    sfc_guide_tail_trigger_m: float = 1.00
    a_ref_brake: float = 0.015
    # Last-resort stop: the solved horizon must keep this far from the raw points.
    min_depth_clearance_m: float = 0.12
    sfc_interference_min_period_s: float = 0.2
    sfc_depth_min_period_s: float = 0.4
    sfc_depth_min_change: int = 30
    min_static_clearance_m: float = 0.05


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
    ) -> None:
        import sobits_intball2_gnc_cpp as _cpp

        if not getattr(_cpp, "HAS_IPC_MPC", False):
            raise ImportError(
                "sobits_intball2_gnc_cpp was built without OSQP (HAS_IPC_MPC=False); "
                "rebuild with GNC_ENABLE_OSQP=ON/AUTO to use direct_ipc"
            )

        self._cpp = _cpp
        self._cfg = config if config is not None else IpcMpcConfig()
        if self._cfg.v_max <= 0.0 or not np.isfinite(self._cfg.v_max):
            raise ValueError("v_max must be finite and positive")
        if self._cfg.horizon <= 0:
            raise ValueError("horizon must be positive")
        if self._cfg.mpc_dt <= 0.0 or not np.isfinite(self._cfg.mpc_dt):
            raise ValueError("mpc_dt must be finite and positive")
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
        self._guide: Optional[LocalGuide] = None
        if grid is not None and bounds is not None and self._route_pts is not None:
            self._guide = LocalGuide(
                self._route_pts,
                grid,
                bounds,
                LocalGuideConfig(lookahead_m=float(self._cfg.horizon_guide_m)),
            )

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
            H_def, h_def = _default_box_force_envelope()
            self._H_body_force = H_def
            self._h_body = h_def * float(self._cfg.envelope_safety)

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

        # Warm-start state
        self._last_U: Optional[np.ndarray] = None
        self.max_slack_m: float = 0.0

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

    def _envelope_world(self, quat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        q = np.asarray(quat, dtype=float).reshape(4)
        nq = float(np.linalg.norm(q))
        R = (
            np.eye(3)
            if (not np.isfinite(nq) or nq < 1e-12)
            else Rotation.from_quat(q / nq).as_matrix()
        )
        Hw = self._H_body_force @ R.T
        h = self._h_body.copy()
        scale = np.max(np.abs(Hw), axis=1)
        scale = np.where(scale > 1e-12, scale, 1.0)
        return (
            np.ascontiguousarray(Hw / scale[:, None], dtype=float),
            np.ascontiguousarray(h / scale, dtype=float),
        )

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
        self, p0: np.ndarray, wps: np.ndarray, is_final: bool
    ) -> Tuple[np.ndarray, bool]:
        """Replace ``wps`` by a local A* detour when it crosses inflated occupancy."""
        guide = self._guide
        if all(
            segment_is_free(a, b, guide.grid, guide.bounds)
            for a, b in zip(wps[:-1], wps[1:])
        ):
            return wps, is_final
        goal_pt, goal_is_final = guide.walked_goal(p0)
        detour = np.asarray(guide.guide_waypoints(p0, goal_pt), dtype=float)
        cut = _truncate_polyline(detour, float(self._cfg.horizon_guide_m))
        full_len = float(np.sum(np.linalg.norm(np.diff(detour, axis=0), axis=1)))
        cut_len = float(np.sum(np.linalg.norm(np.diff(cut, axis=0), axis=1)))
        return cut, bool(goal_is_final and cut_len >= full_len - 1e-4)

    def _check_horizon_clearance(self, P: np.ndarray, obs_snapshot: Any) -> None:
        """Stop when the solved horizon is closer to raw points than the minimum."""
        if obs_snapshot is None:
            return
        for name, floor in (
            ("depth_points", float(self._cfg.min_depth_clearance_m)),
            ("static_points", float(self._cfg.min_static_clearance_m)),
        ):
            raw = getattr(obs_snapshot, name, None)
            if raw is None or len(raw) == 0:
                continue
            pts = np.asarray(raw, dtype=float).reshape(-1, 3)
            lo = P.min(axis=0) - floor
            hi = P.max(axis=0) + floor
            near = pts[np.all((pts >= lo) & (pts <= hi), axis=1)]
            if len(near) == 0:
                continue
            d, _ = cKDTree(near).query(P)
            if float(np.min(d)) < floor:
                raise LocalPlanError(
                    "%s clearance %.3f m below %.3f m" % (name, float(np.min(d)), floor)
                )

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
            wps, is_final = self._detour_if_blocked(p0, wps, is_final)

        corridors: List[Any] = []
        n_static_used = 0
        n_depth_used = 0
        used_inflations: List[float] = []
        has_valid_seg = float(np.linalg.norm(wps[-1] - wps[0])) > 1e-4

        if obs_snapshot is not None and has_valid_seg:
            pad = float(self._cfg.sfc_influence_m) + 0.05
            bb_lo = wps.min(axis=0) - pad
            bb_hi = wps.max(axis=0) + pad
            point_sets = []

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

            if point_sets:
                ok, _err, segs, _n_pl, _n_rel = self._cpp.build_corridor_planes(
                    wps,
                    point_sets,
                    corridor_expand_m=float(self._cfg.sfc_expand_m),
                    influence_m=float(self._cfg.sfc_influence_m),
                    max_planes=int(self._cfg.sfc_max_planes),
                    plane_spacing_m=float(self._cfg.sfc_plane_spacing_m),
                    inside_policy="relax_skip",
                )
                if not ok or len(segs) != len(wps) - 1:
                    # Solving without corridors would ignore every obstacle.
                    raise LocalPlanError("corridor build failed: %s" % (_err,))
                corridors = list(segs)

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
    ) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        N = int(self._cfg.horizon)
        dt = float(self._cfg.mpc_dt)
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

        H_world, h_env = self._envelope_world(quat_arr)
        a0 = _project_accel_to_envelope(a_prev_arr, H_world, h_env, self._mass)

        if (
            not initial
            and self._last_U is not None
            and len(self._last_U) == int(self._cfg.horizon)
        ):
            warm_u: Optional[np.ndarray] = np.vstack(
                [self._last_U[1:], np.zeros((1, 3), dtype=float)]
            )
        else:
            warm_u = None

        p_ref, v_ref, seg_indices = self._build_reference(
            pos_arr, vel_arr, wps, cumlen, guide_is_final, len(corridors)
        )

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
            dt=float(self._cfg.mpc_dt),
            mass=self._mass,
            v_cap=float(self._cfg.v_max),
            j_max=float(self._cfg.j_max),
            w_p=float(self._cfg.w_p),
            w_v=float(self._cfg.w_v),
            w_a=float(self._cfg.w_a),
            w_u=float(self._cfg.w_u),
            w_du=float(self._cfg.w_du),
            w_pN=float(self._cfg.w_pN),
            w_vN=float(self._cfg.w_vN),
            w_aN=float(self._cfg.w_aN),
            w_s1=float(self._cfg.w_s1),
            w_s2=float(self._cfg.w_s2),
            eps=float(self._cfg.osqp_eps),
            max_iter=int(self._cfg.osqp_max_iter),
            time_limit_s=float(self._cfg.osqp_time_limit_s),
            polish=bool(self._cfg.osqp_polish),
            warm_start_u=warm_u,
        )
        solve_s = time.perf_counter() - t0

        if not bool(res.get("success", False)):
            self._last_U = None
            raise LocalPlanError(
                "solve_ipc_mpc failed (status=%s)" % res.get("status", "unknown")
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

        try:
            self._check_horizon_clearance(P, obs_snapshot)
        except LocalPlanError:
            self._last_U = None
            raise

        # Step-average acceleration matches (V[k+1] - V[k]) / dt identically and
        # remains inside the convex thrust envelope at every step.
        a_seq = 0.5 * (A[:-1] + A[1:])

        self._last_U = U.copy()
        self._last_p_seq = P.copy()
        max_slack = float(res.get("max_slack", 0.0))
        self.max_slack_m = max(self.max_slack_m, max_slack)

        return DirectForcePlan(
            p_seq=P,
            v_seq=V,
            a_seq=a_seq,
            dt=float(self._cfg.mpc_dt),
            t_solve=float(t_now),
            collided=False,
            sfc_halfspaces=sfc_halfspaces,
            sfc_version=n_sfc_builds,
            info={
                "mode": self._cfg.mode_name,
                "solve_s": solve_s,
                "solve_time_ms": float(res.get("solve_time_ms", solve_s * 1e3)),
                "status": str(res.get("status", "")),
                "max_slack": max_slack,
                "n_corridors": int(len(corridors)),
                "n_sfc_builds": n_sfc_builds,
                "n_static_points": n_static_pts,
                "n_depth_points": n_depth_pts,
            },
        )

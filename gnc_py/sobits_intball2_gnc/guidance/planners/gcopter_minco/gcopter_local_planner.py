#!/usr/bin/env python3
"""6-DoF GCOPTER-style MINCO + safe-flight-corridor one-shot local planner."""

from dataclasses import dataclass
import logging
import math
import time
from typing import Any, Optional

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.spatial import cKDTree
import sobits_intball2_gnc_cpp as _cpp

from sobits_intball2_gnc.common.dynamics.wrench_envelope import (
    project_force_to_wrench_envelope,
    wrench_usage,
)
from sobits_intball2_gnc.guidance.planners.common.local_guide import (
    LocalGuide,
    LocalGuideConfig,
)
from sobits_intball2_gnc.guidance.planners.common.local_plan import (
    LocalPlan,
    LocalPlanError,
    corridor_segments_to_halfspaces,
)
from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_trajectory import GcopterTrajectory


_logger = logging.getLogger(__name__)


HOLD_CLEARANCE_VIOLATED = "HOLD_CLEARANCE_VIOLATED"


class GcopterPlanError(LocalPlanError):
    """Raised when local GCOPTER planning fails without a reusable fallback tail."""


class _HoldClearanceViolated(GcopterPlanError):
    """Internal signal to return trajectory=None, failure_kind=HOLD_CLEARANCE_VIOLATED."""


_VALID_SFC_BACKENDS = ("box", "emvp", "firi")


@dataclass
class GcopterConfig:
    """Configuration for GcopterLocalPlanner (6-DoF adopted defaults)."""

    # Cost and quadrature weights (planner.py + base.py 6-DoF overrides)
    integral_res: int = 8
    rho_time: float = 1e-3
    w_pos: float = 1e4
    w_vel: float = 1e2
    w_acc: float = 1e2
    w_env: float = 10000.0
    smooth_pos: float = 1e-3
    smooth_vel: float = 1e-4
    smooth_acc: float = 1e-4

    # Route lookahead, local A* guide, and horizon truncation
    lookahead_m: float = 4.0
    horizon_m: float = 2.5
    min_seg_len_m: float = 0.35
    max_segments: int = 5
    goal_walk_max_m: float = 3.0
    goal_walk_step_m: float = 0.05

    # Corridor construction
    sfc_backend: str = "box"
    wall_inflation_m: float = 0.18
    corridor_expand_m: float = 0.35
    influence_m: float = 0.9
    max_planes: int = 32
    plane_spacing_m: float = 0.15

    # Solver and post-check
    max_iter: int = 30
    weight_scales: tuple[float, ...] = (10.0, 100.0)
    reject_colliding_plan: bool = True
    post_check_tol_m: float = 0.001
    allow_uninflated_start_escape: bool = True
    start_escape_max_m: float = 0.25
    start_escape_robot_radius_m: float = 0.10
    v_tail_ratio: float = 0.50
    dt_out: float = 0.02
    lbfgs_ftol: float = 1e-8
    lbfgs_g_epsilon: float = 1e-9
    t_min_s: float = 0.5
    t_max_s: float = 400.0

    # Tail reuse and goal hold
    reuse_vel_tol_mps: float = 0.02
    reuse_depth_clearance_m: float = 0.20
    reuse_static_clearance_m: float = 0.10
    regen_remaining_m: float = 1.2
    regen_remaining_s: float = 8.0
    goal_hold_tol_m: float = 0.05

    # Diagnostic reference for per-axis acceleration ratio
    a_max_axis: tuple[float, float, float] = (
        0.181 / 3.216,
        0.0996 / 3.216,
        0.122 / 3.216,
    )

    # Phase 1B toggles (all default OFF to preserve v1.0 replan_gcopter bit-for-bit)
    use_physical_stop_envelope: bool = False
    rho_stop: float = 0.88
    strict_hold_clearance: bool = False

    # Phase 2B toggles (all default OFF to preserve v1.0 replan_gcopter bit-for-bit)
    sfc_fallback_to_box: bool = False
    human_hard_floor_m: float = 0.0
    clearance_aware_astar: bool = False
    astar_static_weight: float = 1.0
    astar_static_radius_m: float = 0.50
    astar_dynamic_weight: float = 4.0
    astar_dynamic_radius_m: float = 0.80
    clearance_preserving_shortcut: bool = False
    shortcut_dynamic_margin_m: float = 0.40
    shortcut_static_margin_m: float = 0.30
    truncate_fix_stub: bool = False
    truncate_min_stub_len_m: float = 0.10

    # Phase 3B toggles (all default OFF to preserve v1.0 replan_gcopter bit-for-bit)
    low_speed_stretch_guard: bool = False
    guide_hysteresis_enabled: bool = False
    guide_hysteresis_improve_ratio: float = 0.18
    guide_reverse_cos_threshold: float = 0.0
    guide_reverse_penalty_weight: float = 1.5
    guide_reverse_penalty_radius_m: float = 0.60
    guide_reverse_min_speed_mps: float = 0.03

    # B1 overextension & goal overshoot guard (default OFF for v1.0 replan_gcopter bit-compatibility)
    overextension_guard: bool = False
    overext_time_ratio: float = 3.0
    overext_time_floor_s: float = 25.0
    overext_overshoot_final_m: float = 0.35
    overext_overshoot_mid_m: float = 0.50
    overext_min_chord_m: float = 0.30

    def __post_init__(self) -> None:
        if self.sfc_backend not in _VALID_SFC_BACKENDS:
            raise ValueError(
                f"sfc_backend must be one of {_VALID_SFC_BACKENDS}, got {self.sfc_backend!r}"
            )
        if not np.isfinite(self.rho_stop) or not (0.0 < float(self.rho_stop) <= 1.0):
            raise ValueError(
                f"rho_stop must be finite and in (0, 1], got {self.rho_stop!r}"
            )
        for name in (
            "overext_time_ratio",
            "overext_time_floor_s",
            "overext_overshoot_final_m",
            "overext_overshoot_mid_m",
            "overext_min_chord_m",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {getattr(self, name)!r}")
        if float(self.overext_time_ratio) < 1.0:
            raise ValueError(
                f"overext_time_ratio must be >= 1.0, got {self.overext_time_ratio!r}"
            )
        for name in (
            "overext_time_floor_s",
            "overext_overshoot_final_m",
            "overext_overshoot_mid_m",
            "overext_min_chord_m",
        ):
            if float(getattr(self, name)) <= 0.0:
                raise ValueError(f"{name} must be > 0.0, got {getattr(self, name)!r}")


GcopterPlan = LocalPlan


def _basis(t: float, order: int) -> np.ndarray:
    r = np.zeros(6, dtype=float)
    for k in range(order, 6):
        coef = 1.0
        for m in range(order):
            coef *= k - m
        r[k] = coef * (t ** (k - order))
    return r


def _minco_system(times: np.ndarray):
    n = len(times)
    N = 6 * n
    A = np.zeros((N, N), dtype=float)
    q_rows = []
    row = 0
    for order in (0, 1, 2):
        A[row, 0:6] = _basis(0.0, order)
        row += 1
    for j in range(n - 1):
        Tj = float(times[j])
        blk_l = slice(6 * j, 6 * j + 6)
        blk_r = slice(6 * (j + 1), 6 * (j + 1) + 6)
        rl = row
        A[row, blk_l] = _basis(Tj, 0)
        row += 1
        rr = row
        A[row, blk_r] = _basis(0.0, 0)
        row += 1
        q_rows.append((rl, rr))
        for order in (1, 2, 3, 4):
            A[row, blk_l] = _basis(Tj, order)
            A[row, blk_r] = -_basis(0.0, order)
            row += 1
    for order in (0, 1, 2):
        A[row, 6 * (n - 1):6 * n] = _basis(float(times[-1]), order)
        row += 1
    return A, q_rows


def _minco_coeffs_vtail(points, times, v0=None, v_tail=None, a0=None) -> np.ndarray:
    """Solve quintic MINCO coefficients for given points, segment times, and boundary v0/a0/v_tail."""
    n = len(times)
    A, q_rows = _minco_system(times)
    B = np.zeros((6 * n, 3), dtype=float)
    B[0] = points[0]
    if v0 is not None:
        B[1] = np.asarray(v0, dtype=float)
    if a0 is not None:
        B[2] = np.asarray(a0, dtype=float)
    for j, (rl, rr) in enumerate(q_rows):
        B[rl] = points[j + 1]
        B[rr] = points[j + 1]
    B[6 * n - 3] = points[-1]
    if v_tail is not None:
        B[6 * n - 2] = np.asarray(v_tail, dtype=float)
    lu = lu_factor(A, check_finite=False)
    c = lu_solve(lu, B, check_finite=False)
    return c.T.reshape(3, n, 6).transpose(1, 0, 2)


_MAX_SAMPLE_STEPS = 1_000_000


def _sample_times(duration: float, dt: float) -> np.ndarray:
    """Match planner.sample_coeffs timestamp grid."""
    if (
        not np.isfinite(duration)
        or not np.isfinite(dt)
        or duration <= 0.0
        or dt <= 0.0
        or duration > _MAX_SAMPLE_STEPS * dt
    ):
        raise GcopterPlanError(
            f"invalid sample grid parameters: duration={duration}, dt={dt}"
        )
    t = np.arange(0.0, duration, dt)
    if len(t) == 0 or duration - t[-1] > 1e-9:
        t = np.append(t, duration)
    else:
        t[-1] = duration
    return t


class GcopterLocalPlanner:
    """6-DoF GCOPTER corridor + MINCO one-cycle local planner."""

    def __init__(
        self,
        route,
        grid,
        bounds,
        wrench_envelope,
        mass: float,
        inertia: float,
        v_max: float,
        depth_inflation: float,
        config: Optional[GcopterConfig] = None,
        physical_wrench_envelope: Optional[Any] = None,
        static_esdf: Optional[Any] = None,
    ):
        self.config = GcopterConfig() if config is None else config
        cfg = self.config
        if cfg.sfc_backend not in _VALID_SFC_BACKENDS:
            raise ValueError(
                f"sfc_backend must be one of {_VALID_SFC_BACKENDS}, got {cfg.sfc_backend!r}"
            )
        self._static_esdf = static_esdf
        self._last_sfc_backend = str(cfg.sfc_backend)
        self._last_sfc_fallback_used = False
        guide_cfg = LocalGuideConfig(
            lookahead_m=cfg.lookahead_m,
            horizon_m=cfg.horizon_m,
            min_seg_len_m=cfg.min_seg_len_m,
            max_segments=cfg.max_segments,
            goal_walk_max_m=cfg.goal_walk_max_m,
            goal_walk_step_m=cfg.goal_walk_step_m,
            reuse_vel_tol_mps=cfg.reuse_vel_tol_mps,
            reuse_min_remaining_s=cfg.dt_out,
            tail_probe_dt_s=25.0 * cfg.dt_out,
            reuse_depth_clearance_m=cfg.reuse_depth_clearance_m,
            reuse_static_clearance_m=cfg.reuse_static_clearance_m,
            regen_remaining_m=cfg.regen_remaining_m,
            regen_remaining_s=cfg.regen_remaining_s,
            clearance_aware_astar=bool(cfg.clearance_aware_astar),
            astar_static_weight=float(cfg.astar_static_weight),
            astar_static_radius_m=float(cfg.astar_static_radius_m),
            astar_dynamic_weight=float(cfg.astar_dynamic_weight),
            astar_dynamic_radius_m=float(cfg.astar_dynamic_radius_m),
            clearance_preserving_shortcut=bool(cfg.clearance_preserving_shortcut),
            shortcut_dynamic_margin_m=float(cfg.shortcut_dynamic_margin_m),
            shortcut_static_margin_m=float(cfg.shortcut_static_margin_m),
            truncate_fix_stub=bool(cfg.truncate_fix_stub),
            truncate_min_stub_len_m=float(cfg.truncate_min_stub_len_m),
            guide_hysteresis_enabled=bool(cfg.guide_hysteresis_enabled),
            guide_hysteresis_improve_ratio=float(cfg.guide_hysteresis_improve_ratio),
            guide_reverse_cos_threshold=float(cfg.guide_reverse_cos_threshold),
            guide_reverse_penalty_weight=float(cfg.guide_reverse_penalty_weight),
            guide_reverse_penalty_radius_m=float(cfg.guide_reverse_penalty_radius_m),
            guide_reverse_min_speed_mps=float(cfg.guide_reverse_min_speed_mps),
        )
        self._guide = LocalGuide(route, grid, bounds, guide_cfg)
        self.route = self._guide.route
        self.bounds = self._guide.bounds

        env_F, env_g = wrench_envelope
        self._env_F = np.asarray(env_F, dtype=float)
        self._env_g = np.asarray(env_g, dtype=float)
        if (
            self._env_F.ndim != 2
            or self._env_F.shape[1] != 6
            or self._env_g.ndim != 1
            or self._env_F.shape[0] != self._env_g.shape[0]
            or self._env_F.shape[0] == 0
            or not (np.all(np.isfinite(self._env_F)) and np.all(np.isfinite(self._env_g)))
        ):
            raise ValueError("wrench_envelope must be finite (F (M, 6), g (M,)) with M > 0")

        self._phys_env_F: Optional[np.ndarray] = None
        self._phys_env_g: Optional[np.ndarray] = None
        if physical_wrench_envelope is not None:
            phys_F, phys_g = physical_wrench_envelope
            phys_F_arr = np.asarray(phys_F, dtype=float)
            phys_g_arr = np.asarray(phys_g, dtype=float)
            if (
                phys_F_arr.ndim != 2
                or phys_F_arr.shape[1] != 6
                or phys_g_arr.ndim != 1
                or phys_F_arr.shape[0] != phys_g_arr.shape[0]
                or phys_F_arr.shape[0] == 0
                or not (np.all(np.isfinite(phys_F_arr)) and np.all(np.isfinite(phys_g_arr)))
            ):
                raise ValueError(
                    "physical_wrench_envelope must be finite (F (M, 6), g (M,)) with M > 0"
                )
            self._phys_env_F = phys_F_arr
            self._phys_env_g = phys_g_arr

        self.mass = float(mass)
        self.inertia = float(inertia)
        self.v_max = float(v_max)
        self.depth_inflation = float(depth_inflation)
        if self.mass <= 0.0 or self.inertia <= 0.0 or self.v_max <= 0.0 or self.depth_inflation < 0.0:
            raise ValueError("mass, inertia, v_max must be > 0 and depth_inflation >= 0")

        self._a_max_axis = np.asarray(cfg.a_max_axis, dtype=float)

    def _active_grid(self, grid: Any = None):
        if grid is not None:
            return grid
        solve_grid = getattr(self, "_solve_grid", None)
        return self.grid if solve_grid is None else solve_grid

    @property
    def grid(self):
        return self._guide.grid

    @grid.setter
    def grid(self, value) -> None:
        self._guide.grid = value

    @staticmethod
    def _filter_depth_from_static(
        depth_pts: np.ndarray, static_pts: np.ndarray, resolution: float
    ) -> np.ndarray:
        """Exclude static-map points from depth cloud to avoid double wall inflation."""
        if len(depth_pts) == 0 or len(static_pts) == 0:
            return depth_pts
        tol = max(1.5 * float(resolution), 1e-6)
        d, _ = cKDTree(static_pts).query(depth_pts)
        return depth_pts[d > tol]

    def _build_polys(self, waypoints: np.ndarray, point_sets, *, grid: Any = None):
        cfg = self.config
        g = self._active_grid(grid)
        ps = [(np.asarray(item[0], dtype=float).reshape(-1, 3), float(item[1])) for item in point_sets]
        trees = [
            (cKDTree(pts), pts, infl, item[2] if len(item) > 2 else "")
            for (pts, infl), item in zip(ps, point_sets)
            if len(pts)
        ]
        half_res = 0.5 * float(g.resolution)
        world_lo, world_hi = self.bounds
        def _call_corridor(backend: str):
            kwargs = {
                "sfc_backend": str(backend),
                "voxel_half_res_m": half_res,
                "world_lo": np.asarray(world_lo, dtype=float),
                "world_hi": np.asarray(world_hi, dtype=float),
            }
            if float(cfg.human_hard_floor_m) > 0.0:
                kwargs["human_hard_floor_m"] = float(cfg.human_hard_floor_m)
                depth_indices = [
                    i for i, item in enumerate(point_sets)
                    if len(item) > 2 and item[2] == "depth"
                ]
                kwargs["human_layer_index"] = depth_indices[0] if depth_indices else -1
            static_indices = [
                i for i, item in enumerate(point_sets)
                if len(item) > 2 and item[2] == "static"
            ]
            if static_indices:
                kwargs["static_layer_index"] = static_indices[0]
                if bool(getattr(cfg, "allow_uninflated_start_escape", True)) and len(waypoints) >= 2:
                    robot_r = float(getattr(cfg, "start_escape_robot_radius_m", 0.10))
                    escape_max = float(getattr(cfg, "start_escape_max_m", 0.25))
                    tol = float(getattr(cfg, "post_check_tol_m", 0.001))
                    for tree, _pts, _infl, name in trees:
                        if name == "static":
                            d_p0, _ = tree.query(np.asarray(waypoints[0], dtype=float).reshape(3))
                            d_p0_f = float(d_p0)
                            if (robot_r - tol) <= d_p0_f <= (0.125 + 1e-6):
                                kwargs["start_escape_static_floor_m"] = robot_r
                                kwargs["start_escape_max_m"] = escape_max
                            break
            return _cpp.build_corridor_planes(
                np.asarray(waypoints, dtype=float),
                ps,
                float(cfg.corridor_expand_m),
                float(cfg.influence_m),
                int(cfg.max_planes),
                float(cfg.plane_spacing_m),
                "relax_skip",
                **kwargs,
            )

        used_backend = str(cfg.sfc_backend)
        fallback_used = False
        try:
            ok, err, segs, n_planes, n_relaxed = _call_corridor(used_backend)
        except RuntimeError as exc:
            if used_backend == "firi" and cfg.sfc_fallback_to_box:
                _logger.warning("FIRI corridor build raised (%s); falling back to box", exc)
                used_backend = "box"
                fallback_used = True
                ok, err, segs, n_planes, n_relaxed = _call_corridor("box")
            else:
                raise
        if not ok:
            if used_backend == "firi" and cfg.sfc_fallback_to_box:
                _logger.warning("FIRI corridor build failed (%s); falling back to box", err)
                used_backend = "box"
                fallback_used = True
                ok, err, segs, n_planes, n_relaxed = _call_corridor("box")
            if not ok:
                raise GcopterPlanError(err)
        self._last_sfc_backend = used_backend
        self._last_sfc_fallback_used = fallback_used

        corridors = []
        for lo, hi, pls in segs:
            lo_a = np.asarray(lo, dtype=float)
            hi_a = np.asarray(hi, dtype=float)
            rows = [
                [1.0, 0.0, 0.0, -hi_a[0]],
                [-1.0, 0.0, 0.0, lo_a[0]],
                [0.0, 1.0, 0.0, -hi_a[1]],
                [0.0, -1.0, 0.0, lo_a[1]],
                [0.0, 0.0, 1.0, -hi_a[2]],
                [0.0, 0.0, -1.0, lo_a[2]],
            ]
            for pt, nm in pls:
                nm_a = np.asarray(nm, dtype=float)
                pt_a = np.asarray(pt, dtype=float)
                rows.append([-nm_a[0], -nm_a[1], -nm_a[2], float(np.dot(nm_a, pt_a))])
            corridors.append(np.asarray(rows, dtype=float))
        return corridors, int(n_planes), int(n_relaxed), trees

    @staticmethod
    def _sample_jerk(coeffs: np.ndarray, times: np.ndarray, dt: float = 0.05) -> np.ndarray:
        """Sample jerk on the same uniform timestamp grid as _sample_times."""
        traj = GcopterTrajectory(coeffs, times)
        t = _sample_times(traj.duration, dt)
        return traj.sample_jerk_many(t)

    @staticmethod
    def _face_travel_frame(vel: np.ndarray) -> np.ndarray:
        """Build 3x3 face-travel rotation matrix R (world <- body) from velocity."""
        v = np.asarray(vel, dtype=float)
        v2 = float(v @ v)
        ex = v / np.sqrt(v2) if v2 > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=float)
        up = (
            np.array([0.0, 0.0, 1.0], dtype=float)
            if abs(ex[2]) <= 0.99
            else np.array([0.0, 1.0, 0.0], dtype=float)
        )
        ey = np.cross(up, ex)
        ey /= float(np.linalg.norm(ey))
        ez = np.cross(ex, ey)
        return np.column_stack([ex, ey, ez])

    def _clamp_acc_to_envelope(
        self, v0: np.ndarray, a0: np.ndarray, env_F: np.ndarray, env_g: np.ndarray
    ) -> np.ndarray:
        """Clamp world-frame acceleration a0 to the given body-frame wrench envelope."""
        a0_arr = np.asarray(a0, dtype=float)
        if a0_arr.shape != (3,) or not np.all(np.isfinite(a0_arr)):
            return np.zeros(3, dtype=float)
        if float(np.linalg.norm(a0_arr)) <= 1e-12:
            return np.zeros(3, dtype=float)
        R = self._face_travel_frame(v0)
        f_body = self.mass * (R.T @ a0_arr)
        f_proj = project_force_to_wrench_envelope(
            f_body,
            np.zeros(3, dtype=float),
            env_F,
            env_g,
        )
        return (R @ f_proj) / self.mass

    def _clamp_initial_acc(self, v0: np.ndarray, a0: np.ndarray) -> np.ndarray:
        """Clamp world-frame initial acceleration a0 to the body-frame wrench envelope."""
        return self._clamp_acc_to_envelope(v0, a0, self._env_F, self._env_g)

    def _check_overextension(
        self,
        pos: np.ndarray,
        duration: float,
        t0_sum: float,
        wps: np.ndarray,
        p0: np.ndarray,
        v0: np.ndarray,
        plan_end: np.ndarray,
        is_final: bool,
    ) -> None:
        """Reject trajectories with excessive time stretch or braking-compensated overshoot."""
        cfg = self.config
        t_budget = max(cfg.overext_time_floor_s, cfg.overext_time_ratio * t0_sum)
        if duration > t_budget:
            raise GcopterPlanError(
                f"gcopter overextension: time {duration:.2f}s > {t_budget:.2f}s "
                f"(t0_sum={t0_sum:.2f}s)"
            )

        seg_vec = plan_end - p0
        chord = float(np.linalg.norm(seg_vec))
        if chord < cfg.overext_min_chord_m:
            return

        axes = [("seg", seg_vec / chord)]
        if len(wps) >= 2:
            last_vec = wps[-1] - wps[-2]
            n_last = float(np.linalg.norm(last_vec))
            if n_last > 1e-6:
                axes.append(("last", last_vec / n_last))

        base = cfg.overext_overshoot_final_m if is_final else cfg.overext_overshoot_mid_m
        for axis_name, u in axes:
            os_m = max(0.0, float(np.max((pos - plan_end) @ u)))
            v_along = max(0.0, float(v0 @ u))
            a_brk = float(np.linalg.norm(self._clamp_initial_acc(v0, -u)))
            if a_brk <= 1e-4:
                a_brk = float(np.min(self._a_max_axis))
            allow = base + (v_along ** 2) / (2.0 * max(a_brk, 1e-6))
            if os_m > allow:
                raise GcopterPlanError(
                    f"gcopter overextension: overshoot axis={axis_name} "
                    f"{os_m:.3f}m > {allow:.3f}m "
                    f"(base={base:.3f}m, v_along={v_along:.3f}m/s, a_brk={a_brk:.4f}m/s^2)"
                )

    def _face_travel_wrench6(
        self,
        vel: np.ndarray,
        acc: np.ndarray,
        jrk: np.ndarray,
        v_eps: float = 0.05,
        low_speed_taper: bool = False,
    ) -> np.ndarray:
        # Vectorized form of minco_utils.hpp computeFaceTravelWrench6 (a per-sample
        # loop made each dense check cost ~0.2 s).
        vel = np.asarray(vel, dtype=float).reshape(-1, 3)
        acc = np.asarray(acc, dtype=float).reshape(-1, 3)
        jrk = np.asarray(jrk, dtype=float).reshape(-1, 3)
        v2 = np.einsum("ij,ij->i", vel, vel)
        vr2 = v2 + v_eps * v_eps
        moving = v2 > 1e-12
        ex = np.tile([1.0, 0.0, 0.0], (len(vel), 1))
        ex[moving] = vel[moving] / np.sqrt(v2[moving])[:, None]
        up = np.tile([0.0, 0.0, 1.0], (len(vel), 1))
        up[np.abs(ex[:, 2]) > 0.99] = [0.0, 1.0, 0.0]
        ey = np.cross(up, ex)
        ey /= np.linalg.norm(ey, axis=1)[:, None]
        ez = np.cross(ex, ey)
        R = np.stack([ex, ey, ez], axis=2)  # columns ex, ey, ez
        f_body = self.mass * np.einsum("nji,nj->ni", R, acc)
        vxa = np.cross(vel, acc)
        vxj = np.cross(vel, jrk)
        v_dot_a = np.einsum("ij,ij->i", vel, acc)
        alpha_w = vxj / vr2[:, None] - (2.0 * v_dot_a / (vr2 * vr2))[:, None] * vxa
        tau_body = self.inertia * np.einsum("nji,nj->ni", R, alpha_w)
        if low_speed_taper:
            # Below attitude_speed_threshold (~0.015-0.02 m/s), face_travel holds
            # attitude instead of tracking singular (v x j)/(v^2 + v_eps^2).
            # C^1 smoothstep taper over [0.015, 0.06] m/s prevents low-speed
            # angular-acceleration spikes during time stretching.
            spd = np.sqrt(np.maximum(v2, 0.0))
            v_lo = 0.015
            v_hi = max(float(v_eps), 0.06)
            u = np.clip((spd - v_lo) / max(v_hi - v_lo, 1e-6), 0.0, 1.0)
            taper = u * u * (3.0 - 2.0 * u)
            tau_body = tau_body * taper[:, None]
        return np.hstack([f_body, tau_body])

    def _check_trees_clearance(self, pos: np.ndarray, trees, *, grid: Any = None) -> bool:
        if not trees or len(pos) == 0:
            return True
        pos_arr = np.asarray(pos, dtype=float).reshape(-1, 3)
        g = self._active_grid(grid)
        half_res = 0.5 * float(g.resolution)
        tol = float(getattr(self.config, "post_check_tol_m", 0.001))
        allow_escape = bool(getattr(self.config, "allow_uninflated_start_escape", True))
        escape_limit = float(getattr(self.config, "start_escape_max_m", 0.25))
        robot_r = float(getattr(self.config, "start_escape_robot_radius_m", 0.10))
        human_floor = max(0.0, float(getattr(self.config, "human_hard_floor_m", 0.0)))

        tree_evals = []
        p0_in_inflated = False
        for tree, _pts, infl, name in trees:
            d, _ = tree.query(pos_arr)
            hr = 0.0 if name == "static" else half_res
            d_eff = np.asarray(d, dtype=float) - hr
            infl_f = float(infl)
            if name == "static":
                hard_floor = min(infl_f, robot_r)
            else:
                hard_floor = min(infl_f, robot_r + human_floor)
            if float(d_eff[0]) < infl_f - tol:
                p0_in_inflated = True
            tree_evals.append((d_eff, infl_f, hard_floor, name))

        # Normal start (or escape disabled): preserve strict clearance check on pos[1:] verbatim.
        if (not p0_in_inflated) or (not allow_escape):
            start_idx = 1 if len(pos_arr) > 1 else 0
            for d_eff, infl_f, _hf, _name in tree_evals:
                if float(np.min(d_eff[start_idx:])) < infl_f - tol:
                    return False
            return True

        # Start-escape prefix exception (mirroring reference_route.py):
        # pos[0] is inside the inflated band; allow monotonic escape within start_escape_max_m
        # while staying above the uninflated hard floor, then enforce strict clearance.
        for d_eff, _infl_f, hard_floor, _name in tree_evals:
            if float(d_eff[0]) < hard_floor - tol:
                return False
        if len(pos_arr) == 1:
            return False

        escaping = True
        s_curr = 0.0
        for k in range(1, len(pos_arr)):
            s_curr += float(np.linalg.norm(pos_arr[k] - pos_arr[k - 1]))
            if escaping:
                if all(float(d_eff[k]) >= infl_f - tol for d_eff, infl_f, _hf, _name in tree_evals):
                    escaping = False
                else:
                    if s_curr > escape_limit + 1e-9:
                        return False
                    for d_eff, infl_f, hard_floor, _name in tree_evals:
                        dk = float(d_eff[k])
                        if dk < hard_floor - tol:
                            return False
                        d_prev = float(d_eff[k - 1])
                        if (d_prev < infl_f - tol or dk < infl_f - tol) and dk < d_prev - tol:
                            return False
            else:
                for d_eff, infl_f, _hf, _name in tree_evals:
                    if float(d_eff[k]) < infl_f - tol:
                        return False

        return not escaping

    def _build_clearance_trees(
        self, p0_arr: np.ndarray, walls: np.ndarray, depth_arr: np.ndarray, *, grid: Any = None
    ):
        cfg = self.config
        g = self._active_grid(grid)
        lo_w = p0_arr - 3.0
        hi_w = p0_arr + 3.0
        static_near = (
            walls[np.all((walls >= lo_w) & (walls <= hi_w), axis=1)]
            if len(walls)
            else walls
        )
        depth_filtered = self._filter_depth_from_static(
            depth_arr, static_near, float(g.resolution)
        )
        point_sets = [
            (depth_filtered, self.depth_inflation, "depth"),
            (static_near, cfg.wall_inflation_m, "static"),
        ]
        return [
            (cKDTree(pts), pts, infl, name)
            for pts_raw, infl, name in point_sets
            for pts in (np.asarray(pts_raw, dtype=float).reshape(-1, 3),)
            if len(pts)
        ]

    def _build_hold_trajectory(
        self, p0_arr: np.ndarray, v0_arr: np.ndarray, trees, *, grid: Any = None
    ) -> tuple[GcopterTrajectory, np.ndarray]:
        cfg = self.config
        v_norm = float(np.linalg.norm(v0_arr))
        if v_norm <= 1e-4:
            hold_dur = max(float(cfg.dt_out), 0.5)
            hold_coeffs = np.zeros((1, 3, 6), dtype=float)
            hold_coeffs[0, :, 0] = p0_arr
            return GcopterTrajectory(hold_coeffs, np.array([hold_dur], dtype=float)), p0_arr

        a_dir = -v0_arr / v_norm
        if cfg.use_physical_stop_envelope and self._phys_env_F is not None and self._phys_env_g is not None:
            a_env_max = float(
                np.linalg.norm(
                    self._clamp_acc_to_envelope(
                        v0_arr, a_dir, self._phys_env_F, self._phys_env_g * float(cfg.rho_stop)
                    )
                )
            )
        else:
            a_env_max = float(np.linalg.norm(self._clamp_initial_acc(v0_arr, a_dir)))
        if a_env_max <= 1e-4:
            denom = float(np.max(np.abs(a_dir) / np.maximum(self._a_max_axis, 1e-9)))
            a_env_max = (1.0 / denom) if denom > 1e-9 else float(min(cfg.a_max_axis))

        def _make_brake(a_brake_val: float) -> tuple[GcopterTrajectory, np.ndarray]:
            a_val = max(1e-3, float(a_brake_val))
            dur = float(np.clip(v_norm / a_val, float(cfg.dt_out), 30.0))
            a_dec = -v0_arr / dur
            p_end = p0_arr + 0.5 * v0_arr * dur
            coeffs = np.zeros((1, 3, 6), dtype=float)
            coeffs[0, :, 0] = p0_arr
            coeffs[0, :, 1] = v0_arr
            coeffs[0, :, 2] = 0.5 * a_dec
            return GcopterTrajectory(coeffs, np.array([dur], dtype=float)), p_end

        hold_traj, p_stop = _make_brake(0.8 * a_env_max)
        t_samp = _sample_times(hold_traj.duration, 0.05)
        pos_samp, _, _ = hold_traj.sample_many(t_samp)
        if not self._check_trees_clearance(pos_samp, trees, grid=grid):
            hold_traj, p_stop = _make_brake(a_env_max)
            t_samp_max = _sample_times(hold_traj.duration, 0.05)
            pos_samp_max, _, _ = hold_traj.sample_many(t_samp_max)
            if not self._check_trees_clearance(pos_samp_max, trees, grid=grid):
                if cfg.strict_hold_clearance:
                    raise _HoldClearanceViolated(
                        "gcopter hold brake trajectory violates obstacle clearance even at max deceleration "
                        f"(a_env_max={a_env_max:.4f} m/s^2, v0={v_norm:.4f} m/s)"
                    )
                _logger.warning(
                    "gcopter hold brake trajectory violates obstacle clearance even at max deceleration "
                    "(a_env_max=%.4f m/s^2, v0=%.4f m/s)",
                    a_env_max,
                    v_norm,
                )
        return hold_traj, p_stop

    def _dense_check(self, coeffs: np.ndarray, times: np.ndarray, trees, v0: np.ndarray):
        traj = GcopterTrajectory(coeffs, times)
        t = _sample_times(traj.duration, 0.05)
        pos, vel, acc = traj.sample_many(t)
        jrk = traj.sample_jerk_many(t)
        clear_ok = self._check_trees_clearance(pos, trees)

        v_denom = max(float(self.v_max), float(np.linalg.norm(v0)))
        vel_m = vel[1:] if len(vel) > 1 else vel
        acc_m = acc[1:] if len(acc) > 1 else acc
        jrk_m = jrk[1:] if len(jrk) > 1 else jrk
        max_spd = float(np.linalg.norm(vel_m, axis=1).max())
        acc_ratio = float(np.max(np.abs(acc_m) / self._a_max_axis))

        if self.config.low_speed_stretch_guard:
            w6 = self._face_travel_wrench6(vel_m, acc_m, jrk_m, low_speed_taper=True)
        else:
            w6 = self._face_travel_wrench6(vel_m, acc_m, jrk_m)
        env_ratio = float(np.max(wrench_usage(self._env_F, self._env_g, w6)))

        # UNIFY_BODY_ENVELOPE=True: per-axis acc box does not gate dyn_ok.
        dyn_ok = max_spd <= v_denom + 2e-3 and env_ratio <= 1.02
        return clear_ok, dyn_ok, max_spd, acc_ratio, env_ratio

    def _tail_plan(
        self,
        tail_traj: Optional[GcopterTrajectory],
        active: Optional[GcopterPlan],
        goal_point: np.ndarray,
        reaches_goal: bool,
        waypoints: np.ndarray,
        v_tail: np.ndarray,
        n_depth_points: int,
        mode: str,
        status: str,
        t_solve: float,
        error: Optional[str] = None,
        has_valid_tail: Optional[bool] = None,
        failure_kind: Optional[str] = None,
    ) -> GcopterPlan:
        cfg = self.config
        info = {
            "mode": mode,
            "status": status,
            "sfc_backend": str(cfg.sfc_backend),
            "solve_s": float(time.perf_counter() - t_solve),
            "plan_duration_s": 0.0 if tail_traj is None else float(tail_traj.duration),
            "n_depth_points": int(n_depth_points),
            "goal_point": [float(x) for x in goal_point],
            "n_waypoints": int(len(waypoints)),
            "n_planes": int(active.info.get("n_planes", 0)) if active is not None else 0,
            # Tail/fallback plans perform no new corridor relaxation; do not
            # inherit active.info["n_relaxed"] (or per-layer counts) to avoid double-counting.
            "n_relaxed": 0,
            "weight_scale": active.info.get("weight_scale") if active is not None else None,
            "stretch_count": 0,
            "regen_remaining_m": float(
                active.info.get("regen_remaining_m", cfg.regen_remaining_m)
                if active is not None
                else cfg.regen_remaining_m
            ),
            "regen_remaining_s": float(
                active.info.get("regen_remaining_s", cfg.regen_remaining_s)
                if active is not None
                else cfg.regen_remaining_s
            ),
            "error": error,
            **({"primary_failure": error} if error else {}),
            **({"has_valid_tail": bool(has_valid_tail)} if has_valid_tail is not None else {}),
            **({"failure_kind": str(failure_kind)} if failure_kind else {}),
        }
        return GcopterPlan(
            trajectory=tail_traj,
            waypoints=waypoints.copy(),
            v_tail=v_tail.copy(),
            reaches_goal=bool(reaches_goal),
            reused=mode in ("reuse", "hold"),
            replan_failure=mode == "fallback",
            info=info,
            sfc_halfspaces=getattr(active, "sfc_halfspaces", None),
            failure_kind=failure_kind,
        )

    def plan(
        self,
        p0,
        v0,
        static_points,
        depth_points,
        active: Optional[GcopterPlan] = None,
        t_active: float = 0.0,
        a0: Optional[Any] = None,
    ) -> GcopterPlan:
        """Run one replanning cycle and return a GcopterPlan."""
        p0_arr = np.asarray(p0, dtype=float)
        v0_arr = np.asarray(v0, dtype=float)
        t_act = float(t_active)
        if p0_arr.shape != (3,) or v0_arr.shape != (3,):
            raise ValueError("p0 and v0 must have shape (3,)")
        if not (np.all(np.isfinite(p0_arr)) and np.all(np.isfinite(v0_arr)) and np.isfinite(t_act)):
            raise ValueError("p0, v0, and t_active must be finite")

        if a0 is not None:
            a0_raw = np.asarray(a0, dtype=float)
            if a0_raw.shape != (3,) or not np.all(np.isfinite(a0_raw)):
                raise ValueError("a0 must be a finite array of shape (3,)")
        elif active is not None and getattr(active, "trajectory", None) is not None:
            _, _, a0_raw = active.trajectory.sample(t_act)
        else:
            a0_raw = np.zeros(3, dtype=float)
        a0_arr = self._clamp_initial_acc(v0_arr, a0_raw)

        walls = np.asarray(static_points, dtype=float).reshape(-1, 3)
        depth_arr = np.asarray(depth_points, dtype=float).reshape(-1, 3)
        cfg = self.config
        t_solve = time.perf_counter()
        snap_fn = getattr(self._guide.grid, "snapshot", None)
        grid_snap = snap_fn() if callable(snap_fn) else self._guide.grid
        self._solve_grid = grid_snap

        tail_traj, reuse_reason = self._guide.reuse_tail(
            p0_arr, v0_arr, static_points, depth_arr, active, t_act, grid=grid_snap
        )
        if tail_traj is not None and active is not None:
            self._solve_grid = None
            return self._tail_plan(
                tail_traj,
                active,
                np.asarray(active.waypoints[-1], dtype=float),
                active.reaches_goal,
                active.waypoints,
                active.v_tail,
                len(depth_arr),
                mode="reuse",
                status="ok",
                t_solve=t_solve,
            )

        goal = self.route.points[-1]
        if reuse_reason == "tail-exhausted" and float(np.linalg.norm(p0_arr - goal)) <= cfg.goal_hold_tol_m:
            hold_coeffs = np.zeros((1, 3, 6), dtype=float)
            hold_coeffs[0, :, 0] = p0_arr
            hold_traj = GcopterTrajectory(hold_coeffs, np.array([cfg.dt_out], dtype=float))
            self._solve_grid = None
            return self._tail_plan(
                hold_traj,
                None,
                goal,
                True,
                np.array([p0_arr, p0_arr]),
                np.zeros(3, dtype=float),
                len(depth_arr),
                mode="hold",
                status="goal-hold",
                t_solve=t_solve,
            )

        trees = None
        try:
            goal_pt, is_final = self._guide.walked_goal(p0_arr, grid=grid_snap)
            prev_wps = active.waypoints if (cfg.guide_hysteresis_enabled and active is not None) else None
            guide_vel = v0_arr if cfg.guide_hysteresis_enabled else None
            if cfg.clearance_aware_astar or cfg.clearance_preserving_shortcut or cfg.guide_hysteresis_enabled:
                wps = self._guide.guide_waypoints(
                    p0_arr,
                    goal_pt,
                    depth_points=depth_arr,
                    static_points=walls,
                    static_esdf=self._static_esdf,
                    grid=grid_snap,
                    velocity=guide_vel,
                    prev_waypoints=prev_wps,
                )
            else:
                wps = self._guide.guide_waypoints(p0_arr, goal_pt, grid=grid_snap)
            wps, truncated = self._guide.truncate_waypoints(wps, grid=grid_snap)
            if truncated:
                is_final = False
            plan_end = np.asarray(wps[-1], dtype=float)
            if is_final:
                v_tail = np.zeros(3, dtype=float)
            else:
                s1 = self.route.arclength_of_closest(plan_end)
                tang = (
                    self.route.point_at(min(self.route.length_m, s1 + 0.05))
                    - self.route.point_at(max(0.0, s1 - 0.05))
                )
                tnorm = float(np.linalg.norm(tang))
                v_tail = (
                    tang / tnorm * (cfg.v_tail_ratio * self.v_max)
                    if tnorm > 1e-9
                    else np.zeros(3, dtype=float)
                )

            lo_w = wps.min(axis=0) - 1.2
            hi_w = wps.max(axis=0) + 1.2
            static_near = (
                walls[np.all((walls >= lo_w) & (walls <= hi_w), axis=1)]
                if len(walls)
                else walls
            )
            depth_filtered = self._filter_depth_from_static(
                depth_arr, static_near, float(grid_snap.resolution)
            )
            point_sets = [
                (depth_filtered, self.depth_inflation, "depth"),
                (static_near, cfg.wall_inflation_m, "static"),
            ]
            corridors, n_planes, n_relaxed, trees = self._build_polys(
                wps, point_sets, grid=grid_snap
            )

            n = len(wps) - 1
            lens = np.linalg.norm(np.diff(wps, axis=0), axis=1)
            T0 = np.maximum(2.0, lens / max(0.55 * self.v_max, 0.03))
            t0_sum = float(np.sum(T0))
            head_pva = np.zeros((3, 3), dtype=float)
            head_pva[:, 0] = p0_arr
            head_pva[:, 1] = v0_arr
            head_pva[:, 2] = a0_arr
            tail_pva = np.zeros((3, 3), dtype=float)
            tail_pva[:, 0] = plan_end
            tail_pva[:, 1] = v_tail
            init_in = (
                np.asarray(wps[1:-1], dtype=float).T
                if n > 1
                else np.zeros((3, 0), dtype=float)
            )

            points = T = coeffs = None
            used_scale = None
            last_status = ""
            clear_ok = dyn_ok = False
            max_spd = acc_r = env_r = 0.0
            # Start each replan from current A* guide waypoints (corridors shift with p0);
            # carry warm_x across weight_scales within this solve.
            warm_x = None
            for scale in cfg.weight_scales:
                ok_g, st_g, _cost_g, opt_in, opt_T, opt_c, opt_x = _cpp.solve_gcopter_minco_stage(
                    head_pva,
                    tail_pva,
                    init_in,
                    np.asarray(T0, dtype=float),
                    corridors,
                    self._env_F,
                    self._env_g,
                    int(cfg.integral_res),
                    int(cfg.max_iter),
                    float(cfg.lbfgs_ftol),
                    float(cfg.lbfgs_g_epsilon),
                    float(cfg.rho_time),
                    float(cfg.w_pos),
                    float(cfg.w_vel),
                    float(cfg.w_acc),
                    float(cfg.w_env),
                    float(cfg.smooth_pos),
                    float(cfg.smooth_vel),
                    float(cfg.smooth_acc),
                    True,
                    float(self.v_max),
                    self._a_max_axis,
                    float(scale),
                    float(cfg.t_min_s),
                    float(cfg.t_max_s),
                    warm_x,
                    True,
                    float(self.mass),
                    float(self.inertia),
                    True,
                    str(self._last_sfc_backend),
                )
                last_status = str(st_g)
                if not ok_g:
                    continue
                T_cand = np.asarray(opt_T, dtype=float)
                c_cand = np.asarray(opt_c, dtype=float)
                in_cand = np.asarray(opt_in, dtype=float)
                x_cand = np.asarray(opt_x, dtype=float)
                if not (
                    np.all(np.isfinite(T_cand))
                    and np.all(T_cand > 0.0)
                    and np.all(np.isfinite(c_cand))
                    and np.all(np.isfinite(in_cand))
                    and np.all(np.isfinite(x_cand))
                ):
                    continue

                warm_x = x_cand
                T = T_cand
                if n > 1:
                    points = np.vstack([p0_arr[None, :], in_cand.T, plan_end[None, :]])
                else:
                    points = np.vstack([p0_arr[None, :], plan_end[None, :]])
                coeffs = c_cand.reshape(n, 6, 3).transpose(0, 2, 1)
                used_scale = float(scale)
                clear_ok, dyn_ok, max_spd, acc_r, env_r = self._dense_check(
                    coeffs, T, trees, v0_arr
                )
                if clear_ok and dyn_ok:
                    break

            if coeffs is None:
                raise GcopterPlanError("gcopter C++ solver failed on all weight scales")

            v_denom = max(float(self.v_max), float(np.linalg.norm(v0_arr)))
            stretch_count = 0
            prev_violation: Optional[float] = None
            prev_T: Optional[np.ndarray] = None
            prev_factor: float = 1.0
            for _ in range(15):
                clear_ok, dyn_ok, max_spd, acc_r, env_r = self._dense_check(
                    coeffs, T, trees, v0_arr
                )
                if dyn_ok:
                    break
                if not (np.isfinite(max_spd) and np.isfinite(env_r)):
                    raise GcopterPlanError(
                        "gcopter plan produced non-finite metrics during time stretch"
                    )
                violation = max(max(0.0, max_spd / v_denom - 1.0), max(0.0, env_r - 1.0))
                if prev_violation is not None and violation > prev_violation * 1.05 + 1e-3:
                    recovered = False
                    if cfg.low_speed_stretch_guard and prev_T is not None:
                        # Low-speed boundary-condition overshoot guard: retry with
                        # damped uniform stretch and (for multi-segment plans)
                        # tail-only stretch keeping T[0] fixed to avoid v0 jerk spikes.
                        damped_f = 1.0 + 0.35 * max(prev_factor - 1.0, 0.05)
                        candidates = [prev_T * damped_f]
                        if len(prev_T) > 1:
                            t_tail_only = prev_T.copy()
                            t_tail_only[1:] = t_tail_only[1:] * damped_f
                            candidates.append(t_tail_only)
                        best_cand = None
                        for t_try in candidates:
                            if (
                                not (np.all(np.isfinite(t_try)) and np.all(t_try > 0.0))
                                or bool(np.any(t_try > cfg.t_max_s))
                                or float(np.sum(t_try)) > cfg.t_max_s
                            ):
                                continue
                            c_try = _minco_coeffs_vtail(
                                points, t_try, v0=v0_arr, v_tail=v_tail, a0=a0_arr
                            )
                            if not np.all(np.isfinite(c_try)):
                                continue
                            cl_t, dy_t, ms_t, ar_t, er_t = self._dense_check(
                                c_try, t_try, trees, v0_arr
                            )
                            if not (np.isfinite(ms_t) and np.isfinite(er_t)):
                                continue
                            v_t = max(max(0.0, ms_t / v_denom - 1.0), max(0.0, er_t - 1.0))
                            if best_cand is None or v_t < best_cand[0]:
                                best_cand = (v_t, t_try, c_try, cl_t, dy_t, ms_t, ar_t, er_t)
                        if best_cand is not None and best_cand[0] <= prev_violation * 1.05 + 1e-3:
                            violation, T, coeffs, clear_ok, dyn_ok, max_spd, acc_r, env_r = best_cand
                            recovered = True
                            if dyn_ok:
                                break
                    if not recovered:
                        raise GcopterPlanError(
                            "gcopter time stretch diverged: violation worsened"
                        )
                prev_violation = violation

                factor = max(1.0, max_spd / v_denom, np.sqrt(max(env_r, 0.0))) * 1.03
                if cfg.low_speed_stretch_guard:
                    factor = min(factor, 1.35)
                prev_T = T.copy()
                prev_factor = float(factor)
                T = T * factor
                if (
                    not (np.all(np.isfinite(T)) and np.all(T > 0.0))
                    or bool(np.any(T > cfg.t_max_s))
                    or float(np.sum(T)) > cfg.t_max_s
                ):
                    raise GcopterPlanError(
                        "gcopter plan exceeded t_max_s or became non-finite during time stretch"
                    )
                coeffs = _minco_coeffs_vtail(
                    points, T, v0=v0_arr, v_tail=v_tail, a0=a0_arr
                )
                if not np.all(np.isfinite(coeffs)):
                    raise GcopterPlanError("gcopter plan became non-finite during time stretch")
                stretch_count += 1
            else:
                clear_ok, dyn_ok, max_spd, acc_r, env_r = self._dense_check(
                    coeffs, T, trees, v0_arr
                )
                if not dyn_ok:
                    if not (np.isfinite(max_spd) and np.isfinite(env_r)):
                        raise GcopterPlanError(
                            "gcopter plan produced non-finite metrics during time stretch"
                        )
                    violation = max(max(0.0, max_spd / v_denom - 1.0), max(0.0, env_r - 1.0))
                    if prev_violation is not None and violation > prev_violation * 1.05 + 1e-3:
                        raise GcopterPlanError(
                            "gcopter time stretch diverged: violation worsened"
                        )
                    raise GcopterPlanError(
                        "gcopter time stretch exhausted 15 iterations with dyn_ok=False "
                        f"(max_spd={max_spd:.4f}, v_denom={v_denom:.4f}, env_ratio={env_r:.4f})"
                    )

            if not dyn_ok:
                raise GcopterPlanError("gcopter plan failed dynamic feasibility check")

            if stretch_count > 0 and cfg.reject_colliding_plan and not clear_ok:
                reopt_in = (
                    np.asarray(points[1:-1], dtype=float).T
                    if n > 1
                    else np.zeros((3, 0), dtype=float)
                )
                reopt_scale = float(used_scale) if used_scale is not None else float(cfg.weight_scales[-1])
                ok_r, st_r, _cost_r, opt_in_r, opt_T_r, opt_c_r, _opt_x_r = _cpp.solve_gcopter_minco_stage(
                    head_pva,
                    tail_pva,
                    reopt_in,
                    np.asarray(T, dtype=float),
                    corridors,
                    self._env_F,
                    self._env_g,
                    int(cfg.integral_res),
                    int(cfg.max_iter),
                    float(cfg.lbfgs_ftol),
                    float(cfg.lbfgs_g_epsilon),
                    float(cfg.rho_time),
                    float(cfg.w_pos),
                    float(cfg.w_vel),
                    float(cfg.w_acc),
                    float(cfg.w_env),
                    float(cfg.smooth_pos),
                    float(cfg.smooth_vel),
                    float(cfg.smooth_acc),
                    True,
                    float(self.v_max),
                    self._a_max_axis,
                    reopt_scale,
                    float(cfg.t_min_s),
                    float(cfg.t_max_s),
                    None,
                    True,
                    float(self.mass),
                    float(self.inertia),
                    True,
                    str(self._last_sfc_backend),
                )
                if ok_r:
                    T_r = np.asarray(opt_T_r, dtype=float)
                    c_r = np.asarray(opt_c_r, dtype=float)
                    in_r = np.asarray(opt_in_r, dtype=float)
                    if (
                        np.all(np.isfinite(T_r))
                        and np.all(T_r > 0.0)
                        and np.all(np.isfinite(c_r))
                        and np.all(np.isfinite(in_r))
                    ):
                        T = T_r
                        if n > 1:
                            points = np.vstack([p0_arr[None, :], in_r.T, plan_end[None, :]])
                        else:
                            points = np.vstack([p0_arr[None, :], plan_end[None, :]])
                        coeffs = c_r.reshape(n, 6, 3).transpose(0, 2, 1)
                        last_status = str(st_r)
                        clear_ok, dyn_ok, max_spd, acc_r, env_r = self._dense_check(
                            coeffs, T, trees, v0_arr
                        )
                        if not dyn_ok:
                            reopt_prev_violation: Optional[float] = None
                            reopt_prev_T: Optional[np.ndarray] = None
                            reopt_prev_factor: float = 1.0
                            for _ in range(5):
                                if dyn_ok:
                                    break
                                if not (np.isfinite(max_spd) and np.isfinite(env_r)):
                                    raise GcopterPlanError(
                                        "gcopter plan produced non-finite metrics during post-reopt time stretch "
                                        f"(max_spd={max_spd}, env_r={env_r}, clear_ok={clear_ok})"
                                    )
                                violation = max(
                                    max(0.0, max_spd / v_denom - 1.0),
                                    max(0.0, env_r - 1.0),
                                )
                                if (
                                    reopt_prev_violation is not None
                                    and violation > reopt_prev_violation * 1.05 + 1e-3
                                ):
                                    recovered = False
                                    if cfg.low_speed_stretch_guard and reopt_prev_T is not None:
                                        damped_f = 1.0 + 0.35 * max(reopt_prev_factor - 1.0, 0.05)
                                        candidates = [reopt_prev_T * damped_f]
                                        if len(reopt_prev_T) > 1:
                                            t_tail_only = reopt_prev_T.copy()
                                            t_tail_only[1:] = t_tail_only[1:] * damped_f
                                            candidates.append(t_tail_only)
                                        best_cand = None
                                        for t_try in candidates:
                                            if (
                                                not (np.all(np.isfinite(t_try)) and np.all(t_try > 0.0))
                                                or bool(np.any(t_try > cfg.t_max_s))
                                                or float(np.sum(t_try)) > cfg.t_max_s
                                            ):
                                                continue
                                            c_try = _minco_coeffs_vtail(
                                                points, t_try, v0=v0_arr, v_tail=v_tail, a0=a0_arr
                                            )
                                            if not np.all(np.isfinite(c_try)):
                                                continue
                                            cl_t, dy_t, ms_t, ar_t, er_t = self._dense_check(
                                                c_try, t_try, trees, v0_arr
                                            )
                                            if not (np.isfinite(ms_t) and np.isfinite(er_t)):
                                                continue
                                            v_t = max(
                                                max(0.0, ms_t / v_denom - 1.0),
                                                max(0.0, er_t - 1.0),
                                            )
                                            if best_cand is None or v_t < best_cand[0]:
                                                best_cand = (
                                                    v_t, t_try, c_try, cl_t, dy_t, ms_t, ar_t, er_t
                                                )
                                        if (
                                            best_cand is not None
                                            and best_cand[0] <= reopt_prev_violation * 1.05 + 1e-3
                                        ):
                                            (
                                                violation, T, coeffs, clear_ok, dyn_ok,
                                                max_spd, acc_r, env_r,
                                            ) = best_cand
                                            recovered = True
                                            if dyn_ok:
                                                stretch_count += 1
                                                break
                                    if not recovered:
                                        raise GcopterPlanError(
                                            "gcopter time stretch diverged: violation worsened during post-reopt stretch "
                                            f"(max_spd={max_spd:.4f}, v_denom={v_denom:.4f}, env_r={env_r:.4f})"
                                        )
                                reopt_prev_violation = violation

                                factor = max(1.0, max_spd / v_denom, np.sqrt(max(env_r, 0.0))) * 1.03
                                if cfg.low_speed_stretch_guard:
                                    factor = min(factor, 1.35)
                                reopt_prev_T = T.copy()
                                reopt_prev_factor = float(factor)
                                T_next = T * factor
                                if (
                                    not (np.all(np.isfinite(T_next)) and np.all(T_next > 0.0))
                                    or bool(np.any(T_next > cfg.t_max_s))
                                    or float(np.sum(T_next)) > cfg.t_max_s
                                ):
                                    raise GcopterPlanError(
                                        "gcopter plan exceeded t_max_s or became non-finite during post-reopt time stretch "
                                        f"(max_spd={max_spd:.4f}, v_denom={v_denom:.4f}, "
                                        f"env_r={env_r:.4f}, clear_ok={clear_ok})"
                                    )
                                coeffs_next = _minco_coeffs_vtail(
                                    points, T_next, v0=v0_arr, v_tail=v_tail, a0=a0_arr
                                )
                                if not np.all(np.isfinite(coeffs_next)):
                                    raise GcopterPlanError(
                                        "gcopter plan became non-finite during post-reopt time stretch "
                                        f"(max_spd={max_spd:.4f}, env_r={env_r:.4f}, clear_ok={clear_ok})"
                                    )
                                T = T_next
                                coeffs = coeffs_next
                                stretch_count += 1
                                clear_ok, dyn_ok, max_spd, acc_r, env_r = self._dense_check(
                                    coeffs, T, trees, v0_arr
                                )

            if not dyn_ok:
                raise GcopterPlanError(
                    "gcopter plan failed dynamic feasibility check "
                    f"(max_spd={max_spd:.4f}, v_denom={v_denom:.4f}, acc_r={acc_r:.4f}, "
                    f"env_r={env_r:.4f}, clear_ok={clear_ok}, stretch_count={stretch_count})"
                )

            if cfg.reject_colliding_plan and not clear_ok:
                raise GcopterPlanError(
                    "gcopter plan failed dense clearance check "
                    f"(max_spd={max_spd:.4f}, env_r={env_r:.4f}, clear_ok={clear_ok}, "
                    f"stretch_count={stretch_count})"
                )

            traj = GcopterTrajectory(coeffs, T)
            pos_out, _, _ = traj.sample_many(_sample_times(traj.duration, cfg.dt_out))
            if not np.all(np.isfinite(pos_out)):
                raise GcopterPlanError("gcopter plan produced non-finite samples")
            if cfg.overextension_guard:
                self._check_overextension(
                    pos_out,
                    float(traj.duration),
                    t0_sum,
                    wps,
                    p0_arr,
                    v0_arr,
                    plan_end,
                    bool(is_final),
                )

            solve_s = time.perf_counter() - t_solve
            plan_len_m = float(np.sum(np.linalg.norm(np.diff(pos_out, axis=0), axis=1)))
            info = {
                "mode": "generate",
                "regen_reason": reuse_reason,
                "status": last_status,
                "sfc_backend": str(self._last_sfc_backend),
                **({"sfc_fallback_used": True} if self._last_sfc_fallback_used else {}),
                "n_depth_points": int(len(depth_arr)),
                "goal_point": [float(x) for x in plan_end],
                "n_waypoints": int(len(wps)),
                "n_planes": int(n_planes),
                "n_relaxed": int(n_relaxed),
                "weight_scale": float(used_scale),
                "stretch_count": int(stretch_count),
                "v_cap_mps": float(self.v_max),
                "max_speed_plan_mps": float(max_spd),
                "max_acc_ratio": float(acc_r),
                "max_env_ratio": float(env_r),
                "solve_s": float(solve_s),
                "plan_duration_s": float(traj.duration),
                "regen_remaining_m": min(cfg.regen_remaining_m, 0.4 * plan_len_m),
                "regen_remaining_s": min(cfg.regen_remaining_s, 0.4 * float(traj.duration)),
                "error": None,
            }
            return GcopterPlan(
                trajectory=traj,
                waypoints=points,
                v_tail=v_tail,
                reaches_goal=bool(is_final),
                reused=False,
                replan_failure=False,
                info=info,
                sfc_halfspaces=corridor_segments_to_halfspaces(corridors),
            )
        except (RuntimeError, np.linalg.LinAlgError) as exc:
            if active is None:
                if isinstance(exc, GcopterPlanError):
                    raise
                raise GcopterPlanError(str(exc)) from exc
            err_msg = f"{type(exc).__name__}: {exc}"
            tail_fb, _ = self._guide.reuse_tail(
                p0_arr, v0_arr, static_points, depth_arr, active, t_act,
                ignore_ending=True, grid=grid_snap,
            )
            if tail_fb is not None:
                return self._tail_plan(
                    tail_fb,
                    active,
                    np.asarray(active.waypoints[-1], dtype=float),
                    active.reaches_goal,
                    active.waypoints,
                    active.v_tail,
                    len(depth_arr),
                    mode="fallback",
                    status=err_msg,
                    t_solve=t_solve,
                    error=err_msg,
                    has_valid_tail=True,
                )
            # H-4 / M-3: No reusable tail on replan error -> return a constant-deceleration
            # brake trajectory from v0 (or stationary hold if already at rest) with replan_failure=True.
            if trees is None:
                trees = self._build_clearance_trees(p0_arr, walls, depth_arr, grid=grid_snap)
            try:
                hold_traj, p_stop = self._build_hold_trajectory(p0_arr, v0_arr, trees, grid=grid_snap)
            except _HoldClearanceViolated as hc_exc:
                # Delegate emergency braking to Gatekeeper rather than escaping with an exception.
                return self._tail_plan(
                    None,
                    active,
                    p0_arr,
                    False,
                    np.array([p0_arr], dtype=float),
                    np.zeros(3, dtype=float),
                    len(depth_arr),
                    mode="fallback",
                    status=str(hc_exc),
                    t_solve=t_solve,
                    error=str(hc_exc),
                    has_valid_tail=False,
                    failure_kind=HOLD_CLEARANCE_VIOLATED,
                )
            return self._tail_plan(
                hold_traj,
                active,
                p_stop,
                False,
                np.array([p0_arr, p_stop], dtype=float),
                np.zeros(3, dtype=float),
                len(depth_arr),
                mode="fallback",
                status=err_msg,
                t_solve=t_solve,
                error=err_msg,
                has_valid_tail=False,
            )
        finally:
            self._solve_grid = None

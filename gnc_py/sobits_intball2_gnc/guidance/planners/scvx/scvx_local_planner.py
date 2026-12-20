#!/usr/bin/env python3
"""FOH-SCvx (Malyuta et al., 2022, DOI 10.1109/MCS.2022.3187542) local planner (C++ OSQP backend)."""

from dataclasses import dataclass
import math
import time
from typing import Any, Optional

import numpy as np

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
)
from sobits_intball2_gnc.guidance.planners.scp_gusto.gusto_trajectory import GustoTrajectory
from sobits_intball2_gnc.guidance.search.path_shortcut import segment_is_free


class ScvxPlanError(LocalPlanError):
    """Raised when local FOH-SCvx planning fails without a reusable fallback tail."""


@dataclass
class ScvxConfig:
    """Configuration for ScvxLocalPlanner (adopted benchmark defaults)."""

    # Route lookahead, local A* guide, and horizon truncation
    lookahead_m: float = 4.0
    horizon_m: float = 2.5
    min_seg_len_m: float = 0.35
    goal_walk_max_m: float = 3.0
    goal_walk_step_m: float = 0.05
    guide_deviation_max_m: float = 0.35

    # Point-cloud linearization and clearance buffers
    wall_inflation_m: float = 0.18
    buffer_depth_m: float = 0.02
    buffer_wall_m: float = 0.01
    k_depth: int = 2
    k_static: int = 2
    point_spacing_m: float = 0.15
    obs_skip_margin_m: float = 0.20

    # Discretization, actuation envelope scaling, and time bounds
    n_intervals: int = 20
    envelope_safety: float = 0.68
    input_envelope_safety: float = 0.70
    v_tail_ratio: float = 0.55
    t_min_floor_s: float = 2.0
    t_max_s: float = 140.0
    plan_dt: float = 0.05

    # Dimensionless objective weights
    w_T: float = 1.0
    w_a: float = 0.1
    w_da: float = 1.0
    w_vtail: float = 2.0
    w_nu: float = 500.0
    w_s: float = 500.0

    # Trust region, SCP outer loop, and inner OSQP solver settings
    rho_p0: float = 0.30
    rho_p_min: float = 0.01
    rho_p_max: float = 1.0
    rho_t_rel0: float = 0.25
    rho_t_min: float = 0.005
    rho_t_max: float = 0.50
    dyn_tol: float = 1e-4
    ctcs_tol: float = 1e-4
    step_tol: float = 0.015
    tau_tol: float = 0.01
    max_iter: int = 20
    total_time_budget_s: float = 0.45
    osqp_eps: float = 2.5e-4
    osqp_max_iter: int = 4000
    osqp_time_limit_s: float = 0.10
    osqp_polish: bool = True

    # Acceptance thresholds
    max_accept_dyn_defect: float = 0.002
    max_hermite_accept_dyn_defect: float = 0.005
    max_accept_ctcs_viol_m: float = 0.015

    # Tail reuse and goal hold
    reuse_pos_tol_m: float = 0.15
    reuse_vel_tol_mps: float = 0.02
    reuse_vel_tol_final_mps: float = 0.04
    tail_probe_dt_s: float = 0.50
    reuse_depth_clearance_m: float = 0.20
    reuse_static_clearance_m: float = 0.10
    regen_remaining_m: float = 1.2
    regen_remaining_s: float = 8.0
    goal_hold_tol_m: float = 0.05
    goal_hold_vel_mps: float = 0.03

    # v2.0 common platform toggles (all default OFF to preserve v1.0 replan_scvx bit-for-bit)
    clearance_aware_astar: bool = False
    clearance_preserving_shortcut: bool = False


ScvxPlan = LocalPlan


def _require_cpp():
    if (
        _cpp is None
        or not getattr(_cpp, "HAS_OSQP", False)
        or not hasattr(_cpp, "solve_scvx")
    ):
        raise ScvxPlanError("sobits_intball2_gnc_cpp with OSQP solve_scvx is required")
    return _cpp


def _build_isotropic_inscribed_envelope(
    env_F_force: np.ndarray,
    env_g: np.ndarray,
    safety_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the 14-face SO(3)-invariant force polytope inscribed in the rescaled envelope."""
    h_scaled = env_g * float(safety_scale)
    norms = np.linalg.norm(env_F_force, axis=1)
    r_inscribed = float(np.min(h_scaled / np.where(norms > 1e-12, norms, 1.0)))

    dirs = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if (abs(dx) + abs(dy) + abs(dz)) not in (1, 3):
                    continue
                v = np.array([dx, dy, dz], dtype=float)
                dirs.append(v / float(np.linalg.norm(v)))
    # Vertices of {||x||_inf <= d, ||x||_1 <= sqrt(3)*d} are permutations of
    # (d, (sqrt(3) - 1)*d, 0) with L2 norm sqrt(5 - 2*sqrt(3)) * d ~= 1.2393 * d.
    # Scale face offsets so every vertex satisfies ||v||_2 <= r_inscribed (CT-M1/CT-03).
    inscribed_scale = (1.0 - 1e-12) / math.sqrt(5.0 - 2.0 * math.sqrt(3.0))
    r_face = r_inscribed * inscribed_scale

    n14 = np.asarray(dirs, dtype=float)
    h14 = np.full(len(n14), r_face, dtype=float)
    scale = np.max(np.abs(n14), axis=1)
    scale = np.where(scale > 1e-12, scale, 1.0)
    return n14 / scale[:, None], h14 / scale


def _sample_hermite_plan(
    P: np.ndarray,
    V: np.ndarray,
    A: np.ndarray,
    T_f: float,
    plan_dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate FOH knots ``(P, V, A)`` via solver-consistent FOH spline interpolation.

    Integrates the solver's piecewise-linear acceleration ``a(alpha) = (1 - alpha) A[k]
    + alpha A[k+1]`` over each interval ``[k*dt, (k+1)*dt]`` while distributing any
    small per-interval dynamics defect linearly so knot positions ``P`` and velocities
    ``V`` remain exact and C^0-continuous without introducing spurious Hermite 6*defect/dt^2
    acceleration spikes (M-5). When ``dyn_defect == 0``, this matches cubic Hermite
    interpolation identically.
    """
    P = np.asarray(P, dtype=float)
    V = np.asarray(V, dtype=float)
    A = np.asarray(A, dtype=float)
    n_intervals = len(P) - 1
    T_f = max(float(T_f), float(plan_dt))
    dt = T_f / float(n_intervals)

    n_pts = max(2, int(np.ceil(T_f / float(plan_dt))) + 1)
    t = np.linspace(0.0, T_f, n_pts)

    # Per-interval FOH dynamics defects absorbed linearly in pos/vel without distorting acc.
    dp_defect = P[1:] - (
        P[:-1] + dt * V[:-1] + (dt * dt) * (A[:-1] / 3.0 + A[1:] / 6.0)
    )
    dv_defect = V[1:] - (V[:-1] + 0.5 * dt * (A[:-1] + A[1:]))

    t_body = t[:-1]
    k = np.minimum((t_body / dt).astype(int), n_intervals - 1)
    alpha = np.clip((t_body - k * dt) / dt, 0.0, 1.0)[:, None]
    a2 = alpha * alpha
    a3 = a2 * alpha
    pos_body = (
        P[k]
        + (alpha * dt) * V[k]
        + (dt * dt) * ((0.5 * a2 - a3 / 6.0) * A[k] + (a3 / 6.0) * A[k + 1])
        + alpha * dp_defect[k]
    )
    vel_body = (
        V[k]
        + dt * ((alpha - 0.5 * a2) * A[k] + (0.5 * a2) * A[k + 1])
        + alpha * dv_defect[k]
    )
    pos = np.vstack([pos_body, P[-1:]])
    vel = np.vstack([vel_body, V[-1:]])

    t_mid = 0.5 * (t[:-1] + t[1:])
    km = np.minimum((t_mid / dt).astype(int), n_intervals - 1)
    am = np.clip((t_mid - km * dt) / dt, 0.0, 1.0)[:, None]
    acc = (1.0 - am) * A[km] + am * A[km + 1]
    return t, pos, vel, acc


def _truncate_polyline(wps: np.ndarray, max_len: float) -> np.ndarray:
    """Truncate a polyline (M, 3) to at most ``max_len`` meters of arc length."""
    if len(wps) <= 1 or max_len <= 0.0:
        return np.asarray(wps, dtype=float)
    out = [np.asarray(wps[0], dtype=float)]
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
        out.append(np.asarray(wps[i + 1], dtype=float))
        acc += d
    if len(out) < 2:
        out.append(np.asarray(wps[-1], dtype=float))
    return np.asarray(out, dtype=float)


def _slice_polyline_from(
    wps: np.ndarray,
    p0: np.ndarray,
    max_len: float,
) -> tuple[np.ndarray, bool, float, np.ndarray]:
    """Slice polyline starting near ``p0`` and extending forward up to ``max_len``."""
    wps = np.asarray(wps, dtype=float)
    p0 = np.asarray(p0, dtype=float)
    if len(wps) < 2:
        pt = wps[0].copy() if len(wps) == 1 else p0.copy()
        return np.vstack([p0, pt]), True, float(np.linalg.norm(p0 - pt)), pt

    a = wps[:-1]
    ab = wps[1:] - a
    ab2 = np.sum(ab * ab, axis=1)
    t_seg = np.where(
        ab2 >= 1e-12,
        np.sum((p0[None, :] - a) * ab, axis=1) / np.where(ab2 >= 1e-12, ab2, 1.0),
        0.0,
    )
    t_seg = np.clip(t_seg, 0.0, 1.0)
    projs = a + t_seg[:, None] * ab
    d2 = np.sum((p0[None, :] - projs) ** 2, axis=1)
    best_seg = int(np.argmin(d2))
    proj = projs[best_seg]
    dist_to_guide = math.sqrt(float(d2[best_seg]))

    rem_pts: list[np.ndarray] = [p0.copy()]
    if float(np.linalg.norm(proj - p0)) > 0.03:
        rem_pts.append(proj.copy())
    for idx in range(best_seg + 1, len(wps)):
        if float(np.linalg.norm(wps[idx] - rem_pts[-1])) > 1e-4:
            rem_pts.append(wps[idx].copy())
    if len(rem_pts) < 2:
        rem_pts.append(wps[-1].copy())

    rem_arr = np.asarray(rem_pts, dtype=float)
    full_rem_len = float(np.sum(np.linalg.norm(np.diff(rem_arr, axis=0), axis=1)))
    sliced = _truncate_polyline(rem_arr, max_len)
    reaches_end = full_rem_len <= max_len + 1e-4
    return sliced, reaches_end, dist_to_guide, proj


class ScvxLocalPlanner:
    """FOH-SCvx free-final-time FOH one-cycle local planner using C++ OSQP."""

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
        config: Optional[ScvxConfig] = None,
        static_esdf: Any = None,
    ):
        _require_cpp()
        self.config = ScvxConfig() if config is None else config
        cfg = self.config
        self._static_esdf = static_esdf
        if cfg.envelope_safety <= 0.0 or cfg.input_envelope_safety <= 0.0:
            raise ValueError("envelope_safety and input_envelope_safety must be > 0")

        guide_cfg = LocalGuideConfig(
            lookahead_m=cfg.lookahead_m,
            horizon_m=cfg.horizon_m,
            min_seg_len_m=cfg.min_seg_len_m,
            max_segments=None,
            goal_walk_max_m=cfg.goal_walk_max_m,
            goal_walk_step_m=cfg.goal_walk_step_m,
            reuse_pos_tol_m=cfg.reuse_pos_tol_m,
            reuse_vel_tol_mps=cfg.reuse_vel_tol_mps,
            reuse_min_remaining_s=cfg.plan_dt,
            tail_probe_dt_s=cfg.tail_probe_dt_s,
            reuse_depth_clearance_m=cfg.reuse_depth_clearance_m,
            reuse_static_clearance_m=cfg.reuse_static_clearance_m,
            regen_remaining_m=cfg.regen_remaining_m,
            regen_remaining_s=cfg.regen_remaining_s,
            clearance_aware_astar=bool(cfg.clearance_aware_astar),
            clearance_preserving_shortcut=bool(cfg.clearance_preserving_shortcut),
        )
        self._guide = LocalGuide(route, grid, bounds, guide_cfg)
        self.route = self._guide.route
        self.bounds = self._guide.bounds

        env_F, env_g = wrench_envelope
        env_F_arr = np.asarray(env_F, dtype=float)
        env_g_arr = np.asarray(env_g, dtype=float)
        if (
            env_F_arr.ndim != 2
            or env_F_arr.shape[1] != 6
            or env_g_arr.ndim != 1
            or env_F_arr.shape[0] != env_g_arr.shape[0]
            or env_F_arr.shape[0] == 0
            or not (np.all(np.isfinite(env_F_arr)) and np.all(np.isfinite(env_g_arr)))
        ):
            raise ValueError("wrench_envelope must be finite (F (M, 6), g (M,)) with M > 0")

        # Input wrench_envelope is scaled by input_envelope_safety (0.70); homothetic
        # scaling about the origin yields the exact envelope at cfg.envelope_safety (0.68).
        safety_scale = float(cfg.envelope_safety) / float(cfg.input_envelope_safety)
        self._env_H_world, self._env_h_world = _build_isotropic_inscribed_envelope(
            env_F_arr[:, :3],
            env_g_arr,
            safety_scale,
        )

        self.mass = float(mass)
        self.inertia = float(inertia)
        self.v_max = float(v_max)
        self.depth_inflation = float(depth_inflation)
        if self.mass <= 0.0 or self.inertia <= 0.0 or self.v_max <= 0.0 or self.depth_inflation < 0.0:
            raise ValueError("mass, inertia, v_max must be > 0 and depth_inflation >= 0")

        self._full_guide_wps: Optional[np.ndarray] = None
        self._full_guide_reaches_goal: bool = False
        self._last_guide_n_depth: int = -1

    @property
    def grid(self):
        return self._guide.grid

    @grid.setter
    def grid(self, value) -> None:
        self._guide.grid = value

    def _envelope_world(self, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the SO(3)-invariant 14-face force halfspaces: Hw @ (m * a) <= h."""
        del direction
        return self._env_H_world, self._env_h_world

    def _hermite_kinematics_ok(
        self,
        P: np.ndarray,
        V: np.ndarray,
        A: np.ndarray,
        T_f: float,
        H_world: np.ndarray,
        h_env: np.ndarray,
        v0_norm: float,
        relaxed: bool = False,
    ) -> tuple[bool, str]:
        """Verify sampled FOH velocity and acceleration ``A`` against limits (M-5)."""
        _, _, v_chk, a_chk = _sample_hermite_plan(P, V, A, float(T_f), self.config.plan_dt)
        A_arr = np.asarray(A, dtype=float)
        if not (np.all(np.isfinite(v_chk)) and np.all(np.isfinite(a_chk)) and np.all(np.isfinite(A_arr))):
            return False, "non-finite FOH velocity/acceleration"
        v_limit = max(self.v_max, float(v0_norm)) + (0.030 if relaxed else 0.015)
        max_v = float(np.max(np.linalg.norm(v_chk, axis=1)))
        if max_v > v_limit:
            return False, f"FOH speed {max_v:.4f} m/s exceeds limit {v_limit:.4f} m/s"
        if len(H_world) > 0:
            H_norms = np.linalg.norm(H_world, axis=1)
            H_norms = np.where(H_norms > 1e-12, H_norms, 1.0)
            H_unit = H_world / H_norms[:, None]
            h_unit = h_env / H_norms
            r_env = float(np.min(h_unit))
            a_eff = max(r_env / self.mass, 1e-3)
            a_all = np.vstack([a_chk, A_arr])
            acc_viol_mps2 = (
                float(np.max((self.mass * a_all) @ H_unit.T - h_unit[None, :])) / self.mass
            )
            acc_tol_mps2 = max(0.015, 0.35 * a_eff) if relaxed else max(0.005, 0.20 * a_eff)
            if acc_viol_mps2 > acc_tol_mps2:
                return (
                    False,
                    f"FOH accel violation {acc_viol_mps2:.4f} m/s^2 > {acc_tol_mps2:.4f} m/s^2",
                )
        return True, "ok"

    def _polyline_free(self, wps: np.ndarray) -> bool:
        if len(wps) < 2:
            return True
        return all(
            segment_is_free(a, b, self.grid, self.bounds)
            for a, b in zip(wps[:-1], wps[1:])
        )

    def _clean_waypoints(self, wps: np.ndarray) -> np.ndarray:
        deduped = [np.asarray(wps[0], dtype=float)]
        for wp in wps[1:]:
            wp_arr = np.asarray(wp, dtype=float)
            if float(np.linalg.norm(wp_arr - deduped[-1])) > 1e-6:
                deduped.append(wp_arr)
        if len(deduped) < 2:
            deduped.append(np.asarray(wps[-1], dtype=float))
        pruned = True
        while pruned and len(deduped) > 2:
            pruned = False
            for i in range(1, len(deduped) - 1):
                seg_in = float(np.linalg.norm(deduped[i] - deduped[i - 1]))
                seg_out = float(np.linalg.norm(deduped[i + 1] - deduped[i]))
                if (
                    min(seg_in, seg_out) < self.config.min_seg_len_m
                    and segment_is_free(deduped[i - 1], deduped[i + 1], self.grid, self.bounds)
                ):
                    del deduped[i]
                    pruned = True
                    break
        return np.asarray(deduped, dtype=float)

    def _guide_waypoints(
        self,
        p0: np.ndarray,
        goal: np.ndarray,
        n_depth_points: int,
        depth_points: Optional[np.ndarray] = None,
        static_points: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, bool]:
        """Return ``(horizon_wps, is_final)`` using a cached LocalGuide A* path."""
        cfg = self.config
        map_changed = n_depth_points != self._last_guide_n_depth

        need_astar = self._full_guide_wps is None
        if not need_astar and self._full_guide_wps is not None:
            cand_wps, reaches_end, dist_guide, _ = _slice_polyline_from(
                self._full_guide_wps, p0, cfg.horizon_m
            )
            if dist_guide > cfg.guide_deviation_max_m:
                need_astar = True
            elif not self._polyline_free(cand_wps):
                need_astar = True
            elif (
                not self._full_guide_reaches_goal
                and reaches_end
                and float(np.linalg.norm(cand_wps[-1] - goal)) > 0.20
            ):
                need_astar = True

        if need_astar:
            full_wps = None
            reaches_goal = False
            last_err = None
            targets: list[tuple[np.ndarray, bool]] = [(np.asarray(goal, dtype=float), True)]
            try:
                walked_pt, walked_is_final = self._guide.walked_goal(p0)
                if float(np.linalg.norm(walked_pt - goal)) > 0.15:
                    targets.append((walked_pt, bool(walked_is_final)))
            except (RuntimeError, ValueError) as exc:
                last_err = exc

            for target_pt, target_is_final in targets:
                try:
                    if cfg.clearance_aware_astar or cfg.clearance_preserving_shortcut:
                        full_wps = self._guide.guide_waypoints(
                            p0,
                            target_pt,
                            depth_points=depth_points,
                            static_points=static_points,
                            static_esdf=self._static_esdf,
                        )
                    else:
                        full_wps = self._guide.guide_waypoints(p0, target_pt)
                    reaches_goal = bool(
                        target_is_final
                        or float(np.linalg.norm(full_wps[-1] - goal)) <= 0.15
                    )
                    break
                except (RuntimeError, ValueError) as exc:
                    last_err = exc

            if full_wps is None:
                if last_err is not None:
                    raise last_err
                raise ScvxPlanError("local A* failed: no reachable guide target")

            self._full_guide_wps = full_wps
            self._full_guide_reaches_goal = reaches_goal
            self._last_guide_n_depth = n_depth_points
        elif map_changed:
            self._last_guide_n_depth = n_depth_points

        wps, reaches_end, _, _ = _slice_polyline_from(
            self._full_guide_wps, p0, cfg.horizon_m
        )
        is_final = bool(
            reaches_end
            and (
                self._full_guide_reaches_goal
                or float(np.linalg.norm(wps[-1] - goal)) <= 0.15
            )
        )
        if is_final:
            wps = wps.copy()
            wps[-1] = np.asarray(goal, dtype=float)
        wps = self._clean_waypoints(wps)
        return wps, is_final

    @staticmethod
    def _sample_polyline(wps: np.ndarray, n_intervals: int) -> np.ndarray:
        diffs = np.diff(wps, axis=0)
        lens = np.linalg.norm(diffs, axis=1)
        cum = np.concatenate(([0.0], np.cumsum(lens)))
        total = float(cum[-1])
        if total < 1e-9:
            return np.tile(wps[0], (n_intervals + 1, 1))
        s_grid = np.linspace(0.0, total, n_intervals + 1)
        return np.column_stack([np.interp(s_grid, cum, wps[:, ax]) for ax in range(3)])

    def _route_tangent_at(self, pt: np.ndarray, wps: np.ndarray) -> np.ndarray:
        vec = None
        if self.route.length_m > 1e-6:
            s_cur = self.route.arclength_of_closest(pt)
            s_next = min(s_cur + 0.5, self.route.length_m)
            if s_next > s_cur + 1e-4:
                vec = self.route.point_at(s_next) - self.route.point_at(s_cur)
        if vec is None or float(np.linalg.norm(vec)) < 1e-6:
            if len(wps) >= 2:
                vec = wps[-1] - wps[-2]
            else:
                return np.zeros(3, dtype=float)
        nrm = float(np.linalg.norm(vec))
        return vec / nrm if nrm > 1e-9 else np.zeros(3, dtype=float)

    @staticmethod
    def _init_reference_pva(
        wps: np.ndarray,
        p0: np.ndarray,
        v0: np.ndarray,
        plan_end: np.ndarray,
        v_tail: np.ndarray,
        is_final: bool,
        T_init: float,
        n_intervals: int,
        v_cap: float,
        a_eff: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ref_P = ScvxLocalPlanner._sample_polyline(wps, n_intervals)
        ref_P[0] = p0
        ref_P[-1] = plan_end
        dt0 = max(float(T_init) / float(n_intervals), 1e-3)

        ref_V = np.zeros((n_intervals + 1, 3), dtype=float)
        ref_V[0] = v0
        if n_intervals >= 2:
            ref_V[1:-1] = (ref_P[2:] - ref_P[:-2]) / (2.0 * dt0)
        ref_V[-1] = np.zeros(3, dtype=float) if is_final else v_tail

        v_lim = 0.885 * float(v_cap)
        vn = np.linalg.norm(ref_V[1:], axis=1)
        scale_v = np.where((vn > v_lim) & (vn > 1e-9), v_lim / np.where(vn > 1e-9, vn, 1.0), 1.0)
        ref_V[1:] *= scale_v[:, None]

        ref_A = np.zeros((n_intervals + 1, 3), dtype=float)
        ref_A[0] = (ref_V[1] - ref_V[0]) / dt0
        if n_intervals >= 2:
            ref_A[1:-1] = (ref_V[2:] - ref_V[:-2]) / (2.0 * dt0)
        ref_A[-1] = (ref_V[-1] - ref_V[-2]) / dt0

        an = np.linalg.norm(ref_A, axis=1)
        scale_a = np.where((an > a_eff) & (an > 1e-9), a_eff / np.where(an > 1e-9, an, 1.0), 1.0)
        ref_A *= scale_a[:, None]
        return ref_P, ref_V, ref_A

    def _call_solver(
        self,
        cpp,
        p0: np.ndarray,
        v0: np.ndarray,
        plan_end: np.ndarray,
        ref_P: np.ndarray,
        ref_V: np.ndarray,
        ref_A: np.ndarray,
        T_init: float,
        H_world: np.ndarray,
        h_env: np.ndarray,
        depth_pts: np.ndarray,
        static_pts: np.ndarray,
        is_final: bool,
        v_tail: np.ndarray,
        t_min: float,
        w_nu: float,
        w_s: float,
        rho_p0: float,
        rho_t_rel0: float,
        max_iter: int,
        total_time_budget_s: float,
        osqp_eps: float,
        osqp_time_limit_s: float,
    ) -> dict:
        cfg = self.config
        return cpp.solve_scvx(
            p0=p0,
            v0=v0,
            p_target=plan_end,
            ref_P=ref_P,
            ref_V=ref_V,
            ref_A=ref_A,
            T_init=float(T_init),
            wrench_H_world=H_world,
            wrench_h=h_env,
            depth_pts=depth_pts,
            static_pts=static_pts,
            resolution=float(self.grid.resolution),
            n_intervals=int(cfg.n_intervals),
            mass=float(self.mass),
            v_cap=float(self.v_max),
            is_final=bool(is_final),
            v_tail=v_tail,
            t_min=float(t_min),
            t_max=float(cfg.t_max_s),
            w_T=float(cfg.w_T),
            w_a=float(cfg.w_a),
            w_da=float(cfg.w_da),
            w_vtail=float(cfg.w_vtail),
            w_nu=float(w_nu),
            w_s=float(w_s),
            k_depth=int(cfg.k_depth),
            k_static=int(cfg.k_static),
            point_spacing_m=float(cfg.point_spacing_m),
            inflation_depth_m=float(self.depth_inflation),
            buffer_depth_m=float(cfg.buffer_depth_m),
            inflation_wall_m=float(cfg.wall_inflation_m),
            buffer_wall_m=float(cfg.buffer_wall_m),
            obs_skip_margin_m=float(cfg.obs_skip_margin_m),
            rho_p0=float(rho_p0),
            rho_p_min=float(cfg.rho_p_min),
            rho_p_max=float(cfg.rho_p_max),
            rho_t_rel0=float(rho_t_rel0),
            rho_t_min=float(cfg.rho_t_min),
            rho_t_max=float(cfg.rho_t_max),
            dyn_tol=float(cfg.dyn_tol),
            ctcs_tol=float(cfg.ctcs_tol),
            step_tol=float(cfg.step_tol),
            tau_tol=float(cfg.tau_tol),
            max_iter=int(max_iter),
            total_time_budget_s=float(total_time_budget_s),
            osqp_eps=float(osqp_eps),
            osqp_max_iter=int(cfg.osqp_max_iter),
            osqp_time_limit_s=float(osqp_time_limit_s),
            osqp_polish=bool(cfg.osqp_polish),
        )

    def _tail_plan(
        self,
        tail_traj: GustoTrajectory,
        active: Optional[ScvxPlan],
        goal_point: np.ndarray,
        reaches_goal: bool,
        waypoints: np.ndarray,
        v_tail: np.ndarray,
        n_depth_points: int,
        mode: str,
        status: str,
        t_solve: float,
        error: Optional[str] = None,
    ) -> ScvxPlan:
        cfg = self.config
        info = {
            "mode": mode,
            "status": status,
            "solve_s": float(time.perf_counter() - t_solve),
            "plan_duration_s": float(tail_traj.duration),
            "n_depth_points": int(n_depth_points),
            "goal_point": [float(x) for x in goal_point],
            "n_waypoints": int(len(waypoints)),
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
        }
        return ScvxPlan(
            trajectory=tail_traj,
            waypoints=waypoints.copy(),
            v_tail=v_tail.copy(),
            reaches_goal=bool(reaches_goal),
            reused=mode in ("reuse", "hold"),
            replan_failure=mode == "fallback",
            info=info,
        )

    def _hold_plan(
        self,
        goal: np.ndarray,
        n_depth_points: int,
        t_solve: float,
    ) -> ScvxPlan:
        hold_dt = max(1.0, float(self.config.plan_dt))
        hold_traj = GustoTrajectory(
            np.array([0.0, hold_dt], dtype=float),
            np.array([goal, goal], dtype=float),
            np.zeros((2, 3), dtype=float),
            np.zeros((1, 3), dtype=float),
        )
        return self._tail_plan(
            hold_traj,
            None,
            goal,
            True,
            np.array([goal, goal], dtype=float),
            np.zeros(3, dtype=float),
            n_depth_points,
            mode="hold",
            status="goal-hold",
            t_solve=t_solve,
        )

    def plan(
        self,
        p0,
        v0,
        static_points,
        depth_points,
        active: Optional[ScvxPlan] = None,
        t_active: float = 0.0,
    ) -> ScvxPlan:
        """Run one FOH-SCvx replanning cycle and return a LocalPlan."""
        p0_arr = np.asarray(p0, dtype=float)
        v0_arr = np.asarray(v0, dtype=float)
        t_act = float(t_active)
        if p0_arr.shape != (3,) or v0_arr.shape != (3,):
            raise ValueError("p0 and v0 must have shape (3,)")
        if not (np.all(np.isfinite(p0_arr)) and np.all(np.isfinite(v0_arr)) and np.isfinite(t_act)):
            raise ValueError("p0, v0, and t_active must be finite")

        cpp = _require_cpp()
        walls = np.asarray(static_points, dtype=float).reshape(-1, 3)
        depth_arr = np.asarray(depth_points, dtype=float).reshape(-1, 3)
        cfg = self.config
        t_solve = time.perf_counter()

        goal = np.asarray(self.route.points[-1], dtype=float)
        dist_goal = float(np.linalg.norm(p0_arr - goal))
        v0_norm = float(np.linalg.norm(v0_arr))
        if dist_goal <= cfg.goal_hold_tol_m and v0_norm <= cfg.goal_hold_vel_mps:
            return self._hold_plan(goal, len(depth_arr), t_solve)

        tail_traj, reuse_reason = self._guide.reuse_tail(
            p0_arr, v0_arr, static_points, depth_arr, active, t_act
        )
        if tail_traj is not None and active is not None:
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

        if reuse_reason == "tail-exhausted" and dist_goal <= cfg.goal_hold_tol_m:
            return self._hold_plan(goal, len(depth_arr), t_solve)

        try:
            wps, is_final = self._guide_waypoints(
                p0_arr,
                goal,
                len(depth_arr),
                depth_points=depth_arr,
                static_points=walls,
            )
            plan_end = np.asarray(wps[-1], dtype=float)
            guide_len = float(np.sum(np.linalg.norm(np.diff(wps, axis=0), axis=1)))

            if is_final:
                v_tail = np.zeros(3, dtype=float)
            else:
                t_hat = self._route_tangent_at(plan_end, wps)
                v_tail = (float(cfg.v_tail_ratio) * self.v_max) * t_hat

            r_inscribed = float(
                np.min(self._env_h_world / np.linalg.norm(self._env_H_world, axis=1))
            )
            a_eff = max(r_inscribed / self.mass, 1e-3)

            if is_final:
                t_brake = v0_norm / max(0.75 * a_eff, 1e-3) + 1.0
            else:
                t_brake = max(0.0, v0_norm - float(cfg.v_tail_ratio) * self.v_max) / max(
                    0.75 * a_eff, 1e-3
                )

            t_dist_min = guide_len / max(0.885 * self.v_max, 0.02)
            t_kin_min = float(np.sqrt(4.0 * max(guide_len, 0.0) / a_eff))
            t_min_hi = max(float(cfg.t_min_floor_s), float(cfg.t_max_s) - 5.0)
            t_min = float(
                np.clip(
                    max(float(cfg.t_min_floor_s), t_brake, 0.85 * max(t_dist_min, 0.7 * t_kin_min)),
                    float(cfg.t_min_floor_s),
                    t_min_hi,
                )
            )

            t_vel = guide_len / max(0.65 * self.v_max, 0.025)
            t_kin = float(np.sqrt(4.0 * max(guide_len, 0.0) / a_eff)) + v0_norm / a_eff
            T_init = float(np.clip(max(t_vel, t_kin, t_min + 1.0), t_min, float(cfg.t_max_s)))

            lo_b = wps.min(axis=0) - 1.2
            hi_b = wps.max(axis=0) + 1.2
            depth_pts = (
                depth_arr[np.all((depth_arr >= lo_b) & (depth_arr <= hi_b), axis=1)]
                if len(depth_arr)
                else depth_arr
            )
            static_pts = (
                walls[np.all((walls >= lo_b) & (walls <= hi_b), axis=1)]
                if len(walls)
                else walls
            )

            H_world, h_env = self._envelope_world(plan_end - p0_arr)

            is_initial_plan = active is None
            effective_budget_s = float(cfg.total_time_budget_s) * (1.5 if is_initial_plan else 1.0)
            res = None
            best_raw_cand = None
            last_status = "no_solution"
            attempt_times = [T_init]
            if T_init * 1.35 <= float(cfg.t_max_s):
                attempt_times.append(min(T_init * 1.35, float(cfg.t_max_s)))
            if is_initial_plan and T_init * 1.85 <= float(cfg.t_max_s):
                attempt_times.append(min(T_init * 1.85, float(cfg.t_max_s)))
            retries_used = 0

            t_scvx_start = time.perf_counter()
            for retry_idx, T_try in enumerate(attempt_times):
                elapsed_scvx_s = time.perf_counter() - t_scvx_start
                rem_budget_s = effective_budget_s - elapsed_scvx_s
                if retry_idx > 0:
                    if rem_budget_s <= 0.015:
                        break
                    retries_used += 1
                attempt_budget_s = max(0.050, rem_budget_s) if retry_idx == 0 else rem_budget_s
                attempt_osqp_limit_s = min(
                    float(cfg.osqp_time_limit_s), max(0.010, attempt_budget_s)
                )
                ref_P, ref_V, ref_A = self._init_reference_pva(
                    wps,
                    p0_arr,
                    v0_arr,
                    plan_end,
                    v_tail,
                    is_final,
                    T_try,
                    int(cfg.n_intervals),
                    self.v_max,
                    a_eff,
                )
                # Benchmark adapter passes osqp_eps=1e-4 on primary solve, cfg.osqp_eps on polish.
                cand = self._call_solver(
                    cpp,
                    p0_arr,
                    v0_arr,
                    plan_end,
                    ref_P,
                    ref_V,
                    ref_A,
                    T_try,
                    H_world,
                    h_env,
                    depth_pts,
                    static_pts,
                    is_final,
                    v_tail,
                    t_min,
                    cfg.w_nu,
                    cfg.w_s,
                    cfg.rho_p0,
                    cfg.rho_t_rel0,
                    cfg.max_iter,
                    attempt_budget_s,
                    1e-4,
                    attempt_osqp_limit_s,
                )
                last_status = str(cand.get("status", "unknown"))
                if (
                    cand["success"]
                    and float(cand["dyn_defect"]) <= float(cfg.max_accept_dyn_defect)
                    and float(cand["ctcs_violation"]) <= float(cfg.max_accept_ctcs_viol_m)
                ):
                    kin_ok, kin_reason = self._hermite_kinematics_ok(
                        cand["P"], cand["V"], cand["A"], float(cand["T_f"]), H_world, h_env, v0_norm
                    )
                    if kin_ok:
                        res = cand
                        break
                    last_status = kin_reason
                elif (
                    cand["success"]
                    and float(cand["ctcs_violation"]) <= float(cfg.max_accept_ctcs_viol_m)
                    and float(cand["dyn_defect"]) > float(cfg.max_accept_dyn_defect)
                ):
                    polish_budget_s = max(
                        0.200,
                        float(cfg.total_time_budget_s) - (time.perf_counter() - t_scvx_start),
                    )
                    polish_cand = self._call_solver(
                        cpp,
                        p0_arr,
                        v0_arr,
                        plan_end,
                        cand["P"],
                        cand["V"],
                        cand["A"],
                        float(cand["T_f"]),
                        H_world,
                        h_env,
                        depth_pts,
                        static_pts,
                        is_final,
                        v_tail,
                        t_min,
                        2000.0,
                        1000.0,
                        0.20,
                        0.05,
                        8,
                        polish_budget_s,
                        float(cfg.osqp_eps),
                        min(float(cfg.osqp_time_limit_s), polish_budget_s),
                    )
                    if polish_cand["success"]:
                        last_status = str(polish_cand.get("status", "unknown"))
                        if (
                            float(polish_cand["ctcs_violation"]),
                            float(polish_cand["dyn_defect"]),
                        ) < (
                            float(cand["ctcs_violation"]),
                            float(cand["dyn_defect"]),
                        ):
                            cand = polish_cand
                        if (
                            float(cand["dyn_defect"]) <= float(cfg.max_accept_dyn_defect)
                            and float(cand["ctcs_violation"]) <= float(cfg.max_accept_ctcs_viol_m)
                        ):
                            kin_ok, kin_reason = self._hermite_kinematics_ok(
                                cand["P"], cand["V"], cand["A"], float(cand["T_f"]), H_world, h_env, v0_norm
                            )
                            if kin_ok:
                                res = cand
                                break
                            last_status = kin_reason
                    if (
                        float(cand["dyn_defect"]) <= float(cfg.max_hermite_accept_dyn_defect)
                        and float(cand["ctcs_violation"]) <= float(cfg.max_accept_ctcs_viol_m)
                    ):
                        kin_ok, kin_reason = self._hermite_kinematics_ok(
                            cand["P"], cand["V"], cand["A"], float(cand["T_f"]), H_world, h_env, v0_norm
                        )
                        if kin_ok:
                            res = cand
                            break
                        last_status = kin_reason

                if cand["success"]:
                    if best_raw_cand is None or (
                        float(cand["ctcs_violation"]),
                        float(cand["dyn_defect"]),
                    ) < (
                        float(best_raw_cand["ctcs_violation"]),
                        float(best_raw_cand["dyn_defect"]),
                    ):
                        best_raw_cand = cand
                    kin_ok, kin_reason = self._hermite_kinematics_ok(
                        cand["P"], cand["V"], cand["A"], float(cand["T_f"]), H_world, h_env, v0_norm
                    )
                    if kin_ok:
                        if res is None or (
                            float(cand["ctcs_violation"]),
                            float(cand["dyn_defect"]),
                        ) < (
                            float(res["ctcs_violation"]),
                            float(res["dyn_defect"]),
                        ):
                            res = cand
                    else:
                        last_status = kin_reason

            # M-5: For the initial plan (no active tail to fall back on), perform one
            # warm-started polish retry and permit mild non-fatal relaxation before aborting.
            initial_relaxed = False
            if is_initial_plan and res is None and best_raw_cand is not None:
                rem_init_s = max(0.15, effective_budget_s - (time.perf_counter() - t_scvx_start))
                init_polish = self._call_solver(
                    cpp,
                    p0_arr,
                    v0_arr,
                    plan_end,
                    best_raw_cand["P"],
                    best_raw_cand["V"],
                    best_raw_cand["A"],
                    float(best_raw_cand["T_f"]),
                    H_world,
                    h_env,
                    depth_pts,
                    static_pts,
                    is_final,
                    v_tail,
                    t_min,
                    2000.0,
                    1500.0,
                    0.20,
                    0.05,
                    10,
                    rem_init_s,
                    float(cfg.osqp_eps),
                    min(float(cfg.osqp_time_limit_s), rem_init_s),
                )
                if init_polish["success"]:
                    if (
                        float(init_polish["ctcs_violation"]),
                        float(init_polish["dyn_defect"]),
                    ) < (
                        float(best_raw_cand["ctcs_violation"]),
                        float(best_raw_cand["dyn_defect"]),
                    ):
                        best_raw_cand = init_polish
                    kin_ok, kin_reason = self._hermite_kinematics_ok(
                        best_raw_cand["P"],
                        best_raw_cand["V"],
                        best_raw_cand["A"],
                        float(best_raw_cand["T_f"]),
                        H_world,
                        h_env,
                        v0_norm,
                    )
                    if kin_ok:
                        res = best_raw_cand
                    else:
                        last_status = kin_reason

            if is_initial_plan and (
                res is None
                or float(res["dyn_defect"]) > float(cfg.max_hermite_accept_dyn_defect)
                or float(res["ctcs_violation"]) > float(cfg.max_accept_ctcs_viol_m)
            ):
                cand_chk = best_raw_cand if res is None else res
                if cand_chk is not None and cand_chk["success"]:
                    mild_dyn_lim = max(float(cfg.max_hermite_accept_dyn_defect) * 3.0, 0.015)
                    mild_ctcs_lim = float(cfg.max_accept_ctcs_viol_m) + float(cfg.buffer_depth_m)
                    kin_rel_ok, kin_rel_reason = self._hermite_kinematics_ok(
                        cand_chk["P"],
                        cand_chk["V"],
                        cand_chk["A"],
                        float(cand_chk["T_f"]),
                        H_world,
                        h_env,
                        v0_norm,
                        relaxed=True,
                    )
                    if (
                        float(cand_chk["dyn_defect"]) <= mild_dyn_lim
                        and float(cand_chk["ctcs_violation"]) <= mild_ctcs_lim
                        and kin_rel_ok
                    ):
                        res = cand_chk
                        initial_relaxed = True
                    else:
                        last_status = kin_rel_reason if not kin_rel_ok else str(cand_chk.get("status", last_status))

            if res is None or not res["success"]:
                st = res["status"] if res is not None else last_status
                raise ScvxPlanError(f"scvx failed (status={st})")
            if not initial_relaxed:
                if float(res["dyn_defect"]) > float(cfg.max_hermite_accept_dyn_defect):
                    raise ScvxPlanError(
                        f"scvx dynamics defect too large: {res['dyn_defect']:.5f}"
                    )
                if float(res["ctcs_violation"]) > float(cfg.max_accept_ctcs_viol_m):
                    raise ScvxPlanError(
                        f"scvx ctcs violation too large: {res['ctcs_violation']:.4f} m"
                    )
                kin_ok, kin_reason = self._hermite_kinematics_ok(
                    res["P"], res["V"], res["A"], float(res["T_f"]), H_world, h_env, v0_norm
                )
                if not kin_ok:
                    raise ScvxPlanError(f"scvx kinematics rejected: {kin_reason}")

            t, pos, vel, acc = _sample_hermite_plan(
                res["P"], res["V"], res["A"], float(res["T_f"]), cfg.plan_dt
            )
            traj = GustoTrajectory(t, pos, vel, acc)
            if not (
                np.all(np.isfinite(traj.pos))
                and np.all(np.isfinite(traj.vel))
                and np.all(np.isfinite(traj.acc))
            ):
                raise ScvxPlanError("scvx plan produced non-finite samples")

            max_spd = float(np.linalg.norm(traj.vel, axis=1).max())
            solve_s = time.perf_counter() - t_solve
            plan_len_m = float(np.sum(np.linalg.norm(np.diff(traj.pos, axis=0), axis=1)))
            info = {
                "mode": "initial_relaxed" if initial_relaxed else "generate",
                "regen_reason": reuse_reason,
                "status": f"initial-relaxed: {last_status}" if initial_relaxed else last_status,
                "n_depth_points": int(len(depth_arr)),
                "goal_point": [float(x) for x in plan_end],
                "n_waypoints": int(len(wps)),
                "n_intervals": int(cfg.n_intervals),
                "scp_iterations": int(res["iters"]),
                "converged": bool(res["converged"]),
                "dyn_defect": float(res["dyn_defect"]),
                "ctcs_violation_m": float(res["ctcs_violation"]),
                "T_f_s": float(res["T_f"]),
                "n_time_retries": int(retries_used),
                "initial_total_time_s": float(T_init),
                "attempt_times_s": [float(x) for x in attempt_times],
                "v_cap_mps": float(self.v_max),
                "max_speed_plan_mps": max_spd,
                "solve_s": float(solve_s),
                "cpp_solve_ms": float(res["solve_time_ms"]),
                "plan_duration_s": float(traj.duration),
                "regen_remaining_m": min(cfg.regen_remaining_m, 0.4 * plan_len_m),
                "regen_remaining_s": min(cfg.regen_remaining_s, 0.4 * float(traj.duration)),
                "primary_failure": last_status if initial_relaxed else "",
                "error": None,
            }
            return ScvxPlan(
                trajectory=traj,
                waypoints=wps.copy(),
                v_tail=v_tail.copy(),
                reaches_goal=bool(is_final),
                reused=False,
                replan_failure=bool(initial_relaxed),
                info=info,
            )
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            tail_fb, _ = self._guide.reuse_tail(
                p0_arr, v0_arr, static_points, depth_arr, active, t_act, ignore_ending=True
            )
            if tail_fb is None or active is None:
                if isinstance(exc, ScvxPlanError):
                    raise
                raise ScvxPlanError(str(exc)) from exc
            err_msg = f"{type(exc).__name__}: {exc}"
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
            )

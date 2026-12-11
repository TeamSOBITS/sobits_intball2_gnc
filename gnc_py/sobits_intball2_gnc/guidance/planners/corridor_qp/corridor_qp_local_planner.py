#!/usr/bin/env python3
"""Piecewise-quintic safe-flight-corridor QP local planner (C++ OSQP backend)."""

from dataclasses import dataclass
import time
from typing import Optional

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
from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_trajectory import (
    GcopterTrajectory,
)


class CorridorQpPlanError(LocalPlanError):
    """Raised when corridor-QP local planning fails without a reusable fallback tail."""


def has_corridor_qp() -> bool:
    """Return True when the C++ corridor-QP OSQP bindings are available."""
    return bool(_cpp is not None and getattr(_cpp, "HAS_CORRIDOR_QP", False))


@dataclass
class CorridorQpConfig:
    """Configuration for CorridorQpLocalPlanner."""

    # Route lookahead, local A* guide, and horizon truncation
    lookahead_m: float = 4.0
    horizon_m: float = 2.0
    min_seg_len_m: float = 0.35
    goal_walk_max_m: float = 3.0
    goal_walk_step_m: float = 0.05

    # Corridor construction
    wall_inflation_m: float = 0.15
    corridor_expand_m: float = 0.35
    influence_m: float = 0.9
    max_planes: int = 16
    plane_spacing_m: float = 0.15
    static_crop_margin_m: float = 1.2

    # Speed, time allocation, and start acceleration estimation
    v_target_ratio: float = 0.07 / 0.15
    v_cap_ratio: float = 0.95
    # End speed of a plan cut at the horizon, along the last segment. 0 would stop the
    # vehicle at every local target whenever the next plan is late or a replan fails.
    v_tail_ratio: float = 0.07 / 0.15
    t_min_s: float = 3.0
    t_first_min_s: float = 1.0
    a0_cap_ratio: float = 0.70
    a0_proj_and_decay: bool = True
    a0_decay: float = 0.5
    replan_dt_nom_s: float = 1.0

    # Wrench envelope (production wrench_envelope is pre-scaled by input_envelope_safety)
    envelope_safety: float = 0.70
    input_envelope_safety: float = 0.70
    constraint_dt_s: float = 0.5
    wrench_dt_s: float = 1.0
    n_samp: int = -1
    n_w: int = -1

    # C++ OSQP solver and retry settings
    qp_eps: float = 1e-5
    qp_time_limit_s: float = 0.30
    qp_polish: bool = False
    qp_max_iter: int = 400000
    max_retries: int = 2
    time_stretch: float = 1.5
    plan_time_budget_s: float = 0.75

    # Tail reuse and goal hold
    enable_reuse: bool = True
    reuse_pos_tol_m: float = 0.15
    reuse_vel_tol_mps: float = 0.02
    tail_probe_dt_s: float = 0.50
    reuse_depth_clearance_m: float = 0.20
    reuse_static_clearance_m: float = 0.10
    regen_remaining_m: float = 1.2
    regen_remaining_s: float = 8.0
    goal_hold_tol_m: float = 0.05

    # Attitude reference threshold and per-axis acceleration limits
    attitude_speed_threshold: float = 0.02
    a_max_axis: tuple[float, float, float] = (
        0.181 / 3.216,
        0.0996 / 3.216,
        0.122 / 3.216,
    )


CorridorQpPlan = LocalPlan

_FORWARD_AXIS = np.array([1.0, 0.0, 0.0])
_IDENTITY_QUAT = np.array([0.0, 0.0, 0.0, 1.0])


def _shortest_arc_quat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 1.0 - 1e-9:
        return _IDENTITY_QUAT.copy()
    if dot < -1.0 + 1e-9:
        trial = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, trial)
        axis = axis / np.linalg.norm(axis)
        return np.array([axis[0], axis[1], axis[2], 0.0])
    axis = np.cross(a, b)
    q = np.array([axis[0], axis[1], axis[2], 1.0 + dot])
    return q / np.linalg.norm(q)


def _attitude_reference(direction: np.ndarray, threshold: float) -> np.ndarray:
    d = np.asarray(direction, dtype=float)
    n = float(np.linalg.norm(d))
    if n < threshold:
        return _IDENTITY_QUAT.copy()
    return _shortest_arc_quat(_FORWARD_AXIS, d / n)


def _normalized_to_physical_quintic(coeffs_norm: np.ndarray, seg_times: np.ndarray) -> np.ndarray:
    """Convert normalized (3, n_seg, 6) coeffs in tau in [0, 1] to physical (n_seg, 3, 6)."""
    n_seg = len(seg_times)
    c_phys = np.empty((n_seg, 3, 6), dtype=float)
    powers = np.arange(6, dtype=float)
    for s in range(n_seg):
        inv_t = float(seg_times[s]) ** (-powers)
        c_phys[s] = coeffs_norm[:, s, :] * inv_t[None, :]
    return c_phys


def _hold_trajectory(pos: np.ndarray, dt: float = 0.05) -> GcopterTrajectory:
    coeffs = np.zeros((1, 3, 6), dtype=float)
    coeffs[0, :, 0] = np.asarray(pos, dtype=float)
    return GcopterTrajectory(coeffs, [max(float(dt), 1e-3)])


class CorridorQpLocalPlanner:
    """One-shot piecewise-quintic corridor-QP local planner backed by C++ OSQP."""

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
        config: Optional[CorridorQpConfig] = None,
    ):
        if not has_corridor_qp():
            raise ImportError(
                "sobits_intball2_gnc_cpp was built without OSQP (corridor_qp unavailable)"
            )
        self.config = CorridorQpConfig() if config is None else config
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
        self._a_max_axis = np.asarray(cfg.a_max_axis, dtype=float)

        # Avoid double-scaling: production wrench_envelope is already scaled by input_envelope_safety.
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
        self._prev_v0: Optional[np.ndarray] = None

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

    def _envelope_world(self, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Rotate force envelope into world frame and pre-multiply by mass (accel space)."""
        q = _attitude_reference(direction, self.config.attitude_speed_threshold)
        R = Rotation.from_quat(q).as_matrix()  # body -> world
        Hw = (self._env_H_force @ R.T) * self.mass
        h = self._env_h.copy()
        scale = np.max(np.abs(Hw), axis=1)
        scale = np.where(scale > 1e-12, scale, 1.0)
        return Hw / scale[:, None], h / scale

    def _seg_times(self, wps: np.ndarray, v0: np.ndarray) -> np.ndarray:
        cfg = self.config
        lens = np.linalg.norm(np.diff(wps, axis=0), axis=1)
        times = np.maximum(cfg.t_min_s, lens / max(self.v_target, 1e-3))
        if len(lens) > 0:
            d0 = wps[1] - wps[0]
            n0 = float(np.linalg.norm(d0))
            if n0 > 1e-9:
                v_along = max(0.0, float(np.dot(v0, d0 / n0)))
                times[0] = max(cfg.t_first_min_s, lens[0] / max(self.v_target, v_along, 1e-3))
        return times

    def _estimate_a0(
        self,
        v0: np.ndarray,
        t_active: float,
        H_world: np.ndarray,
        h_env: np.ndarray,
    ) -> np.ndarray:
        cfg = self.config
        if self._prev_v0 is None:
            return np.zeros(3, dtype=float)
        dt = float(t_active) if t_active > 1e-3 else float(cfg.replan_dt_nom_s)
        a_cap = self._a_max_axis * float(cfg.a0_cap_ratio)
        a0 = np.clip((v0 - self._prev_v0) / dt, -a_cap, a_cap)
        if cfg.a0_proj_and_decay and np.any(a0 != 0.0) and len(h_env) > 0:
            ratios = (H_world @ a0) / np.where(np.abs(h_env) > 1e-12, h_env, 1.0)
            env_ratio0 = float(np.max(ratios))
            if env_ratio0 > 0.95:
                a0 = a0 * (0.95 / env_ratio0)
        return a0

    def _build_corridor(
        self,
        wps: np.ndarray,
        static_points,
        depth_points: np.ndarray,
    ) -> tuple[list, int, int]:
        cfg = self.config
        walls = np.asarray(static_points, dtype=float).reshape(-1, 3)
        if len(walls):
            lo = wps.min(axis=0) - cfg.static_crop_margin_m
            hi = wps.max(axis=0) + cfg.static_crop_margin_m
            mask = np.all((walls >= lo) & (walls <= hi), axis=1)
            static_near = walls[mask]
        else:
            static_near = np.zeros((0, 3), dtype=float)

        point_sets = [
            (depth_points, float(self.depth_inflation)),
            (static_near, float(cfg.wall_inflation_m)),
        ]
        ok, err, segs, n_planes, n_relaxed = _cpp.build_corridor_planes(
            np.asarray(wps, dtype=float),
            point_sets,
            float(cfg.corridor_expand_m),
            float(cfg.influence_m),
            int(cfg.max_planes),
            float(cfg.plane_spacing_m),
            "relax_keep",
        )
        if not ok:
            raise CorridorQpPlanError(f"corridor build failed: {err}")
        corridor = [
            (
                np.asarray(lo_c, dtype=float),
                np.asarray(hi_c, dtype=float),
                [(np.asarray(pt, dtype=float), np.asarray(nm, dtype=float)) for pt, nm in pls],
            )
            for lo_c, hi_c, pls in segs
        ]
        return corridor, int(n_planes), int(n_relaxed)

    def _fallback_or_raise(
        self,
        exc: Exception,
        p0: np.ndarray,
        v0: np.ndarray,
        static_points,
        depth_points: np.ndarray,
        active: Optional[LocalPlan],
        t_active: float,
        t0: float,
    ) -> LocalPlan:
        if active is not None:
            tail_traj, _ = self._guide.reuse_tail(
                p0, v0, static_points, depth_points, active, t_active, ignore_ending=True
            )
            if tail_traj is not None:
                self._prev_v0 = v0.copy()
                return LocalPlan(
                    trajectory=tail_traj,
                    waypoints=active.waypoints.copy(),
                    v_tail=active.v_tail.copy(),
                    reaches_goal=active.reaches_goal,
                    reused=False,
                    replan_failure=True,
                    info={
                        "mode": "fallback",
                        "error": str(exc),
                        "solve_s": time.perf_counter() - t0,
                    },
                )
        raise CorridorQpPlanError(str(exc)) from exc

    def plan(
        self,
        p0,
        v0,
        static_points,
        depth_points,
        active: Optional[LocalPlan] = None,
        t_active: float = 0.0,
    ) -> LocalPlan:
        """Compute one local corridor-QP trajectory from ``(p0, v0)``."""
        t0 = time.perf_counter()
        cfg = self.config
        p0_arr = np.asarray(p0, dtype=float)
        v0_arr = np.asarray(v0, dtype=float)
        if p0_arr.shape != (3,) or not np.all(np.isfinite(p0_arr)):
            raise ValueError("p0 must be a finite 3-vector")
        if v0_arr.shape != (3,) or not np.all(np.isfinite(v0_arr)):
            raise ValueError("v0 must be a finite 3-vector")
        depth_arr = np.asarray(depth_points, dtype=float).reshape(-1, 3)

        if cfg.enable_reuse and active is not None:
            tail_traj, reason = self._guide.reuse_tail(
                p0_arr, v0_arr, static_points, depth_arr, active, t_active
            )
            if tail_traj is not None:
                self._prev_v0 = v0_arr.copy()
                return LocalPlan(
                    trajectory=tail_traj,
                    waypoints=active.waypoints.copy(),
                    v_tail=active.v_tail.copy(),
                    reaches_goal=active.reaches_goal,
                    reused=True,
                    replan_failure=False,
                    info={
                        "mode": "reuse",
                        "solve_s": time.perf_counter() - t0,
                        "regen_remaining_m": active.info.get(
                            "regen_remaining_m", cfg.regen_remaining_m
                        ),
                        "regen_remaining_s": active.info.get(
                            "regen_remaining_s", cfg.regen_remaining_s
                        ),
                    },
                )
            goal = self._guide.route.points[-1]
            if (
                reason == "tail-exhausted"
                and active.reaches_goal
                and float(np.linalg.norm(p0_arr - goal)) <= cfg.goal_hold_tol_m
            ):
                self._prev_v0 = v0_arr.copy()
                return LocalPlan(
                    trajectory=_hold_trajectory(p0_arr),
                    waypoints=np.array([p0_arr, p0_arr], dtype=float),
                    v_tail=np.zeros(3, dtype=float),
                    reaches_goal=True,
                    reused=True,
                    replan_failure=False,
                    info={"mode": "hold", "solve_s": time.perf_counter() - t0},
                )

        try:
            goal_pt, is_final = self._guide.walked_goal(p0_arr)
            wps_full = self._guide.guide_waypoints(p0_arr, goal_pt)
            wps, truncated = self._guide.truncate_waypoints(wps_full)
            reaches_goal = bool(is_final and not truncated)

            H_world, h_env = self._envelope_world(wps[-1] - p0_arr)
            tangent = wps[-1] - wps[-2]
            tangent_norm = float(np.linalg.norm(tangent))
            if reaches_goal or tangent_norm <= 1e-9:
                v_tail = np.zeros(3, dtype=float)
            else:
                v_tail = (tangent / tangent_norm) * (self.v_max * float(cfg.v_tail_ratio))
            a0 = self._estimate_a0(v0_arr, t_active, H_world, h_env)
            seg_times = self._seg_times(wps, v0_arr)
            corridor, n_planes, n_relaxed = self._build_corridor(wps, static_points, depth_arr)

            rem_budget = (
                max(0.05, float(cfg.plan_time_budget_s) - (time.perf_counter() - t0))
                if cfg.plan_time_budget_s > 0.0
                else 0.0
            )
            ok, status, coeffs_flat, final_times, final_a0, n_retries = (
                _cpp.solve_corridor_qp_with_retry(
                    np.asarray(wps, dtype=float),
                    [float(t) for t in seg_times],
                    corridor,
                    v0_arr,
                    a0,
                    v_tail,
                    self._a_max_axis,
                    float(self.v_max * cfg.v_cap_ratio),
                    H_world,
                    h_env,
                    float(cfg.constraint_dt_s),
                    float(cfg.wrench_dt_s),
                    int(cfg.n_samp),
                    int(cfg.n_w),
                    float(cfg.qp_eps),
                    float(cfg.qp_time_limit_s),
                    bool(cfg.qp_polish),
                    int(cfg.qp_max_iter),
                    int(cfg.max_retries),
                    float(cfg.time_stretch),
                    bool(cfg.a0_proj_and_decay),
                    float(cfg.a0_decay),
                    float(rem_budget),
                )
            )
            if not ok:
                raise CorridorQpPlanError(f"corridor_qp solve failed: status={status}")

            final_times_arr = np.asarray(final_times, dtype=float)
            n_seg = len(final_times_arr)
            coeffs_norm = np.asarray(coeffs_flat, dtype=float).reshape(3, n_seg, 6)
            coeffs_phys = _normalized_to_physical_quintic(coeffs_norm, final_times_arr)
            traj = GcopterTrajectory(coeffs_phys, final_times_arr)
            self._prev_v0 = v0_arr.copy()

            path_len = float(np.sum(np.linalg.norm(np.diff(wps, axis=0), axis=1)))
            regen_m = min(cfg.regen_remaining_m, 0.4 * path_len)
            regen_s = min(cfg.regen_remaining_s, 0.4 * traj.duration)
            return LocalPlan(
                trajectory=traj,
                waypoints=wps,
                v_tail=v_tail,
                reaches_goal=reaches_goal,
                reused=False,
                replan_failure=False,
                info={
                    "mode": "solve",
                    "status": str(status),
                    "n_seg": n_seg,
                    "n_planes": n_planes,
                    "n_relaxed": n_relaxed,
                    "n_retries": int(n_retries),
                    "final_a0": np.asarray(final_a0, dtype=float).tolist(),
                    "solve_s": time.perf_counter() - t0,
                    "regen_remaining_m": regen_m,
                    "regen_remaining_s": regen_s,
                },
                sfc_halfspaces=corridor_segments_to_halfspaces(corridor),
            )
        except Exception as exc:
            return self._fallback_or_raise(
                exc, p0_arr, v0_arr, static_points, depth_arr, active, t_active, t0
            )

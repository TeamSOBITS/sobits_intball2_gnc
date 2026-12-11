#!/usr/bin/env python3
"""Astrobee-style degree-7 Hermite corridor-QP local planner (C++ OSQP backend)."""

from dataclasses import dataclass
import time
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation

try:
    import sobits_intball2_gnc_cpp as _cpp
except ImportError:
    _cpp = None

from sobits_intball2_gnc.guidance.planners.astrobee_qp.astrobee_qp_trajectory import (
    AstrobeeQpTrajectory,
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


class AstrobeeQpPlanError(LocalPlanError):
    """Raised when Astrobee-QP local planning fails without a reusable fallback tail."""


def has_astrobee_qp() -> bool:
    """Return True when the C++ Astrobee-QP OSQP bindings are available."""
    return bool(_cpp is not None and getattr(_cpp, "HAS_ASTROBEE_QP", False))


@dataclass
class AstrobeeQpConfig:
    """Configuration for AstrobeeQpLocalPlanner."""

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
    max_planes: int = 32
    plane_spacing_m: float = 0.15
    static_crop_margin_m: float = 1.2

    # Speed, time allocation, and post-solve feasibility scaling
    v_nominal_ratio: float = 0.10 / 0.15
    v_tail_ratio: float = 0.70
    t_seg_min_s: float = 1.0
    a0_cap_ratio: float = 0.70
    replan_dt_nom_s: float = 1.0
    max_time_scale_resolves: int = 3
    scale_safety: float = 1.005
    time_scale_dt_s: float = 0.02
    max_qp_retries: int = 2
    retry_time_stretch: float = 1.5

    # Wrench envelope (production wrench_envelope is pre-scaled by input_envelope_safety)
    envelope_safety: float = 0.70
    input_envelope_safety: float = 0.70

    # C++ OSQP solver settings
    n_corridor_samples: int = 9
    fix_var_scale: bool = True
    qp_eps: float = 1e-5
    qp_max_iter: int = 50000
    qp_time_limit_s: float = 0.65
    qp_polish: bool = False
    plan_time_budget_s: float = 0.65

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


AstrobeeQpPlan = LocalPlan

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


def _hold_trajectory(pos: np.ndarray, dt: float = 0.05) -> AstrobeeQpTrajectory:
    coeffs = np.zeros((1, 3, 8), dtype=float)
    coeffs[0, :, 0] = np.asarray(pos, dtype=float)
    return AstrobeeQpTrajectory(coeffs, [max(float(dt), 1e-3)])


class AstrobeeQpLocalPlanner:
    """One-shot Astrobee-style degree-7 Hermite corridor-QP local planner."""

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
        config: Optional[AstrobeeQpConfig] = None,
    ):
        if not has_astrobee_qp():
            raise ImportError(
                "sobits_intball2_gnc_cpp was built without OSQP (astrobee_qp unavailable)"
            )
        self.config = AstrobeeQpConfig() if config is None else config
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
        self._prev_knot_vals: Optional[np.ndarray] = None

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

    def _estimate_a0(self, v0: np.ndarray, t_active: float) -> np.ndarray:
        cfg = self.config
        if self._prev_v0 is None:
            return np.zeros(3, dtype=float)
        dt = float(t_active) if t_active > 1e-3 else float(cfg.replan_dt_nom_s)
        a_cap = self._a_max_axis * float(cfg.a0_cap_ratio)
        return np.clip((v0 - self._prev_v0) / dt, -a_cap, a_cap)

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
            raise AstrobeeQpPlanError(f"corridor build failed: {err}")
        corridor = [
            (
                np.asarray(lo_c, dtype=float),
                np.asarray(hi_c, dtype=float),
                [(np.asarray(pt, dtype=float), np.asarray(nm, dtype=float)) for pt, nm in pls],
            )
            for lo_c, hi_c, pls in segs
        ]
        return corridor, int(n_planes), int(n_relaxed)

    def _solve_once(
        self,
        wps: np.ndarray,
        seg_times: np.ndarray,
        corridor: list,
        v0: np.ndarray,
        a0: np.ndarray,
        v_tail: np.ndarray,
        H_world: np.ndarray,
        h_env: np.ndarray,
        time_limit_s: float,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        cfg = self.config
        n_seg = len(seg_times)
        n_knot = n_seg + 1
        warm = (
            self._prev_knot_vals.ravel().tolist()
            if (
                self._prev_knot_vals is not None
                and self._prev_knot_vals.shape == (3, n_knot, 4)
            )
            else []
        )
        ok, status, knot_flat, coeffs_flat = _cpp.solve_astrobee_qp(
            [float(t) for t in seg_times],
            corridor,
            np.asarray(wps[0], dtype=float),
            v0,
            a0,
            np.asarray(wps[-1], dtype=float),
            v_tail,
            H_world,
            h_env,
            int(cfg.n_corridor_samples),
            bool(cfg.fix_var_scale),
            float(cfg.qp_eps),
            int(cfg.qp_max_iter),
            float(time_limit_s),
            bool(cfg.qp_polish),
            warm,
        )
        if not ok:
            raise AstrobeeQpPlanError(f"astrobee_qp solve failed: status={status}")
        knot_vals = np.asarray(knot_flat, dtype=float).reshape(3, n_knot, 4)
        coeffs_norm = np.asarray(coeffs_flat, dtype=float).reshape(3, n_seg, 8)
        self._prev_knot_vals = knot_vals.copy()
        return knot_vals, coeffs_norm, str(status)

    def _time_scale_factor(
        self,
        traj: AstrobeeQpTrajectory,
        v0: np.ndarray,
        H_world: np.ndarray,
        h_env: np.ndarray,
    ) -> float:
        cfg = self.config
        dt = float(cfg.time_scale_dt_s)
        dur = traj.duration
        n_steps = max(2, int(round(dur / dt)) + 1)
        ts = np.linspace(0.0, dur, n_steps)
        _, vel, acc = traj.sample_many(ts)
        if len(vel) > 1:
            vel_m, acc_m = vel[1:], acc[1:]
        else:
            vel_m, acc_m = vel, acc
        max_speed = float(np.linalg.norm(vel_m, axis=1).max()) if len(vel_m) else 0.0
        max_acc_ratio = (
            float(np.max(np.abs(acc_m) / self._a_max_axis[None, :])) if len(acc_m) else 0.0
        )
        max_env_ratio = 0.0
        if len(acc_m) and len(h_env):
            env = acc_m @ H_world.T
            max_env_ratio = float(np.max(env / np.where(np.abs(h_env) > 1e-12, h_env, 1.0)[None, :]))
        v_denom = max(self.v_max, float(np.linalg.norm(v0)))
        return max(
            1.0,
            max_speed / v_denom,
            float(np.sqrt(max(max_acc_ratio, 0.0))),
            float(np.sqrt(max(max_env_ratio, 0.0))),
        )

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
        raise AstrobeeQpPlanError(str(exc)) from exc

    def plan(
        self,
        p0,
        v0,
        static_points,
        depth_points,
        active: Optional[LocalPlan] = None,
        t_active: float = 0.0,
    ) -> LocalPlan:
        """Compute one local Astrobee-QP trajectory from ``(p0, v0)``."""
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

            if reaches_goal:
                v_tail = np.zeros(3, dtype=float)
            else:
                tangent = wps[-1] - wps[-2]
                tn = float(np.linalg.norm(tangent))
                v_tail = (
                    (tangent / tn) * (self.v_max * float(cfg.v_tail_ratio))
                    if tn > 1e-9
                    else np.zeros(3, dtype=float)
                )

            H_world, h_env = self._envelope_world(wps[-1] - p0_arr)
            a0 = self._estimate_a0(v0_arr, t_active)
            lens = np.linalg.norm(np.diff(wps, axis=0), axis=1)
            v_nom = max(self.v_max * float(cfg.v_nominal_ratio), 1e-3)
            seg_times = np.maximum(cfg.t_seg_min_s, lens / v_nom)
            corridor, n_planes, n_relaxed = self._build_corridor(wps, static_points, depth_arr)

            # Initial solve with time-stretch retries on primal infeasibility.
            n_retries = 0
            last_exc: Optional[Exception] = None
            coeffs_norm = None
            status = "unsolved"
            for attempt in range(max(0, int(cfg.max_qp_retries)) + 1):
                elapsed = time.perf_counter() - t0
                rem = float(cfg.plan_time_budget_s) - elapsed if cfg.plan_time_budget_s > 0.0 else cfg.qp_time_limit_s
                if cfg.plan_time_budget_s > 0.0 and rem <= 1e-2:
                    break
                tl = min(float(cfg.qp_time_limit_s), rem) if cfg.plan_time_budget_s > 0.0 else float(cfg.qp_time_limit_s)
                try:
                    _, coeffs_norm, status = self._solve_once(
                        wps, seg_times, corridor, v0_arr, a0, v_tail, H_world, h_env, tl
                    )
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt < int(cfg.max_qp_retries):
                        n_retries += 1
                        seg_times = seg_times * float(cfg.retry_time_stretch)

            if coeffs_norm is None:
                raise last_exc if last_exc is not None else AstrobeeQpPlanError("astrobee_qp failed")

            traj = AstrobeeQpTrajectory.from_normalized_coeffs(coeffs_norm, seg_times)
            scale = self._time_scale_factor(traj, v0_arr, H_world, h_env)
            n_resolves = 0
            while scale > 1.0 + 1e-6 and n_resolves < int(cfg.max_time_scale_resolves):
                elapsed = time.perf_counter() - t0
                if cfg.plan_time_budget_s > 0.0 and (float(cfg.plan_time_budget_s) - elapsed) <= 0.05:
                    break
                eff = scale * float(cfg.scale_safety)
                cand_times = seg_times * eff
                tl = (
                    min(float(cfg.qp_time_limit_s), float(cfg.plan_time_budget_s) - elapsed)
                    if cfg.plan_time_budget_s > 0.0
                    else float(cfg.qp_time_limit_s)
                )
                try:
                    _, cand_coeffs, cand_status = self._solve_once(
                        wps, cand_times, corridor, v0_arr, a0, v_tail, H_world, h_env, tl
                    )
                except Exception:
                    break
                seg_times = cand_times
                coeffs_norm = cand_coeffs
                status = cand_status
                traj = AstrobeeQpTrajectory.from_normalized_coeffs(coeffs_norm, seg_times)
                scale = self._time_scale_factor(traj, v0_arr, H_world, h_env)
                n_resolves += 1

            # Fallback uniform time scaling if limits still slightly exceeded.
            if scale > 1.0 + 1e-6:
                eff = scale * float(cfg.scale_safety)
                seg_times = seg_times * eff
                traj = AstrobeeQpTrajectory.from_normalized_coeffs(coeffs_norm, seg_times)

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
                    "n_seg": len(seg_times),
                    "n_planes": n_planes,
                    "n_relaxed": n_relaxed,
                    "n_retries": n_retries,
                    "n_time_scale_resolves": n_resolves,
                    "final_time_scale": float(scale),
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

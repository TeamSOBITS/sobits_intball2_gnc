#!/usr/bin/env python3
"""GuSTO-style SCP one-shot local planner (C++ OSQP backend)."""

from dataclasses import dataclass
import time
from typing import Any, Optional

import numpy as np
from scipy.spatial import cKDTree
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
)
from sobits_intball2_gnc.guidance.planners.scp_gusto.gusto_trajectory import GustoTrajectory


class GustoPlanError(LocalPlanError):
    """Raised when local GuSTO planning fails without a reusable fallback tail."""


@dataclass
class GustoConfig:
    """Configuration for GustoLocalPlanner (adopted benchmark defaults)."""

    # Route lookahead, local A* guide, and horizon truncation
    lookahead_m: float = 4.0
    horizon_m: float = 2.5
    min_seg_len_m: float = 0.35
    goal_walk_max_m: float = 3.0
    goal_walk_step_m: float = 0.05

    # Point-cloud linearization and clearance buffers
    wall_inflation_m: float = 0.18
    human_hard_floor_m: float = 0.0
    buffer_depth_m: float = 0.02
    buffer_wall_m: float = 0.01
    k_depth: int = 2
    k_static: int = 2
    point_spacing_m: float = 0.15

    # Time allocation and retries (adopted overrides: alpha=0.75, retry_time_scale=1.3)
    alpha: float = 0.75
    retry_time_scale: float = 1.3
    retry_knot_scale: float = 1.5
    max_time_retries: int = 2
    t_min_s: float = 6.0
    t_max_s: float = 140.0
    min_knots: int = 8
    max_knots: int = 80

    # SCP outer loop and discretization
    knot_dt: float = 0.5
    step_tol: float = 0.015
    max_iter: int = 15
    plan_dt: float = 0.05
    # Wrench envelope: GuidanceNode builds wrench_envelope with
    # guidance.wrench_envelope_safety_margin (default 0.7). Keep
    # input_envelope_safety equal to that pre-scaling factor (both in (0, 1])
    # so _safety_scale = envelope_safety / input_envelope_safety avoids mismatch.
    envelope_safety: float = 0.7
    input_envelope_safety: float = 0.7
    rate_w: float = 5.0
    penalty_w: float = 1000.0
    rho0: float = 0.25
    rho_min: float = 0.008
    rho_max: float = 0.6
    viol_tol: float = 1e-3
    post_viol_tol: float = 1e-3
    # GuSTO trust-region acceptance thresholds and omega penalty escalation (C++ defaults)
    gusto_rho_good: float = 0.1
    gusto_rho_accept: float = 0.9
    omega_grow: float = 2.0
    omega_max: float = 1e5

    # C++ OSQP solver settings
    osqp_eps: float = 1e-6
    osqp_max_iter: int = 20000
    osqp_time_limit_s: float = 0.25
    osqp_polish: bool = False

    # Tail reuse and goal hold (adopted override: reuse_depth_clearance_m=0.20)
    reuse_pos_tol_m: float = 0.15
    reuse_vel_tol_mps: float = 0.02
    tail_probe_dt_s: float = 0.50
    reuse_depth_clearance_m: float = 0.20
    reuse_static_clearance_m: float = 0.10
    regen_remaining_m: float = 1.2
    regen_remaining_s: float = 8.0
    goal_hold_tol_m: float = 0.05

    # Attitude reference threshold and per-axis body force limits [N]
    # (a_max_axis is derived as f_max_axis / mass unless explicitly overridden)
    attitude_speed_threshold: float = 0.02
    f_max_axis: tuple[float, float, float] = (0.181, 0.0996, 0.122)
    a_max_axis: Optional[tuple[float, float, float]] = None

    # v2.0 common platform toggles (all default OFF to preserve v1.0 replan_gusto bit-for-bit)
    clearance_aware_astar: bool = False
    clearance_preserving_shortcut: bool = False


GustoPlan = LocalPlan

_FORWARD_AXIS = np.array([1.0, 0.0, 0.0])
_IDENTITY_QUAT = np.array([0.0, 0.0, 0.0, 1.0])


# Private copies of benchmark yaw_ref helpers so _envelope_world matches
# reference attitude orientation numerically without extra dependencies
# or production compute_q_des.
def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]])


def _shortest_arc_quat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    cross = np.cross(a, b)
    dot = float(np.dot(a, b))
    if dot < -1.0 + 1e-9:
        axis = np.array([1.0, 0.0, 0.0])
        if abs(a[0]) > 0.9:
            axis = np.array([0.0, 1.0, 0.0])
        axis = axis - a * float(np.dot(axis, a))
        axis = axis / np.linalg.norm(axis)
        return np.array([axis[0], axis[1], axis[2], 0.0])
    q = np.array([cross[0], cross[1], cross[2], 1.0 + dot])
    return q / np.linalg.norm(q)


def _preserve_roll(q_ref: np.ndarray, axis: np.ndarray, reference_q: np.ndarray) -> np.ndarray:
    q_diff = _quat_mul(_quat_conj(q_ref), reference_q)
    proj = float(np.dot(q_diff[:3], axis)) * axis
    twist = np.array([proj[0], proj[1], proj[2], q_diff[3]])
    norm = np.linalg.norm(twist)
    if norm < 1e-9:
        return q_ref
    return _quat_mul(q_ref, twist / norm)


def _compute_q_des(v_des: np.ndarray, prev_q_des, speed_threshold: float) -> np.ndarray:
    v_des = np.asarray(v_des, dtype=float)
    speed = float(np.linalg.norm(v_des))
    if speed < speed_threshold:
        if prev_q_des is None:
            return _IDENTITY_QUAT.copy()
        return np.asarray(prev_q_des, dtype=float)
    target = _shortest_arc_quat(_FORWARD_AXIS, v_des / speed)
    if prev_q_des is None:
        return target
    return _preserve_roll(target, _FORWARD_AXIS, np.asarray(prev_q_des, dtype=float))


def _attitude_reference(vel: np.ndarray, speed_threshold: float, prev_q_des=None) -> np.ndarray:
    vel = np.asarray(vel, dtype=float)
    speed = np.linalg.norm(vel, axis=1)
    active = speed >= speed_threshold
    prev0 = None if prev_q_des is None else np.asarray(prev_q_des, dtype=float)
    if prev0 is not None:
        prev0 = prev0 / np.linalg.norm(prev0)
    q = np.tile(_IDENTITY_QUAT if prev0 is None else prev0, (len(vel), 1))
    if not np.any(active):
        return q
    first = int(np.argmax(active))
    q0 = _compute_q_des(vel[first], prev0, speed_threshold)
    if prev0 is not None and float(np.dot(q0, prev0)) < 0.0:
        q0 = -q0
    prev = q0
    for k in range(len(vel)):
        if k <= first:
            q[k] = q0
        else:
            prev = _compute_q_des(vel[k], prev, speed_threshold)
            if float(np.dot(prev, q[k - 1])) < 0.0:
                prev = -prev
            q[k] = prev
    return q


def _require_cpp():
    if (
        _cpp is None
        or not getattr(_cpp, "HAS_OSQP", False)
        or not hasattr(_cpp, "ScpSubproblemSolver")
    ):
        raise GustoPlanError("sobits_intball2_gnc_cpp with OSQP ScpSubproblemSolver is required")
    return _cpp


def _true_point_violation(
    positions: np.ndarray,
    depth_tree: Optional[cKDTree],
    static_tree: Optional[cKDTree],
    resolution: float,
    depth_inflation: float,
    wall_inflation: float,
) -> float:
    if len(positions) == 0:
        return 0.0
    half_res = 0.5 * float(resolution)
    max_viol = 0.0
    if depth_tree is not None:
        d, _ = depth_tree.query(positions)
        surf = d - half_res
        max_viol = max(max_viol, float(np.max(np.maximum(0.0, float(depth_inflation) - surf))))
    if static_tree is not None:
        d, _ = static_tree.query(positions)
        max_viol = max(max_viol, float(np.max(np.maximum(0.0, float(wall_inflation) - d))))
    return max_viol


class GustoLocalPlanner:
    """GuSTO SCP one-cycle local planner using the C++ OSQP outer loop."""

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
        config: Optional[GustoConfig] = None,
        static_esdf: Any = None,
    ):
        _require_cpp()
        self.config = GustoConfig() if config is None else config
        cfg = self.config
        self._static_esdf = static_esdf
        if not np.isfinite(cfg.envelope_safety) or not (0.0 < float(cfg.envelope_safety) <= 1.0):
            raise ValueError("config.envelope_safety must be finite and in (0, 1]")
        if not np.isfinite(cfg.input_envelope_safety) or not (0.0 < float(cfg.input_envelope_safety) <= 1.0):
            raise ValueError("config.input_envelope_safety must be finite and in (0, 1]")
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
        self._env_H_force = env_F_arr[:, :3].copy()
        self._env_h = env_g_arr.copy()

        self.mass = float(mass)
        self.inertia = float(inertia)
        self.v_max = float(v_max)
        self.depth_inflation = float(depth_inflation)
        if self.mass <= 0.0 or self.inertia <= 0.0 or self.v_max <= 0.0 or self.depth_inflation < 0.0:
            raise ValueError("mass, inertia, v_max must be > 0 and depth_inflation >= 0")

        # GU-M4: Avoid double-scaling when input wrench_envelope is pre-scaled by input_envelope_safety,
        # while applying envelope_safety accurately whenever it differs from input_envelope_safety.
        self._safety_scale = float(cfg.envelope_safety) / float(cfg.input_envelope_safety)
        if cfg.a_max_axis is not None:
            self._a_max_axis = np.asarray(cfg.a_max_axis, dtype=float)
        else:
            self._a_max_axis = np.asarray(cfg.f_max_axis, dtype=float) / self.mass

    @property
    def grid(self):
        return self._guide.grid

    @grid.setter
    def grid(self, value) -> None:
        self._guide.grid = value

    def _envelope_world(self, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        direction = np.asarray(direction, dtype=float)
        if float(np.linalg.norm(direction)) < 1e-9:
            q = _IDENTITY_QUAT.copy()
        else:
            q = _attitude_reference(
                direction[None, :],
                speed_threshold=float(self.config.attitude_speed_threshold),
            )[0]
        R = Rotation.from_quat(q).as_matrix()
        Hw = (self._env_H_force @ R.T) * self.mass
        h = self._env_h * self._safety_scale
        scale = np.max(np.abs(Hw), axis=1)
        scale = np.where(scale > 1e-12, scale, 1.0)
        return Hw / scale[:, None], h / scale

    @staticmethod
    def _nudge_waypoints_from_obstacles(
        wps: np.ndarray,
        depth_tree: Optional[cKDTree],
        static_tree: Optional[cKDTree],
        step_m: float = 0.15,
    ) -> np.ndarray:
        """Nudge intermediate guide waypoints away from nearest obstacles for retry."""
        if len(wps) <= 2 or (depth_tree is None and static_tree is None):
            return wps.copy()
        out = wps.copy()
        for idx in range(1, len(out) - 1):
            pt = out[idx]
            best_d = float("inf")
            best_obs = None
            for tree in (depth_tree, static_tree):
                if tree is None:
                    continue
                d, nn = tree.query(pt)
                if float(d) < best_d:
                    best_d = float(d)
                    best_obs = tree.data[int(nn)]
            if best_obs is not None and best_d < 1.0:
                away = pt - best_obs
                nrm = float(np.linalg.norm(away))
                if nrm > 1e-6:
                    out[idx] = pt + (away / nrm) * float(step_m)
        return out

    @staticmethod
    def _sample_polyline(wps: np.ndarray, n_knots: int) -> np.ndarray:
        diffs = np.diff(wps, axis=0)
        lens = np.linalg.norm(diffs, axis=1)
        cum = np.concatenate(([0.0], np.cumsum(lens)))
        total = float(cum[-1])
        if total < 1e-9:
            return np.tile(wps[0], (n_knots + 1, 1))
        s_grid = np.linspace(0.0, total, n_knots + 1)
        return np.column_stack([np.interp(s_grid, cum, wps[:, ax]) for ax in range(3)])

    def _tail_plan(
        self,
        tail_traj: GustoTrajectory,
        active: Optional[GustoPlan],
        goal_point: np.ndarray,
        reaches_goal: bool,
        waypoints: np.ndarray,
        v_tail: np.ndarray,
        n_depth_points: int,
        mode: str,
        status: str,
        t_solve: float,
        error: Optional[str] = None,
    ) -> GustoPlan:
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
        return GustoPlan(
            trajectory=tail_traj,
            waypoints=waypoints.copy(),
            v_tail=v_tail.copy(),
            reaches_goal=bool(reaches_goal),
            reused=mode in ("reuse", "hold"),
            replan_failure=mode == "fallback",
            info=info,
        )

    def plan(
        self,
        p0,
        v0,
        static_points,
        depth_points,
        active: Optional[GustoPlan] = None,
        t_active: float = 0.0,
    ) -> GustoPlan:
        """Run one GuSTO SCP replanning cycle and return a LocalPlan."""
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

        goal = self.route.points[-1]
        if reuse_reason == "tail-exhausted" and float(np.linalg.norm(p0_arr - goal)) <= cfg.goal_hold_tol_m:
            hold_traj = GustoTrajectory(
                np.array([0.0, cfg.plan_dt], dtype=float),
                np.array([p0_arr, p0_arr], dtype=float),
                np.zeros((2, 3), dtype=float),
                np.zeros((1, 3), dtype=float),
            )
            return self._tail_plan(
                hold_traj,
                None,
                goal,
                True,
                np.array([p0_arr, p0_arr], dtype=float),
                np.zeros(3, dtype=float),
                len(depth_arr),
                mode="hold",
                status="goal-hold",
                t_solve=t_solve,
            )

        try:
            goal_pt, is_final = self._guide.walked_goal(p0_arr)
            if cfg.clearance_aware_astar or cfg.clearance_preserving_shortcut:
                wps = self._guide.guide_waypoints(
                    p0_arr,
                    goal_pt,
                    depth_points=depth_arr,
                    static_points=walls,
                    static_esdf=self._static_esdf,
                )
            else:
                wps = self._guide.guide_waypoints(p0_arr, goal_pt)
            wps, truncated = self._guide.truncate_waypoints(wps)
            if truncated:
                is_final = False
            plan_end = np.asarray(wps[-1], dtype=float)

            guide_len = float(np.sum(np.linalg.norm(np.diff(wps, axis=0), axis=1)))
            v0_norm = float(np.linalg.norm(v0_arr))
            a_max_axis_eff = self._a_max_axis * float(cfg.envelope_safety)
            a_eff = max(float(np.min(a_max_axis_eff)), 1e-3)
            t_vel = guide_len / max(float(cfg.alpha) * self.v_max, 0.025)
            t_kin = float(np.sqrt(4.0 * max(guide_len, 0.0) / a_eff)) + v0_norm / a_eff
            total_time = float(np.clip(max(t_vel, t_kin), cfg.t_min_s, cfg.t_max_s))
            if is_final:
                total_time = max(total_time, v0_norm / max(0.5 * a_eff, 1e-3) + 2.0)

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
            depth_tree = cKDTree(depth_pts) if len(depth_pts) else None
            static_tree = cKDTree(static_pts) if len(static_pts) else None

            H_world, h_env = self._envelope_world(plan_end - p0_arr)
            retry_scale = float(cfg.retry_time_scale)
            max_retries = int(cfg.max_time_retries) if retry_scale > 1.0 else 0

            cur = None
            last_status = ""
            converged = False
            n_knots = 0
            dt = 0.0
            total_iters = 0
            retries_used = 0
            time_retries = 0
            clearance_retries = 0
            last_fail_reason = ""
            attempt_times = []
            wps_try = wps.copy()

            attempt_time = float(np.clip(total_time, cfg.t_min_s, cfg.t_max_s))
            n_knots = int(np.clip(round(attempt_time / cfg.knot_dt), cfg.min_knots, cfg.max_knots))

            for retry_idx in range(max_retries + 1):
                if retry_idx > 0:
                    if last_fail_reason == "clearance":
                        clearance_retries += 1
                        retries_used += 1
                        # M-3: On clearance failure, densify knots instead of only stretching time,
                        # and nudge guide waypoints away from obstacles on a subsequent retry.
                        n_knots = int(
                            np.clip(
                                max(n_knots + 1, round(n_knots * float(cfg.retry_knot_scale))),
                                cfg.min_knots,
                                cfg.max_knots,
                            )
                        )
                        if clearance_retries >= 2:
                            wps_try = self._nudge_waypoints_from_obstacles(
                                wps_try, depth_tree, static_tree
                            )
                    else:
                        time_retries += 1
                        next_time = float(
                            np.clip(
                                total_time * (retry_scale ** time_retries),
                                cfg.t_min_s,
                                cfg.t_max_s,
                            )
                        )
                        if attempt_times and next_time <= attempt_times[-1] + 1e-6:
                            break
                        attempt_time = next_time
                        retries_used += 1
                        n_knots = int(
                            np.clip(round(attempt_time / cfg.knot_dt), cfg.min_knots, cfg.max_knots)
                        )

                attempt_times.append(attempt_time)
                dt = attempt_time / n_knots

                sub = cpp.ScpSubproblemSolver(
                    p0_arr,
                    plan_end,
                    int(n_knots),
                    float(dt),
                    v0_arr,
                    float(self.v_max),
                    bool(is_final),
                    a_max_axis_eff,
                    np.asarray(H_world, dtype=float),
                    np.asarray(h_env, dtype=float),
                    int(cfg.k_depth + cfg.k_static),
                    float(cfg.rate_w),
                    float(cfg.penalty_w),
                    float(cfg.osqp_eps),
                    int(cfg.osqp_max_iter),
                    float(cfg.osqp_time_limit_s),
                    bool(cfg.osqp_polish),
                )
                ref = self._sample_polyline(wps_try, n_knots)
                ref[0] = p0_arr
                ref[-1] = plan_end

                cur = None
                ok_tr, conv_tr, it_tr, st_tr, _mer_tr, _v_tr, X_tr, V_tr, A_tr = (
                    sub.solve_trajectory(
                        np.asarray(ref, dtype=float),
                        np.asarray(depth_pts, dtype=float).reshape(-1, 3),
                        np.asarray(static_pts, dtype=float).reshape(-1, 3),
                        float(self.grid.resolution),
                        int(cfg.k_depth),
                        int(cfg.k_static),
                        float(cfg.point_spacing_m),
                        float(self.depth_inflation),
                        float(cfg.buffer_depth_m),
                        float(cfg.wall_inflation_m),
                        float(cfg.buffer_wall_m),
                        float(cfg.rho0),
                        float(cfg.rho_min),
                        float(cfg.rho_max),
                        float(cfg.step_tol),
                        float(cfg.viol_tol) * max(1, n_knots - 1),
                        int(cfg.max_iter),
                        gusto_rho_good=float(cfg.gusto_rho_good),
                        gusto_rho_accept=float(cfg.gusto_rho_accept),
                        omega_grow=float(cfg.omega_grow),
                        omega_max=float(cfg.omega_max),
                    )
                )
                iters = int(it_tr)
                last_status = str(st_tr)
                converged = bool(conv_tr)
                if ok_tr and X_tr is not None:
                    cur = (
                        np.asarray(X_tr, dtype=float),
                        np.asarray(V_tr, dtype=float),
                        np.asarray(A_tr, dtype=float),
                    )
                total_iters += iters
                if cur is not None:
                    # GU-M3: Exempt fixed initial knot k = 0 (p0) from post-solve violation check.
                    cur_viol = _true_point_violation(
                        cur[0][1:],
                        depth_tree,
                        static_tree,
                        self.grid.resolution,
                        max(float(self.depth_inflation), float(cfg.human_hard_floor_m)),
                        cfg.wall_inflation_m,
                    )
                    post_tol = float(cfg.viol_tol if cfg.post_viol_tol is None else cfg.post_viol_tol)
                    if cur_viol <= post_tol:
                        break
                    last_fail_reason = "clearance"
                    cur = None
                else:
                    last_fail_reason = "solver"

            if cur is None:
                raise GustoPlanError(
                    f"scp gusto failed (status={last_status}, "
                    f"retries={retries_used}, "
                    f"attempt_times_s={[round(x, 2) for x in attempt_times]})"
                )

            X, V, A = cur
            traj = GustoTrajectory.from_knots(X, V, A, dt, plan_dt=cfg.plan_dt)
            if not (np.all(np.isfinite(traj.pos)) and np.all(np.isfinite(traj.vel)) and np.all(np.isfinite(traj.acc))):
                raise GustoPlanError("gusto plan produced non-finite samples")

            max_spd = float(np.linalg.norm(traj.vel, axis=1).max())
            v_tail = np.zeros(3, dtype=float) if is_final else np.asarray(V[-1], dtype=float).copy()
            solve_s = time.perf_counter() - t_solve
            plan_len_m = float(np.sum(np.linalg.norm(np.diff(traj.pos, axis=0), axis=1)))
            info = {
                "mode": "generate",
                "regen_reason": reuse_reason,
                "status": last_status,
                "n_depth_points": int(len(depth_arr)),
                "goal_point": [float(x) for x in plan_end],
                "n_waypoints": int(len(wps)),
                "n_knots": int(n_knots),
                "scp_iterations": int(total_iters),
                "converged": bool(converged),
                "alpha": float(cfg.alpha),
                "retry_time_scale": float(retry_scale),
                "n_time_retries": int(retries_used),
                "initial_total_time_s": float(total_time),
                "attempt_times_s": [float(x) for x in attempt_times],
                "v_cap_mps": float(self.v_max),
                "max_speed_plan_mps": max_spd,
                "solve_s": float(solve_s),
                "plan_duration_s": float(traj.duration),
                "regen_remaining_m": min(cfg.regen_remaining_m, 0.4 * plan_len_m),
                "regen_remaining_s": min(cfg.regen_remaining_s, 0.4 * float(traj.duration)),
                "error": None,
            }
            return GustoPlan(
                trajectory=traj,
                waypoints=wps.copy(),
                v_tail=v_tail,
                reaches_goal=bool(is_final),
                reused=False,
                replan_failure=False,
                info=info,
            )
        except (RuntimeError, np.linalg.LinAlgError) as exc:
            tail_fb, _ = self._guide.reuse_tail(
                p0_arr, v0_arr, static_points, depth_arr, active, t_act, ignore_ending=True
            )
            if tail_fb is None or active is None:
                if isinstance(exc, GustoPlanError):
                    raise
                raise GustoPlanError(str(exc)) from exc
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

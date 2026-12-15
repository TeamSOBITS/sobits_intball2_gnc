"""Thin adapters for upstream trajectory-replanning planners (GCOPTER, GuSTO, FOH-SCvx, RRT*)."""

from __future__ import annotations

import time
from typing import Any
import numpy as np

from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlanError
from sobits_intball2_gnc.guidance.planners.scvx.scvx_local_planner import (
    ScvxConfig,
    ScvxLocalPlanner,
)
from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
    GcopterConfig,
    GcopterLocalPlanner,
)
try:
    from sobits_intball2_gnc.guidance.planners.rrt_star.rrt_star_local_planner import (
        RrtStarPlannerConfig,
        path_is_free,
        plan_local_path,
        tracking_point,
    )
    _RRT_STAR_IMPORT_ERROR: ImportError | None = None
except ImportError as _exc:
    RrtStarPlannerConfig = None  # type: ignore[assignment,misc]
    path_is_free = None  # type: ignore[assignment]
    plan_local_path = None  # type: ignore[assignment]
    tracking_point = None  # type: ignore[assignment]
    _RRT_STAR_IMPORT_ERROR = _exc
from sobits_intball2_gnc.guidance.planners.scp_gusto.gusto_local_planner import (
    GustoConfig,
    GustoLocalPlanner,
)

from eval.headless.adapters.base import (
    EVAL_PROFILES,
    SFC_BACKENDS,
    PlannerAdapter,
    PlannerCommand,
    build_global_route,
    register_adapter,
)
from eval.headless.core.esdf import JemEsdf
from eval.headless.core.occupancy import OccupancySnapshot
from eval.headless.core.scenarios import Scenario
from eval.headless.core.defaults import GncDefaults


class _LocalPlanReplanAdapter(PlannerAdapter):
    """Shared wrapper for upstream planners returning ``LocalPlan``."""

    def __init__(
        self,
        name: str,
        ssot: GncDefaults,
        esdf: JemEsdf,
        scenario: Scenario,
        *,
        replan_period_s: float | None = None,
        route_mode: str | None = None,
        use_v_ref: bool | None = None,
        profile: str = "default",
        enable_compute_latency: bool | None = None,
        latency_override_ms: float | None = None,
    ) -> None:
        super().__init__(ssot, esdf, scenario, profile=profile)
        self.name = name
        faithful = profile == "runtime_faithful"
        self.replan_period_s = float(
            replan_period_s if replan_period_s is not None else (1.0 if faithful else 0.5)
        )
        self.route_mode = (
            route_mode if route_mode is not None else ("shortcut_arch" if faithful else "astar")
        )
        self.use_v_ref = bool(use_v_ref if use_v_ref is not None else faithful)
        self.enable_compute_latency = (
            bool(scenario.level_spec.enable_compute_latency)
            if enable_compute_latency is None
            else bool(enable_compute_latency)
        )
        self.latency_override_ms = (
            None if latency_override_ms is None else max(0.0, float(latency_override_ms))
        )
        self._planner = None
        self._active_plan = None
        self._plan_start_t = 0.0
        self._last_replan_t = -1e9
        self._pending: dict[str, Any] | None = None
        self._hover_pos: np.ndarray | None = None

    def _make_planner(self, snapshot: OccupancySnapshot):
        raise NotImplementedError

    def initialize(self, snapshot: OccupancySnapshot) -> None:
        self.global_route = build_global_route(
            self.scenario.start,
            self.scenario.goal,
            snapshot,
            route_mode=self.route_mode,
        )
        self._planner = self._make_planner(snapshot)
        self._active_plan = None
        self._plan_start_t = 0.0
        self._last_replan_t = -1e9
        self._pending = None
        self._hover_pos = None

    def _active_reference_velocity(self, t_active: float, fallback_vel: np.ndarray) -> np.ndarray:
        """Sample reference velocity ``v_ref`` from active trajectory (ROS 2 faithful mode)."""
        if self._active_plan is None or self._active_plan.trajectory is None:
            return np.asarray(fallback_vel, dtype=np.float64)
        traj = self._active_plan.trajectory
        dur = float(getattr(traj, "duration", getattr(traj, "total_time", 0.0)))
        t_eval = min(max(0.0, float(t_active)), max(dur, 0.0))
        sample = traj.sample(t_eval)
        return np.asarray(sample[1], dtype=np.float64)

    def _adopt_plan_result(
        self,
        t_now: float,
        *,
        plan: Any,
        failed_exc: bool,
        t_start: float,
        solve_ms: float = 0.0,
    ) -> tuple[bool, bool, np.ndarray | None, float | None, float | None]:
        if failed_exc or plan is None:
            return False, True, None, None, None
        replanned = False
        plan_pts = None
        plan_lag_ms: float | None = None
        adopted_solve_ms: float | None = None
        if not plan.reused:
            self._active_plan = plan
            self._plan_start_t = float(t_start)
            replanned = True
            plan_lag_ms = max(0.0, (float(t_now) - float(t_start)) * 1e3)
            adopted_solve_ms = float(solve_ms)
            if plan.waypoints is not None and len(plan.waypoints) > 0:
                plan_pts = np.asarray(plan.waypoints, dtype=np.float64)
        elif self._active_plan is None and plan.trajectory is not None:
            self._active_plan = plan
            self._plan_start_t = float(t_start)
            plan_lag_ms = max(0.0, (float(t_now) - float(t_start)) * 1e3)
            adopted_solve_ms = float(solve_ms)
        replan_failed = bool(plan.replan_failure)
        return replanned, replan_failed, plan_pts, plan_lag_ms, adopted_solve_ms

    def step(
        self,
        t: float,
        pos: np.ndarray,
        vel: np.ndarray,
        quat: np.ndarray,
        snapshot: OccupancySnapshot,
    ) -> PlannerCommand:
        t_now = float(t)
        replanned = False
        replan_failed = False
        solve_ms = 0.0
        adopted_solve_ms: float | None = None
        plan_pts = None
        plan_lag_ms: float | None = None

        if (
            self.enable_compute_latency
            and self._pending is not None
            and t_now >= self._pending["t_ready"] - 1e-9
        ):
            pending = self._pending
            self._pending = None
            replanned, replan_failed, plan_pts, plan_lag_ms, adopted_solve_ms = self._adopt_plan_result(
                t_now,
                plan=pending["plan"],
                failed_exc=pending["failed_exc"],
                t_start=pending["t_start"],
                solve_ms=pending["solve_ms"],
            )

        first_attempt = self._active_plan is None and self._last_replan_t < -1e8
        need_replan = first_attempt or (t_now - self._last_replan_t) >= self.replan_period_s - 1e-6
        can_dispatch = (self._pending is None) if self.enable_compute_latency else True
        if can_dispatch and need_replan:
            t_active = max(0.0, float(t_now - self._plan_start_t))
            plan_vel = (
                self._active_reference_velocity(t_active, vel)
                if self.use_v_ref
                else vel
            )
            candidate_plan = None
            candidate_failed_exc = False
            t0 = time.perf_counter()
            try:
                candidate_plan = self._planner.plan(
                    pos,
                    plan_vel,
                    snapshot.static_points,
                    snapshot.depth_points,
                    active=self._active_plan,
                    t_active=t_active,
                )
                solve_ms = (time.perf_counter() - t0) * 1e3
                self._last_replan_t = t_now
            except LocalPlanError:
                solve_ms = (time.perf_counter() - t0) * 1e3
                self._last_replan_t = t_now
                candidate_failed_exc = True
            except (TypeError, AttributeError):
                raise
            except Exception:
                solve_ms = (time.perf_counter() - t0) * 1e3
                self._last_replan_t = t_now
                candidate_failed_exc = True

            if not self.enable_compute_latency:
                r_ok, r_fail, r_pts, r_lag, r_adopted_ms = self._adopt_plan_result(
                    t_now,
                    plan=candidate_plan,
                    failed_exc=candidate_failed_exc,
                    t_start=t_now,
                    solve_ms=solve_ms,
                )
                replanned = replanned or r_ok
                replan_failed = replan_failed or r_fail
                if r_pts is not None:
                    plan_pts = r_pts
                if r_lag is not None:
                    plan_lag_ms = r_lag
                if r_adopted_ms is not None:
                    adopted_solve_ms = r_adopted_ms
            else:
                delay_s = (
                    self.latency_override_ms * 1e-3
                    if self.latency_override_ms is not None
                    else max(0.0, solve_ms * 1e-3)
                )
                if delay_s <= 1e-9:
                    r_ok, r_fail, r_pts, r_lag, r_adopted_ms = self._adopt_plan_result(
                        t_now,
                        plan=candidate_plan,
                        failed_exc=candidate_failed_exc,
                        t_start=t_now,
                        solve_ms=solve_ms,
                    )
                    replanned = replanned or r_ok
                    replan_failed = replan_failed or r_fail
                    if r_pts is not None:
                        plan_pts = r_pts
                    if r_lag is not None:
                        plan_lag_ms = r_lag
                    if r_adopted_ms is not None:
                        adopted_solve_ms = r_adopted_ms
                else:
                    self._pending = {
                        "t_start": t_now,
                        "t_ready": t_now + delay_s,
                        "plan": candidate_plan,
                        "failed_exc": candidate_failed_exc,
                        "solve_ms": solve_ms,
                    }

        if self._active_plan is None or self._active_plan.trajectory is None:
            if self._hover_pos is None:
                self._hover_pos = np.asarray(pos, dtype=np.float64).copy()
            return PlannerCommand(
                pos_des=self._hover_pos.copy(),
                vel_des=np.zeros(3, dtype=np.float64),
                acc_des=np.zeros(3, dtype=np.float64),
                replanned=replanned,
                replan_failed=replan_failed,
                solve_time_ms=solve_ms,
                adopted_solve_time_ms=adopted_solve_ms,
                plan_lag_ms=plan_lag_ms,
            )

        traj = self._active_plan.trajectory
        dur = float(getattr(traj, "duration", getattr(traj, "total_time", 0.0)))
        elapsed = float(t_now - self._plan_start_t)
        played_out = elapsed >= max(dur, 0.0) - 1e-9
        t_eval = min(max(0.0, elapsed), max(dur, 0.0))
        sample = traj.sample(t_eval)
        p_des = np.asarray(sample[0], dtype=np.float64)
        if played_out:
            v_des = np.zeros(3, dtype=np.float64)
            a_des = np.zeros(3, dtype=np.float64)
        else:
            v_des = np.asarray(sample[1], dtype=np.float64)
            a_des = np.asarray(sample[2], dtype=np.float64)

        return PlannerCommand(
            pos_des=p_des,
            vel_des=v_des,
            acc_des=a_des,
            plan_waypoints=plan_pts,
            replanned=replanned,
            replan_failed=replan_failed,
            solve_time_ms=solve_ms,
            adopted_solve_time_ms=adopted_solve_ms,
            plan_lag_ms=plan_lag_ms,
        )


@register_adapter("replan_gcopter")
class ReplanGcopterAdapter(_LocalPlanReplanAdapter):
    def __init__(
        self,
        ssot: GncDefaults,
        esdf: JemEsdf,
        scenario: Scenario,
        *,
        sfc_backend: str | None = None,
        **kwargs: Any,
    ) -> None:
        if sfc_backend is not None and sfc_backend not in SFC_BACKENDS:
            raise ValueError(f"Unknown sfc_backend {sfc_backend!r}; expected one of {SFC_BACKENDS}")
        self.sfc_backend = sfc_backend
        super().__init__("replan_gcopter", ssot, esdf, scenario, **kwargs)

    def _make_planner(self, snapshot: OccupancySnapshot) -> GcopterLocalPlanner:
        cfg_kwargs: dict[str, Any] = {"a_max_axis": self.ssot.a_max_axis}
        if self.sfc_backend is not None:
            cfg_kwargs["sfc_backend"] = self.sfc_backend
        cfg = GcopterConfig(**cfg_kwargs)
        return GcopterLocalPlanner(
            route=self.global_route,
            grid=snapshot.grid,
            bounds=snapshot.bounds,
            wrench_envelope=(self.ssot.wrench_H_safe, self.ssot.wrench_g_safe),
            mass=self.ssot.mass_kg,
            inertia=self.ssot.inertia_scalar,
            v_max=self.ssot.max_vel_mps,
            depth_inflation=self.ssot.depth_map.inflation_m,
            config=cfg,
        )


@register_adapter("replan_gusto")
class ReplanGustoAdapter(_LocalPlanReplanAdapter):
    def __init__(self, ssot: GncDefaults, esdf: JemEsdf, scenario: Scenario, **kwargs: Any) -> None:
        super().__init__("replan_gusto", ssot, esdf, scenario, **kwargs)

    def _make_planner(self, snapshot: OccupancySnapshot) -> GustoLocalPlanner:
        cfg = GustoConfig(a_max_axis=self.ssot.a_max_axis)
        return GustoLocalPlanner(
            route=self.global_route,
            grid=snapshot.grid,
            bounds=snapshot.bounds,
            wrench_envelope=(self.ssot.wrench_H_safe, self.ssot.wrench_g_safe),
            mass=self.ssot.mass_kg,
            inertia=self.ssot.inertia_scalar,
            v_max=self.ssot.max_vel_mps,
            depth_inflation=self.ssot.depth_map.inflation_m,
            config=cfg,
        )


@register_adapter("replan_scvx")
class ReplanScvxAdapter(_LocalPlanReplanAdapter):
    def __init__(self, ssot: GncDefaults, esdf: JemEsdf, scenario: Scenario, **kwargs: Any) -> None:
        super().__init__("replan_scvx", ssot, esdf, scenario, **kwargs)

    def _make_planner(self, snapshot: OccupancySnapshot) -> ScvxLocalPlanner:
        cfg = ScvxConfig()
        return ScvxLocalPlanner(
            route=self.global_route,
            grid=snapshot.grid,
            bounds=snapshot.bounds,
            wrench_envelope=(self.ssot.wrench_H_safe, self.ssot.wrench_g_safe),
            mass=self.ssot.mass_kg,
            inertia=self.ssot.inertia_scalar,
            v_max=self.ssot.max_vel_mps,
            depth_inflation=self.ssot.depth_map.inflation_m,
            config=cfg,
        )


@register_adapter("replan_rrt_star")
class ReplanRrtStarAdapter(PlannerAdapter):
    """Thin adapter for upstream RRT* local replanning."""

    supported_attitude_modes: tuple[str, ...] = ("face_travel", "look_at")

    def __init__(
        self,
        ssot: GncDefaults,
        esdf: JemEsdf,
        scenario: Scenario,
        *,
        profile: str = "default",
        enable_compute_latency: bool | None = None,
        latency_override_ms: float | None = None,
    ) -> None:
        super().__init__(ssot, esdf, scenario, profile=profile)
        if _RRT_STAR_IMPORT_ERROR is not None or RrtStarPlannerConfig is None:
            raise ImportError(
                "replan_rrt_star requires OMPL support (HAS_OMPL=True)"
            ) from _RRT_STAR_IMPORT_ERROR
        self.name = "replan_rrt_star"
        self.enable_compute_latency = (
            bool(scenario.level_spec.enable_compute_latency)
            if enable_compute_latency is None
            else bool(enable_compute_latency)
        )
        self.latency_override_ms = (
            None if latency_override_ms is None else max(0.0, float(latency_override_ms))
        )
        self._cfg = RrtStarPlannerConfig()
        self._path: np.ndarray | None = None
        self._last_replan_t = -1e9
        self._pending: dict[str, Any] | None = None
        self._hover_pos: np.ndarray | None = None
        self._replan_period_s = 1.0
        self._lookahead_m = 0.6

    def initialize(self, snapshot: OccupancySnapshot) -> None:
        self.global_route = build_global_route(
            self.scenario.start, self.scenario.goal, snapshot
        )
        self._path = None
        self._last_replan_t = -1e9
        self._pending = None
        self._hover_pos = None

    def step(
        self,
        t: float,
        pos: np.ndarray,
        vel: np.ndarray,
        quat: np.ndarray,
        snapshot: OccupancySnapshot,
    ) -> PlannerCommand:
        t_now = float(t)
        replanned = False
        replan_failed = False
        solve_ms = 0.0
        adopted_solve_ms: float | None = None
        plan_pts = None
        plan_lag_ms: float | None = None

        if (
            self.enable_compute_latency
            and self._pending is not None
            and t_now >= self._pending["t_ready"] - 1e-9
        ):
            pending = self._pending
            self._pending = None
            if pending["failed"] or pending["path"] is None:
                replan_failed = True
            else:
                self._path = pending["path"]
                replanned = True
                plan_pts = self._path.copy()
                plan_lag_ms = max(0.0, (t_now - float(pending["t_start"])) * 1e3)
                adopted_solve_ms = float(pending["solve_ms"])

        first_attempt = self._path is None and self._last_replan_t < -1e8
        period_elapsed = (t_now - self._last_replan_t) >= self._replan_period_s - 1e-6
        need = first_attempt or (self._path is None and period_elapsed)
        if not need and self._path is not None and period_elapsed:
            if not path_is_free(self._path, snapshot.grid, snapshot.bounds):
                need = True

        can_dispatch = (self._pending is None) if self.enable_compute_latency else True
        if can_dispatch and need:
            candidate_path = None
            candidate_failed = False
            t0 = time.perf_counter()
            try:
                new_path = plan_local_path(
                    pos,
                    self.scenario.goal,
                    snapshot.grid,
                    snapshot.bounds,
                    int(self.scenario.seed + int(t_now * 10)),
                    self._cfg,
                )
                solve_ms = (time.perf_counter() - t0) * 1e3
                candidate_path = np.asarray(new_path, dtype=np.float64)
                self._last_replan_t = t_now
            except Exception:
                solve_ms = (time.perf_counter() - t0) * 1e3
                self._last_replan_t = t_now
                candidate_failed = True

            if not self.enable_compute_latency:
                if candidate_failed or candidate_path is None:
                    replan_failed = True
                else:
                    self._path = candidate_path
                    replanned = True
                    plan_pts = self._path.copy()
                    plan_lag_ms = 0.0
                    adopted_solve_ms = float(solve_ms)
            else:
                delay_s = (
                    self.latency_override_ms * 1e-3
                    if self.latency_override_ms is not None
                    else max(0.0, solve_ms * 1e-3)
                )
                if delay_s <= 1e-9:
                    if candidate_failed or candidate_path is None:
                        replan_failed = True
                    else:
                        self._path = candidate_path
                        replanned = True
                        plan_pts = self._path.copy()
                        plan_lag_ms = 0.0
                        adopted_solve_ms = float(solve_ms)
                else:
                    self._pending = {
                        "t_start": t_now,
                        "t_ready": t_now + delay_s,
                        "path": candidate_path,
                        "failed": candidate_failed,
                        "solve_ms": solve_ms,
                    }

        if self._path is None or len(self._path) < 2:
            if self.enable_compute_latency and self._path is None:
                if self._hover_pos is None:
                    self._hover_pos = np.asarray(pos, dtype=np.float64).copy()
                return PlannerCommand(
                    pos_des=self._hover_pos.copy(),
                    vel_des=np.zeros(3, dtype=np.float64),
                    plan_waypoints=plan_pts,
                    replanned=replanned,
                    replan_failed=replan_failed,
                    solve_time_ms=solve_ms,
                    adopted_solve_time_ms=adopted_solve_ms,
                    plan_lag_ms=plan_lag_ms,
                )
            target = self.scenario.goal.copy()
        else:
            target = np.asarray(
                tracking_point(self._path, pos, self._lookahead_m), dtype=np.float64
            )
        diff = target - pos
        dist = float(np.linalg.norm(diff))
        v_des = (
            diff / dist * min(self.ssot.max_vel_mps, 0.5 * dist)
            if dist > 1e-3
            else np.zeros(3, dtype=np.float64)
        )
        return PlannerCommand(
            pos_des=target,
            vel_des=v_des,
            plan_waypoints=plan_pts,
            replanned=replanned,
            replan_failed=replan_failed,
            solve_time_ms=solve_ms,
            adopted_solve_time_ms=adopted_solve_ms,
            plan_lag_ms=plan_lag_ms,
        )

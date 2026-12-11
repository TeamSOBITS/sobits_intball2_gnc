"""Thin adapters for upstream trajectory-replanning planners (GCOPTER, GuSTO, CT-SCvx, Corridor-QP, Astrobee-QP, DYNUS, RRT*)."""

from __future__ import annotations

import time
from typing import Any
import numpy as np

from sobits_intball2_gnc.guidance.planners.astrobee_qp.astrobee_qp_local_planner import (
    AstrobeeQpConfig,
    AstrobeeQpLocalPlanner,
)
from sobits_intball2_gnc.guidance.planners.corridor_qp.corridor_qp_local_planner import (
    CorridorQpConfig,
    CorridorQpLocalPlanner,
)
from sobits_intball2_gnc.guidance.planners.ct_scvx.ct_scvx_local_planner import (
    CtScvxConfig,
    CtScvxLocalPlanner,
)
from sobits_intball2_gnc.guidance.planners.dynus.dynus_local_planner import (
    DynusConfig,
    DynusLocalPlanner,
)
from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
    GcopterConfig,
    GcopterLocalPlanner,
)
from sobits_intball2_gnc.guidance.planners.rrt_star.rrt_star_local_planner import (
    RrtStarPlannerConfig,
    path_is_free,
    plan_local_path,
    tracking_point,
)
from sobits_intball2_gnc.guidance.planners.scp_gusto.gusto_local_planner import (
    GustoConfig,
    GustoLocalPlanner,
)

from offline_eval.adapters.base import (
    PlannerAdapter,
    PlannerCommand,
    build_global_route,
    register_adapter,
)
from offline_eval.core.esdf import JemEsdf
from offline_eval.core.occupancy import OccupancySnapshot
from offline_eval.core.scenarios import Scenario
from offline_eval.core.ssot import GncSsot


class _LocalPlanReplanAdapter(PlannerAdapter):
    """Shared wrapper for upstream planners returning ``LocalPlan``."""

    def __init__(
        self,
        name: str,
        ssot: GncSsot,
        esdf: JemEsdf,
        scenario: Scenario,
        *,
        replan_period_s: float = 0.5,
    ) -> None:
        super().__init__(ssot, esdf, scenario)
        self.name = name
        self.replan_period_s = float(replan_period_s)
        self._planner = None
        self._active_plan = None
        self._plan_start_t = 0.0
        self._last_replan_t = -1e9

    def _make_planner(self, snapshot: OccupancySnapshot):
        raise NotImplementedError

    def _plan_kwargs(self, t: float) -> dict[str, Any]:
        return {}

    def _sample_q_des_override(self, plan: Any, traj: Any, t_eval: float) -> np.ndarray | None:
        return None

    def initialize(self, snapshot: OccupancySnapshot) -> None:
        self.global_route = build_global_route(
            self.scenario.start, self.scenario.goal, snapshot
        )
        self._planner = self._make_planner(snapshot)
        self._active_plan = None
        self._plan_start_t = 0.0
        self._last_replan_t = -1e9

    def step(
        self,
        t: float,
        pos: np.ndarray,
        vel: np.ndarray,
        quat: np.ndarray,
        snapshot: OccupancySnapshot,
    ) -> PlannerCommand:
        replanned = False
        replan_failed = False
        solve_ms = 0.0
        plan_pts = None

        need_replan = (
            self._active_plan is None
            or (t - self._last_replan_t) >= self.replan_period_s - 1e-6
        )
        if need_replan:
            t_active = max(0.0, float(t - self._plan_start_t))
            t0 = time.perf_counter()
            try:
                plan = self._planner.plan(
                    pos,
                    vel,
                    snapshot.static_points,
                    snapshot.depth_points,
                    active=self._active_plan,
                    t_active=t_active,
                    **self._plan_kwargs(t),
                )
                solve_ms = (time.perf_counter() - t0) * 1e3
                self._last_replan_t = float(t)
                if not plan.reused:
                    self._active_plan = plan
                    self._plan_start_t = float(t)
                    replanned = True
                    if plan.waypoints is not None and len(plan.waypoints) > 0:
                        plan_pts = np.asarray(plan.waypoints, dtype=np.float64)
                elif self._active_plan is None:
                    self._active_plan = plan
                    self._plan_start_t = float(t)
                replan_failed = bool(plan.replan_failure)
            except Exception:
                solve_ms = (time.perf_counter() - t0) * 1e3
                self._last_replan_t = float(t)
                replan_failed = True

        if self._active_plan is None or self._active_plan.trajectory is None:
            return PlannerCommand(
                pos_des=self.scenario.goal.copy(),
                vel_des=np.zeros(3, dtype=np.float64),
                replanned=replanned,
                replan_failed=replan_failed,
                solve_time_ms=solve_ms,
            )

        traj = self._active_plan.trajectory
        dur = float(getattr(traj, "duration", getattr(traj, "total_time", 0.0)))
        t_eval = min(max(0.0, float(t - self._plan_start_t)), max(dur, 0.0))
        sample = traj.sample(t_eval)
        p_des = np.asarray(sample[0], dtype=np.float64)
        v_des = np.asarray(sample[1], dtype=np.float64)
        a_des = np.asarray(sample[2], dtype=np.float64)

        return PlannerCommand(
            pos_des=p_des,
            vel_des=v_des,
            acc_des=a_des,
            q_des_override=self._sample_q_des_override(self._active_plan, traj, t_eval),
            plan_waypoints=plan_pts,
            replanned=replanned,
            replan_failed=replan_failed,
            solve_time_ms=solve_ms,
        )


@register_adapter("replan_gcopter")
class ReplanGcopterAdapter(_LocalPlanReplanAdapter):
    def __init__(self, ssot: GncSsot, esdf: JemEsdf, scenario: Scenario) -> None:
        super().__init__("replan_gcopter", ssot, esdf, scenario)

    def _make_planner(self, snapshot: OccupancySnapshot) -> GcopterLocalPlanner:
        cfg = GcopterConfig(a_max_axis=self.ssot.a_max_axis)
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
    def __init__(self, ssot: GncSsot, esdf: JemEsdf, scenario: Scenario) -> None:
        super().__init__("replan_gusto", ssot, esdf, scenario)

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


@register_adapter("replan_ct_scvx")
class ReplanCtScvxAdapter(_LocalPlanReplanAdapter):
    def __init__(self, ssot: GncSsot, esdf: JemEsdf, scenario: Scenario) -> None:
        super().__init__("replan_ct_scvx", ssot, esdf, scenario)

    def _make_planner(self, snapshot: OccupancySnapshot) -> CtScvxLocalPlanner:
        cfg = CtScvxConfig()
        return CtScvxLocalPlanner(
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


@register_adapter("replan_corridor_qp")
class ReplanCorridorQpAdapter(_LocalPlanReplanAdapter):
    def __init__(self, ssot: GncSsot, esdf: JemEsdf, scenario: Scenario) -> None:
        super().__init__("replan_corridor_qp", ssot, esdf, scenario)

    def _make_planner(self, snapshot: OccupancySnapshot) -> CorridorQpLocalPlanner:
        margin = float(self.ssot.wrench_envelope_safety_margin)
        cfg = CorridorQpConfig(
            a_max_axis=self.ssot.a_max_axis,
            envelope_safety=margin,
            input_envelope_safety=margin,
        )
        return CorridorQpLocalPlanner(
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


@register_adapter("replan_astrobee_qp")
class ReplanAstrobeeQpAdapter(_LocalPlanReplanAdapter):
    def __init__(self, ssot: GncSsot, esdf: JemEsdf, scenario: Scenario) -> None:
        super().__init__("replan_astrobee_qp", ssot, esdf, scenario)

    def _make_planner(self, snapshot: OccupancySnapshot) -> AstrobeeQpLocalPlanner:
        margin = float(self.ssot.wrench_envelope_safety_margin)
        cfg = AstrobeeQpConfig(
            a_max_axis=self.ssot.a_max_axis,
            envelope_safety=margin,
            input_envelope_safety=margin,
        )
        return AstrobeeQpLocalPlanner(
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


@register_adapter("replan_dynus")
class ReplanDynusAdapter(_LocalPlanReplanAdapter):
    def __init__(self, ssot: GncSsot, esdf: JemEsdf, scenario: Scenario) -> None:
        super().__init__("replan_dynus", ssot, esdf, scenario)

    def _make_planner(self, snapshot: OccupancySnapshot) -> DynusLocalPlanner:
        margin = float(self.ssot.wrench_envelope_safety_margin)
        cfg = DynusConfig(
            a_max_axis=self.ssot.a_max_axis,
            envelope_safety=margin,
            input_envelope_safety=margin,
        )
        att_mode = (
            self.scenario.attitude_mode
            if self.scenario.attitude_mode in DynusLocalPlanner.supported_attitude_modes
            else "face_travel"
        )
        look_at_fn = (
            (lambda: self.scenario.look_at_target)
            if self.scenario.look_at_target is not None
            else None
        )
        return DynusLocalPlanner(
            route=self.global_route,
            grid=snapshot.grid,
            bounds=snapshot.bounds,
            wrench_envelope=(self.ssot.wrench_H_safe, self.ssot.wrench_g_safe),
            mass=self.ssot.mass_kg,
            inertia=self.ssot.inertia_scalar,
            v_max=self.ssot.max_vel_mps,
            depth_inflation=self.ssot.depth_map.inflation_m,
            attitude_mode=att_mode,
            look_at_target_fn=look_at_fn,
            forward_axis=tuple(float(x) for x in self.ssot.main_camera.forward_axis),
            config=cfg,
        )

    def _plan_kwargs(self, t: float) -> dict[str, Any]:
        return {"t_now": float(t)}

    def _sample_q_des_override(self, plan: Any, traj: Any, t_eval: float) -> np.ndarray | None:
        if self.scenario.attitude_mode not in DynusLocalPlanner.supported_attitude_modes:
            return None
        sample_quat = getattr(plan, "sample_quat", None)
        if callable(sample_quat):
            return np.asarray(sample_quat(t_eval), dtype=np.float64)
        if getattr(traj, "has_quats", False) and hasattr(traj, "sample_quat"):
            return np.asarray(traj.sample_quat(t_eval), dtype=np.float64)
        return None


@register_adapter("replan_rrt_star")
class ReplanRrtStarAdapter(PlannerAdapter):
    """Thin adapter for upstream RRT* local replanning."""

    def __init__(self, ssot: GncSsot, esdf: JemEsdf, scenario: Scenario) -> None:
        super().__init__(ssot, esdf, scenario)
        self.name = "replan_rrt_star"
        self._cfg = RrtStarPlannerConfig()
        self._path: np.ndarray | None = None
        self._last_replan_t = -1e9
        self._replan_period_s = 1.0
        self._lookahead_m = 0.6

    def initialize(self, snapshot: OccupancySnapshot) -> None:
        self.global_route = build_global_route(
            self.scenario.start, self.scenario.goal, snapshot
        )
        self._path = None
        self._last_replan_t = -1e9

    def step(
        self,
        t: float,
        pos: np.ndarray,
        vel: np.ndarray,
        quat: np.ndarray,
        snapshot: OccupancySnapshot,
    ) -> PlannerCommand:
        replanned = False
        replan_failed = False
        solve_ms = 0.0
        plan_pts = None

        need = self._path is None
        if not need and (t - self._last_replan_t) >= self._replan_period_s - 1e-6:
            if not path_is_free(self._path, snapshot.grid, snapshot.bounds):
                need = True

        if need:
            t0 = time.perf_counter()
            try:
                new_path = plan_local_path(
                    pos,
                    self.scenario.goal,
                    snapshot.grid,
                    snapshot.bounds,
                    int(self.scenario.seed + int(t * 10)),
                    self._cfg,
                )
                solve_ms = (time.perf_counter() - t0) * 1e3
                self._path = np.asarray(new_path, dtype=np.float64)
                self._last_replan_t = float(t)
                replanned = True
                plan_pts = self._path.copy()
            except Exception:
                solve_ms = (time.perf_counter() - t0) * 1e3
                self._last_replan_t = float(t)
                replan_failed = True

        if self._path is None or len(self._path) < 2:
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
        )

"""Thin adapters for upstream direct-force planners (DIAL-MPC, MPPI, IPC-MPC)."""

from __future__ import annotations

import time
import numpy as np

from sobits_intball2_gnc.guidance.planners.dial_mpc.dial_mpc_local_planner import (
    DialMpcConfig,
    DialMpcLocalPlanner,
)
from sobits_intball2_gnc.guidance.planners.ipc_mpc.ipc_mpc_local_planner import (
    IpcMpcConfig,
    IpcMpcLocalPlanner,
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


class _DirectForceAdapter(PlannerAdapter):
    """Runs an upstream direct-force planner at 10 Hz and holds its force/setpoint plan."""

    def __init__(
        self,
        name: str,
        ssot: GncSsot,
        esdf: JemEsdf,
        scenario: Scenario,
        *,
        solve_period_s: float = 0.1,
    ) -> None:
        super().__init__(ssot, esdf, scenario)
        self.name = name
        self.solve_period_s = float(solve_period_s)
        self._planner = None
        self._last_solve_t = -1e9
        self._active_plan = None
        self._a_prev = np.zeros(3, dtype=np.float64)

    def _make_planner(self):
        raise NotImplementedError

    def initialize(self, snapshot: OccupancySnapshot) -> None:
        self.global_route = build_global_route(
            self.scenario.start, self.scenario.goal, snapshot
        )
        self._planner = self._make_planner()
        self._last_solve_t = -1e9
        self._active_plan = None
        self._a_prev = np.zeros(3, dtype=np.float64)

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

        if self._active_plan is None or (t - self._last_solve_t) >= self.solve_period_s - 1e-6:
            initial = self._active_plan is None
            shift_s = 0.0 if initial else float(t - self._last_solve_t)
            t0 = time.perf_counter()
            try:
                plan = self._planner.solve(
                    pos,
                    vel,
                    quat,
                    self._a_prev,
                    obs_snapshot=snapshot,
                    shift_s=shift_s,
                    t_now=t,
                    initial=initial,
                )
                solve_ms = (time.perf_counter() - t0) * 1e3
                self._active_plan = plan
                self._last_solve_t = float(t)
                replanned = True
                if plan.p_seq is not None and len(plan.p_seq) > 0:
                    plan_pts = np.asarray(plan.p_seq, dtype=np.float64)
            except Exception:
                solve_ms = (time.perf_counter() - t0) * 1e3
                replan_failed = True

        if self._active_plan is None:
            return PlannerCommand(
                pos_des=self.scenario.goal.copy(),
                vel_des=np.zeros(3, dtype=np.float64),
                replanned=replanned,
                replan_failed=replan_failed,
                solve_time_ms=solve_ms,
            )

        plan = self._active_plan
        dt_plan = max(float(plan.dt), 1e-3)
        elapsed = max(0.0, float(t - self._last_solve_t))
        idx = min(int(elapsed / dt_plan), len(plan.a_seq) - 1)
        a_cmd = np.asarray(plan.a_seq[idx], dtype=np.float64)
        self._a_prev = a_cmd.copy()

        p_idx = min(idx + 1, len(plan.p_seq) - 1)
        p_des = np.asarray(plan.p_seq[p_idx], dtype=np.float64)
        v_des = np.asarray(plan.v_seq[p_idx], dtype=np.float64)
        f_world = self.ssot.mass_kg * a_cmd

        return PlannerCommand(
            pos_des=p_des,
            vel_des=v_des,
            acc_des=a_cmd,
            direct_force_world=f_world,
            plan_waypoints=plan_pts,
            replanned=replanned,
            replan_failed=replan_failed,
            solve_time_ms=solve_ms,
        )


@register_adapter("direct_dial_mpc")
class DirectDialMpcAdapter(_DirectForceAdapter):
    def __init__(self, ssot: GncSsot, esdf: JemEsdf, scenario: Scenario) -> None:
        super().__init__("direct_dial_mpc", ssot, esdf, scenario)

    def _make_planner(self) -> DialMpcLocalPlanner:
        cfg = DialMpcConfig.dial_mpc_preset(
            v_max=self.ssot.max_vel_mps,
            seed=self.scenario.seed + 42,
        )
        return DialMpcLocalPlanner(
            route_points=self.global_route,
            goal=self.scenario.goal,
            wrench_envelope=(self.ssot.wrench_H_safe, self.ssot.wrench_g_safe),
            mass=self.ssot.mass_kg,
            config=cfg,
            static_esdf=self.esdf,
            a_max_axis=self.ssot.a_max_axis,
        )


@register_adapter("direct_mppi")
class DirectMppiAdapter(_DirectForceAdapter):
    def __init__(self, ssot: GncSsot, esdf: JemEsdf, scenario: Scenario) -> None:
        super().__init__("direct_mppi", ssot, esdf, scenario)

    def _make_planner(self) -> DialMpcLocalPlanner:
        cfg = DialMpcConfig.mppi_preset(
            v_max=self.ssot.max_vel_mps,
            seed=self.scenario.seed + 42,
        )
        return DialMpcLocalPlanner(
            route_points=self.global_route,
            goal=self.scenario.goal,
            wrench_envelope=(self.ssot.wrench_H_safe, self.ssot.wrench_g_safe),
            mass=self.ssot.mass_kg,
            config=cfg,
            static_esdf=self.esdf,
            a_max_axis=self.ssot.a_max_axis,
        )


@register_adapter("direct_ipc")
class DirectIpcAdapter(_DirectForceAdapter):
    def __init__(self, ssot: GncSsot, esdf: JemEsdf, scenario: Scenario) -> None:
        super().__init__("direct_ipc", ssot, esdf, scenario)

    def _make_planner(self) -> IpcMpcLocalPlanner:
        cfg = IpcMpcConfig(v_max=self.ssot.max_vel_mps)
        return IpcMpcLocalPlanner(
            route_points=self.global_route,
            goal=self.scenario.goal,
            wrench_envelope=(self.ssot.wrench_H_safe, self.ssot.wrench_g_safe),
            mass=self.ssot.mass_kg,
            config=cfg,
        )

"""Thin adapters for upstream static trajectory generators (MINCO, TOPP-RA, Min-Snap)."""

from __future__ import annotations

import time
import numpy as np

from sobits_intball2_gnc.guidance.planners.min_snap.min_snap_trajectory import (
    MinSnapTrajectory,
)
from sobits_intball2_gnc.guidance.planners.minco.minco_trajectory import (
    MincoTrajectory,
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


class _StaticTrajectoryAdapter(PlannerAdapter):
    """Generates a single open-loop reference trajectory at t=0 and samples it at 50 Hz."""

    def __init__(self, name: str, ssot: GncSsot, esdf: JemEsdf, scenario: Scenario) -> None:
        super().__init__(ssot, esdf, scenario)
        self.name = name
        self._traj = None
        self._init_solve_ms = 0.0
        self._reported_init = False

    def _build_trajectory(self, waypoints: np.ndarray, q0: np.ndarray):
        raise NotImplementedError

    def initialize(self, snapshot: OccupancySnapshot) -> None:
        self.global_route = build_global_route(
            self.scenario.start, self.scenario.goal, snapshot, spacing_m=0.8
        )
        q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        t0 = time.perf_counter()
        self._traj = self._build_trajectory(self.global_route, q0)
        self._init_solve_ms = (time.perf_counter() - t0) * 1e3
        self._reported_init = False

    def step(
        self,
        t: float,
        pos: np.ndarray,
        vel: np.ndarray,
        quat: np.ndarray,
        snapshot: OccupancySnapshot,
    ) -> PlannerCommand:
        replanned = not self._reported_init
        solve_ms = self._init_solve_ms if replanned else 0.0
        plan_pts = self.global_route.copy() if replanned else None
        self._reported_init = True

        if self._traj is None:
            return PlannerCommand(
                pos_des=self.scenario.goal.copy(),
                vel_des=np.zeros(3, dtype=np.float64),
                replanned=replanned,
                replan_failed=True,
                solve_time_ms=solve_ms,
            )

        dur = float(getattr(self._traj, "total_time", getattr(self._traj, "duration", 0.0)))
        t_eval = min(max(0.0, float(t)), max(dur, 0.0))
        sample = self._traj.sample(t_eval)
        p_des = np.asarray(sample[0], dtype=np.float64)
        v_des = np.asarray(sample[1], dtype=np.float64)
        a_des = np.asarray(sample[2], dtype=np.float64)
        return PlannerCommand(
            pos_des=p_des,
            vel_des=v_des,
            acc_des=a_des,
            plan_waypoints=plan_pts,
            replanned=replanned,
            solve_time_ms=solve_ms,
        )


@register_adapter("static_minco")
class StaticMincoAdapter(_StaticTrajectoryAdapter):
    def __init__(self, ssot: GncSsot, esdf: JemEsdf, scenario: Scenario) -> None:
        super().__init__("static_minco", ssot, esdf, scenario)

    def _build_trajectory(self, waypoints: np.ndarray, q0: np.ndarray):
        return MincoTrajectory(
            position_waypoints=waypoints,
            q0=q0,
            forward_axis=tuple(float(x) for x in self.ssot.main_camera.forward_axis),
            face_travel=True,
            wrench_safety_margin=self.ssot.wrench_envelope_safety_margin,
            target_speed=self.ssot.max_vel_mps,
        )


@register_adapter("static_toppra")
class StaticToppraAdapter(_StaticTrajectoryAdapter):
    def __init__(self, ssot: GncSsot, esdf: JemEsdf, scenario: Scenario) -> None:
        super().__init__("static_toppra", ssot, esdf, scenario)

    def _build_trajectory(self, waypoints: np.ndarray, q0: np.ndarray):
        from sobits_intball2_gnc.guidance.planners.toppra.toppra_trajectory import (
            ToppraTrajectory,
        )

        return ToppraTrajectory(
            position_waypoints=waypoints,
            q0=q0,
            max_vel=self.ssot.max_vel_mps,
            mass=self.ssot.mass_kg,
            inertia=self.ssot.inertia_scalar,
            wrench_envelope=(self.ssot.wrench_H_safe, self.ssot.wrench_g_safe),
            max_angular_rate=float(np.radians(self.ssot.max_angular_rate_deg)),
            forward_axis=tuple(float(x) for x in self.ssot.main_camera.forward_axis),
            face_travel=True,
        )


@register_adapter("static_min_snap")
class StaticMinSnapAdapter(_StaticTrajectoryAdapter):
    def __init__(self, ssot: GncSsot, esdf: JemEsdf, scenario: Scenario) -> None:
        super().__init__("static_min_snap", ssot, esdf, scenario)

    def _build_trajectory(self, waypoints: np.ndarray, q0: np.ndarray):
        a_max = float(min(self.ssot.a_max_axis)) * self.ssot.wrench_envelope_safety_margin
        return MinSnapTrajectory(
            position_waypoints=waypoints,
            q0=q0,
            max_vel=self.ssot.max_vel_mps,
            max_accel=max(a_max, 0.01),
        )

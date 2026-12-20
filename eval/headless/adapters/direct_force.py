"""Thin adapters for upstream direct-force planners (DIAL-MPC, IPC-MPC)."""

from __future__ import annotations

import time
from typing import Any
import numpy as np

from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlanError
from sobits_intball2_gnc.guidance.planners.dial_mpc.dial_mpc_local_planner import (
    DialMpcConfig,
    DialMpcLocalPlanner,
)
from sobits_intball2_gnc.guidance.search.reference_route import densify
from sobits_intball2_gnc.guidance.planners.ipc_mpc.ipc_mpc_local_planner import (
    IpcMpcConfig,
    IpcMpcLocalPlanner,
)

from eval.headless.adapters.base import (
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

DEFAULT_STALE_TIMEOUT_S = 0.30


def _plan_has_sequences(plan) -> bool:
    """Return True iff ``plan`` carries non-empty acceleration, position, and velocity sequences."""
    if plan is None:
        return False
    a_seq = getattr(plan, "a_seq", None)
    p_seq = getattr(plan, "p_seq", None)
    v_seq = getattr(plan, "v_seq", None)
    return (
        a_seq is not None
        and len(a_seq) > 0
        and p_seq is not None
        and len(p_seq) > 0
        and v_seq is not None
        and len(v_seq) > 0
    )


class _DirectForceAdapter(PlannerAdapter):
    """Runs an upstream direct-force planner at 10 Hz and holds its force/setpoint plan."""

    def __init__(
        self,
        name: str,
        ssot: GncDefaults,
        esdf: JemEsdf,
        scenario: Scenario,
        *,
        solve_period_s: float = 0.1,
        stale_timeout_s: float = DEFAULT_STALE_TIMEOUT_S,
        route_mode: str | None = None,
        profile: str = "default",
        enable_compute_latency: bool | None = None,
        latency_override_ms: float | None = None,
    ) -> None:
        super().__init__(ssot, esdf, scenario, profile=profile)
        self.name = name
        self.solve_period_s = float(solve_period_s)
        self.stale_timeout_s = float(stale_timeout_s)
        self.route_mode = (
            route_mode
            if route_mode is not None
            else ("shortcut_arch" if profile == "runtime_faithful" else "astar")
        )
        self.enable_compute_latency = (
            bool(scenario.level_spec.enable_compute_latency)
            if enable_compute_latency is None
            else bool(enable_compute_latency)
        )
        self.latency_override_ms = (
            None if latency_override_ms is None else max(0.0, float(latency_override_ms))
        )
        self._planner = None
        self._last_solve_t = -1e9
        self._last_plan_t = -1e9
        self._active_plan = None
        self._pending: dict[str, Any] | None = None
        self._a_prev = np.zeros(3, dtype=np.float64)
        self._hover_pos: np.ndarray | None = None

    def _make_planner(self, snapshot: OccupancySnapshot | None = None):
        raise NotImplementedError

    def initialize(self, snapshot: OccupancySnapshot) -> None:
        self.global_route = build_global_route(
            self.scenario.start,
            self.scenario.goal,
            snapshot,
            route_mode=self.route_mode,
        )
        self._planner = self._make_planner(snapshot)
        self._last_solve_t = -1e9
        self._last_plan_t = -1e9
        self._active_plan = None
        self._pending = None
        self._a_prev = np.zeros(3, dtype=np.float64)
        self._hover_pos = None

    def _adopt_result(
        self,
        t_now: float,
        *,
        plan: Any,
        failed: bool,
        plan_pts: np.ndarray | None,
        t_start: float,
        solve_ms: float = 0.0,
    ) -> tuple[bool, bool, np.ndarray | None, float | None, float | None]:
        if failed or not _plan_has_sequences(plan):
            return False, True, None, None, None
        self._active_plan = plan
        self._last_plan_t = float(t_start)
        lag_ms = max(0.0, (float(t_now) - float(t_start)) * 1e3)
        return True, False, plan_pts, lag_ms, float(solve_ms)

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

        if snapshot is not None and snapshot.grid is not None:
            set_grid = getattr(self._planner, "set_obstacle_grid", None)
            if callable(set_grid):
                set_grid(snapshot.grid)

        if (
            self.enable_compute_latency
            and self._pending is not None
            and t_now >= self._pending["t_ready"] - 1e-9
        ):
            pending = self._pending
            self._pending = None
            replanned, replan_failed, plan_pts, plan_lag_ms, adopted_solve_ms = self._adopt_result(
                t_now,
                plan=pending["plan"],
                failed=pending["failed"],
                plan_pts=pending["plan_pts"],
                t_start=pending["t_start"],
                solve_ms=pending["solve_ms"],
            )

        first_attempt = self._active_plan is None and self._last_solve_t < -1e8
        need_solve = first_attempt or (t_now - self._last_solve_t) >= self.solve_period_s - 1e-6
        can_dispatch = (self._pending is None) if self.enable_compute_latency else True
        if can_dispatch and need_solve:
            initial = self._active_plan is None
            shift_s = 0.0 if initial else max(0.0, float(t_now - self._last_plan_t))
            candidate_plan = None
            candidate_pts = None
            candidate_failed = False
            t0 = time.perf_counter()
            try:
                plan = self._planner.solve(
                    pos,
                    vel,
                    quat,
                    self._a_prev,
                    obs_snapshot=snapshot,
                    shift_s=shift_s,
                    t_now=t_now,
                    initial=initial,
                )
                solve_ms = (time.perf_counter() - t0) * 1e3
                self._last_solve_t = t_now
                if _plan_has_sequences(plan):
                    candidate_plan = plan
                    candidate_pts = np.asarray(plan.p_seq, dtype=np.float64)
                else:
                    candidate_failed = True
            except LocalPlanError:
                solve_ms = (time.perf_counter() - t0) * 1e3
                self._last_solve_t = t_now
                candidate_failed = True
            except (TypeError, AttributeError):
                raise
            except Exception:
                solve_ms = (time.perf_counter() - t0) * 1e3
                self._last_solve_t = t_now
                candidate_failed = True

            if not self.enable_compute_latency:
                r_ok, r_fail, r_pts, r_lag, r_adopted_ms = self._adopt_result(
                    t_now,
                    plan=candidate_plan,
                    failed=candidate_failed,
                    plan_pts=candidate_pts,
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
                    r_ok, r_fail, r_pts, r_lag, r_adopted_ms = self._adopt_result(
                        t_now,
                        plan=candidate_plan,
                        failed=candidate_failed,
                        plan_pts=candidate_pts,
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
                        "failed": candidate_failed,
                        "plan_pts": candidate_pts,
                        "solve_ms": solve_ms,
                    }

        if not _plan_has_sequences(self._active_plan):
            self._a_prev = np.zeros(3, dtype=np.float64)
            if self._hover_pos is None:
                self._hover_pos = np.asarray(pos, dtype=np.float64).copy()
            return PlannerCommand(
                pos_des=self._hover_pos.copy(),
                vel_des=np.zeros(3, dtype=np.float64),
                acc_des=np.zeros(3, dtype=np.float64),
                direct_force_world=None,
                replanned=replanned,
                replan_failed=replan_failed,
                solve_time_ms=solve_ms,
                adopted_solve_time_ms=adopted_solve_ms,
                plan_lag_ms=plan_lag_ms,
            )

        plan = self._active_plan
        dt_plan = max(float(plan.dt), 1e-3)
        elapsed = max(0.0, float(t_now - self._last_plan_t))
        raw_idx = int((elapsed + 1e-9) / dt_plan)
        n_a = len(plan.a_seq)
        n_p = len(plan.p_seq)
        n_v = len(plan.v_seq)
        is_stale = (elapsed > self.stale_timeout_s + 1e-9) or (raw_idx >= n_a)

        if is_stale:
            # Avoid indefinitely holding the final acceleration tail after stale failure.
            a_cmd = np.zeros(3, dtype=np.float64)
            self._a_prev = np.zeros(3, dtype=np.float64)
            p_idx = min(raw_idx + 1, n_p - 1)
            p_des = np.asarray(plan.p_seq[p_idx], dtype=np.float64)
            v_des = np.zeros(3, dtype=np.float64)
            return PlannerCommand(
                pos_des=p_des,
                vel_des=v_des,
                acc_des=a_cmd,
                direct_force_world=None,
                plan_waypoints=plan_pts,
                replanned=replanned,
                replan_failed=replan_failed,
                solve_time_ms=solve_ms,
                adopted_solve_time_ms=adopted_solve_ms,
                plan_lag_ms=plan_lag_ms,
            )

        idx = raw_idx
        a_cmd = np.asarray(plan.a_seq[idx], dtype=np.float64)
        self._a_prev = a_cmd.copy()

        p_idx = min(idx + 1, n_p - 1)
        v_idx = min(idx + 1, n_v - 1)
        p_des = np.asarray(plan.p_seq[p_idx], dtype=np.float64)
        v_des = np.asarray(plan.v_seq[v_idx], dtype=np.float64)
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
            adopted_solve_time_ms=adopted_solve_ms,
            plan_lag_ms=plan_lag_ms,
        )


@register_adapter("direct_dial_mpc")
class DirectDialMpcAdapter(_DirectForceAdapter):
    def __init__(self, ssot: GncDefaults, esdf: JemEsdf, scenario: Scenario, **kwargs) -> None:
        super().__init__("direct_dial_mpc", ssot, esdf, scenario, **kwargs)

    def _make_planner(self, snapshot: OccupancySnapshot | None = None) -> DialMpcLocalPlanner:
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


@register_adapter("direct_ipc")
class DirectIpcAdapter(_DirectForceAdapter):
    def __init__(
        self,
        ssot: GncDefaults,
        esdf: JemEsdf,
        scenario: Scenario,
        *,
        sfc_backend: str | None = None,
        **kwargs,
    ) -> None:
        if sfc_backend is not None and sfc_backend not in SFC_BACKENDS:
            raise ValueError(f"Unknown sfc_backend {sfc_backend!r}; expected one of {SFC_BACKENDS}")
        self.sfc_backend = sfc_backend
        super().__init__("direct_ipc", ssot, esdf, scenario, **kwargs)

    def _make_planner(self, snapshot: OccupancySnapshot | None = None) -> IpcMpcLocalPlanner:
        if snapshot is None or snapshot.grid is None or snapshot.bounds is None:
            raise ValueError(
                "DirectIpcAdapter requires non-None snapshot.grid and snapshot.bounds "
                "so IpcMpcLocalPlanner initializes LocalGuide (Fail-Fast)."
            )
        route = np.asarray(self.global_route, dtype=np.float64).reshape(-1, 3)
        if len(route) >= 2:
            route = np.asarray(densify(route, 0.25), dtype=np.float64)
        cfg_kwargs = {"v_max": self.ssot.max_vel_mps}
        if self.sfc_backend is not None:
            cfg_kwargs["sfc_backend"] = self.sfc_backend
        cfg = IpcMpcConfig(**cfg_kwargs)
        return IpcMpcLocalPlanner(
            route_points=route,
            goal=self.scenario.goal,
            wrench_envelope=(self.ssot.wrench_H_safe, self.ssot.wrench_g_safe),
            mass=self.ssot.mass_kg,
            grid=snapshot.grid,
            bounds=snapshot.bounds,
            config=cfg,
            require_guide=True,
        )


@register_adapter("direct_dial_mpc_x_wls")
class DirectDialMpcXWlsAdapter(DirectDialMpcAdapter):
    """DIAL-MPC on the shared v2.0 common perception/ESDF platform + WLS-QP thrust allocator."""

    optimal_thrust_allocation: bool = True
    eager_esdf: bool = True
    static_inflation: float = 0.15
    depth_inflation: float = 0.22
    depth_ttl_s: float = 4.5
    depth_max_range_m: float = 2.5
    depth_init_unknown: bool = True
    wall_gate_config: dict[str, Any] = {
        "enabled": True,
        "tol_hard_m": 0.12,
        "tol_soft_m": 0.20,
        "keep_cell_m": 0.15,
    }

    def __init__(
        self,
        ssot: GncDefaults,
        esdf: JemEsdf,
        scenario: Scenario,
        *,
        eager_esdf: bool = True,
        static_inflation: float = 0.15,
        depth_inflation: float = 0.22,
        depth_ttl_s: float = 4.5,
        depth_max_range_m: float = 2.5,
        depth_init_unknown: bool = True,
        wall_gate_config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.eager_esdf = bool(eager_esdf)
        self.static_inflation = float(static_inflation)
        self.depth_inflation = float(depth_inflation)
        self.depth_ttl_s = float(depth_ttl_s)
        self.depth_max_range_m = float(depth_max_range_m)
        self.depth_init_unknown = bool(depth_init_unknown)
        self.wall_gate_config = (
            dict(wall_gate_config)
            if wall_gate_config is not None
            else dict(self.__class__.wall_gate_config)
        )
        super().__init__(ssot, esdf, scenario, **kwargs)
        self.name = "direct_dial_mpc_x_wls"


@register_adapter("direct_ipc_x_wls")
class DirectIpcXWlsAdapter(DirectIpcAdapter):
    """IPC-MPC on the shared v2.0 common perception/guide/SFC platform + WLS-QP thrust allocator."""

    optimal_thrust_allocation: bool = True
    eager_esdf: bool = True
    static_inflation: float = 0.15
    depth_inflation: float = 0.22
    depth_ttl_s: float = 4.5
    depth_max_range_m: float = 2.5
    wall_gate_config: dict[str, Any] = {
        "enabled": True,
        "tol_hard_m": 0.12,
        "tol_soft_m": 0.20,
        "keep_cell_m": 0.15,
    }

    def __init__(
        self,
        ssot: GncDefaults,
        esdf: JemEsdf,
        scenario: Scenario,
        *,
        sfc_backend: str | None = None,
        human_hard_floor_m: float = 0.22,
        clearance_aware_astar: bool = True,
        clearance_preserving_shortcut: bool = True,
        eager_esdf: bool = True,
        static_inflation: float = 0.15,
        depth_inflation: float = 0.22,
        depth_ttl_s: float = 4.5,
        depth_max_range_m: float = 2.5,
        depth_init_unknown: bool = True,
        wall_gate_config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.human_hard_floor_m = float(human_hard_floor_m)
        self.clearance_aware_astar = bool(clearance_aware_astar)
        self.clearance_preserving_shortcut = bool(clearance_preserving_shortcut)
        self.eager_esdf = bool(eager_esdf)
        self.static_inflation = float(static_inflation)
        self.depth_inflation = float(depth_inflation)
        self.depth_ttl_s = float(depth_ttl_s)
        self.depth_max_range_m = float(depth_max_range_m)
        self.depth_init_unknown = bool(depth_init_unknown)
        self.wall_gate_config = (
            dict(wall_gate_config)
            if wall_gate_config is not None
            else dict(self.__class__.wall_gate_config)
        )
        super().__init__(ssot, esdf, scenario, sfc_backend=sfc_backend, **kwargs)
        self.name = "direct_ipc_x_wls"

    def _make_planner(self, snapshot: OccupancySnapshot | None = None) -> IpcMpcLocalPlanner:
        if snapshot is None or snapshot.grid is None or snapshot.bounds is None:
            raise ValueError(
                "DirectIpcXWlsAdapter requires non-None snapshot.grid and snapshot.bounds "
                "so IpcMpcLocalPlanner initializes LocalGuide (Fail-Fast)."
            )
        route = np.asarray(self.global_route, dtype=np.float64).reshape(-1, 3)
        if len(route) >= 2:
            route = np.asarray(densify(route, 0.25), dtype=np.float64)
        cfg_kwargs: dict[str, Any] = {
            "v_max": self.ssot.max_vel_mps,
            "static_inflation_m": self.static_inflation,
            "depth_inflation_m": self.depth_inflation,
            "human_hard_floor_m": self.human_hard_floor_m,
            "clearance_aware_astar": self.clearance_aware_astar,
            "clearance_preserving_shortcut": self.clearance_preserving_shortcut,
        }
        if self.sfc_backend is not None:
            cfg_kwargs["sfc_backend"] = self.sfc_backend
        cfg = IpcMpcConfig(**cfg_kwargs)
        return IpcMpcLocalPlanner(
            route_points=route,
            goal=self.scenario.goal,
            wrench_envelope=(self.ssot.wrench_H_safe, self.ssot.wrench_g_safe),
            mass=self.ssot.mass_kg,
            grid=snapshot.grid,
            bounds=snapshot.bounds,
            config=cfg,
            require_guide=True,
            static_esdf=self.esdf,
        )

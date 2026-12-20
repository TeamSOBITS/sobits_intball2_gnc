"""Thin adapters for upstream trajectory-replanning planners (GCOPTER, GuSTO, FOH-SCvx, RRT*)."""

from __future__ import annotations

import time
from typing import Any
import numpy as np

from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlanError
from sobits_intball2_gnc.guidance.safety import (
    GatekeeperState,
    SafetyGatekeeper,
    SafetyGatekeeperConfig,
)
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
        # Explicit legacy vs v2 runtime parity:
        #   - "runtime_faithful": matches ROS 2 v2 (replan_period_s=1.0, route_mode="shortcut_arch", use_v_ref=True)
        #   - "default": legacy headless preset (replan_period_s=0.5, route_mode="astar", use_v_ref=False)
        faithful = profile == "runtime_faithful"
        if not faithful and not getattr(_LocalPlanReplanAdapter, "_warned_legacy_profile", False):
            import logging

            _LocalPlanReplanAdapter._warned_legacy_profile = True
            logging.getLogger(__name__).warning(
                "eval.headless adapter using legacy profile=%r (replan_period_s=0.5, route_mode='astar', "
                "use_v_ref=False); pass profile='runtime_faithful' for ROS 2 v2 parity.",
                profile,
            )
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

    def _replan_velocity(self, t_now: float, t_active: float, fallback_vel: np.ndarray) -> np.ndarray:
        if self.use_v_ref:
            return self._active_reference_velocity(t_active, fallback_vel)
        return np.asarray(fallback_vel, dtype=np.float64)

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
            plan_vel = self._replan_velocity(t_now, t_active, vel)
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

        plan_info: dict[str, Any] = {}
        active = self._active_plan
        if active is not None:
            active_info = getattr(active, "info", None)
            if not isinstance(active_info, dict):
                active_info = {}
            n_rel = active_info.get("n_relaxed", getattr(active, "n_relaxed", None))
            if n_rel is not None:
                plan_info["n_relaxed"] = int(n_rel)
            n_rel_layer = active_info.get(
                "n_relaxed_by_layer", getattr(active, "n_relaxed_by_layer", None)
            )
            if isinstance(n_rel_layer, dict):
                plan_info["n_relaxed_by_layer"] = {
                    str(k): int(v) for k, v in n_rel_layer.items()
                }
            mode_str = str(
                active_info.get("mode", getattr(active, "mode", "")) or ""
            ).strip().lower()
            is_brake = bool(
                active_info.get("emergency_brake", getattr(active, "emergency_brake", False))
                or active_info.get("is_hold", getattr(active, "is_hold", False))
                or mode_str in ("hold", "emergency_brake")
                or bool(getattr(active, "replan_failure", False))
            )
            plan_info["emergency_brake"] = is_brake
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
            info=plan_info,
        )


@register_adapter("replan_gcopter")
class ReplanGcopterAdapter(_LocalPlanReplanAdapter):
    control_envelope_projection: bool = False
    control_envelope_rho: float = 0.98
    control_envelope_torque_rho: float = 0.0
    control_envelope_allocator_aware: bool = False
    smooth_low_speed_heading: bool = False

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


@register_adapter("replan_space_gcopter")
class ReplanXAdapter(ReplanGcopterAdapter):
    """v2.0 Phase 1+2+3 preset backed by GcopterLocalPlanner with full v2.0 wiring.

    Note (eval/headless scope):
        ``eval/headless`` samples trajectories directly via ``_LocalPlanReplanAdapter``
        and does NOT use ``ReplanTrajectoryTracker``. The ``fov_alignment_*`` and
        ``braking_*`` attributes below are retained solely for ROS 2 preset parity
        checks and are NOT enforced during headless evaluation.
    """

    control_envelope_projection: bool = True
    control_envelope_rho: float = 0.98
    control_envelope_torque_rho: float = 0.72
    control_envelope_allocator_aware: bool = True
    optimal_thrust_allocation: bool = False
    so3_attitude_enabled: bool = False
    so3_max_torque: float = 0.0
    delay_compensation_s: float = 0.0
    smooth_low_speed_heading: bool = True
    # Preset parity metadata only: eval/headless does not run ReplanTrajectoryTracker,
    # so fov_alignment_* and braking_* are not enforced in headless runs.
    fov_alignment_enabled: bool = True
    fov_alignment_max_angle_deg: float = 35.0
    fov_alignment_min_speed_mps: float = 0.02
    fov_alignment_retreat_max_speed_mps: float = 0.05
    braking_cap_enabled: bool = True
    braking_tau_gk_s: float = 0.50
    braking_c_poly: float = 1.875
    braking_margin_m: float = 0.120
    braking_rho_stop: float = 0.88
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
        sfc_backend: str | None = None,
        sfc_fallback_to_box: bool = True,
        human_hard_floor_m: float = 0.22,
        clearance_aware_astar: bool = True,
        clearance_preserving_shortcut: bool = True,
        truncate_fix_stub: bool = True,
        low_speed_stretch_guard: bool = True,
        smooth_low_speed_heading: bool = True,
        fov_alignment_enabled: bool = True,
        fov_alignment_max_angle_deg: float = 35.0,
        fov_alignment_min_speed_mps: float = 0.02,
        fov_alignment_retreat_max_speed_mps: float = 0.05,
        braking_cap_enabled: bool = True,
        braking_tau_gk_s: float = 0.50,
        braking_c_poly: float = 1.875,
        braking_margin_m: float = 0.120,
        braking_rho_stop: float = 0.88,
        safety_gatekeeper_enabled: bool = True,
        safety_monitor_rate_hz: float = 10.0,
        safety_lookahead_s: float = 2.0,
        safety_safe_hold_resume_m: float = 0.38,
        safety_static_hard_floor_m: float = 0.09,
        safety_backup_stop_resume_s: float = 0.5,
        safety_backup_require_known_free: bool = False,
        depth_ttl_s: float = 4.5,
        depth_max_range_m: float = 2.5,
        depth_init_unknown: bool = True,
        rho_stop: float = 0.88,
        strict_hold_clearance: bool = True,
        eager_esdf: bool = True,
        static_inflation: float = 0.15,
        depth_inflation: float = 0.22,
        wall_gate_config: dict[str, Any] | None = None,
        so3_attitude_enabled: bool | None = None,
        so3_max_torque: float | None = None,
        delay_compensation_s: float | None = None,
        **kwargs: Any,
    ) -> None:
        self.sfc_fallback_to_box = bool(sfc_fallback_to_box)
        self.human_hard_floor_m = float(human_hard_floor_m)
        self.clearance_aware_astar = bool(clearance_aware_astar)
        self.clearance_preserving_shortcut = bool(clearance_preserving_shortcut)
        self.truncate_fix_stub = bool(truncate_fix_stub)
        self.low_speed_stretch_guard = bool(low_speed_stretch_guard)
        self.smooth_low_speed_heading = bool(smooth_low_speed_heading)
        self.fov_alignment_enabled = bool(fov_alignment_enabled)
        self.fov_alignment_max_angle_deg = float(fov_alignment_max_angle_deg)
        self.fov_alignment_min_speed_mps = float(fov_alignment_min_speed_mps)
        self.fov_alignment_retreat_max_speed_mps = float(fov_alignment_retreat_max_speed_mps)
        self.braking_cap_enabled = bool(braking_cap_enabled)
        self.braking_tau_gk_s = float(braking_tau_gk_s)
        self.braking_c_poly = float(braking_c_poly)
        self.braking_margin_m = float(braking_margin_m)
        self.braking_rho_stop = float(braking_rho_stop)
        self.safety_gatekeeper_enabled = bool(safety_gatekeeper_enabled)
        self.safety_monitor_rate_hz = float(safety_monitor_rate_hz)
        self.safety_lookahead_s = float(safety_lookahead_s)
        self.safety_safe_hold_resume_m = float(safety_safe_hold_resume_m)
        self.safety_static_hard_floor_m = float(safety_static_hard_floor_m)
        self.safety_backup_stop_resume_s = float(safety_backup_stop_resume_s)
        self.safety_backup_require_known_free = bool(safety_backup_require_known_free)
        self.depth_ttl_s = float(depth_ttl_s)
        self.depth_max_range_m = float(depth_max_range_m)
        self.depth_init_unknown = bool(depth_init_unknown)
        self.rho_stop = float(rho_stop)
        self.strict_hold_clearance = bool(strict_hold_clearance)
        self.eager_esdf = bool(eager_esdf)
        self.static_inflation = float(static_inflation)
        self.depth_inflation = float(depth_inflation)
        self.wall_gate_config = (
            dict(wall_gate_config)
            if wall_gate_config is not None
            else dict(self.__class__.wall_gate_config)
        )
        self.so3_attitude_enabled = (
            bool(self.__class__.so3_attitude_enabled)
            if so3_attitude_enabled is None
            else bool(so3_attitude_enabled)
        )
        self.so3_max_torque = (
            float(self.__class__.so3_max_torque) if so3_max_torque is None else float(so3_max_torque)
        )
        self.delay_compensation_s = (
            float(self.__class__.delay_compensation_s)
            if delay_compensation_s is None
            else float(delay_compensation_s)
        )
        self._gatekeeper: SafetyGatekeeper | None = None
        self._cpp_esdf_view: Any = None
        self._last_gk_t: float | None = None
        effective_sfc = "box" if sfc_backend is None else sfc_backend
        super().__init__(ssot, esdf, scenario, sfc_backend=effective_sfc, **kwargs)
        self.name = "replan_space_gcopter"

    def initialize(self, snapshot: OccupancySnapshot) -> None:
        super().initialize(snapshot)
        self._last_gk_t = None
        self._cpp_esdf_view = None
        if self.esdf is not None:
            try:
                import sobits_intball2_gnc_cpp as _cpp

                esdf_cls = getattr(_cpp, "EsdfView", None)
                if callable(esdf_cls):
                    self._cpp_esdf_view = esdf_cls(
                        self.esdf.grid,
                        self.esdf.origin.tolist(),
                        float(self.esdf.res),
                    )
            except Exception:
                self._cpp_esdf_view = None
        if self.safety_gatekeeper_enabled:
            gk_cfg = SafetyGatekeeperConfig(
                enabled=True,
                monitor_rate_hz=self.safety_monitor_rate_hz,
                lookahead_s=self.safety_lookahead_s,
                human_hard_floor_m=self.human_hard_floor_m if self.human_hard_floor_m > 0.0 else 0.22,
                safe_hold_resume_m=self.safety_safe_hold_resume_m,
                static_hard_floor_m=self.safety_static_hard_floor_m,
                backup_stop_resume_s=self.safety_backup_stop_resume_s,
                backup_require_known_free=self.safety_backup_require_known_free,
                rho_stop=self.rho_stop,
                voxel_half_res_m=0.5 * float(getattr(snapshot.grid, "resolution", 0.0)),
            )
            self._gatekeeper = SafetyGatekeeper(
                gk_cfg,
                mass=self.ssot.mass_kg,
                wrench_envelope=(self.ssot.wrench_H_safe, self.ssot.wrench_g_safe),
                physical_wrench_envelope=(self.ssot.wrench_H, self.ssot.wrench_g),
            )
        else:
            self._gatekeeper = None

    def _make_planner(self, snapshot: OccupancySnapshot) -> GcopterLocalPlanner:
        cfg_kwargs: dict[str, Any] = {
            "a_max_axis": self.ssot.a_max_axis,
            "use_physical_stop_envelope": True,
            "rho_stop": self.rho_stop,
            "strict_hold_clearance": self.strict_hold_clearance,
            "sfc_fallback_to_box": self.sfc_fallback_to_box,
            "human_hard_floor_m": self.human_hard_floor_m,
            "clearance_aware_astar": self.clearance_aware_astar,
            "clearance_preserving_shortcut": self.clearance_preserving_shortcut,
            "truncate_fix_stub": self.truncate_fix_stub,
            "low_speed_stretch_guard": self.low_speed_stretch_guard,
        }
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
            depth_inflation=self.depth_inflation,
            config=cfg,
            physical_wrench_envelope=(self.ssot.wrench_H, self.ssot.wrench_g),
            static_esdf=self.esdf,
        )

    def _sample_active_aux(self, t_now: float) -> tuple[np.ndarray, np.ndarray] | None:
        if self._gatekeeper is None or not self._gatekeeper.config.enabled:
            return None
        st = self._gatekeeper.state
        if st == GatekeeperState.EMERGENCY_BRAKE:
            return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
        if st == GatekeeperState.BACKUP_STOP and self._gatekeeper.active_aux_trajectory is not None:
            aux_traj = self._gatekeeper.active_aux_trajectory
            aux_tau = max(0.0, float(t_now) - self._gatekeeper.aux_start_t)
            if aux_tau >= aux_traj.duration:
                return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
            _, v_aux, a_aux = aux_traj.sample(aux_tau)
            return np.asarray(v_aux, dtype=np.float64), np.asarray(a_aux, dtype=np.float64)
        return None

    def _replan_velocity(self, t_now: float, t_active: float, fallback_vel: np.ndarray) -> np.ndarray:
        aux = self._sample_active_aux(t_now)
        if aux is not None:
            return aux[0]
        return super()._replan_velocity(t_now, t_active, fallback_vel)

    def step(
        self,
        t: float,
        pos: np.ndarray,
        vel: np.ndarray,
        quat: np.ndarray,
        snapshot: OccupancySnapshot,
    ) -> PlannerCommand:
        t_now = float(t)
        dt_step = 0.0 if self._last_gk_t is None else max(0.0, t_now - self._last_gk_t)
        self._last_gk_t = t_now
        if (
            self._gatekeeper is not None
            and self._gatekeeper.config.enabled
            and self._gatekeeper.state != GatekeeperState.NOMINAL
        ):
            self._plan_start_t += dt_step

        aux_before = self._sample_active_aux(t_now)
        cmd = super().step(t, pos, vel, quat, snapshot)
        if self._gatekeeper is None or not self._gatekeeper.config.enabled:
            return cmd

        if aux_before is not None:
            v_eval, a_eval = aux_before
        else:
            v_eval = np.asarray(vel, dtype=np.float64)
            a_eval = np.asarray(cmd.acc_des, dtype=np.float64)

        active_traj = None if self._active_plan is None else self._active_plan.trajectory
        t_active = max(0.0, t_now - self._plan_start_t)
        gk_dec = self._gatekeeper.evaluate(
            t=t_now,
            pos=np.asarray(pos, dtype=np.float64),
            vel=v_eval,
            acc=a_eval,
            active_trajectory=active_traj,
            t_active=t_active,
            depth_points=snapshot.depth_points,
            static_points=snapshot.static_points,
            static_esdf=self.esdf,
            replan_failed=bool(cmd.replan_failed and active_traj is None),
            quat_xyzw=np.asarray(quat, dtype=np.float64),
            grid=snapshot.grid,
            esdf_storage=self._cpp_esdf_view,
        )
        if gk_dec.transitioned and gk_dec.state == GatekeeperState.NOMINAL:
            self._last_replan_t = -1e9

        info = dict(cmd.info or {})
        info["gatekeeper_state"] = gk_dec.state.value
        info["yield_active"] = False
        info["backup_stop_active"] = gk_dec.state == GatekeeperState.BACKUP_STOP
        info["gatekeeper_emergency_brake_active"] = gk_dec.state == GatekeeperState.EMERGENCY_BRAKE
        if gk_dec.state == GatekeeperState.EMERGENCY_BRAKE:
            info["emergency_brake"] = False
            return PlannerCommand(
                pos_des=np.asarray(pos, dtype=np.float64).copy(),
                vel_des=np.zeros(3, dtype=np.float64),
                acc_des=np.zeros(3, dtype=np.float64),
                plan_waypoints=cmd.plan_waypoints,
                replanned=cmd.replanned,
                replan_failed=cmd.replan_failed,
                solve_time_ms=cmd.solve_time_ms,
                adopted_solve_time_ms=cmd.adopted_solve_time_ms,
                plan_lag_ms=cmd.plan_lag_ms,
                info=info,
            )
        if (
            gk_dec.state == GatekeeperState.BACKUP_STOP
            and gk_dec.trajectory is not None
        ):
            info["emergency_brake"] = False
            aux_tau = max(0.0, t_now - gk_dec.traj_start_t)
            p_aux, v_aux, a_aux = gk_dec.trajectory.sample(aux_tau)
            if aux_tau >= gk_dec.trajectory.duration:
                v_aux = np.zeros(3, dtype=np.float64)
                a_aux = np.zeros(3, dtype=np.float64)
            return PlannerCommand(
                pos_des=np.asarray(p_aux, dtype=np.float64),
                vel_des=np.asarray(v_aux, dtype=np.float64),
                acc_des=np.asarray(a_aux, dtype=np.float64),
                plan_waypoints=cmd.plan_waypoints,
                replanned=cmd.replanned,
                replan_failed=cmd.replan_failed,
                solve_time_ms=cmd.solve_time_ms,
                adopted_solve_time_ms=cmd.adopted_solve_time_ms,
                plan_lag_ms=cmd.plan_lag_ms,
                info=info,
            )
        cmd.info = info
        return cmd


@register_adapter("replan_space_gcopter_wls")
class ReplanXWlsAdapter(ReplanXAdapter):
    """A/B variant of replan_space_gcopter using OptimalThrustAllocator (WLS-QP) on the physical 24-facet envelope."""

    control_envelope_allocator_aware: bool = False
    optimal_thrust_allocation: bool = True

    def __init__(self, ssot: GncDefaults, esdf: JemEsdf, scenario: Scenario, **kwargs: Any) -> None:
        super().__init__(ssot, esdf, scenario, **kwargs)
        self.name = "replan_space_gcopter_wls"


@register_adapter("replan_space_gcopter_wls_so3")
class ReplanXWlsSo3Adapter(ReplanXWlsAdapter):
    """Ablation variant of replan_space_gcopter_wls with geometric SO(3) attitude controller enabled."""

    so3_attitude_enabled: bool = True

    def __init__(self, ssot: GncDefaults, esdf: JemEsdf, scenario: Scenario, **kwargs: Any) -> None:
        super().__init__(ssot, esdf, scenario, **kwargs)
        self.name = "replan_space_gcopter_wls_so3"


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


class _CommonPlatformWlsReplanAdapter(_LocalPlanReplanAdapter):
    """Shared v2.0 common platform (wall-gate, ESDF, clearance guide, SafetyGatekeeper, WLS-QP) for replan adapters."""

    control_envelope_projection: bool = True
    control_envelope_rho: float = 0.98
    control_envelope_torque_rho: float = 0.72
    control_envelope_allocator_aware: bool = False
    optimal_thrust_allocation: bool = True
    smooth_low_speed_heading: bool = True
    # Preset parity metadata only: eval/headless does not run ReplanTrajectoryTracker,
    # so fov_alignment_* and braking_* are not enforced in headless runs.
    fov_alignment_enabled: bool = True
    fov_alignment_max_angle_deg: float = 35.0
    fov_alignment_min_speed_mps: float = 0.02
    fov_alignment_retreat_max_speed_mps: float = 0.05
    braking_cap_enabled: bool = True
    braking_tau_gk_s: float = 0.50
    braking_c_poly: float = 1.875
    braking_margin_m: float = 0.120
    braking_rho_stop: float = 0.88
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
        name: str,
        ssot: GncDefaults,
        esdf: JemEsdf,
        scenario: Scenario,
        *,
        human_hard_floor_m: float = 0.22,
        clearance_aware_astar: bool = True,
        clearance_preserving_shortcut: bool = True,
        smooth_low_speed_heading: bool = True,
        fov_alignment_enabled: bool = True,
        fov_alignment_max_angle_deg: float = 35.0,
        fov_alignment_min_speed_mps: float = 0.02,
        fov_alignment_retreat_max_speed_mps: float = 0.05,
        braking_cap_enabled: bool = True,
        braking_tau_gk_s: float = 0.50,
        braking_c_poly: float = 1.875,
        braking_margin_m: float = 0.120,
        braking_rho_stop: float = 0.88,
        safety_gatekeeper_enabled: bool = True,
        safety_monitor_rate_hz: float = 10.0,
        safety_lookahead_s: float = 2.0,
        safety_safe_hold_resume_m: float = 0.38,
        safety_static_hard_floor_m: float = 0.09,
        safety_backup_stop_resume_s: float = 0.5,
        safety_backup_require_known_free: bool = False,
        rho_stop: float = 0.88,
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
        self.smooth_low_speed_heading = bool(smooth_low_speed_heading)
        self.fov_alignment_enabled = bool(fov_alignment_enabled)
        self.fov_alignment_max_angle_deg = float(fov_alignment_max_angle_deg)
        self.fov_alignment_min_speed_mps = float(fov_alignment_min_speed_mps)
        self.fov_alignment_retreat_max_speed_mps = float(fov_alignment_retreat_max_speed_mps)
        self.braking_cap_enabled = bool(braking_cap_enabled)
        self.braking_tau_gk_s = float(braking_tau_gk_s)
        self.braking_c_poly = float(braking_c_poly)
        self.braking_margin_m = float(braking_margin_m)
        self.braking_rho_stop = float(braking_rho_stop)
        self.safety_gatekeeper_enabled = bool(safety_gatekeeper_enabled)
        self.safety_monitor_rate_hz = float(safety_monitor_rate_hz)
        self.safety_lookahead_s = float(safety_lookahead_s)
        self.safety_safe_hold_resume_m = float(safety_safe_hold_resume_m)
        self.safety_static_hard_floor_m = float(safety_static_hard_floor_m)
        self.safety_backup_stop_resume_s = float(safety_backup_stop_resume_s)
        self.safety_backup_require_known_free = bool(safety_backup_require_known_free)
        self.rho_stop = float(rho_stop)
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
        self._gatekeeper: SafetyGatekeeper | None = None
        self._cpp_esdf_view: Any = None
        self._last_gk_t: float | None = None
        super().__init__(name, ssot, esdf, scenario, **kwargs)

    def initialize(self, snapshot: OccupancySnapshot) -> None:
        super().initialize(snapshot)
        self._last_gk_t = None
        self._cpp_esdf_view = None
        if self.esdf is not None:
            try:
                import sobits_intball2_gnc_cpp as _cpp

                esdf_cls = getattr(_cpp, "EsdfView", None)
                if callable(esdf_cls):
                    self._cpp_esdf_view = esdf_cls(
                        self.esdf.grid,
                        self.esdf.origin.tolist(),
                        float(self.esdf.res),
                    )
            except Exception:
                self._cpp_esdf_view = None
        if self.safety_gatekeeper_enabled:
            gk_cfg = SafetyGatekeeperConfig(
                enabled=True,
                monitor_rate_hz=self.safety_monitor_rate_hz,
                lookahead_s=self.safety_lookahead_s,
                human_hard_floor_m=self.human_hard_floor_m if self.human_hard_floor_m > 0.0 else 0.22,
                safe_hold_resume_m=self.safety_safe_hold_resume_m,
                static_hard_floor_m=self.safety_static_hard_floor_m,
                backup_stop_resume_s=self.safety_backup_stop_resume_s,
                backup_require_known_free=self.safety_backup_require_known_free,
                rho_stop=self.rho_stop,
                voxel_half_res_m=0.5 * float(getattr(snapshot.grid, "resolution", 0.0)),
            )
            self._gatekeeper = SafetyGatekeeper(
                gk_cfg,
                mass=self.ssot.mass_kg,
                wrench_envelope=(self.ssot.wrench_H_safe, self.ssot.wrench_g_safe),
                physical_wrench_envelope=(self.ssot.wrench_H, self.ssot.wrench_g),
            )
        else:
            self._gatekeeper = None

    def _sample_active_aux(self, t_now: float) -> tuple[np.ndarray, np.ndarray] | None:
        if self._gatekeeper is None or not self._gatekeeper.config.enabled:
            return None
        st = self._gatekeeper.state
        if st == GatekeeperState.EMERGENCY_BRAKE:
            return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
        if st == GatekeeperState.BACKUP_STOP and self._gatekeeper.active_aux_trajectory is not None:
            aux_traj = self._gatekeeper.active_aux_trajectory
            aux_tau = max(0.0, float(t_now) - self._gatekeeper.aux_start_t)
            if aux_tau >= aux_traj.duration:
                return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
            _, v_aux, a_aux = aux_traj.sample(aux_tau)
            return np.asarray(v_aux, dtype=np.float64), np.asarray(a_aux, dtype=np.float64)
        return None

    def _replan_velocity(self, t_now: float, t_active: float, fallback_vel: np.ndarray) -> np.ndarray:
        aux = self._sample_active_aux(t_now)
        if aux is not None:
            return aux[0]
        return super()._replan_velocity(t_now, t_active, fallback_vel)

    def step(
        self,
        t: float,
        pos: np.ndarray,
        vel: np.ndarray,
        quat: np.ndarray,
        snapshot: OccupancySnapshot,
    ) -> PlannerCommand:
        t_now = float(t)
        dt_step = 0.0 if self._last_gk_t is None else max(0.0, t_now - self._last_gk_t)
        self._last_gk_t = t_now
        if (
            self._gatekeeper is not None
            and self._gatekeeper.config.enabled
            and self._gatekeeper.state != GatekeeperState.NOMINAL
        ):
            self._plan_start_t += dt_step

        aux_before = self._sample_active_aux(t_now)
        cmd = super().step(t, pos, vel, quat, snapshot)
        if self._gatekeeper is None or not self._gatekeeper.config.enabled:
            return cmd

        if aux_before is not None:
            v_eval, a_eval = aux_before
        else:
            v_eval = np.asarray(vel, dtype=np.float64)
            a_eval = np.asarray(cmd.acc_des, dtype=np.float64)

        active_traj = None if self._active_plan is None else self._active_plan.trajectory
        t_active = max(0.0, t_now - self._plan_start_t)
        gk_dec = self._gatekeeper.evaluate(
            t=t_now,
            pos=np.asarray(pos, dtype=np.float64),
            vel=v_eval,
            acc=a_eval,
            active_trajectory=active_traj,
            t_active=t_active,
            depth_points=snapshot.depth_points,
            static_points=snapshot.static_points,
            static_esdf=self.esdf,
            replan_failed=bool(cmd.replan_failed and active_traj is None),
            quat_xyzw=np.asarray(quat, dtype=np.float64),
            grid=snapshot.grid,
            esdf_storage=self._cpp_esdf_view,
        )
        if gk_dec.transitioned and gk_dec.state == GatekeeperState.NOMINAL:
            self._last_replan_t = -1e9

        info = dict(cmd.info or {})
        info["gatekeeper_state"] = gk_dec.state.value
        info["yield_active"] = False
        info["backup_stop_active"] = gk_dec.state == GatekeeperState.BACKUP_STOP
        info["gatekeeper_emergency_brake_active"] = gk_dec.state == GatekeeperState.EMERGENCY_BRAKE
        if gk_dec.state == GatekeeperState.EMERGENCY_BRAKE:
            info["emergency_brake"] = False
            return PlannerCommand(
                pos_des=np.asarray(pos, dtype=np.float64).copy(),
                vel_des=np.zeros(3, dtype=np.float64),
                acc_des=np.zeros(3, dtype=np.float64),
                plan_waypoints=cmd.plan_waypoints,
                replanned=cmd.replanned,
                replan_failed=cmd.replan_failed,
                solve_time_ms=cmd.solve_time_ms,
                adopted_solve_time_ms=cmd.adopted_solve_time_ms,
                plan_lag_ms=cmd.plan_lag_ms,
                info=info,
            )
        if (
            gk_dec.state == GatekeeperState.BACKUP_STOP
            and gk_dec.trajectory is not None
        ):
            info["emergency_brake"] = False
            aux_tau = max(0.0, t_now - gk_dec.traj_start_t)
            p_aux, v_aux, a_aux = gk_dec.trajectory.sample(aux_tau)
            if aux_tau >= gk_dec.trajectory.duration:
                v_aux = np.zeros(3, dtype=np.float64)
                a_aux = np.zeros(3, dtype=np.float64)
            return PlannerCommand(
                pos_des=np.asarray(p_aux, dtype=np.float64),
                vel_des=np.asarray(v_aux, dtype=np.float64),
                acc_des=np.asarray(a_aux, dtype=np.float64),
                plan_waypoints=cmd.plan_waypoints,
                replanned=cmd.replanned,
                replan_failed=cmd.replan_failed,
                solve_time_ms=cmd.solve_time_ms,
                adopted_solve_time_ms=cmd.adopted_solve_time_ms,
                plan_lag_ms=cmd.plan_lag_ms,
                info=info,
            )
        cmd.info = info
        return cmd


@register_adapter("replan_gusto_x_wls")
class ReplanGustoXWlsAdapter(_CommonPlatformWlsReplanAdapter):
    """GuSTO SCP on the shared v2.0 common platform + SafetyGatekeeper + WLS-QP thrust allocator."""

    def __init__(self, ssot: GncDefaults, esdf: JemEsdf, scenario: Scenario, **kwargs: Any) -> None:
        super().__init__("replan_gusto_x_wls", ssot, esdf, scenario, **kwargs)

    def _make_planner(self, snapshot: OccupancySnapshot) -> GustoLocalPlanner:
        cfg = GustoConfig(
            a_max_axis=self.ssot.a_max_axis,
            wall_inflation_m=self.static_inflation,
            clearance_aware_astar=self.clearance_aware_astar,
            clearance_preserving_shortcut=self.clearance_preserving_shortcut,
        )
        return GustoLocalPlanner(
            route=self.global_route,
            grid=snapshot.grid,
            bounds=snapshot.bounds,
            wrench_envelope=(self.ssot.wrench_H_safe, self.ssot.wrench_g_safe),
            mass=self.ssot.mass_kg,
            inertia=self.ssot.inertia_scalar,
            v_max=self.ssot.max_vel_mps,
            depth_inflation=self.depth_inflation,
            config=cfg,
            static_esdf=self.esdf,
        )


@register_adapter("replan_scvx_x_wls")
class ReplanScvxXWlsAdapter(_CommonPlatformWlsReplanAdapter):
    """FOH-SCvx on the shared v2.0 common platform + SafetyGatekeeper + WLS-QP thrust allocator."""

    def __init__(self, ssot: GncDefaults, esdf: JemEsdf, scenario: Scenario, **kwargs: Any) -> None:
        super().__init__("replan_scvx_x_wls", ssot, esdf, scenario, **kwargs)

    def _make_planner(self, snapshot: OccupancySnapshot) -> ScvxLocalPlanner:
        cfg = ScvxConfig(
            wall_inflation_m=self.static_inflation,
            clearance_aware_astar=self.clearance_aware_astar,
            clearance_preserving_shortcut=self.clearance_preserving_shortcut,
        )
        return ScvxLocalPlanner(
            route=self.global_route,
            grid=snapshot.grid,
            bounds=snapshot.bounds,
            wrench_envelope=(self.ssot.wrench_H_safe, self.ssot.wrench_g_safe),
            mass=self.ssot.mass_kg,
            inertia=self.ssot.inertia_scalar,
            v_max=self.ssot.max_vel_mps,
            depth_inflation=self.depth_inflation,
            config=cfg,
            static_esdf=self.esdf,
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

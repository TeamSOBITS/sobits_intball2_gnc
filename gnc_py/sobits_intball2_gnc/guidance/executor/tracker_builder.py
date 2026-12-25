#!/usr/bin/env python3
"""Registry-based tracker builder for one ``move_to`` goal (ROS-agnostic).

Dispatches ``trajectory_tracking_mode`` via a ``mode -> builder(ctx, options)``
registry where every builder receives a unified
:class:`~sobits_intball2_gnc.guidance.executor.planning_context.PlanningContext`
and a mode-specific ``options`` dict. Planner implementations are imported lazily
inside their builders so optional dependencies remain isolated.

``replan_rrt_star`` is the RRT* tracking-point replanner (Nishishita et al., IAC 2022):
it has no timed trajectory, so ``build`` returns ``traj=None`` for it.
``replan_minco`` falls back to ``static_minco`` on failure; any other failure
raises :class:`TrajectoryBuildError` and the goal is aborted.
"""
from dataclasses import replace
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import numpy as np

from sobits_intball2_gnc.guidance.executor.direct_mpc_builders import (
    DIRECT_MPC_BUILDERS,
)
from sobits_intball2_gnc.guidance.executor.planning_context import (
    BuilderFn,
    PlanningContext,
    TrajectoryBuildError,
    _obstacle_tracker_kwargs,
)
from sobits_intball2_gnc.guidance.executor.replan_local_builders import (
    REPLAN_LOCAL_BUILDERS,
)
from sobits_intball2_gnc.guidance.guidance_params import (
    GUIDANCE_PARAM_DEFAULTS,
    validate_sfc_backend,
)
from sobits_intball2_gnc.guidance.planners.minco.replan_minco_tracker import (
    DEFAULT_LOCAL_REPLAN_PERIOD_S,
    DEFAULT_PLANNING_HORIZON_M,
)
from sobits_intball2_gnc.guidance.trajectory_tracking.static_trajectory_tracker import (
    StaticTrajectoryTracker,
)


def _build_static_minco(ctx: PlanningContext, options: Dict[str, Any]) -> Tuple[Any, Any]:
    if ctx.reference_route is not None:
        raise TrajectoryBuildError("reference_route requires replan_minco")
    from sobits_intball2_gnc.guidance.planners.minco import minco_trajectory

    via_half_width = options.get("via_half_width", 0.0)
    attitude_resample_spacing_m = options.get("attitude_resample_spacing_m")
    wrench_safety_margin = options.get("wrench_safety_margin", 1.0)
    try:
        traj = minco_trajectory.MincoTrajectory(
            ctx.waypoints,
            ctx.q0,
            v0=np.zeros(3),
            w0=np.zeros(3),
            forward_axis=ctx.forward_axis,
            face_travel=ctx.face_travel,
            via_half_width=via_half_width,
            attitude_resample_spacing_m=attitude_resample_spacing_m,
            wrench_safety_margin=wrench_safety_margin,
        )
    except minco_trajectory.MincoInfeasibleError as exc:
        raise TrajectoryBuildError("static MINCO trajectory infeasible (%s)" % exc) from exc
    if ctx.logger is not None:
        ctx.logger.info(
            "[TrackerBuilder] static MINCO solve took %.2fs "
            "(%d waypoints, via_half_width=%.2f, "
            "attitude_resample_spacing_m=%s, wrench_safety_margin=%.2f)"
            % (
                traj.solve_wall_seconds,
                traj.num_waypoints,
                via_half_width,
                attitude_resample_spacing_m,
                wrench_safety_margin,
            )
        )
    return StaticTrajectoryTracker(traj), traj


def _build_static_min_snap(ctx: PlanningContext, options: Dict[str, Any]) -> Tuple[Any, Any]:
    """Minimum snap (Mellinger & Kumar 2011) solved once, like ``static_minco``.

    The attitude is held at ``q0`` for the whole trajectory, or with
    ``attitude_mode="look_at"`` aims ``forward_axis`` from ``p(t)`` at the target
    read once from ``look_at_target_fn`` here (a moving target is not followed).
    ``face_travel`` is not supported (selected via ``motion_profile: custom`` with
    ``trajectory_tracking_mode: static_min_snap``; ``align_at_arrival`` turns
    to the goal attitude). Limits are ``|v| <= target_speed`` and, with
    ``wrench_envelope``/``mass``/``inertia`` in the context, the 24-facet wrench envelope
    (time scaling); otherwise ``|a| <= max_accel``.
    """
    if ctx.reference_route is not None:
        raise TrajectoryBuildError("reference_route requires replan_minco")
    if ctx.max_accel is None:
        raise TrajectoryBuildError("static_min_snap needs max_accel configured")
    from sobits_intball2_gnc.guidance.planners.min_snap import min_snap_trajectory

    order = int(options.get("order", 4))
    optimize_segment_times = bool(options.get("optimize_segment_times", True))
    extra = {}
    if ctx.wrench_envelope is not None and ctx.mass is not None and ctx.inertia is not None:
        extra.update(wrench_envelope=ctx.wrench_envelope, mass=ctx.mass, inertia=ctx.inertia)
    if ctx.attitude_mode == "look_at":
        target = ctx.look_at_target_fn() if ctx.look_at_target_fn is not None else None
        if target is None:
            raise TrajectoryBuildError(
                "static_min_snap: attitude_mode='look_at' but the look-at target is unavailable")
        extra.update(look_at_target=target, forward_axis=ctx.forward_axis)
    try:
        traj = min_snap_trajectory.MinSnapTrajectory(
            ctx.waypoints,
            ctx.q0,
            max_vel=ctx.target_speed,
            max_accel=ctx.max_accel,
            order=order,
            optimize_segment_times=optimize_segment_times,
            **extra,
        )
    except min_snap_trajectory.MinSnapInfeasibleError as exc:
        raise TrajectoryBuildError(
            "minimum snap trajectory infeasible (%s)" % exc
        ) from exc
    except ValueError as exc:
        raise TrajectoryBuildError("static_min_snap: %s" % exc) from exc
    if ctx.logger is not None:
        ctx.logger.info(
            "[TrackerBuilder] minimum snap solve took %.2fs (%d waypoints, order=%d, "
            "optimize_segment_times=%s, duration=%.2fs)"
            % (
                traj.solve_wall_seconds,
                traj.num_waypoints,
                order,
                optimize_segment_times,
                traj.global_total_duration,
            )
        )
        if "look_at_target" in extra:
            offset_deg = np.degrees(traj.look_at_initial_error_rad)
            ctx.logger.info(
                "[TrackerBuilder] static_min_snap look_at: target=%s, min clearance=%.3fm, "
                "start attitude offset from q0=%.1fdeg, wrench usage peak=%s"
                % (np.round(target, 3), traj.look_at_min_clearance, offset_deg,
                   traj.wrench_usage_peak))
            if offset_deg > 5.0:
                ctx.logger.warn("[TrackerBuilder] static_min_snap look_at: the trajectory starts "
                                "%.1fdeg off the current attitude (pre_align off?)" % offset_deg)
    return StaticTrajectoryTracker(traj), traj


def _build_replan_minco(ctx: PlanningContext, options: Dict[str, Any]) -> Tuple[Any, Any]:
    from sobits_intball2_gnc.guidance.planners.minco import (
        minco_trajectory,
        replan_minco_tracker,
    )

    fallback_builder: BuilderFn = options.get("_fallback_builder", _build_static_minco)
    freetime = bool(options.get("freetime", False))
    if ctx.max_accel is None and not freetime:
        # Only the (one-time) global build's heuristic-time path needs
        # max_accel; minco_freetime doesn't.
        if ctx.logger is not None:
            ctx.logger.warn(
                "[TrackerBuilder] trajectory_tracking_mode='replan_minco' "
                "requires max_accel to be configured (unless minco_freetime=True) "
                "-- falling back to 'static_minco'"
            )
        return fallback_builder(ctx, {})

    if ctx.reference_route is not None and ctx.via_waypoints:
        raise TrajectoryBuildError("reference_route and via_waypoints are exclusive")

    obstacle_kwargs: Dict[str, Any] = {}
    if options.get("obstacle_avoidance", False):
        obstacle_kwargs = _obstacle_tracker_kwargs(ctx, options)

    try:
        replan_tracker = replan_minco_tracker.ReplanMincoTracker(
            ctx.p0,
            ctx.p_target,
            pose_fn=ctx.pose_fn,
            tf_fresh_fn=ctx.tf_fresh_fn,
            q0=ctx.q0,
            target_speed=(None if freetime else ctx.target_speed),
            max_accel=(None if freetime else ctx.max_accel),
            route_waypoints=ctx.via_waypoints,
            via_half_width=options.get("via_half_width", 0.0),
            wrench_safety_margin=options.get("wrench_safety_margin", 1.0),
            attitude_resample_spacing_m=options.get("attitude_resample_spacing_m"),
            local_replan_period=options.get(
                "local_replan_period", DEFAULT_LOCAL_REPLAN_PERIOD_S
            ),
            planning_horizon_m=options.get(
                "planning_horizon_m", DEFAULT_PLANNING_HORIZON_M
            ),
            face_travel=ctx.face_travel,
            forward_axis=ctx.forward_axis,
            local_max_vel=options.get("local_max_vel"),
            async_replan=bool(options.get("async_replan", False)),
            reference_route=ctx.reference_route,
            wrench_envelope=ctx.wrench_envelope,
            mass=ctx.mass,
            inertia=ctx.inertia,
            scalar_limits=options.get("scalar_limits"),
            report_wrench_use=bool(options.get("report_wrench_use", True)),
            **obstacle_kwargs,
        )
        if getattr(replan_tracker, "initial_local_collides", False) and ctx.logger is not None:
            ctx.logger.warn(
                "[TrackerBuilder] initial local crosses an obstacle -- holding "
                "and replanning from rest before departure"
            )
        if obstacle_kwargs:
            if ctx.register_obstacle_tracker is not None:
                ctx.register_obstacle_tracker(replan_tracker)
            if ctx.obstacle_map.grid is not obstacle_kwargs["obstacle_grid"]:
                replan_tracker.set_obstacle_grid(ctx.obstacle_map.grid)
        traj = replan_tracker.trajectory
        if ctx.logger is not None:
            ctx.logger.info(
                "[TrackerBuilder] initial replan_minco global "
                "solve took %.2fs (%d waypoints), initial local solve took %.2fs"
                % (
                    traj.solve_wall_seconds,
                    traj.num_waypoints,
                    replan_tracker.last_replan_solve_seconds,
                )
            )
        return replan_tracker, traj
    except (minco_trajectory.MincoInfeasibleError, ValueError) as exc:
        if ctx.logger is not None:
            ctx.logger.warn(
                "[TrackerBuilder] replan_minco tracker "
                "construction failed (%s) -- falling back to 'static_minco'" % exc
            )
        fallback_ctx = replace(ctx, reference_route=None)
        return fallback_builder(fallback_ctx, {})


def _build_replan_rrt_star(ctx: PlanningContext, options: Dict[str, Any]) -> Tuple[Any, Any]:
    """``options``: ``lookahead_m``, ``bounds`` ([xmin, ymin, zmin, xmax, ymax, zmax]),
    ``collision_check_period``, ``goal_facing_hold_m``, the optional
    ``path_facing_ahead_m``, ``path_facing_max_rate_deg``, and
    :class:`RrtStarPlannerConfig` fields. Attitude uses ``ctx.attitude_mode``
    and ``ctx.look_at_target_fn``."""
    if ctx.reference_route is not None and ctx.via_waypoints:
        raise TrajectoryBuildError("reference_route and via_waypoints are exclusive")
    if ctx.obstacle_map is None:
        raise TrajectoryBuildError("replan_rrt_star needs an obstacle map")
    if ctx.via_waypoints:
        raise TrajectoryBuildError("replan_rrt_star does not take via_waypoints")

    try:
        from sobits_intball2_gnc.guidance.planners.rrt_star import (
            replan_rrt_star_tracker,
            rrt_star_local_planner,
        )
    except ImportError as exc:
        raise TrajectoryBuildError(
            "trajectory_tracking_mode='replan_rrt_star' requires optional "
            "OMPL C++ bindings (%s); install OMPL with "
            "install_scripts/ompl_rrt.sh and rebuild sobits_intball2_gnc_cpp" % exc
        ) from exc

    opts = dict(options)
    bounds = [float(x) for x in opts.pop("bounds")]
    tracker_kwargs = {
        key: opts.pop(key)
        for key in ("lookahead_m", "collision_check_period", "goal_facing_hold_m")
    }
    tracker_kwargs.update(
        {
            key: opts.pop(key)
            for key in ("path_facing_ahead_m", "path_facing_max_rate_deg")
            if key in opts
        }
    )
    attitude_mode = opts.pop("attitude_mode", ctx.attitude_mode)
    try:
        tracker = replan_rrt_star_tracker.ReplanRrtStarTracker(
            ctx.p0,
            ctx.p_target,
            pose_fn=ctx.pose_fn,
            tf_fresh_fn=ctx.tf_fresh_fn,
            q0=ctx.q0,
            obstacle_grid=ctx.obstacle_map.grid,
            bounds=(bounds[:3], bounds[3:]),
            config=rrt_star_local_planner.RrtStarPlannerConfig(**opts),
            forward_axis=ctx.forward_axis,
            async_replan=True,
            reference_route=ctx.reference_route,
            attitude_mode=attitude_mode,
            look_at_target_fn=ctx.look_at_target_fn,
            **tracker_kwargs,
        )
    except ValueError as exc:
        raise TrajectoryBuildError("replan_rrt_star: %s" % exc) from exc
    except rrt_star_local_planner.RrtStarPlanError as exc:
        raise TrajectoryBuildError("replan_rrt_star initial plan failed (%s)" % exc) from exc
    if ctx.register_obstacle_tracker is not None:
        ctx.register_obstacle_tracker(tracker)
    if ctx.logger is not None:
        ctx.logger.info(
            "[TrackerBuilder] replan_rrt_star initial plan took %.2fs (%d attempt(s), %d waypoints)"
            % (tracker.last_replan_solve_seconds, tracker.plans[0]["attempts"], len(tracker.path))
        )
    return tracker, None



DEFAULT_TRACKER_BUILDERS: Dict[str, BuilderFn] = {
    "static_minco": _build_static_minco,
    "static_min_snap": _build_static_min_snap,
    "replan_minco": _build_replan_minco,
    "replan_rrt_star": _build_replan_rrt_star,
    **REPLAN_LOCAL_BUILDERS,
    **DIRECT_MPC_BUILDERS,
}

TRAJECTORY_TRACKING_MODES = frozenset(DEFAULT_TRACKER_BUILDERS.keys())


class TrackerBuilder:
    """Registry-backed builder for per-goal trajectory trackers.

    Args mirror ``GuidanceExecutor``'s of the same names; ``tf_fresh_fn`` is its
    TF-liveness check, ``stop_profile_fn(p, v, q, omega)`` the emergency-stop
    profile for obstacle avoidance (``None`` = no emergency stop). While an
    obstacle-avoiding ``replan_minco`` or ``replan_rrt_star`` goal runs, grids rebuilt
    by ``obstacle_map`` are handed to its tracker.
    """

    def __init__(
        self,
        tf_client,
        tf_fresh_fn,
        logger,
        target_speed,
        max_accel,
        max_angular_rate,
        wrench_envelope,
        mass,
        inertia,
        obstacle_map=None,
        stop_profile_fn=None,
        registry: Optional[Mapping[str, BuilderFn]] = None,
        velocity_fn=None,
        angular_velocity_fn=None,
        physical_wrench_envelope=None,
        wrench_envelope_safety_margin=0.7,
        tf_staleness_timeout: Optional[float] = None,
        replan_scheduler_factory: Optional[Callable[[], Any]] = None,
    ):
        self._tf = tf_client
        self._tf_fresh_fn = tf_fresh_fn
        self._tf_staleness_timeout = (
            None if tf_staleness_timeout is None else float(tf_staleness_timeout)
        )
        self._log = logger
        self._target_speed = target_speed
        self._max_accel = max_accel
        self._max_angular_rate = max_angular_rate
        self._wrench_envelope = wrench_envelope
        self._physical_wrench_envelope = physical_wrench_envelope
        self._wrench_envelope_safety_margin = float(wrench_envelope_safety_margin)
        self._mass = mass
        self._inertia = inertia
        self._obstacle_map = obstacle_map
        self._stop_profile_fn = stop_profile_fn
        self._velocity_fn = velocity_fn
        self._angular_velocity_fn = angular_velocity_fn
        self._replan_scheduler_factory = replan_scheduler_factory
        self._obstacle_tracker = None
        self._sfc_backends: Dict[str, str] = {
            "gcopter": str(GUIDANCE_PARAM_DEFAULTS["guidance.gcopter_sfc_backend"]),
            "ipc_mpc": str(GUIDANCE_PARAM_DEFAULTS["guidance.ipc_mpc_sfc_backend"]),
        }
        self._registry: Dict[str, BuilderFn] = dict(
            DEFAULT_TRACKER_BUILDERS if registry is None else registry
        )
        if obstacle_map is not None:
            obstacle_map.add_listener(self._on_obstacle_grid)

    @property
    def registered_modes(self):
        return frozenset(self._registry.keys())

    def set_tf_staleness_timeout(self, timeout: Optional[float]) -> None:
        self._tf_staleness_timeout = None if timeout is None else float(timeout)

    def register(self, mode: str, builder: BuilderFn) -> None:
        """Register or override a tracker builder for ``mode``."""
        self._registry[mode] = builder

    def set_sfc_backends(
        self,
        *,
        gcopter: Optional[str] = None,
        ipc_mpc: Optional[str] = None,
    ) -> None:
        """Update the latched per-planner SFC backend names for subsequent goals."""
        if gcopter is not None:
            self._sfc_backends["gcopter"] = validate_sfc_backend(
                "guidance.gcopter_sfc_backend", gcopter
            )
        if ipc_mpc is not None:
            self._sfc_backends["ipc_mpc"] = validate_sfc_backend(
                "guidance.ipc_mpc_sfc_backend", ipc_mpc
            )

    def make_context(
        self,
        p0,
        q0,
        p_target,
        via_waypoints=None,
        forward_axis=(1.0, 0.0, 0.0),
        face_travel=True,
        reference_route=None,
        attitude_mode=None,
        look_at_target_fn=None,
        target_speed: Optional[float] = None,
    ) -> PlanningContext:
        """Build a :class:`PlanningContext` populated with this builder's shared state."""
        return PlanningContext(
            p0=p0,
            q0=q0,
            p_target=p_target,
            via_waypoints=[] if via_waypoints is None else list(via_waypoints),
            forward_axis=forward_axis,
            face_travel=face_travel,
            obstacle_map=self._obstacle_map,
            reference_route=reference_route,
            target_speed=self._target_speed if target_speed is None else float(target_speed),
            max_accel=self._max_accel,
            max_angular_rate=self._max_angular_rate,
            wrench_envelope=self._wrench_envelope,
            physical_wrench_envelope=self._physical_wrench_envelope,
            wrench_envelope_safety_margin=self._wrench_envelope_safety_margin,
            mass=self._mass,
            inertia=self._inertia,
            pose_fn=None if self._tf is None else self._tf.get_pose,
            tf_fresh_fn=self._tf_fresh_fn,
            tf_staleness_timeout=self._tf_staleness_timeout,
            velocity_fn=self._velocity_fn,
            angular_velocity_fn=self._angular_velocity_fn,
            stop_profile_fn=self._stop_profile_fn,
            logger=self._log,
            register_obstacle_tracker=self._set_obstacle_tracker,
            replan_scheduler_factory=self._replan_scheduler_factory,
            attitude_mode=attitude_mode,
            look_at_target_fn=look_at_target_fn,
        )

    def build_from_context(
        self,
        mode: str,
        ctx: PlanningContext,
        options: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[Any, Any]:
        """Dispatch ``mode`` through the registry with a prepared :class:`PlanningContext`."""
        builder = self._registry.get(mode)
        if builder is None:
            raise TrajectoryBuildError("unknown trajectory_tracking_mode=%r" % mode)
        self._obstacle_tracker = None
        opts = dict(options or {})
        if mode == "replan_minco" and "_fallback_builder" not in opts:
            fallback = self._registry.get("static_minco")
            if fallback is not None:
                opts["_fallback_builder"] = fallback
        elif mode in ("replan_gcopter", "replan_space_gcopter") and "sfc_backend" not in opts:
            opts["sfc_backend"] = self._sfc_backends["gcopter"]
        elif mode == "direct_ipc" and "sfc_backend" not in opts:
            opts["sfc_backend"] = self._sfc_backends["ipc_mpc"]
        return builder(ctx, opts)

    def build(
        self,
        p0,
        q0,
        p_target,
        via_waypoints,
        trajectory_tracking_mode,
        forward_axis,
        face_travel,
        minco_via_half_width=0.0,
        minco_attitude_resample_spacing_m=None,
        minco_wrench_safety_margin=1.0,
        minco_freetime=False,
        minco_local_replan_period=DEFAULT_LOCAL_REPLAN_PERIOD_S,
        minco_planning_horizon_m=DEFAULT_PLANNING_HORIZON_M,
        minco_local_max_vel=None,
        minco_async_replan=False,
        minco_obstacle_avoidance=False,
        minco_local_piece_length_m=None,
        minco_obstacle_clearance_soft=0.2,
        minco_obstacle_clearance=None,
        minco_obstacle_lbfgs_delta=None,
        minco_scalar_limits=None,
        minco_report_wrench_use=True,
        min_snap_order=4,
        min_snap_optimize_segment_times=True,
        rrt_star_options=None,
        gcopter_options=None,
        gusto_options=None,
        scvx_options=None,
        dial_mpc_options=None,
        ipc_options=None,
        reference_route=None,
        attitude_mode=None,
        look_at_target_fn=None,
        mode_options=None,
        target_speed: Optional[float] = None,
        request=None,
    ):
        """Returns ``(tracker, traj)``: ``traj`` is the trajectory to preview (the
        tracked one, the global one for ``replan_minco``, ``None`` for ``replan_rrt_star``).
        ``forward_axis`` must already be resolved (never ``None``).
        Raises :class:`TrajectoryBuildError` if no trajectory can be built."""
        if request is not None:
            mode = request.planner.trajectory_tracking_mode
            ctx = self.make_context(
                p0=p0,
                q0=q0,
                p_target=p_target,
                via_waypoints=via_waypoints,
                forward_axis=forward_axis,
                face_travel=face_travel,
                reference_route=reference_route,
                attitude_mode=attitude_mode if attitude_mode is not None else request.motion.attitude_mode,
                look_at_target_fn=(
                    look_at_target_fn
                    if look_at_target_fn is not None
                    else request.motion.look_at_target_fn
                ),
                target_speed=(
                    target_speed if target_speed is not None else request.motion.target_speed
                ),
            )
            options = dict(mode_options) if mode_options is not None else request.to_tracker_options(mode)
            return self.build_from_context(mode, ctx, options)
        ctx = self.make_context(
            p0=p0,
            q0=q0,
            p_target=p_target,
            via_waypoints=via_waypoints,
            forward_axis=forward_axis,
            face_travel=face_travel,
            reference_route=reference_route,
            attitude_mode=attitude_mode,
            look_at_target_fn=look_at_target_fn,
            target_speed=target_speed,
        )
        mode = trajectory_tracking_mode
        if mode_options is not None:
            options = dict(mode_options)
        elif mode == "static_minco":
            options = {
                "via_half_width": minco_via_half_width,
                "attitude_resample_spacing_m": minco_attitude_resample_spacing_m,
                "wrench_safety_margin": minco_wrench_safety_margin,
            }
        elif mode == "replan_minco":
            options = {
                "via_half_width": minco_via_half_width,
                "attitude_resample_spacing_m": minco_attitude_resample_spacing_m,
                "wrench_safety_margin": minco_wrench_safety_margin,
                "freetime": minco_freetime,
                "local_replan_period": minco_local_replan_period,
                "planning_horizon_m": minco_planning_horizon_m,
                "local_max_vel": minco_local_max_vel,
                "async_replan": minco_async_replan,
                "obstacle_avoidance": minco_obstacle_avoidance,
                "local_piece_length_m": minco_local_piece_length_m,
                "obstacle_clearance_soft": minco_obstacle_clearance_soft,
                "obstacle_clearance": minco_obstacle_clearance,
                "obstacle_lbfgs_delta": minco_obstacle_lbfgs_delta,
                "scalar_limits": minco_scalar_limits,
                "report_wrench_use": minco_report_wrench_use,
            }
        elif mode == "static_min_snap":
            options = {
                "order": min_snap_order,
                "optimize_segment_times": min_snap_optimize_segment_times,
            }
        elif mode == "replan_rrt_star":
            options = dict(rrt_star_options or {})
        elif mode in ("replan_gcopter", "replan_space_gcopter"):
            options = dict(gcopter_options or {})
        elif mode == "replan_gusto":
            options = dict(gusto_options or {})
        elif mode == "replan_scvx":
            options = dict(scvx_options or {})
        elif mode == "direct_dial_mpc":
            options = dict(dial_mpc_options or {})
        elif mode == "direct_ipc":
            options = dict(ipc_options or {})
        else:
            options = {}
        return self.build_from_context(mode, ctx, options)

    def _set_obstacle_tracker(self, tracker) -> None:
        self._obstacle_tracker = tracker

    def _on_obstacle_grid(self, grid) -> None:
        tracker = self._obstacle_tracker
        if tracker is not None:
            tracker.set_obstacle_grid(grid)

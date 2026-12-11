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
import time
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import numpy as np

from sobits_intball2_gnc.guidance.executor.planning_context import PlanningContext
from sobits_intball2_gnc.guidance.planners.minco.replan_minco_tracker import (
    DEFAULT_LOCAL_REPLAN_PERIOD_S,
    DEFAULT_PLANNING_HORIZON_M,
)
from sobits_intball2_gnc.guidance.trajectory_tracking.static_trajectory_tracker import (
    StaticTrajectoryTracker,
)

BuilderFn = Callable[[PlanningContext, Dict[str, Any]], Tuple[Any, Any]]


class TrajectoryBuildError(RuntimeError):
    pass


def _obstacle_tracker_kwargs(ctx: PlanningContext, options: Mapping[str, Any]) -> Dict[str, Any]:
    if ctx.obstacle_map is None:
        if ctx.logger is not None:
            ctx.logger.warn(
                "[TrackerBuilder] minco_obstacle_avoidance needs an "
                "obstacle map -- planning without obstacles"
            )
        return {}
    kwargs: Dict[str, Any] = {
        "obstacle_grid": ctx.obstacle_map.grid,
        "local_piece_length_m": options.get("local_piece_length_m"),
        "obstacle_clearance_soft": options.get("obstacle_clearance_soft", 0.2),
        "obstacle_clearance": options.get("obstacle_clearance"),
        "obstacle_lbfgs_delta": options.get("obstacle_lbfgs_delta"),
    }
    if ctx.stop_profile_fn is not None:
        kwargs["stop_profile_fn"] = ctx.stop_profile_fn
        if ctx.obstacle_map.sensor_fresh_fn is not None:
            kwargs["sensor_fresh_fn"] = ctx.obstacle_map.sensor_fresh_fn
    elif ctx.logger is not None:
        ctx.logger.warn(
            "[TrackerBuilder] no allocator/mass/inertia -- obstacle "
            "avoidance replans without an emergency stop"
        )
    return kwargs


def _build_static_toppra(ctx: PlanningContext, _options: Dict[str, Any]) -> Tuple[Any, Any]:
    if ctx.reference_route is not None:
        raise TrajectoryBuildError("reference_route requires replan_minco")
    try:
        import toppra  # noqa: F401
        from sobits_intball2_gnc.guidance.planners.toppra import toppra_trajectory
    except ImportError as exc:
        raise TrajectoryBuildError(
            "trajectory_tracking_mode='static_toppra' requires optional "
            "dependency 'toppra' (%s); install it with "
            "install_scripts/toppra.sh" % exc
        ) from exc

    missing = [
        name
        for name, value in (
            ("wrench_envelope", ctx.wrench_envelope),
            ("mass", ctx.mass),
            ("inertia", ctx.inertia),
            ("max_angular_rate", ctx.max_angular_rate),
        )
        if value is None
    ]
    if missing:
        raise TrajectoryBuildError("TOPP-RA needs %s configured" % ", ".join(missing))
    waypoints = ctx.waypoints
    try:
        build_t0 = time.perf_counter()
        traj = toppra_trajectory.ToppraTrajectory(
            waypoints,
            ctx.q0,
            max_vel=ctx.target_speed,
            mass=ctx.mass,
            inertia=ctx.inertia,
            wrench_envelope=ctx.wrench_envelope,
            max_angular_rate=ctx.max_angular_rate,
            forward_axis=ctx.forward_axis,
            face_travel=ctx.face_travel,
        )
        build_wall_seconds = time.perf_counter() - build_t0
    except toppra_trajectory.TrajectoryInfeasibleError as exc:
        raise TrajectoryBuildError(
            "TOPP-RA time-parameterization infeasible (%s)" % exc
        ) from exc
    if ctx.logger is not None:
        ctx.logger.info(
            "[TrackerBuilder] TOPP-RA trajectory used (%d waypoints, "
            "duration=%.2fs, build_time=%.3fs)"
            % (len(waypoints), traj.global_total_duration, build_wall_seconds)
        )
    return StaticTrajectoryTracker(traj), traj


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

    The attitude is held at ``q0`` for the whole trajectory: ``face_travel``
    is not supported (selected via ``motion_profile: custom`` with
    ``trajectory_tracking_mode: static_min_snap``; ``align_at_arrival`` turns
    to the goal attitude). Limits are
    ``|v| <= target_speed`` and ``|a| <= max_accel`` only -- no wrench envelope.
    """
    if ctx.reference_route is not None:
        raise TrajectoryBuildError("reference_route requires replan_minco")
    if ctx.max_accel is None:
        raise TrajectoryBuildError("static_min_snap needs max_accel configured")
    from sobits_intball2_gnc.guidance.planners.min_snap import min_snap_trajectory

    order = int(options.get("order", 4))
    optimize_segment_times = bool(options.get("optimize_segment_times", True))
    try:
        traj = min_snap_trajectory.MinSnapTrajectory(
            ctx.waypoints,
            ctx.q0,
            max_vel=ctx.target_speed,
            max_accel=ctx.max_accel,
            order=order,
            optimize_segment_times=optimize_segment_times,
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


def _build_replan_local(mode: str, ctx: PlanningContext, options: Dict[str, Any],
                        load_planner: Callable[[], Any]) -> Tuple[Any, Any]:
    """Shared builder for trajectory-replanning local planners (``replan_gcopter``,
    ``replan_gusto``, ``replan_ct_scvx``). ``options``: ``local_max_vel``, ``replan_period``,
    ``goal_facing_hold_m``, ``path_facing_max_rate_deg``. Needs face_travel
    attitude, the shared A* ``reference_route`` and a depth obstacle map.
    ``load_planner`` imports and returns the planner class (an ImportError means
    its optional C++ bindings are missing)."""
    if ctx.attitude_mode != "face_travel":
        # Both planners evaluate the wrench envelope with the body +x along the velocity.
        raise TrajectoryBuildError(
            "%s supports attitude_reference_mode=face_travel only (got %r)"
            % (mode, ctx.attitude_mode))
    if ctx.via_waypoints:
        raise TrajectoryBuildError("%s does not take via_waypoints" % mode)
    if ctx.reference_route is None:
        raise TrajectoryBuildError("%s needs global_planner=astar" % mode)
    obstacle_map = ctx.obstacle_map
    if obstacle_map is None or not obstacle_map.uses_depth:
        raise TrajectoryBuildError("%s needs obstacle_source=depth" % mode)
    if ctx.wrench_envelope is None or ctx.mass is None or ctx.inertia is None:
        raise TrajectoryBuildError("%s needs wrench_envelope, mass and inertia" % mode)

    try:
        from sobits_intball2_gnc.guidance.planners.common import local_plan
        from sobits_intball2_gnc.guidance.trajectory_tracking import (
            replan_trajectory_tracker,
        )
        planner_cls = load_planner()
    except ImportError as exc:
        raise TrajectoryBuildError(
            "trajectory_tracking_mode=%r requires its optional C++ bindings (%s); "
            "rebuild sobits_intball2_gnc_cpp" % (mode, exc)
        ) from exc
    from sobits_intball2_gnc.guidance.search.reference_route import densify

    p0 = np.asarray(ctx.p0, dtype=float)
    goal = np.asarray(ctx.p_target, dtype=float)
    route = np.asarray(ctx.reference_route, dtype=float).reshape(-1, 3)
    route = np.asarray(densify(np.vstack((p0, route[1:-1], goal)), 0.25), dtype=float)
    try:
        planner = planner_cls(
            route,
            obstacle_map.grid,
            obstacle_map.depth_bounds,
            ctx.wrench_envelope,
            ctx.mass,
            ctx.inertia,
            v_max=float(options.get("local_max_vel", 0.15)),
            depth_inflation=obstacle_map.inflation,
        )
        tracker = replan_trajectory_tracker.ReplanTrajectoryTracker(
            p0,
            goal,
            pose_fn=ctx.pose_fn,
            tf_fresh_fn=ctx.tf_fresh_fn,
            q0=ctx.q0,
            planner=planner,
            obstacle_map=obstacle_map,
            forward_axis=ctx.forward_axis,
            replan_period=float(options.get("replan_period", 1.0)),
            goal_facing_hold_m=float(options.get("goal_facing_hold_m", 0.3)),
            path_facing_max_rate_deg=float(options.get("path_facing_max_rate_deg", 20.0)),
            async_replan=True,
        )
    except ValueError as exc:
        raise TrajectoryBuildError("%s: %s" % (mode, exc)) from exc
    except local_plan.LocalPlanError as exc:
        raise TrajectoryBuildError("%s initial plan failed (%s)" % (mode, exc)) from exc
    if ctx.register_obstacle_tracker is not None:
        ctx.register_obstacle_tracker(tracker)
    if ctx.logger is not None:
        ctx.logger.info(
            "[TrackerBuilder] %s initial plan took %.3fs (%d route points)"
            % (mode, tracker.last_replan_solve_seconds, len(route))
        )
    return tracker, None


def _load_gcopter_planner():
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
        GcopterLocalPlanner,
    )
    return GcopterLocalPlanner


def _load_gusto_planner():
    import sobits_intball2_gnc_cpp

    if not getattr(sobits_intball2_gnc_cpp, "HAS_OSQP", False):
        raise ImportError("built without OSQP (run install_scripts/osqp.sh)")
    from sobits_intball2_gnc.guidance.planners.scp_gusto.gusto_local_planner import (
        GustoLocalPlanner,
    )
    return GustoLocalPlanner


def _load_ct_scvx_planner():
    import sobits_intball2_gnc_cpp

    if not getattr(sobits_intball2_gnc_cpp, "HAS_OSQP", False):
        raise ImportError("built without OSQP (run install_scripts/osqp.sh)")
    from sobits_intball2_gnc.guidance.planners.ct_scvx.ct_scvx_local_planner import (
        CtScvxLocalPlanner,
    )
    return CtScvxLocalPlanner


def _build_replan_gcopter(ctx: PlanningContext, options: Dict[str, Any]) -> Tuple[Any, Any]:
    return _build_replan_local("replan_gcopter", ctx, options, _load_gcopter_planner)


def _build_replan_gusto(ctx: PlanningContext, options: Dict[str, Any]) -> Tuple[Any, Any]:
    return _build_replan_local("replan_gusto", ctx, options, _load_gusto_planner)


def _load_corridor_qp_planner():
    import sobits_intball2_gnc_cpp

    if not getattr(sobits_intball2_gnc_cpp, "HAS_CORRIDOR_QP", False):
        raise ImportError("built without OSQP (run install_scripts/osqp.sh)")
    from sobits_intball2_gnc.guidance.planners.corridor_qp.corridor_qp_local_planner import (
        CorridorQpLocalPlanner,
    )
    return CorridorQpLocalPlanner


def _load_astrobee_qp_planner():
    import sobits_intball2_gnc_cpp

    if not getattr(sobits_intball2_gnc_cpp, "HAS_ASTROBEE_QP", False):
        raise ImportError("built without OSQP (run install_scripts/osqp.sh)")
    from sobits_intball2_gnc.guidance.planners.astrobee_qp.astrobee_qp_local_planner import (
        AstrobeeQpLocalPlanner,
    )
    return AstrobeeQpLocalPlanner


def _build_replan_ct_scvx(ctx: PlanningContext, options: Dict[str, Any]) -> Tuple[Any, Any]:
    return _build_replan_local("replan_ct_scvx", ctx, options, _load_ct_scvx_planner)


def _build_replan_corridor_qp(ctx: PlanningContext, options: Dict[str, Any]) -> Tuple[Any, Any]:
    return _build_replan_local("replan_corridor_qp", ctx, options, _load_corridor_qp_planner)


def _build_replan_astrobee_qp(ctx: PlanningContext, options: Dict[str, Any]) -> Tuple[Any, Any]:
    return _build_replan_local("replan_astrobee_qp", ctx, options, _load_astrobee_qp_planner)


def _load_dynus_planner():
    import sobits_intball2_gnc_cpp

    if not getattr(sobits_intball2_gnc_cpp, "HAS_DYNUS", False):
        raise ImportError("built without OSQP (run install_scripts/osqp.sh)")
    from sobits_intball2_gnc.guidance.planners.dynus.dynus_local_planner import (
        DynusLocalPlanner,
    )
    return DynusLocalPlanner


def _build_replan_dynus(ctx: PlanningContext, options: Dict[str, Any]) -> Tuple[Any, Any]:
    """Builder for ``replan_dynus`` (supports ``face_travel`` and ``look_at``)."""
    mode = "replan_dynus"
    if ctx.attitude_mode not in ("face_travel", "look_at"):
        raise TrajectoryBuildError(
            "%s supports attitude_reference_mode in ('face_travel', 'look_at') (got %r)"
            % (mode, ctx.attitude_mode)
        )
    if ctx.via_waypoints:
        raise TrajectoryBuildError("%s does not take via_waypoints" % mode)
    if ctx.reference_route is None:
        raise TrajectoryBuildError("%s needs global_planner=astar" % mode)
    obstacle_map = ctx.obstacle_map
    if obstacle_map is None or not obstacle_map.uses_depth:
        raise TrajectoryBuildError("%s needs obstacle_source=depth" % mode)
    if ctx.wrench_envelope is None or ctx.mass is None or ctx.inertia is None:
        raise TrajectoryBuildError("%s needs wrench_envelope, mass and inertia" % mode)

    try:
        from sobits_intball2_gnc.guidance.planners.common import local_plan
        from sobits_intball2_gnc.guidance.trajectory_tracking import (
            replan_trajectory_tracker,
        )
        planner_cls = _load_dynus_planner()
    except ImportError as exc:
        raise TrajectoryBuildError(
            "trajectory_tracking_mode=%r requires its optional C++ bindings (%s); "
            "rebuild sobits_intball2_gnc_cpp" % (mode, exc)
        ) from exc
    from sobits_intball2_gnc.guidance.search.reference_route import densify

    p0 = np.asarray(ctx.p0, dtype=float)
    goal = np.asarray(ctx.p_target, dtype=float)
    route = np.asarray(ctx.reference_route, dtype=float).reshape(-1, 3)
    route = np.asarray(densify(np.vstack((p0, route[1:-1], goal)), 0.25), dtype=float)
    try:
        planner = planner_cls(
            route,
            obstacle_map.grid,
            obstacle_map.depth_bounds,
            ctx.wrench_envelope,
            ctx.mass,
            ctx.inertia,
            v_max=float(options.get("local_max_vel", 0.15)),
            depth_inflation=obstacle_map.inflation,
            attitude_mode=ctx.attitude_mode,
            look_at_target_fn=ctx.look_at_target_fn,
            forward_axis=ctx.forward_axis,
            initial_quat=ctx.q0,
        )
        tracker = replan_trajectory_tracker.ReplanTrajectoryTracker(
            p0,
            goal,
            pose_fn=ctx.pose_fn,
            tf_fresh_fn=ctx.tf_fresh_fn,
            q0=ctx.q0,
            planner=planner,
            obstacle_map=obstacle_map,
            forward_axis=ctx.forward_axis,
            replan_period=float(options.get("replan_period", 1.0)),
            goal_facing_hold_m=float(options.get("goal_facing_hold_m", 0.3)),
            path_facing_max_rate_deg=float(options.get("path_facing_max_rate_deg", 20.0)),
            async_replan=True,
        )
    except ValueError as exc:
        raise TrajectoryBuildError("%s: %s" % (mode, exc)) from exc
    except local_plan.LocalPlanError as exc:
        raise TrajectoryBuildError("%s initial plan failed (%s)" % (mode, exc)) from exc
    if ctx.register_obstacle_tracker is not None:
        ctx.register_obstacle_tracker(tracker)
    if ctx.logger is not None:
        ctx.logger.info(
            "[TrackerBuilder] %s initial plan took %.3fs (%d route points)"
            % (mode, tracker.last_replan_solve_seconds, len(route))
        )
    return tracker, None



def _build_direct_dial_mpc_mode(
    mode: str, ctx: PlanningContext, options: Dict[str, Any], preset: str
) -> Tuple[Any, Any]:
    """Shared builder for direct-force modes (``direct_dial_mpc``, ``direct_mppi``)."""
    if ctx.attitude_mode == "look_at":
        raise TrajectoryBuildError(
            "%s does not support attitude_reference_mode='look_at' yet; "
            "use 'face_travel' or 'fixed'" % mode
        )
    if ctx.via_waypoints:
        raise TrajectoryBuildError("%s does not take via_waypoints" % mode)
    if ctx.wrench_envelope is None or ctx.mass is None:
        raise TrajectoryBuildError("%s needs wrench_envelope and mass" % mode)

    try:
        from sobits_intball2_gnc.guidance.planners.common import local_plan
        from sobits_intball2_gnc.guidance.trajectory_tracking import (
            direct_force_tracker,
        )
        from sobits_intball2_gnc.guidance.planners.dial_mpc.dial_mpc_local_planner import (
            DialMpcConfig,
            DialMpcLocalPlanner,
        )
    except ImportError as exc:
        raise TrajectoryBuildError(
            "trajectory_tracking_mode=%r failed to import dial_mpc (%s)" % (mode, exc)
        ) from exc

    p0 = np.asarray(ctx.p0, dtype=float)
    goal = np.asarray(ctx.p_target, dtype=float)
    if ctx.reference_route is not None:
        from sobits_intball2_gnc.guidance.search.reference_route import densify

        route = np.asarray(ctx.reference_route, dtype=float).reshape(-1, 3)
        route = np.asarray(densify(np.vstack((p0, route[1:-1], goal)), 0.25), dtype=float)
    else:
        route = np.vstack((p0, goal))

    cfg_overrides: Dict[str, Any] = {
        "v_max": float(options.get("local_max_vel", 0.15)),
    }
    if "horizon" in options and options["horizon"] is not None:
        cfg_overrides["horizon"] = int(options["horizon"])
    if "n_sample" in options and options["n_sample"] is not None:
        cfg_overrides["n_sample"] = int(options["n_sample"])
    if "n_diffuse" in options and options["n_diffuse"] is not None:
        cfg_overrides["n_diffuse"] = int(options["n_diffuse"])
    if "n_diffuse_init" in options and options["n_diffuse_init"] is not None:
        cfg_overrides["n_diffuse_init"] = int(options["n_diffuse_init"])

    if preset == "mppi":
        cfg = DialMpcConfig.mppi_preset(**cfg_overrides)
    else:
        cfg = DialMpcConfig.dial_mpc_preset(**cfg_overrides)

    obstacle_map = ctx.obstacle_map
    static_esdf = obstacle_map.static_esdf if obstacle_map is not None else None
    try:
        planner = DialMpcLocalPlanner(
            route,
            goal,
            ctx.wrench_envelope,
            ctx.mass,
            config=cfg,
            static_esdf=static_esdf,
        )
        tracker = direct_force_tracker.DirectForceTracker(
            p0,
            goal,
            pose_fn=ctx.pose_fn,
            tf_fresh_fn=ctx.tf_fresh_fn,
            q0=ctx.q0,
            planner=planner,
            obstacle_map=obstacle_map,
            velocity_fn=ctx.velocity_fn,
            angular_velocity_fn=ctx.angular_velocity_fn,
            wrench_envelope=ctx.wrench_envelope,
            mass=ctx.mass,
            forward_axis=ctx.forward_axis,
            attitude_mode=ctx.attitude_mode,
            look_at_target_fn=ctx.look_at_target_fn,
            solve_period=float(options.get("control_dt", 0.10)),
            stale_timeout_s=float(options.get("stale_timeout", 0.30)),
            async_solve=bool(options.get("async_solve", True)),
            goal_facing_hold_m=float(options.get("goal_facing_hold_m", 0.30)),
            path_facing_max_rate_deg=float(options.get("path_facing_max_rate_deg", 18.0)),
        )
    except ValueError as exc:
        raise TrajectoryBuildError("%s: %s" % (mode, exc)) from exc
    except local_plan.LocalPlanError as exc:
        raise TrajectoryBuildError("%s initial plan failed (%s)" % (mode, exc)) from exc

    if ctx.register_obstacle_tracker is not None:
        ctx.register_obstacle_tracker(tracker)
    if ctx.logger is not None:
        ctx.logger.info(
            "[TrackerBuilder] %s initial solve took %.3fs (%d route points)"
            % (mode, tracker.last_replan_solve_seconds or 0.0, len(route))
        )
    return tracker, None


def _build_direct_dial_mpc(ctx: PlanningContext, options: Dict[str, Any]) -> Tuple[Any, Any]:
    return _build_direct_dial_mpc_mode("direct_dial_mpc", ctx, options, preset="dial_mpc")


def _build_direct_mppi(ctx: PlanningContext, options: Dict[str, Any]) -> Tuple[Any, Any]:
    return _build_direct_dial_mpc_mode("direct_mppi", ctx, options, preset="mppi")


def _build_direct_ipc(ctx: PlanningContext, options: Dict[str, Any]) -> Tuple[Any, Any]:
    """Builder for ``direct_ipc`` (10 Hz OSQP SFC + sparse linear MPC with direct force)."""
    mode = "direct_ipc"
    if ctx.attitude_mode == "look_at":
        raise TrajectoryBuildError(
            "trajectory_tracking_mode=%r does not support attitude_mode='look_at' yet; "
            "use 'face_travel' or 'fixed'" % mode
        )
    if ctx.via_waypoints:
        raise TrajectoryBuildError("%s does not take via_waypoints" % mode)
    if ctx.mass is None or ctx.mass <= 0.0:
        raise TrajectoryBuildError(
            "trajectory_tracking_mode=%r requires a positive vehicle mass" % mode
        )
    try:
        from sobits_intball2_gnc.guidance.planners.ipc_mpc.ipc_mpc_local_planner import (
            IpcMpcConfig,
            IpcMpcLocalPlanner,
            has_ipc_mpc,
        )
        from sobits_intball2_gnc.guidance.planners.common import local_plan
        from sobits_intball2_gnc.guidance.trajectory_tracking import (
            direct_force_tracker,
        )
    except ImportError as exc:
        raise TrajectoryBuildError(
            "trajectory_tracking_mode=%r failed to import ipc_mpc (%s)" % (mode, exc)
        ) from exc

    if not has_ipc_mpc():
        raise TrajectoryBuildError(
            "trajectory_tracking_mode=%r requires OSQP support in sobits_intball2_gnc_cpp "
            "(HAS_IPC_MPC=False)" % mode
        )

    p0 = np.asarray(ctx.p0, dtype=float)
    goal = np.asarray(ctx.p_target, dtype=float)
    if ctx.reference_route is not None and len(ctx.reference_route) >= 2:
        # No densify: the planner slices the route itself, and every extra vertex
        # becomes one more corridor segment to build per solve.
        route = np.asarray(ctx.reference_route, dtype=float).reshape(-1, 3)
        route = np.vstack((p0, route[1:-1], goal))
    else:
        route = np.vstack((p0, goal))

    cfg_overrides: Dict[str, Any] = {
        "v_max": float(options.get("local_max_vel", 0.15)),
    }
    if "horizon" in options and options["horizon"] is not None:
        cfg_overrides["horizon"] = int(options["horizon"])
    if "mpc_dt" in options and options["mpc_dt"] is not None:
        cfg_overrides["mpc_dt"] = float(options["mpc_dt"])

    cfg = IpcMpcConfig(**cfg_overrides)
    obstacle_map = ctx.obstacle_map
    grid = getattr(obstacle_map, "grid", None)
    bounds = getattr(obstacle_map, "depth_bounds", None)
    try:
        planner = IpcMpcLocalPlanner(
            route,
            goal,
            ctx.wrench_envelope,
            ctx.mass,
            config=cfg,
            grid=grid,
            bounds=bounds,
        )
        tracker = direct_force_tracker.DirectForceTracker(
            p0,
            goal,
            pose_fn=ctx.pose_fn,
            tf_fresh_fn=ctx.tf_fresh_fn,
            q0=ctx.q0,
            planner=planner,
            obstacle_map=ctx.obstacle_map,
            velocity_fn=ctx.velocity_fn,
            angular_velocity_fn=ctx.angular_velocity_fn,
            wrench_envelope=ctx.wrench_envelope,
            mass=ctx.mass,
            forward_axis=ctx.forward_axis,
            attitude_mode=ctx.attitude_mode,
            look_at_target_fn=ctx.look_at_target_fn,
            solve_period=float(options.get("control_dt", 0.10)),
            stale_timeout_s=float(options.get("stale_timeout", 0.30)),
            async_solve=bool(options.get("async_solve", True)),
            goal_facing_hold_m=float(options.get("goal_facing_hold_m", 0.30)),
            path_facing_max_rate_deg=float(options.get("path_facing_max_rate_deg", 18.0)),
        )
    except (ImportError, ValueError) as exc:
        raise TrajectoryBuildError("%s: %s" % (mode, exc)) from exc
    except local_plan.LocalPlanError as exc:
        raise TrajectoryBuildError("%s initial plan failed (%s)" % (mode, exc)) from exc

    if ctx.register_obstacle_tracker is not None:
        ctx.register_obstacle_tracker(tracker)
    if ctx.logger is not None:
        ctx.logger.info(
            "[TrackerBuilder] %s initial solve took %.3fs (%d route points)"
            % (mode, tracker.last_replan_solve_seconds or 0.0, len(route))
        )
    return tracker, None


DEFAULT_TRACKER_BUILDERS: Dict[str, BuilderFn] = {
    "static_toppra": _build_static_toppra,
    "static_minco": _build_static_minco,
    "static_min_snap": _build_static_min_snap,
    "replan_minco": _build_replan_minco,
    "replan_rrt_star": _build_replan_rrt_star,
    "replan_gcopter": _build_replan_gcopter,
    "replan_gusto": _build_replan_gusto,
    "replan_ct_scvx": _build_replan_ct_scvx,
    "replan_corridor_qp": _build_replan_corridor_qp,
    "replan_astrobee_qp": _build_replan_astrobee_qp,
    "replan_dynus": _build_replan_dynus,
    "direct_dial_mpc": _build_direct_dial_mpc,
    "direct_mppi": _build_direct_mppi,
    "direct_ipc": _build_direct_ipc,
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
    ):
        self._tf = tf_client
        self._tf_fresh_fn = tf_fresh_fn
        self._log = logger
        self._target_speed = target_speed
        self._max_accel = max_accel
        self._max_angular_rate = max_angular_rate
        self._wrench_envelope = wrench_envelope
        self._mass = mass
        self._inertia = inertia
        self._obstacle_map = obstacle_map
        self._stop_profile_fn = stop_profile_fn
        self._velocity_fn = velocity_fn
        self._angular_velocity_fn = angular_velocity_fn
        self._obstacle_tracker = None
        self._registry: Dict[str, BuilderFn] = dict(
            DEFAULT_TRACKER_BUILDERS if registry is None else registry
        )
        if obstacle_map is not None:
            obstacle_map.add_listener(self._on_obstacle_grid)

    @property
    def registered_modes(self):
        return frozenset(self._registry.keys())

    def register(self, mode: str, builder: BuilderFn) -> None:
        """Register or override a tracker builder for ``mode``."""
        self._registry[mode] = builder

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
            target_speed=self._target_speed,
            max_accel=self._max_accel,
            max_angular_rate=self._max_angular_rate,
            wrench_envelope=self._wrench_envelope,
            mass=self._mass,
            inertia=self._inertia,
            pose_fn=None if self._tf is None else self._tf.get_pose,
            tf_fresh_fn=self._tf_fresh_fn,
            velocity_fn=self._velocity_fn,
            angular_velocity_fn=self._angular_velocity_fn,
            stop_profile_fn=self._stop_profile_fn,
            logger=self._log,
            register_obstacle_tracker=self._set_obstacle_tracker,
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
        ct_scvx_options=None,
        corridor_qp_options=None,
        astrobee_qp_options=None,
        dynus_options=None,
        dial_mpc_options=None,
        mppi_options=None,
        ipc_options=None,
        reference_route=None,
        attitude_mode=None,
        look_at_target_fn=None,
        mode_options=None,
    ):
        """Returns ``(tracker, traj)``: ``traj`` is the trajectory to preview (the
        tracked one, the global one for ``replan_minco``, ``None`` for ``replan_rrt_star``).
        ``forward_axis`` must already be resolved (never ``None``).
        Raises :class:`TrajectoryBuildError` if no trajectory can be built."""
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
        elif mode == "replan_gcopter":
            options = dict(gcopter_options or {})
        elif mode == "replan_gusto":
            options = dict(gusto_options or {})
        elif mode == "replan_ct_scvx":
            options = dict(ct_scvx_options or {})
        elif mode == "replan_corridor_qp":
            options = dict(corridor_qp_options or {})
        elif mode == "replan_astrobee_qp":
            options = dict(astrobee_qp_options or {})
        elif mode == "replan_dynus":
            options = dict(dynus_options or {})
        elif mode == "direct_dial_mpc":
            options = dict(dial_mpc_options or {})
        elif mode == "direct_mppi":
            options = dict(mppi_options or {})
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

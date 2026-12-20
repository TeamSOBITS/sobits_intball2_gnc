#!/usr/bin/env python3
"""Direct-force MPC tracker builders (``direct_dial_mpc`` / ``direct_ipc``, ROS-agnostic).

Publishes :data:`DIRECT_MPC_BUILDERS`, merged into
:data:`~sobits_intball2_gnc.guidance.executor.tracker_builder.DEFAULT_TRACKER_BUILDERS`.
Planner implementations are imported lazily inside each builder.
"""
from typing import Any, Dict, Tuple

import numpy as np

from sobits_intball2_gnc.guidance.executor.planning_context import (
    BuilderFn,
    PlanningContext,
    TrajectoryBuildError,
    _config_accepts_field,
)
from sobits_intball2_gnc.guidance.guidance_params import validate_sfc_backend


def _build_direct_dial_mpc_mode(
    mode: str, ctx: PlanningContext, options: Dict[str, Any]
) -> Tuple[Any, Any]:
    """Builder for ``direct_dial_mpc``."""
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
            input_envelope_safety=cfg.input_envelope_safety,
            dist_envelope_cap=cfg.dist_envelope_cap,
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
    return _build_direct_dial_mpc_mode("direct_dial_mpc", ctx, options)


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
        from sobits_intball2_gnc.guidance.search.reference_route import densify

        route = np.asarray(ctx.reference_route, dtype=float).reshape(-1, 3)
        route = np.asarray(densify(np.vstack((p0, route[1:-1], goal)), 0.25), dtype=float)
    else:
        route = np.vstack((p0, goal))

    obstacle_map = ctx.obstacle_map
    grid = getattr(obstacle_map, "grid", None)
    bounds = getattr(obstacle_map, "depth_bounds", None)
    try:
        cfg_overrides: Dict[str, Any] = {
            "v_max": float(options.get("local_max_vel", 0.15)),
        }
        if "horizon" in options and options["horizon"] is not None:
            cfg_overrides["horizon"] = int(options["horizon"])
        if "mpc_dt" in options and options["mpc_dt"] is not None:
            cfg_overrides["mpc_dt"] = float(options["mpc_dt"])
        if "sfc_backend" in options and options["sfc_backend"] is not None:
            sfc_backend = validate_sfc_backend(
                "guidance.ipc_mpc_sfc_backend", options["sfc_backend"]
            )
            if _config_accepts_field(IpcMpcConfig, "sfc_backend"):
                cfg_overrides["sfc_backend"] = sfc_backend
        for opt_key, cfg_key, caster in (
            ("clearance_aware_astar", "clearance_aware_astar", bool),
            ("clearance_preserving_shortcut", "clearance_preserving_shortcut", bool),
            ("human_hard_floor_m", "human_hard_floor_m", float),
        ):
            if opt_key in options and options[opt_key] is not None:
                if _config_accepts_field(IpcMpcConfig, cfg_key):
                    cfg_overrides[cfg_key] = caster(options[opt_key])
        cfg = IpcMpcConfig(**cfg_overrides)
        planner_kwargs: Dict[str, Any] = {}
        static_esdf = options.get("static_esdf")
        if (
            static_esdf is None
            and (
                getattr(cfg, "clearance_aware_astar", False)
                or getattr(cfg, "clearance_preserving_shortcut", False)
            )
            and getattr(obstacle_map, "static_esdf", None) is not None
        ):
            static_esdf = obstacle_map.static_esdf
        if static_esdf is not None and _config_accepts_field(IpcMpcLocalPlanner, "static_esdf"):
            planner_kwargs["static_esdf"] = static_esdf
        planner = IpcMpcLocalPlanner(
            route,
            goal,
            ctx.wrench_envelope,
            ctx.mass,
            config=cfg,
            grid=grid,
            bounds=bounds,
            require_guide=True,
            **planner_kwargs,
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
            input_envelope_safety=cfg.input_envelope_safety,
            dist_envelope_cap=cfg.dist_envelope_cap,
            max_torque_deduction_ratio=cfg.max_torque_deduction_ratio,
            min_residual_ratio=cfg.min_residual_ratio,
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


DIRECT_MPC_BUILDERS: Dict[str, BuilderFn] = {
    "direct_dial_mpc": _build_direct_dial_mpc,
    "direct_ipc": _build_direct_ipc,
}

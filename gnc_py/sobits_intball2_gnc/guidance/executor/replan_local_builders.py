#!/usr/bin/env python3
"""Local trajectory-replanning tracker builders (GCOPTER / GuSTO / SCvx, ROS-agnostic).

Provides the shared :func:`_build_replan_local` factory, lazy planner loaders
(keeping optional C++ / OSQP bindings isolated), config builders, and the
:data:`REPLAN_LOCAL_BUILDERS` registry dict merged into
:data:`~sobits_intball2_gnc.guidance.executor.tracker_builder.DEFAULT_TRACKER_BUILDERS`.
"""
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from sobits_intball2_gnc.guidance.executor.planning_context import (
    BuilderFn,
    PlanningContext,
    TrajectoryBuildError,
    _config_accepts_field,
)
from sobits_intball2_gnc.guidance.guidance_params import validate_sfc_backend


def _build_replan_local(
    mode: str,
    ctx: PlanningContext,
    options: Dict[str, Any],
    load_planner: Callable[[], Any],
    build_config: Optional[Callable[[Dict[str, Any]], Any]] = None,
    max_consecutive_failures: Optional[int] = None,
    replan_failure_timeout_s: Optional[float] = None,
) -> Tuple[Any, Any]:
    """Shared builder for trajectory-replanning local planners (``replan_gcopter``,
    ``replan_gusto``, ``replan_scvx``). ``options``: ``local_max_vel``, ``replan_period``,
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
        planner_kwargs: Dict[str, Any] = {}
        cfg_obj = None
        if build_config is not None:
            cfg_options = dict(options)
            if (
                cfg_options.get("wall_inflation_m") is None
                and bool(getattr(obstacle_map, "separate_inflation", False))
            ):
                static_infl = getattr(obstacle_map, "static_inflation", None)
                if isinstance(static_infl, (int, float)) and not isinstance(static_infl, bool):
                    cfg_options["wall_inflation_m"] = float(static_infl)
            cfg_obj = build_config(cfg_options)
            if cfg_obj is not None:
                planner_kwargs["config"] = cfg_obj
        if (
            ctx.physical_wrench_envelope is not None
            and _config_accepts_field(planner_cls, "physical_wrench_envelope")
        ):
            planner_kwargs["physical_wrench_envelope"] = ctx.physical_wrench_envelope
        if (
            cfg_obj is not None
            and (
                getattr(cfg_obj, "clearance_aware_astar", False)
                or getattr(cfg_obj, "clearance_preserving_shortcut", False)
            )
            and _config_accepts_field(planner_cls, "static_esdf")
            and getattr(obstacle_map, "static_esdf", None) is not None
        ):
            planner_kwargs["static_esdf"] = obstacle_map.static_esdf
        planner = planner_cls(
            route,
            obstacle_map.grid,
            obstacle_map.depth_bounds,
            ctx.wrench_envelope,
            ctx.mass,
            ctx.inertia,
            v_max=float(options.get("local_max_vel", 0.15)),
            depth_inflation=getattr(obstacle_map, "depth_inflation", obstacle_map.inflation),
            **planner_kwargs,
        )
        allow_phase3 = mode in ("replan_gcopter", "replan_space_gcopter", "replan_gusto", "replan_scvx")
        from types import SimpleNamespace
        from sobits_intball2_gnc.guidance.guidance_params import resolve_unknown_gap_tolerance_cells

        gap_tol_opt = options.get("safety_unknown_gap_tolerance_cells", None)
        raw_gap_tol = -1 if gap_tol_opt is None else int(gap_tol_opt)
        src_name = getattr(obstacle_map, "depth_source", getattr(obstacle_map, "_depth_source", "gt"))
        profiles_fn = getattr(obstacle_map, "depth_source_profiles", None)
        profiles = (profiles_fn() or {}) if callable(profiles_fn) else {}
        extra_profiles = [SimpleNamespace(profile=p) for p in profiles.values()]
        try:
            gap_tol = resolve_unknown_gap_tolerance_cells(raw_gap_tol, src_name, extra_profiles)
        except ValueError:
            gap_tol = 0

        # Cap braking-cap raycast range to the active depth sensor max_range so the
        # braking cap neither over-trusts unobserved space beyond sensor reach nor
        # wastes raycast steps past the depth layer horizon (fallback: 2.5 m).
        braking_max_vis = options.get("braking_max_visible_range_m", None)
        if braking_max_vis is None:
            depth_params = getattr(obstacle_map, "_depth_params", None)
            if isinstance(depth_params, dict):
                raw_max = depth_params.get("depth_max_range_m") or depth_params.get("max_range")
                if raw_max is not None and float(raw_max) > 0.0:
                    braking_max_vis = float(raw_max)
        if braking_max_vis is None:
            braking_max_vis = 2.5

        gatekeeper = None
        if allow_phase3 and bool(options.get("safety_gatekeeper_enabled", False)):
            from sobits_intball2_gnc.guidance.safety import (
                SafetyGatekeeper,
                SafetyGatekeeperConfig,
                validate_clearance_contract,
            )
            robot_radius_m = float(options.get("safety_robot_radius_m", 0.10))
            shhf_raw = options.get("safety_human_hard_floor_m")
            gk_human_hard_floor = float(shhf_raw) if shhf_raw is not None else 0.09
            rho_raw = options.get("rho_stop")
            rho_stop = (
                0.88
                if (rho_raw is None or float(rho_raw) == 0.0)
                else float(rho_raw)
            )
            active_depth_source = str(
                getattr(obstacle_map, "depth_source", getattr(obstacle_map, "_depth_source", "gt"))
                or "gt"
            )
            gk_cfg = SafetyGatekeeperConfig(
                enabled=True,
                robot_radius_m=robot_radius_m,
                monitor_rate_hz=float(options.get("safety_monitor_rate_hz", 10.0)),
                lookahead_s=float(options.get("safety_lookahead_s", 2.0)),
                human_hard_floor_m=gk_human_hard_floor,
                safe_hold_resume_m=float(options.get("safety_safe_hold_resume_m", 0.145)),
                static_hard_floor_m=float(options.get("safety_static_hard_floor_m", 0.04)),
                static_resume_margin_m=float(options.get("safety_static_resume_margin_m", 0.02)),
                backup_stop_resume_s=float(options.get("safety_backup_stop_resume_s", 0.5)),
                stop_max_duration_s=float(options.get("safety_stop_max_duration_s", 12.0)),
                backup_require_known_free=bool(options.get("safety_backup_require_known_free", True)),
                unknown_gap_tolerance_cells=gap_tol,
                rho_stop=rho_stop,
                voxel_half_res_m=0.5 * float(getattr(obstacle_map.grid, "resolution", 0.0)),
                active_depth_source=active_depth_source,
                cluster_radius_m=float(options.get("safety_cluster_radius_m", 0.35)),
                cluster_reappear_window_s=float(options.get("safety_cluster_reappear_window_s", 10.0)),
                cluster_move_range_m=float(options.get("safety_cluster_move_range_m", 0.60)),
                retreat_min_dist_m=float(options.get("safety_retreat_min_dist_m", 0.05)),
                retreat_max_dist_m=float(options.get("safety_retreat_max_dist_m", 0.15)),
                retreat_max_speed_mps=float(options.get("safety_retreat_max_speed_mps", 0.05)),
                max_retreat_attempts=int(options.get("safety_max_retreat_attempts", 2)),
                safe_hold_max_duration_s=float(options.get("safety_safe_hold_max_duration_s", 10.0)),
                max_safe_hold_entries=int(options.get("safety_max_safe_hold_entries", 3)),
                progress_check_enabled=bool(options.get("safety_progress_check_enabled", True)),
                progress_window_s=float(options.get("safety_progress_window_s", 18.0)),
                progress_min_net_dist_m=float(options.get("safety_progress_min_net_dist_m", 0.08)),
                progress_min_angle_deg=float(options.get("safety_progress_min_angle_deg", 15.0)),
                progress_hard_window_s=float(
                    0.0
                    if options.get("safety_progress_hard_window_s") is None
                    else options["safety_progress_hard_window_s"]
                ),
                depth_delay_margin_gt_m=float(options.get("safety_depth_delay_margin_gt_m", 0.13)),
                depth_delay_margin_stereo_m=float(options.get("safety_depth_delay_margin_stereo_m", 0.31)),
                depth_delay_margin_da3_m=float(options.get("safety_depth_delay_margin_da3_m", 0.22)),
            )
            static_infl = getattr(obstacle_map, "static_inflation", None)
            depth_infl = getattr(obstacle_map, "depth_inflation", None)
            validate_clearance_contract(
                gk_cfg,
                static_inflation_m=(float(static_infl) if static_infl is not None else None),
                depth_inflation_m=(float(depth_infl) if depth_infl is not None else None),
            )
            gatekeeper = SafetyGatekeeper(
                gk_cfg,
                mass=float(ctx.mass),
                wrench_envelope=ctx.wrench_envelope,
                physical_wrench_envelope=ctx.physical_wrench_envelope,
            )
            gatekeeper.set_progress_route(route)
        tracker = replan_trajectory_tracker.ReplanTrajectoryTracker(
            p0,
            goal,
            pose_fn=ctx.pose_fn,
            tf_fresh_fn=ctx.tf_fresh_fn,
            velocity_fn=ctx.velocity_fn,
            q0=ctx.q0,
            planner=planner,
            obstacle_map=obstacle_map,
            forward_axis=ctx.forward_axis,
            replan_period=float(options.get("replan_period", 1.0)),
            goal_facing_hold_m=float(options.get("goal_facing_hold_m", 0.3)),
            path_facing_max_rate_deg=float(options.get("path_facing_max_rate_deg", 20.0)),
            async_replan=True,
            replan_scheduler_factory=ctx.replan_scheduler_factory,
            max_consecutive_failures=max_consecutive_failures,
            replan_failure_timeout_s=replan_failure_timeout_s,
            safety_gatekeeper=gatekeeper,
            smooth_low_speed_heading=(
                bool(options.get("smooth_low_speed_heading", False)) if allow_phase3 else False
            ),
            fov_alignment_enabled=(
                bool(options.get("fov_alignment_enabled", False)) if allow_phase3 else False
            ),
            fov_alignment_max_angle_deg=float(options.get("fov_alignment_max_angle_deg", 35.0)),
            fov_alignment_min_speed_mps=float(options.get("fov_alignment_min_speed_mps", 0.02)),
            fov_alignment_retreat_max_speed_mps=float(
                options.get("fov_alignment_retreat_max_speed_mps", 0.05)
            ),
            braking_cap_enabled=(
                bool(options.get("braking_cap_enabled", False)) if allow_phase3 else False
            ),
            braking_tau_gk_s=float(options.get("braking_tau_gk_s", 0.50)),
            braking_c_poly=float(options.get("braking_c_poly", 1.875)),
            braking_margin_m=float(options.get("braking_margin_m", 0.120)),
            braking_rho_stop=float(options.get("braking_rho_stop", 0.88)),
            braking_max_visible_range_m=float(braking_max_vis),
            unknown_gap_tolerance_cells=gap_tol,
            static_escape_enabled=(
                bool(options.get("static_escape_enabled", False)) if allow_phase3 else False
            ),
            static_escape_speed_mps=float(options.get("static_escape_speed_mps", 0.04)),
            static_escape_max_dist_m=float(options.get("static_escape_max_dist_m", 0.25)),
            static_escape_look_timeout_s=float(options.get("static_escape_look_timeout_s", 6.0)),
            static_escape_push_timeout_s=float(options.get("static_escape_push_timeout_s", 9.25)),
            static_escape_max_attempts=int(options.get("static_escape_max_attempts", 2)),
            static_escape_align_tol_deg=float(options.get("static_escape_align_tol_deg", 15.0)),
            static_hard_floor_m=float(options.get("safety_static_hard_floor_m", 0.04)),
            static_resume_margin_m=float(options.get("safety_static_resume_margin_m", 0.02)),
            robot_radius_m=float(options.get("safety_robot_radius_m", 0.10)),
            plan_hard_static_m=(
                max(
                    0.0,
                    float(getattr(obstacle_map, "static_inflation", 0.18))
                    - float(options.get("safety_robot_radius_m", 0.10)),
                )
                if getattr(obstacle_map, "static_inflation", None) is not None
                else 0.08
            ),
            tf_staleness_timeout=ctx.tf_staleness_timeout,
            replan_forward_dt=options.get("replan_forward_dt"),
            replan_solve_overrun_s=options.get("replan_solve_overrun_s"),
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


def _load_scvx_planner():
    import sobits_intball2_gnc_cpp

    if not getattr(sobits_intball2_gnc_cpp, "HAS_OSQP", False):
        raise ImportError("built without OSQP (run install_scripts/osqp.sh)")
    from sobits_intball2_gnc.guidance.planners.scvx.scvx_local_planner import (
        ScvxLocalPlanner,
    )
    return ScvxLocalPlanner


def _build_gcopter_config(options: Dict[str, Any]) -> Any:
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
        GcopterConfig,
    )

    cfg_kwargs: Dict[str, Any] = {}
    sfc_backend = options.get("sfc_backend")
    if sfc_backend is not None:
        sfc_backend = validate_sfc_backend("guidance.gcopter_sfc_backend", sfc_backend)
        if _config_accepts_field(GcopterConfig, "sfc_backend"):
            cfg_kwargs["sfc_backend"] = sfc_backend
    for opt_key, cfg_key, caster in (
        ("use_physical_stop_envelope", "use_physical_stop_envelope", bool),
        ("rho_stop", "rho_stop", float),
        ("strict_hold_clearance", "strict_hold_clearance", bool),
        ("sfc_fallback_to_box", "sfc_fallback_to_box", bool),
        ("human_hard_floor_m", "human_hard_floor_m", float),
        ("clearance_aware_astar", "clearance_aware_astar", bool),
        ("clearance_preserving_shortcut", "clearance_preserving_shortcut", bool),
        ("truncate_fix_stub", "truncate_fix_stub", bool),
        ("low_speed_stretch_guard", "low_speed_stretch_guard", bool),
        ("overextension_guard", "overextension_guard", bool),
        ("guide_hysteresis_enabled", "guide_hysteresis_enabled", bool),
        ("wall_inflation_m", "wall_inflation_m", float),
    ):
        if opt_key in options and options[opt_key] is not None:
            if _config_accepts_field(GcopterConfig, cfg_key):
                cfg_kwargs[cfg_key] = caster(options[opt_key])
    if not cfg_kwargs:
        return None
    return GcopterConfig(**cfg_kwargs)


def _build_replan_gcopter(ctx: PlanningContext, options: Dict[str, Any]) -> Tuple[Any, Any]:
    return _build_replan_local(
        "replan_gcopter",
        ctx,
        options,
        _load_gcopter_planner,
        build_config=_build_gcopter_config,
        max_consecutive_failures=5,
        replan_failure_timeout_s=10.0,
    )


def _build_replan_space_gcopter(ctx: PlanningContext, options: Dict[str, Any]) -> Tuple[Any, Any]:
    """v2.0 ``replan_space_gcopter`` preset backed by ``GcopterLocalPlanner`` with Phase 1B+2B options enabled by default."""
    opts = dict(options)
    if opts.get("use_physical_stop_envelope") is None:
        opts["use_physical_stop_envelope"] = True
    if opts.get("rho_stop") is None:
        opts["rho_stop"] = 0.88
    if opts.get("strict_hold_clearance") is None:
        opts["strict_hold_clearance"] = True
    if opts.get("sfc_backend") is None:
        opts["sfc_backend"] = "box"
    if opts.get("sfc_fallback_to_box") is None:
        opts["sfc_fallback_to_box"] = True
    if opts.get("human_hard_floor_m") is None or float(opts["human_hard_floor_m"]) <= 0.0:
        opts["human_hard_floor_m"] = 0.25
    if opts.get("clearance_aware_astar") is None:
        opts["clearance_aware_astar"] = True
    if opts.get("clearance_preserving_shortcut") is None:
        opts["clearance_preserving_shortcut"] = True
    if opts.get("truncate_fix_stub") is None:
        opts["truncate_fix_stub"] = True
    if opts.get("low_speed_stretch_guard") is None:
        opts["low_speed_stretch_guard"] = True
    if opts.get("overextension_guard") is None:
        opts["overextension_guard"] = True
    if opts.get("guide_hysteresis_enabled") is None:
        opts["guide_hysteresis_enabled"] = True
    if opts.get("smooth_low_speed_heading") is None:
        opts["smooth_low_speed_heading"] = True
    if opts.get("fov_alignment_enabled") is None:
        opts["fov_alignment_enabled"] = True
    if opts.get("braking_cap_enabled") is None:
        opts["braking_cap_enabled"] = True
    if opts.get("static_escape_enabled") is None:
        opts["static_escape_enabled"] = True
    if opts.get("safety_gatekeeper_enabled") is None:
        opts["safety_gatekeeper_enabled"] = True
    if opts.get("safety_progress_hard_window_s") is None:
        opts["safety_progress_hard_window_s"] = 60.0
    return _build_replan_local(
        "replan_space_gcopter",
        ctx,
        opts,
        _load_gcopter_planner,
        build_config=_build_gcopter_config,
        max_consecutive_failures=5,
        replan_failure_timeout_s=10.0,
    )


def _build_gusto_config(options: Dict[str, Any]) -> Any:
    from sobits_intball2_gnc.guidance.planners.scp_gusto.gusto_local_planner import (
        GustoConfig,
    )

    cfg_kwargs: Dict[str, Any] = {}
    for opt_key, cfg_key, caster in (
        ("clearance_aware_astar", "clearance_aware_astar", bool),
        ("clearance_preserving_shortcut", "clearance_preserving_shortcut", bool),
        ("wall_inflation_m", "wall_inflation_m", float),
    ):
        if opt_key in options and options[opt_key] is not None:
            if _config_accepts_field(GustoConfig, cfg_key):
                cfg_kwargs[cfg_key] = caster(options[opt_key])
    if not cfg_kwargs:
        return None
    return GustoConfig(**cfg_kwargs)


def _build_scvx_config(options: Dict[str, Any]) -> Any:
    from sobits_intball2_gnc.guidance.planners.scvx.scvx_local_planner import (
        ScvxConfig,
    )

    cfg_kwargs: Dict[str, Any] = {}
    for opt_key, cfg_key, caster in (
        ("clearance_aware_astar", "clearance_aware_astar", bool),
        ("clearance_preserving_shortcut", "clearance_preserving_shortcut", bool),
        ("wall_inflation_m", "wall_inflation_m", float),
    ):
        if opt_key in options and options[opt_key] is not None:
            if _config_accepts_field(ScvxConfig, cfg_key):
                cfg_kwargs[cfg_key] = caster(options[opt_key])
    if not cfg_kwargs:
        return None
    return ScvxConfig(**cfg_kwargs)


def _build_replan_gusto(ctx: PlanningContext, options: Dict[str, Any]) -> Tuple[Any, Any]:
    return _build_replan_local(
        "replan_gusto",
        ctx,
        options,
        _load_gusto_planner,
        build_config=_build_gusto_config,
    )


def _build_replan_scvx(ctx: PlanningContext, options: Dict[str, Any]) -> Tuple[Any, Any]:
    return _build_replan_local(
        "replan_scvx",
        ctx,
        options,
        _load_scvx_planner,
        build_config=_build_scvx_config,
    )


REPLAN_LOCAL_BUILDERS: Dict[str, BuilderFn] = {
    "replan_gcopter": _build_replan_gcopter,
    "replan_space_gcopter": _build_replan_space_gcopter,
    "replan_gusto": _build_replan_gusto,
    "replan_scvx": _build_replan_scvx,
}

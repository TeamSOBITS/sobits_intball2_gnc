#!/usr/bin/env python3
"""Dynamic parameter validation and RViz method-label publishing for GuidanceNode.

Must never import ``sobits_intball2_gnc.guidance.guidance`` (acyclic DAG).
"""
import numpy as np

from sobits_intball2_gnc.guidance.executor.tracker_builder import (
    TRAJECTORY_TRACKING_MODES,
)
from sobits_intball2_gnc.guidance.guidance_params import (
    ATTITUDE_REFERENCE_MODES,
    CAMERA_NAMES,
    MOTION_PROFILES,
    MOTION_PROFILE_FIELDS,
    SFC_BACKEND_PARAM_KEYS,
    SFC_BACKEND_PARAMS,
    goal_motion_profile,
    validate_look_at_target_position,
    validate_sfc_backend,
)
from sobits_intball2_gnc.guidance.planners.min_snap.min_snap_trajectory import MIN_SNAP_ORDERS

CONTROL_MODE_STALE_S = 2.0


def publish_method_label(node) -> None:
    """Show the effective method and speeds on the RViz overlay.

    The method applies from the next goal; the speed is the filtered TF estimate.
    """
    with node._method_label_monitor.track():
        try:
            with node._param_lock:
                overrides = node._motion_profile_overrides
            profile, attitude, kwargs = goal_motion_profile(node, overrides)
            mode = str(kwargs["trajectory_tracking_mode"])
        except ValueError:
            mode = str(node.get_parameter("guidance.trajectory_tracking_mode").value)
            profile = str(node.get_parameter("guidance.motion_profile").value)
            attitude = str(node.get_parameter("guidance.attitude_reference_mode").value)
            kwargs = {}
        key = (
            "gcopter"
            if mode == "replan_space_gcopter"
            else (mode.split("_", 1)[1] if mode.startswith(("replan_", "direct_")) else None)
        )
        cap_kw = "%s_local_max_vel" % key if key else None
        if cap_kw and cap_kw in kwargs and kwargs[cap_kw] is not None:
            cap = float(kwargs[cap_kw])
        else:
            cap_name = "guidance.%s" % cap_kw if cap_kw else "guidance.target_speed"
            if not node.has_parameter(cap_name):
                cap_name = "guidance.target_speed"
            cap = float(node.get_parameter(cap_name).value)
        est = node._vel_estimator.get()
        speed = float(np.linalg.norm(est.vel)) if est is not None else float("nan")
        lag = node._executor_logic.last_replan_lag_s
        lag_text = "-" if lag is None else "%.3f s" % float(lag)
        age = node.get_clock().now().nanoseconds * 1e-9 - node._control_mode_rx
        control = (
            node._control_mode_text
            if node._control_mode_text is not None and 0.0 <= age < CONTROL_MODE_STALE_S
            else "?"
        )
        raw_obstacle_source = (
            node.get_parameter("guidance.obstacle_source").value
            if node.has_parameter("guidance.obstacle_source")
            else None
        )
        obstacle_source = (
            str(raw_obstacle_source).strip() if raw_obstacle_source is not None else ""
        )
        if obstacle_source != "depth":
            depth_text = obstacle_source or "-"
        else:
            obs_map = getattr(node, "_obstacle_map", None)
            profiles = None
            profiles_fn = getattr(obs_map, "depth_source_profiles", None)
            if callable(profiles_fn):
                try:
                    profiles = profiles_fn()
                except Exception:
                    profiles = None
            ordered_profiles = []
            if isinstance(profiles, dict) and profiles:
                if profiles.get("primary"):
                    ordered_profiles.append(str(profiles["primary"]).strip())
                for sid, prof in profiles.items():
                    if sid != "primary" and prof:
                        ordered_profiles.append(str(prof).strip())
                ordered_profiles = [p for p in ordered_profiles if p]
            if ordered_profiles:
                src_text = "+".join(ordered_profiles)
            else:
                raw_src = getattr(obs_map, "depth_source", None)
                if not raw_src and node.has_parameter("guidance.depth.source"):
                    raw_src = node.get_parameter("guidance.depth.source").value
                src_text = str(raw_src).strip() if raw_src else "-"
                if not src_text:
                    src_text = "-"
            max_range = None
            if node.has_parameter("guidance.depth.max_range"):
                try:
                    val = float(node.get_parameter("guidance.depth.max_range").value)
                    if np.isfinite(val) and val > 0.0:
                        max_range = val
                except (TypeError, ValueError):
                    max_range = None
            depth_text = (
                "%s %.1fm" % (src_text, max_range)
                if src_text != "-" and max_range is not None
                else src_text
            )
        facing_raw = kwargs.get("look_at_camera")
        if not facing_raw and node.has_parameter("guidance.look_at_camera"):
            facing_raw = node.get_parameter("guidance.look_at_camera").value
        facing_text = str(facing_raw).strip() if facing_raw else "-"
        if not facing_text:
            facing_text = "-"
        rows = (
            (("control", control), (mode, "(%s)" % profile)),
            (("attitude", attitude), ("replan lag", lag_text)),
            (
                ("est speed", "%.1f cm/s" % (speed * 100.0)),
                ("speed cap", "%.1f cm/s" % (cap * 100.0)),
            ),
            (("depth", depth_text), ("facing", facing_text)),
        )
        node._method_label_pub.publish(rows)


def on_set_parameters(node, params):
    """Route the align-loop's Category-A parameters to GuidanceExecutor.

    ``execute()`` runs inside the action server's execute_callback under
    a ``ReentrantCallbackGroup`` on ``main()``'s ``MultiThreadedExecutor``,
    so this callback can run concurrently with an in-progress align-wait
    on a different thread. Each affected attribute is a single float,
    reassigned atomically under the GIL, so no lock is needed here.
    """
    from rcl_interfaces.msg import SetParametersResult

    pending_sfc_backends = {}
    for p in params:
        if p.name == "guidance.align_tolerance_deg":
            node._executor_logic.set_gains(align_tolerance_deg=float(p.value))
        elif p.name == "guidance.align_timeout":
            node._executor_logic.set_gains(align_timeout=float(p.value))
        elif p.name == "guidance.align_settle_time":
            node._executor_logic.set_gains(align_settle_time=float(p.value))
        elif p.name == "guidance.align_pos_tolerance_m":
            node._executor_logic.set_gains(align_pos_tolerance_m=float(p.value))
        elif p.name == "guidance.align_pos_settle_time":
            node._executor_logic.set_gains(align_pos_settle_time=float(p.value))
        elif p.name == "guidance.align_pos_timeout":
            node._executor_logic.set_gains(align_pos_timeout=float(p.value))
        elif p.name == "guidance.tf_staleness_timeout":
            node._executor_logic.set_gains(tf_staleness_timeout=float(p.value))
            node._vel_estimator.set_gains(max_dt=float(p.value))
        elif p.name == "guidance.velocity_estimate_alpha":
            node._vel_estimator.set_gains(alpha=float(p.value))
        elif p.name == "guidance.events_jsonl_path":
            node._executor_logic.set_event_logger(str(p.value or ""))
        elif p.name == "guidance.target_speed":
            try:
                val = float(p.value)
            except (TypeError, ValueError):
                val = float("nan")
            if not np.isfinite(val) or val <= 0.0:
                return SetParametersResult(
                    successful=False,
                    reason="guidance.target_speed must be > 0.0 (got %r)" % (p.value,),
                )
        elif p.name == "guidance.motion_profile":
            if str(p.value) not in MOTION_PROFILES:
                return SetParametersResult(
                    successful=False,
                    reason="guidance.motion_profile must be one of %s"
                    % sorted(MOTION_PROFILES),
                )
        elif p.name == "guidance.attitude_reference_mode":
            if str(p.value) not in ATTITUDE_REFERENCE_MODES:
                return SetParametersResult(
                    successful=False,
                    reason="guidance.attitude_reference_mode must be one "
                    "of %s" % sorted(ATTITUDE_REFERENCE_MODES),
                )
        elif p.name in ("guidance.look_at_camera",
                         "guidance.align_at_arrival_camera"):
            if str(p.value) not in CAMERA_NAMES:
                return SetParametersResult(
                    successful=False,
                    reason="%s must be one of %s"
                    % (p.name, sorted(CAMERA_NAMES)),
                )
        elif p.name == "guidance.look_at_target_position":
            try:
                validate_look_at_target_position(p.value)
            except ValueError as exc:
                return SetParametersResult(
                    successful=False,
                    reason=str(exc),
                )
        elif p.name == "guidance.trajectory_tracking_mode":
            if str(p.value) not in TRAJECTORY_TRACKING_MODES:
                return SetParametersResult(
                    successful=False,
                    reason="guidance.trajectory_tracking_mode must be "
                    "one of %s" % sorted(TRAJECTORY_TRACKING_MODES),
                )
        elif p.name == "guidance.gcopter_rho_stop":
            try:
                val = float(p.value)
            except (TypeError, ValueError):
                val = float("nan")
            if not np.isfinite(val) or not (0.0 < val <= 1.0):
                return SetParametersResult(
                    successful=False,
                    reason="guidance.gcopter_rho_stop must be in (0, 1] (got %r)" % (p.value,),
                )
        elif p.name in ("guidance.safety_monitor_rate_hz", "guidance.safety_lookahead_s"):
            try:
                val = float(p.value)
            except (TypeError, ValueError):
                val = float("nan")
            if not np.isfinite(val) or val <= 0.0:
                return SetParametersResult(
                    successful=False,
                    reason="%s must be > 0 (got %r)" % (p.name, p.value),
                )
        elif p.name == "guidance.min_snap_order":
            if p.value not in MIN_SNAP_ORDERS:
                return SetParametersResult(
                    successful=False,
                    reason="guidance.min_snap_order must be one of %s"
                    % sorted(MIN_SNAP_ORDERS),
                )
        elif p.name in SFC_BACKEND_PARAMS:
            try:
                pending_sfc_backends[SFC_BACKEND_PARAM_KEYS[p.name]] = (
                    validate_sfc_backend(p.name, p.value)
                )
            except ValueError as exc:
                return SetParametersResult(
                    successful=False,
                    reason=str(exc),
                )
        # Any other declared parameter is Category B/C (latched or
        # static) -- accepted but intentionally not applied at runtime.
    has_profile_change = any(p.name == "guidance.motion_profile" for p in params)
    new_fields = []
    for p in params:
        if p.name.startswith("guidance."):
            field = p.name.removeprefix("guidance.")
            if field in MOTION_PROFILE_FIELDS and field != "motion_profile":
                new_fields.append(field)
    if pending_sfc_backends or has_profile_change or new_fields:
        with node._param_lock:
            if pending_sfc_backends:
                if not hasattr(node, "_sfc_backends"):
                    node._sfc_backends = {}
                node._sfc_backends.update(pending_sfc_backends)
            if has_profile_change or new_fields:
                overrides = frozenset() if has_profile_change else node._motion_profile_overrides
                node._motion_profile_overrides = overrides | frozenset(new_fields)
    return SetParametersResult(successful=True)

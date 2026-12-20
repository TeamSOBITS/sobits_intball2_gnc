#!/usr/bin/env python3
"""Depth frame integration, timing aggregation, freshness checks, and map loading.

ROS-side depth pipeline helpers called by :class:`~sobits_intball2_gnc.guidance.guidance.GuidanceNode`.
Every depth frame function takes ``source_id: str`` explicitly to support
primary + auxiliary/stereo/estimated depth sources without reverse imports.
"""
import os

from ament_index_python.packages import get_package_share_directory

from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleMap
from sobits_intball2_gnc.guidance.utils.timer_monitor import (
    CALLBACK_WARN_THRESHOLD_S,
    TimerJitterMonitor,
)

DEPTH_LOCK_WAIT_WARN_S = 0.2
DEPTH_TIMING_LOG_PERIOD_S = 10.0


def on_depth(
    node,
    depth,
    fx,
    fy,
    cx,
    cy,
    rotation,
    origin,
    stamp,
    *,
    source_id: str = "primary",
    allow_free_clear: bool = True,
    min_range=None,
    max_range=None,
    skip_pixel=None,
) -> None:
    monitors = getattr(node, "_depth_cb_monitors", None)
    if monitors is not None:
        monitor = monitors.get(source_id)
        if monitor is None:
            monitor = TimerJitterMonitor(
                f"depth_callback[{source_id}]",
                nominal_period_s=None,
                warn_threshold_s=CALLBACK_WARN_THRESHOLD_S,
                period_clock_fn=getattr(node, "_sim_clock_fn", None),
                logger=node.get_logger(),
            )
            monitors[source_id] = monitor
    else:
        monitor = node._depth_cb_monitor
    with monitor.track():
        pose = node._tf.get_pose()
        body_position = pose[0] if pose is not None else None
        if (
            source_id == "primary"
            and allow_free_clear
            and min_range is None
            and max_range is None
            and skip_pixel is None
        ):
            points, cells_updated, _flipped = node._obstacle_map.integrate_depth(
                depth, fx, fy, cx, cy, rotation, origin, stamp,
                body_position=body_position)
        else:
            points, cells_updated, _flipped = node._obstacle_map.integrate_depth(
                depth, fx, fy, cx, cy, rotation, origin, stamp,
                source_id=source_id,
                allow_free_clear=allow_free_clear,
                min_range=min_range,
                max_range=max_range,
                skip_pixel=skip_pixel,
                body_position=body_position,
            )
        stats_fn = getattr(node._obstacle_map, "last_integration_stats", None)
        if callable(stats_fn):
            s = stats_fn(source_id)
            lock_wait = float(s.get("lock_wait_s", 0.0))
            integrate = float(s.get("integrate_s", 0.0))
            prep = float(s.get("prep_s", 0.0))
        else:
            lock_wait, integrate = node._obstacle_map.grid.last_integration_timing()
            prep = (
                node._obstacle_map.grid.last_integration_prep_s()
                if hasattr(node._obstacle_map.grid, "last_integration_prep_s")
                else 0.0
            )
        with node._depth_timing_lock:
            if isinstance(node._depth_timing_max, dict):
                prev_wait, prev_int, prev_prep = node._depth_timing_max.get(
                    source_id, (0.0, 0.0, 0.0)
                )
                node._depth_timing_max[source_id] = (
                    max(prev_wait, lock_wait),
                    max(prev_int, integrate),
                    max(prev_prep, prep),
                )
            else:
                node._depth_timing_max = (
                    max(node._depth_timing_max[0], lock_wait),
                    max(node._depth_timing_max[1], integrate),
                )
            node._depth_frames += 1
            depth_frames = node._depth_frames
        if lock_wait > DEPTH_LOCK_WAIT_WARN_S:
            node.get_logger().warn(
                "[GuidanceNode] depth frame stamp=%.3f waited %.3fs for the grid lock"
                % (stamp, lock_wait))
        if depth_frames == 1:
            node.get_logger().info(
                "[GuidanceNode] first depth frame integrated (%dx%d, %d points, %d cells updated)"
                % (depth.shape[1], depth.shape[0], points, cells_updated))


def log_depth_timing(node) -> None:
    with node._depth_timing_lock:
        timing_max = node._depth_timing_max
        if isinstance(timing_max, dict):
            node._depth_timing_max = {}
        else:
            node._depth_timing_max = (0.0, 0.0)
    if isinstance(timing_max, dict):
        if timing_max:
            overall_wait = max(v[0] for v in timing_max.values())
            overall_int = max(v[1] for v in timing_max.values())
        else:
            overall_wait, overall_int = 0.0, 0.0
        per_src_str = (
            ", ".join(
                "%s=(wait=%.3fs,int=%.3fs,prep=%.3fs)" % (sid, v[0], v[1], v[2])
                for sid, v in timing_max.items()
            )
            if timing_max
            else "none"
        )
    else:
        overall_wait, overall_int = timing_max
        per_src_str = "primary=(wait=%.3fs,int=%.3fs,prep=0.000s)" % (
            overall_wait,
            overall_int,
        )

    msg = (
        "[GuidanceNode] last %.0fs: grid lock wait max %.3fs, integrate max %.3fs"
        % (DEPTH_TIMING_LOG_PERIOD_S, overall_wait, overall_int)
    )
    extra_subs = getattr(node, "_extra_depth_subs", ())
    if extra_subs:
        pose = node._tf.get_pose()
        now_stamp = pose[2] if pose is not None else None
        status = node._obstacle_map.depth_source_status(
            now_stamp,
            node._depth_timeout,
            expected_sources=getattr(node, "_depth_source_names", ("primary",)),
        )
        parts = []
        for name, info in status.items():
            age = info["age"]
            age_str = "none" if age is None else "%.2fs" % age
            state = "fresh" if info["fresh"] else "stale"
            parts.append("%s=%s(%s,%d)" % (name, state, age_str, info["frames"]))
        msg += " | sources: " + ", ".join(parts)
    msg += " | per-source: " + per_src_str
    node.get_logger().info(msg)


def depth_fresh(node) -> bool:
    pose = node._tf.get_pose()
    fresh = pose is not None and node._obstacle_map.depth_fresh(pose[2], node._depth_timeout)
    extra_subs = getattr(node, "_extra_depth_subs", ())
    if not fresh:
        reason = "no vehicle pose from TF" if pose is None else "depth map stale"
        if pose is not None and extra_subs:
            status = node._obstacle_map.depth_source_status(
                pose[2],
                node._depth_timeout,
                expected_sources=getattr(node, "_depth_source_names", ("primary",)),
            )
            stale_req = [
                name for name, info in status.items()
                if info.get("role") == "required" and not info["fresh"]
            ]
            if stale_req:
                reason = "required depth source(s) stale: %s" % ", ".join(stale_req)
        drop_parts = []
        if hasattr(node, "_depth_sub") and hasattr(node._depth_sub, "drop_summary"):
            primary_drop = node._depth_sub.drop_summary()
            if primary_drop:
                drop_parts.append(primary_drop)
        depth_source_names = getattr(node, "_depth_source_names", ())
        for idx, extra_sub in enumerate(extra_subs):
            if hasattr(extra_sub, "drop_summary"):
                extra_drop = extra_sub.drop_summary()
                if extra_drop:
                    src_name = (
                        depth_source_names[idx + 1]
                        if idx + 1 < len(depth_source_names)
                        else f"extra_{idx}"
                    )
                    drop_parts.append("%s: %s" % (src_name, extra_drop))
        drop_summary = "; ".join(drop_parts)
        suffix = " (%s; %s)" % (reason, drop_summary) if drop_summary else " (%s)" % reason
        node.get_logger().warn(
            "[GuidanceNode] no depth frame within %.1fs -- holding%s"
            % (node._depth_timeout, suffix),
            throttle_duration_sec=2.0)
    elif extra_subs:
        status = node._obstacle_map.depth_source_status(
            pose[2],
            node._depth_timeout,
            expected_sources=getattr(node, "_depth_source_names", ("primary",)),
        )
        stale = [name for name, info in status.items() if not info["fresh"]]
        if stale:
            node.get_logger().warn(
                "[GuidanceNode] auxiliary depth source(s) stale (degraded continuation): %s"
                % ", ".join(stale),
                throttle_duration_sec=5.0)
    return fresh


def expire_depth_tick(node) -> None:
    """Periodically expire depth-occupied cells independent of integrateDepth."""
    if node._obstacle_map is None or not node._obstacle_map.uses_depth:
        return
    now_s = float(node.get_clock().now().nanoseconds) * 1e-9
    if now_s <= 0.0:
        return
    node._obstacle_map.expire_depth(now_s)


def on_reset_depth_layer(node, _request, response):
    """Manually clear the depth layer via the /gnc/reset_depth_layer Trigger service."""
    obs_map = getattr(node, "_obstacle_map", None)
    if obs_map is None:
        response.success = False
        response.message = "obstacle map unavailable"
        return response
    if not obs_map.uses_depth:
        response.success = False
        response.message = "depth layer is not enabled (obstacle_source != 'depth')"
        return response
    try:
        result = obs_map.reset_depth_layer(reason="ros_service")
    except Exception as exc:  # noqa: BLE001 -- service must report failure cleanly
        node.get_logger().error(
            "[GuidanceNode] reset_depth_layer service failed: %r" % (exc,)
        )
        response.success = False
        response.message = "reset_depth_layer failed: %r" % (exc,)
        return response
    msg = (
        "depth layer reset: clear_epoch=%d obs_seq=%d cleared_cells=%d "
        "cleared_sources=%d cleared_aux=%d snapshot_version=%d reason=%s"
        % (
            result.clear_epoch,
            result.obs_seq,
            result.cleared_cells,
            result.cleared_sources,
            result.cleared_auxiliary_invalidated,
            result.snapshot_version,
            result.reason,
        )
    )
    node.get_logger().info("[GuidanceNode] %s" % msg)
    response.success = True
    response.message = msg
    return response


def load_obstacle_map(
    node,
    map_file,
    resolution,
    inflation,
    depth_params=None,
    *,
    eager_esdf: bool = False,
    esdf_file=None,
    static_inflation=None,
    depth_inflation=None,
    wall_gate_config=None,
    sphere_inflation: bool = False,
):
    if map_file and not os.path.isabs(map_file):
        map_file = os.path.join(
            get_package_share_directory("sobits_intball2_gnc"), "maps", map_file)
    esdf_path = str(esdf_file).strip() if esdf_file else ""
    if esdf_path and not os.path.isabs(esdf_path):
        esdf_path = os.path.join(
            get_package_share_directory("sobits_intball2_gnc"), "maps", esdf_path)
    obstacle_kwargs = {}
    if eager_esdf:
        obstacle_kwargs["eager_esdf"] = True
    if esdf_path:
        obstacle_kwargs["esdf_file"] = esdf_path
    if static_inflation is not None:
        obstacle_kwargs["static_inflation"] = float(static_inflation)
    if depth_inflation is not None:
        obstacle_kwargs["depth_inflation"] = float(depth_inflation)
    if wall_gate_config is not None:
        obstacle_kwargs["wall_gate_config"] = wall_gate_config
    if sphere_inflation:
        obstacle_kwargs["sphere_inflation"] = True
    try:
        obstacle_map = ObstacleMap(
            resolution, inflation, map_file or None, depth_params, **obstacle_kwargs
        )
    except Exception as exc:  # noqa: BLE001 -- guidance must still serve goals without it
        node.get_logger().error(
            "[GuidanceNode] obstacle map '%s' failed to load (%r) -- obstacle "
            "avoidance unavailable" % (map_file, exc))
        return None
    node.get_logger().info(
        "[GuidanceNode] obstacle map: %d static points from '%s', resolution %.2fm, "
        "inflation %.2fm" % (obstacle_map.static_point_count, map_file, resolution, inflation))
    return obstacle_map

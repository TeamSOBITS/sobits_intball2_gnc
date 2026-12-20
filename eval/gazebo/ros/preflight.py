"""Checks before the first trial, reported in one table; any failure stops the run."""

from __future__ import annotations

import re
import time

import numpy as np
import rclpy
from gazebo_msgs.msg import ModelStates
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from ib2_msgs.action import CtlCommand
from eval.gazebo.core.scenario import Scenario
from eval.headless.core.scenarios import find_tf_frame_collisions
from eval.gazebo.ros import trial_setup
from eval.gazebo.ros.spawner import spin_until
from eval.gazebo.ros.tf_cache import current_pose
from sobits_intball2_gnc.common.ros.control_authority_probe import ControlAuthorityProbe
from sobits_intball2_gnc.common.utils.control_authority import GNC, GNC_CONTROL_NODE

GUIDANCE_NODE_NAME = "guidance_node"
DEPTH_NODE_NAMES = {
    "virtual": "virtual_camera_node",
    "stereo": "stereo_node",
    "da3": "depth_node",
    "da3_stereo": ("depth_node", "stereo_node"),
    "stereo_da3": ("stereo_node", "depth_node"),
}


def required_depth_nodes(depth_source: str) -> tuple[str, ...]:
    """Return required ROS depth node names for ``depth_source``."""
    entry = DEPTH_NODE_NAMES[depth_source]
    if isinstance(entry, str):
        return (entry,)
    return tuple(entry)
AUTHORITY_WINDOW_SEC = 3.0
PREFLIGHT_ATTEMPTS = 3
OPTIMAL_ALLOC_PARAM = "control.optimal_thrust_allocation_enabled"
# Verified in docs/archive/overnight_verification_plan_20261219.md §1.1:
# /camera_main/image_raw Rec.601 luma mean is 25.70 (lights OFF) vs 78.84 (lights ON).
LIGHTING_CAMERA_TOPIC = "/camera_main/image_raw"
MIN_MEAN_LUMA = 40.0
LIGHTING_TIMEOUT_SEC = 5.0
LEFTOVER = re.compile(r"^(?:float2?_[a-z]+|vbox_[0-9.x]+|obj_[a-z0-9_]+?)_(?:t|chk)\d+(?:_\d+)?$")


def image_mean_luminance(msg) -> float:
    """Compute Rec.601 mean luminance for ``rgb8``, ``bgr8``, or ``mono8`` image messages."""
    encoding = str(getattr(msg, "encoding", "") or "").lower()
    height = int(msg.height)
    width = int(msg.width)
    step = int(msg.step)
    if height <= 0 or width <= 0:
        raise ValueError(f"invalid image dimensions: {width}x{height}")

    if encoding == "mono8":
        channels = 1
    elif encoding in ("rgb8", "bgr8"):
        channels = 3
    else:
        raise ValueError(f"unsupported image encoding for lighting check: {encoding!r}")

    row_bytes = width * channels
    if step < row_bytes:
        raise ValueError(f"invalid image step {step} for width={width} encoding={encoding!r}")

    needed = height * step
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if buf.size < needed:
        raise ValueError(f"truncated image buffer: got {buf.size} bytes, expected >= {needed}")

    rows = buf[:needed].reshape(height, step)[:, :row_bytes]
    if encoding == "mono8":
        return float(rows.mean())

    img = rows.reshape(height, width, 3).astype(np.float64, copy=False)
    if encoding == "rgb8":
        luma = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    else:  # bgr8
        luma = 0.114 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.299 * img[:, :, 2]
    return float(luma.mean())


def check_camera_lighting(
    node,
    depth_source: str,
    *,
    topic: str = LIGHTING_CAMERA_TOPIC,
    min_mean_luma: float = MIN_MEAN_LUMA,
    timeout_sec: float = LIGHTING_TIMEOUT_SEC,
) -> tuple[bool, str]:
    """Verify interior lighting is ON for non-virtual depth sources by sampling one camera frame."""
    if depth_source == "virtual":
        return True, "skipped (virtual depth)"

    frames = []
    sub = node.create_subscription(
        Image, topic, lambda m: frames.append(m), qos_profile_sensor_data
    )
    try:
        spin_until(node, timeout_sec, lambda: bool(frames))
    finally:
        node.destroy_subscription(sub)

    if not frames:
        return (
            False,
            f"no image received on {topic} within {timeout_sec:.1f}s "
            f"(depth_source={depth_source}; ensure Gazebo camera is running and turn on lights: "
            "ros2 run intball2_programs spawn_lights)",
        )

    mean_luma = image_mean_luminance(frames[-1])
    if mean_luma < min_mean_luma:
        return (
            False,
            f"mean luminance {mean_luma:.2f} < {min_mean_luma:.2f} on {topic} "
            f"(depth_source={depth_source}; interior lights appear OFF — run: "
            "ros2 run intball2_programs spawn_lights)",
        )
    return True, f"mean luminance {mean_luma:.2f} >= {min_mean_luma:.2f} on {topic}"


def leftover_models(names):
    return [n for n in names if LEFTOVER.match(n)]


def _wait_for_graph(node, names):
    def seen():
        present = node.get_node_names()
        return all(n in present for n in (*names, GNC_CONTROL_NODE))

    spin_until(node, 5.0, seen)


def control_authority_row(verdict):
    """Preflight row for a ControlAuthority: only the GNC control node may be driving."""
    return verdict.authority == GNC, f"{verdict.authority}: {verdict.detail}"


def _query_expect_direct_duty(node) -> bool:
    """Read ``control.optimal_thrust_allocation_enabled`` from ``/jaxa_control_node`` (default False)."""
    try:
        return bool(trial_setup.get_parameter(node, trial_setup.CONTROL_NODE, OPTIMAL_ALLOC_PARAM))
    except Exception:
        return False


def _check_control_authority(node, present):
    expect_direct_duty = _query_expect_direct_duty(node)
    probe = ControlAuthorityProbe(node)
    try:
        window = probe.observe(AUTHORITY_WINDOW_SEC)
        return control_authority_row(
            probe.judge(present, window, expect_direct_duty=expect_direct_duty)
        )
    finally:
        probe.destroy()


def _check_clock(node):
    clock = node.get_clock()
    spin_until(node, 5.0, lambda: clock.now().nanoseconds > 0)
    t0 = clock.now().nanoseconds
    deadline = time.monotonic() + 10.0
    while clock.now().nanoseconds - t0 < 1e9 and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.05)
    return clock.now().nanoseconds - t0 >= 1e9, "sim clock advancing"


def look_at_target_row(scenario, frame_available):
    """Check that a ``look_at`` trial has a target; guidance skips the look-at silently without one."""
    if scenario.attitude_mode != "look_at":
        return True, "not used"
    frame = str(scenario.look_at_frame or "").strip()
    if not frame:
        return True, "fixed point %s" % (tuple(scenario.look_at_pos),)
    for spec in scenario.obstacles:
        if spec.publish_tf and spec.resolved_tf_frame == frame:
            return True, "frame %r published by pattern %r (%s)" % (
                frame, scenario.pattern, spec.slot)
    if frame_available(frame):
        return True, "frame %r in TF" % frame
    return False, (
        "frame %r is not in TF and no obstacle of pattern %r publishes it; use --look-at-pos X Y Z, "
        "an existing TF frame (e.g. a location in gnc_py/maps/iss_location.yaml), "
        "or a pattern that publishes one (e.g. look_marker)" % (frame, scenario.pattern)
    )


def run_preflight(
    node,
    scenario: Scenario,
    spawner,
    attempts=PREFLIGHT_ATTEMPTS,
    all_scenarios=None,
):
    for attempt in range(1, attempts + 1):
        rows = _run_checks(node, scenario, spawner, all_scenarios=all_scenarios)
        failed = [name for name, ok, _ in rows if not ok]
        if not failed or attempt == attempts:
            break
        print(
            f"preflight attempt {attempt}/{attempts} failed ({', '.join(failed)}); retrying",
            flush=True,
        )
    width = max(len(r[0]) for r in rows)
    for name, ok, detail in rows:
        print(f"[{'OK' if ok else 'NG'}] {name.ljust(width)}  {detail}", flush=True)
    if failed:
        raise RuntimeError("preflight failed: " + ", ".join(failed))
    return rows


def _run_checks(node, scenario, spawner, all_scenarios=None):
    rows = []
    required_nodes = (GUIDANCE_NODE_NAME, *required_depth_nodes(scenario.depth_source))

    def check(name, fn):
        try:
            ok, detail = fn()
        except Exception as error:
            ok, detail = False, repr(error)
        rows.append((name, ok, detail))

    check("sim clock", lambda: _check_clock(node))
    _wait_for_graph(node, required_nodes)
    present = node.get_node_names()
    for name in required_nodes:
        check(
            f"node {name}",
            lambda name=name: (name in present, "running" if name in present else "missing"),
        )
    check(
        f"node {GNC_CONTROL_NODE}",
        lambda: (
            GNC_CONTROL_NODE in present,
            "running" if GNC_CONTROL_NODE in present else "missing",
        ),
    )
    check("control authority", lambda: _check_control_authority(node, present))
    check(
        "action /gnc/move_to",
        lambda: (
            ActionClient(node, CtlCommand, "/gnc/move_to").wait_for_server(timeout_sec=5.0),
            "server",
        ),
    )

    states = []
    sub = node.create_subscription(
        ModelStates, "/gazebo/model_states", lambda m: states.append(m), qos_profile_sensor_data
    )
    spin_until(node, 5.0, lambda: bool(states))
    node.destroy_subscription(sub)
    names = list(states[-1].name) if states else []
    check("model_states iss, ib2", lambda: ("iss" in names and "ib2" in names, f"{len(names)} models"))
    leftovers = leftover_models(names)
    if leftovers:
        spawner.delete([{"name": n} for n in leftovers])
    check("leftover obstacles", lambda: (True, f"removed {len(leftovers)}" if leftovers else "none"))
    check(
        "spawn/delete services",
        lambda: (
            spawner._spawn.wait_for_service(timeout_sec=5.0)
            and spawner._delete.wait_for_service(timeout_sec=5.0),
            "available",
        ),
    )
    check("TF iss_body <- body", lambda: (current_pose(node, "body") is not None, "available"))
    check("guidance depth topic", lambda: (True, trial_setup.check_guidance_depth_topic(node, scenario)))
    check("max depth", lambda: (True, str(trial_setup.check_depth(node, scenario))))
    if scenario.depth_source in ("da3_stereo", "stereo_da3"):
        check(
            "da3 pointcloud disabled",
            lambda: (
                bool(trial_setup.check_da3_pointcloud_disabled(node, scenario)),
                "publish_cloud_input=false",
            ),
        )
    if scenario.depth_source != "virtual":
        check(
            "camera lighting",
            lambda: check_camera_lighting(node, scenario.depth_source),
        )

    def _check_tf_frames():
        targets = list(all_scenarios) if all_scenarios is not None else [scenario]
        seen = set()
        all_collisions = []
        tf_count = 0
        for sc in targets:
            key = (sc.pattern, sc.pattern_file)
            if key in seen:
                continue
            seen.add(key)
            collisions = find_tf_frame_collisions(sc.obstacles)
            if collisions:
                detail = "; ".join(
                    f"{sc.pattern}.{slot}: {msg}" for slot, msg in collisions.items()
                )
                all_collisions.append(detail)
            tf_count += sum(1 for o in sc.obstacles if o.publish_tf)
        if all_collisions:
            return False, "; ".join(all_collisions)
        return True, f"{tf_count} published frame(s) across {len(seen)} pattern(s), no collision"

    check("tf_frame collisions", _check_tf_frames)

    def _frame_available(frame):
        try:
            current_pose(node, frame)
        except RuntimeError:
            return False
        return True

    def _check_look_at_target():
        seen = set()
        details = []
        for sc in (list(all_scenarios) if all_scenarios is not None else [scenario]):
            key = (sc.pattern, sc.attitude_mode, sc.look_at_frame, sc.look_at_pos)
            if key in seen:
                continue
            seen.add(key)
            ok, detail = look_at_target_row(sc, _frame_available)
            if not ok:
                return False, detail
            if sc.attitude_mode == "look_at":
                details.append(detail)
        return True, "; ".join(details) if details else "not used"

    check("look_at target", _check_look_at_target)

    return rows

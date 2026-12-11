"""Apply a scenario's method / speed / attitude parameters to /guidance_node and verify depth range."""

from __future__ import annotations

from gazebo_eval.core.scenario import (
    LOOKAHEAD_PER_SPEED_S,
    Scenario,
    method_parameters,
)
from gazebo_eval.ros.params import get_parameter, set_parameters

GUIDANCE_NODE = "/guidance_node"

DEPTH_SOURCE_NODES = {
    "virtual": {
        "topic": "/virtual_camera/main/depth",
        "node": "/virtual_camera_node",
        "max_param": "virtual_camera.max_range",
    },
    "stereo": {
        "topic": "/stereo/depth",
        "node": "/stereo_node",
        "max_param": "depth.max_depth_m",
    },
}


def check_applied(expected, actual):
    """Raise when a value read back from the node differs from the one that was set."""
    wrong = {}
    for k, v in expected.items():
        got = actual[k]
        if isinstance(v, float) and isinstance(got, (int, float)) and abs(got - v) < 1e-9:
            continue
        if isinstance(v, list) and isinstance(got, (list, tuple)):
            if len(v) == len(got) and all(
                abs(float(a) - float(b)) < 1e-9 for a, b in zip(v, got)
            ):
                continue
        if got != v:
            wrong[k] = (v, got)
    if wrong:
        raise RuntimeError(f"parameters not applied as set (expected, read back): {wrong}")


def apply_method(node, scenario: Scenario):
    """Set the method's parameters on /guidance_node, read each back, and return read-back dict."""
    applied = {}
    for values in method_parameters(scenario):
        set_parameters(node, GUIDANCE_NODE, values)
        read_back = {name: get_parameter(node, GUIDANCE_NODE, name) for name in values}
        check_applied(values, read_back)
        applied.update(read_back)
    return applied


def apply_return_profile(node):
    """Fast, straight return to the start with the arrival attitude aligned."""
    set_parameters(node, GUIDANCE_NODE, {"guidance.motion_profile": "fast"})
    set_parameters(node, GUIDANCE_NODE, {"guidance.align_at_arrival": True})


def depth_topic(depth_source: str) -> str:
    return DEPTH_SOURCE_NODES[depth_source]["topic"]


def live_depth_ranges(node, depth_source="virtual"):
    source = DEPTH_SOURCE_NODES[depth_source]
    return {
        depth_source: float(get_parameter(node, source["node"], source["max_param"])),
        "guidance": float(get_parameter(node, GUIDANCE_NODE, "guidance.depth.max_range")),
    }


def check_depth(node, scenario: Scenario):
    ranges = live_depth_ranges(node, scenario.depth_source)
    for owner, value in ranges.items():
        if abs(value - scenario.max_depth_m) > 1e-6:
            raise RuntimeError(
                f"max depth mismatch: scenario {scenario.max_depth_m} m, {owner} runs {value} m "
                "(change it in the launch config and restart that node)"
            )
    return ranges


def check_guidance_depth_topic(node, scenario: Scenario):
    topic = str(get_parameter(node, GUIDANCE_NODE, "guidance.depth.topic"))
    expected = depth_topic(scenario.depth_source)
    if topic != expected:
        raise RuntimeError(
            f"guidance reads depth from {topic}, scenario depth source '{scenario.depth_source}' "
            f"needs {expected} (restart guidance with the matching launch)"
        )
    return topic


__all__ = [
    "DEPTH_SOURCE_NODES",
    "GUIDANCE_NODE",
    "LOOKAHEAD_PER_SPEED_S",
    "apply_method",
    "apply_return_profile",
    "check_applied",
    "check_depth",
    "check_guidance_depth_topic",
    "depth_topic",
    "live_depth_ranges",
    "method_parameters",
]

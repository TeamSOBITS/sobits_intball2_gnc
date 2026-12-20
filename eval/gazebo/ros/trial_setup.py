"""Apply a scenario's method / speed / attitude parameters to /guidance_node and verify depth range."""

from __future__ import annotations

import json

from eval.gazebo.core.scenario import (
    AUX_DA3_MAX_DEPTH_M,
    AUX_STEREO_MAX_DEPTH_M,
    DEFAULT_MAX_DEPTH_BY_SOURCE,
    LOOKAHEAD_PER_SPEED_S,
    REPLAN_SPACE_GCOPTER_WLS_METHODS,
    Scenario,
    control_parameters,
    method_parameters,
    requires_direct_duty,
)
from eval.gazebo.ros.params import get_parameter, set_parameters
from sobits_intball2_gnc.guidance.guidance_params import parse_extra_depth_sources

GUIDANCE_NODE = "/guidance_node"
CONTROL_NODE = "/jaxa_control_node"
OPTIMAL_ALLOC_PARAM = "control.optimal_thrust_allocation_enabled"

_REPLAN_SPACE_GCOPTER_STATIC_PARAMS = {
    "guidance.esdf_startup_load": True,
    "guidance.obstacle_grid_separate_inflation": True,
    "guidance.depth.wall_gate_enabled": True,
    "guidance.depth.init_unknown": True,
    "guidance.depth.ttl_s": lambda v: float(v) > 0.0,
    "guidance.depth.max_range": 2.5,
}

_V1_BASELINE_STATIC_PARAMS = {
    "guidance.esdf_startup_load": False,
    "guidance.obstacle_grid_separate_inflation": False,
    "guidance.depth.wall_gate_enabled": False,
    "guidance.depth.init_unknown": False,
    "guidance.depth.ttl_s": lambda v: float(v) == 0.0,
    "guidance.depth.max_range": 3.0,
}

_REPLAN_SPACE_GCOPTER_STATIC_METHODS = frozenset({
    "replan_space_gcopter",
    *REPLAN_SPACE_GCOPTER_WLS_METHODS,
    "replan_gusto_x_wls",
})

_V1_BASELINE_STATIC_METHODS = (
    "replan_gcopter",
    "replan_minco",
    "replan_rrt_star",
    "replan_gusto",
    "replan_scvx",
    "direct_ipc",
    "direct_dial_mpc",
)

PHASE1A_STATIC_PARAMS_BY_METHOD = {
    **{m: _REPLAN_SPACE_GCOPTER_STATIC_PARAMS for m in _REPLAN_SPACE_GCOPTER_STATIC_METHODS},
    **{m: _V1_BASELINE_STATIC_PARAMS for m in _V1_BASELINE_STATIC_METHODS},
}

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
    "da3": {
        "topic": "/depth/depth_raw",
        "node": "/depth_node",
        "max_param": "clipping_max",
    },
    "da3_stereo": {
        "topic": "/depth/depth_raw",
        "node": "/depth_node",
        "max_param": "clipping_max",
        "publish_cloud_input": False,
        "aux_topic": "/stereo/depth",
        "aux_node": "/stereo_node",
        "aux_max_param": "depth.max_depth_m",
        "aux_max_depth_m": AUX_STEREO_MAX_DEPTH_M,
    },
    "stereo_da3": {
        "topic": "/stereo/depth",
        "node": "/stereo_node",
        "max_param": "depth.max_depth_m",
        "publish_cloud_input": False,
        "aux_topic": "/depth/depth_raw",
        "aux_node": "/depth_node",
        "aux_max_param": "clipping_max",
        "aux_max_depth_m": AUX_DA3_MAX_DEPTH_M,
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


def check_optimal_alloc_mode(node, scenario: Scenario, *, v1_baseline: bool = False) -> bool:
    """Verify read-only ``control.optimal_thrust_allocation_enabled`` matches ``scenario.method``."""
    expected = requires_direct_duty(scenario.method, v1_baseline=v1_baseline)
    actual = bool(get_parameter(node, CONTROL_NODE, OPTIMAL_ALLOC_PARAM))
    if actual != expected:
        raise RuntimeError(
            f"optimal_thrust_allocation_enabled mismatch on {CONTROL_NODE} for method "
            f"{scenario.method!r}: expected {expected}, got {actual}. "
            "Relaunch control.launch.py with "
            + (
                f"{OPTIMAL_ALLOC_PARAM}=true (Stage C default gnc_params.yaml)."
                if expected
                else "override_params_file:=.../v1_baseline_override.yaml "
                f"(or {OPTIMAL_ALLOC_PARAM}=false)."
            )
        )
    return actual


def check_static_phase1a_params(node, scenario: Scenario):
    """Verify read-only Phase 1A static parameters on /guidance_node match ``scenario.method``."""
    base_expected = PHASE1A_STATIC_PARAMS_BY_METHOD.get(scenario.method)
    if not base_expected:
        return {}
    expected = dict(base_expected)
    if scenario.method in _REPLAN_SPACE_GCOPTER_STATIC_METHODS:
        expected["guidance.depth.max_range"] = DEFAULT_MAX_DEPTH_BY_SOURCE.get(
            scenario.depth_source, 2.5
        )
    read_back = {name: get_parameter(node, GUIDANCE_NODE, name) for name in expected}
    wrong = {}
    for k, v in expected.items():
        if callable(v):
            if not v(read_back[k]):
                wrong[k] = (
                    "> 0.0" if scenario.method in _REPLAN_SPACE_GCOPTER_STATIC_METHODS else "0.0",
                    read_back[k],
                )
        elif isinstance(v, bool):
            if bool(read_back[k]) != v:
                wrong[k] = (v, read_back[k])
        elif isinstance(v, float):
            if abs(float(read_back[k]) - v) > 1e-6:
                wrong[k] = (v, read_back[k])
        elif read_back[k] != v:
            wrong[k] = (v, read_back[k])
    if wrong:
        hint = (
            "relaunch /guidance_node with default gnc_params.yaml or override_params_file:=.../replan_space_gcopter_override.yaml"
            if scenario.method in _REPLAN_SPACE_GCOPTER_STATIC_METHODS
            else "relaunch /guidance_node with override_params_file:=.../v1_baseline_override.yaml"
        )
        raise RuntimeError(
            f"static Phase 1A parameter mismatch on {GUIDANCE_NODE} for method "
            f"{scenario.method!r} (expected, read back): {wrong} ({hint})"
        )
    return read_back


def apply_method(node, scenario: Scenario, *, v1_baseline: bool = False):
    """Set the method's parameters on /guidance_node (and /jaxa_control_node when specified), verify static Phase 1A and optimal_alloc flags, read each back, and return read-back dict."""
    applied = {}
    static_read_back = check_static_phase1a_params(node, scenario)
    applied.update(static_read_back)
    applied[OPTIMAL_ALLOC_PARAM] = check_optimal_alloc_mode(
        node, scenario, v1_baseline=v1_baseline
    )
    for values in method_parameters(scenario):
        set_parameters(node, GUIDANCE_NODE, values)
        read_back = {name: get_parameter(node, GUIDANCE_NODE, name) for name in values}
        check_applied(values, read_back)
        applied.update(read_back)
    ctl_values = control_parameters(scenario)
    if ctl_values:
        set_parameters(node, CONTROL_NODE, ctl_values)
        ctl_read_back = {name: get_parameter(node, CONTROL_NODE, name) for name in ctl_values}
        check_applied(ctl_values, ctl_read_back)
        applied.update(ctl_read_back)
    return applied


def apply_return_profile(node):
    """Fast, straight return to the start with the arrival attitude aligned."""
    set_parameters(node, GUIDANCE_NODE, {"guidance.motion_profile": "fast"})
    set_parameters(node, GUIDANCE_NODE, {"guidance.align_at_arrival": True})


def depth_topic(depth_source: str) -> str:
    return DEPTH_SOURCE_NODES[depth_source]["topic"]


def depth_topics(depth_source: str) -> tuple[str, ...]:
    source = DEPTH_SOURCE_NODES[depth_source]
    if "aux_topic" in source:
        return (source["topic"], source["aux_topic"])
    return (source["topic"],)


def live_depth_ranges(node, depth_source="virtual"):
    source = DEPTH_SOURCE_NODES[depth_source]
    if depth_source == "da3_stereo":
        return {
            "da3": float(get_parameter(node, source["node"], source["max_param"])),
            "stereo": float(get_parameter(node, source["aux_node"], source["aux_max_param"])),
            "guidance": float(get_parameter(node, GUIDANCE_NODE, "guidance.depth.max_range")),
        }
    if depth_source == "stereo_da3":
        return {
            "stereo": float(get_parameter(node, source["node"], source["max_param"])),
            "da3": float(get_parameter(node, source["aux_node"], source["aux_max_param"])),
            "guidance": float(get_parameter(node, GUIDANCE_NODE, "guidance.depth.max_range")),
        }
    return {
        depth_source: float(get_parameter(node, source["node"], source["max_param"])),
        "guidance": float(get_parameter(node, GUIDANCE_NODE, "guidance.depth.max_range")),
    }


def check_depth(node, scenario: Scenario):
    ranges = live_depth_ranges(node, scenario.depth_source)
    expected_by_owner = {owner: float(scenario.max_depth_m) for owner in ranges}
    if scenario.depth_source == "da3_stereo":
        expected_by_owner["stereo"] = float(
            DEPTH_SOURCE_NODES["da3_stereo"].get("aux_max_depth_m", AUX_STEREO_MAX_DEPTH_M)
        )
    elif scenario.depth_source == "stereo_da3":
        expected_by_owner["da3"] = float(
            DEPTH_SOURCE_NODES["stereo_da3"].get("aux_max_depth_m", AUX_DA3_MAX_DEPTH_M)
        )
    for owner, value in ranges.items():
        expected = expected_by_owner[owner]
        if abs(value - expected) > 1e-6:
            raise RuntimeError(
                f"max depth mismatch: scenario {expected} m, {owner} runs {value} m "
                "(change it in the launch config and restart that node)"
            )
    return ranges


def check_da3_pointcloud_disabled(node, scenario: Scenario) -> bool:
    """Verify ``/depth_node`` ``publish_cloud_input`` is False under dual-sensor DA3 presets."""
    if scenario.depth_source not in ("da3_stereo", "stereo_da3"):
        return True
    source = DEPTH_SOURCE_NODES[scenario.depth_source]
    da3_node = source["node"] if scenario.depth_source == "da3_stereo" else source["aux_node"]
    enabled = bool(get_parameter(node, da3_node, "publish_cloud_input"))
    if enabled:
        raise RuntimeError(
            f"{da3_node} has publish_cloud_input=True under depth_source={scenario.depth_source!r}; "
            "relaunch depth_node with publish_cloud_input:=false"
        )
    return True


def _parse_extra_sources_entries(raw_extra: str, primary_max: float) -> list[dict]:
    """Parse ``guidance.depth.extra_sources`` via ``parse_extra_depth_sources`` or JSON fallback."""
    try:
        entries = parse_extra_depth_sources(raw_extra, default_max_range=primary_max)
        return [
            {
                "topic": e.topic,
                "profile": e.profile,
                "max_range": e.max_range if e.max_range is not None else primary_max,
            }
            for e in entries
        ]
    except ValueError as exc:
        if "unrecognized keys" not in str(exc):
            raise
    text = raw_extra.strip()
    if not text:
        return []
    parsed = json.loads(text)
    if not isinstance(parsed, list):
        raise ValueError("guidance.depth.extra_sources must decode to a JSON list")
    out = []
    for entry in parsed:
        if not isinstance(entry, dict):
            continue
        topic = str(entry.get("topic") or "").strip()
        name = str(entry.get("name") or "").strip().lower()
        profile = str(entry.get("profile") or "").strip().lower()
        if not profile:
            profile = "stereo" if "stereo" in name else ("da3" if "da3" in name else "gt")
        raw_max = entry.get("max_range")
        max_range = float(raw_max) if raw_max is not None else primary_max
        out.append({"topic": topic, "profile": profile, "max_range": max_range})
    return out


def check_guidance_depth_topic(node, scenario: Scenario):
    topic = str(get_parameter(node, GUIDANCE_NODE, "guidance.depth.topic"))
    expected = depth_topic(scenario.depth_source)
    if topic != expected:
        raise RuntimeError(
            f"guidance reads depth from {topic}, scenario depth source '{scenario.depth_source}' "
            f"needs {expected} (restart guidance with the matching launch)"
        )
    if scenario.depth_source in ("da3_stereo", "stereo_da3"):
        aux_profile = "stereo" if scenario.depth_source == "da3_stereo" else "da3"
        raw_extra = str(get_parameter(node, GUIDANCE_NODE, "guidance.depth.extra_sources") or "")
        primary_max = float(scenario.max_depth_m)
        try:
            entries = _parse_extra_sources_entries(raw_extra, primary_max)
        except Exception as exc:
            raise RuntimeError(
                f"invalid guidance.depth.extra_sources for {scenario.depth_source!r}: {exc} "
                f"(relaunch guidance with {scenario.depth_source} config and /depth_node with publish_cloud_input:=false)"
            ) from exc
        aux_topic = DEPTH_SOURCE_NODES[scenario.depth_source]["aux_topic"]
        aux_max = float(DEPTH_SOURCE_NODES[scenario.depth_source]["aux_max_depth_m"])
        matching = [
            e
            for e in entries
            if e["topic"] == aux_topic
            and e["profile"] == aux_profile
            and abs(float(e["max_range"]) - aux_max) <= 1e-6
        ]
        if not matching:
            raise RuntimeError(
                f"guidance.depth.extra_sources for {scenario.depth_source!r} must include an auxiliary {aux_profile} "
                f"entry with topic={aux_topic!r}, profile={aux_profile!r}, max_range={aux_max} "
                f"(got {raw_extra!r}; launch guidance with {scenario.depth_source} config and "
                "/depth_node with publish_cloud_input:=false)"
            )
    return topic


__all__ = [
    "AUX_DA3_MAX_DEPTH_M",
    "AUX_STEREO_MAX_DEPTH_M",
    "DEPTH_SOURCE_NODES",
    "DEFAULT_MAX_DEPTH_BY_SOURCE",
    "CONTROL_NODE",
    "GUIDANCE_NODE",
    "LOOKAHEAD_PER_SPEED_S",
    "OPTIMAL_ALLOC_PARAM",
    "PHASE1A_STATIC_PARAMS_BY_METHOD",
    "apply_method",
    "apply_return_profile",
    "check_applied",
    "check_da3_pointcloud_disabled",
    "check_depth",
    "check_guidance_depth_topic",
    "check_optimal_alloc_mode",
    "check_static_phase1a_params",
    "depth_topic",
    "depth_topics",
    "live_depth_ranges",
    "control_parameters",
    "method_parameters",
]

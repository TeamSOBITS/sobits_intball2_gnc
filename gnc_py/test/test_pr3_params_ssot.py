#!/usr/bin/env python3
"""PR-3a / PR-3b CI tests: SSOT parameter parity across YAML, guidance_params, ExecutionRequest, and eval."""

from dataclasses import fields
from pathlib import Path
from typing import Any

import pytest
import yaml

from sobits_intball2_gnc.guidance import guidance_params as gp_mod
from sobits_intball2_gnc.guidance.guidance_params import (
    GUIDANCE_PARAM_DEFAULTS,
    _GOAL_EXECUTE_PARAMS,
)
from sobits_intball2_gnc.guidance.params.execution_request import (
    EscapeFovConfig,
    MotionConfig,
    PerceptionConfig,
    PlannerConfig,
    SafetyConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "gnc_py" / "config"
GNC_PARAMS_YAML = CONFIG_DIR / "gnc_params.yaml"
REPLAN_SPACE_GCOPTER_YAML = CONFIG_DIR / "replan_space_gcopter_override.yaml"
V1_BASELINE_YAML = CONFIG_DIR / "v1_baseline_override.yaml"


def _flatten(mapping: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in mapping.items():
        full = f"{prefix}.{key}" if prefix else key
        if isinstance(val, dict):
            out.update(_flatten(val, full))
        else:
            out[full] = val
    return out


def _load_ros_params(path: Path) -> dict[str, Any]:
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return doc["/**"]["ros__parameters"]


def test_replan_space_gcopter_default_fields_removed():
    assert not hasattr(gp_mod, "REPLAN_SPACE_GCOPTER_DEFAULT_FIELDS")


def test_gnc_params_yaml_and_guidance_param_defaults_exact_ssot_parity():
    flat = _flatten(_load_ros_params(GNC_PARAMS_YAML))
    yaml_guidance = {k: v for k, v in flat.items() if k.startswith("guidance.")}

    missing_in_yaml = sorted(set(GUIDANCE_PARAM_DEFAULTS) - set(yaml_guidance))
    missing_in_code = sorted(set(yaml_guidance) - set(GUIDANCE_PARAM_DEFAULTS))
    assert not missing_in_yaml, f"Keys in GUIDANCE_PARAM_DEFAULTS missing from gnc_params.yaml: {missing_in_yaml}"
    assert not missing_in_code, f"Keys in gnc_params.yaml missing from GUIDANCE_PARAM_DEFAULTS: {missing_in_code}"

    mismatches: list[str] = []
    for key in sorted(GUIDANCE_PARAM_DEFAULTS):
        dv = GUIDANCE_PARAM_DEFAULTS[key]
        yv = yaml_guidance[key]
        if dv != yv:
            mismatches.append(f"{key}: code={dv!r} vs yaml={yv!r}")
    assert not mismatches, "GUIDANCE_PARAM_DEFAULTS != gnc_params.yaml:\n" + "\n".join(mismatches)


def test_execution_request_defaults_match_gnc_params_yaml():
    flat = _flatten(_load_ros_params(GNC_PARAMS_YAML))
    dc_defaults: dict[str, Any] = {}
    for cls in (MotionConfig, PlannerConfig, SafetyConfig, EscapeFovConfig, PerceptionConfig):
        for f in fields(cls):
            dc_defaults[f.name] = f.default

    mismatches: list[str] = []
    for exec_key, (gname, _kind) in sorted(_GOAL_EXECUTE_PARAMS.items()):
        if exec_key not in dc_defaults:
            continue
        param_key = f"guidance.{gname}"
        yv = flat[param_key]
        dcv = dc_defaults[exec_key]
        yv_cmp = tuple(yv) if isinstance(yv, list) and isinstance(dcv, tuple) else yv
        if dcv != yv_cmp:
            mismatches.append(f"{exec_key} ({param_key}): dataclass={dcv!r} vs yaml={yv!r}")
    assert not mismatches, "ExecutionRequest defaults != gnc_params.yaml:\n" + "\n".join(mismatches)


def test_override_yamls_have_complete_resets_and_valid_keys():
    base_flat = _flatten(_load_ros_params(GNC_PARAMS_YAML))
    rx_flat = _flatten(_load_ros_params(REPLAN_SPACE_GCOPTER_YAML))
    v1_flat = _flatten(_load_ros_params(V1_BASELINE_YAML))

    for name, ovr in (("replan_space_gcopter_override.yaml", rx_flat), ("v1_baseline_override.yaml", v1_flat)):
        unknown = sorted(set(ovr) - set(base_flat))
        assert not unknown, f"{name} contains keys absent from gnc_params.yaml: {unknown}"

    assert rx_flat["guidance.static_escape_enabled"] is True
    assert rx_flat["guidance.fov_alignment_enabled"] is True
    assert rx_flat["guidance.braking_cap_enabled"] is True

    # v1_baseline_override.yaml must explicitly reset static/control keys added in v2
    for required_v1_key in (
        "guidance.attitude_reference_mode",
        "guidance.gcopter_sfc_backend",
        "guidance.gcopter_rho_stop",
        "guidance.obstacle_grid_depth_inflation",
        "guidance.depth.wall_gate_enabled",
        "guidance.depth.wall_gate_tol_hard",
        "guidance.depth.wall_gate_tol_soft",
        "guidance.depth.wall_gate_anchor_radius",
        "trajectory_controller.trajectory_envelope_rho",
    ):
        assert required_v1_key in v1_flat, f"Missing reset key in v1_baseline_override.yaml: {required_v1_key}"


def test_gazebo_scenario_loads_override_yamls_as_ssot():
    from eval.gazebo.core.scenario import Scenario, method_parameters

    rx_yaml = _flatten(_load_ros_params(REPLAN_SPACE_GCOPTER_YAML))
    _p, rx_ov = method_parameters(Scenario(pattern="h2", method="replan_space_gcopter_wls", speed_mps=0.15))
    assert rx_ov["guidance.static_escape_enabled"] is rx_yaml["guidance.static_escape_enabled"]
    assert rx_ov["guidance.gcopter_overextension_guard"] is rx_yaml["guidance.gcopter_overextension_guard"]
    assert rx_ov["guidance.safety_progress_hard_window_s"] == pytest.approx(
        rx_yaml["guidance.safety_progress_hard_window_s"]
    )
    assert rx_ov["guidance.fov_alignment_enabled"] is True
    assert rx_ov["guidance.braking_cap_enabled"] is True

    _p, v1_ov = method_parameters(Scenario(pattern="h2", method="replan_gcopter", speed_mps=0.15))
    assert v1_ov["guidance.static_escape_enabled"] is False
    assert v1_ov["guidance.gcopter_overextension_guard"] is False
    assert v1_ov["guidance.safety_progress_hard_window_s"] == pytest.approx(0.0)


def test_headless_depth_map_spec_matches_gnc_params_yaml():
    from eval.headless.core.defaults import load_defaults

    ssot = load_defaults()
    g = ssot.raw_gnc_params["guidance"]
    d = g["depth"]
    dm = ssot.depth_map

    assert dm.separate_inflation is bool(g["obstacle_grid_separate_inflation"])
    assert dm.static_inflation_m == pytest.approx(float(g["obstacle_grid_static_inflation"]))
    assert dm.depth_inflation_m == pytest.approx(float(g["obstacle_grid_depth_inflation"]))
    assert dm.sphere_inflation is bool(g["obstacle_grid_sphere_inflation"])
    assert dm.ttl_s == pytest.approx(float(d["ttl_s"]))
    assert dm.max_range_m == pytest.approx(float(d["max_range"]))
    assert dm.init_unknown is bool(d["init_unknown"])
    assert dm.near_out_of_fov_keep_radius_m == pytest.approx(float(d["near_out_of_fov_keep_radius_m"]))
    assert dm.near_out_of_fov_max_ttl_s == pytest.approx(float(d["near_out_of_fov_max_ttl_s"]))
    assert dm.wall_gate_enabled is bool(d["wall_gate_enabled"])
    assert dm.wall_gate_tol_hard_m == pytest.approx(float(d["wall_gate_tol_hard"]))
    assert dm.wall_gate_tol_soft_m == pytest.approx(float(d["wall_gate_tol_soft"]))
    assert dm.wall_gate_anchor_radius_m == pytest.approx(float(d["wall_gate_anchor_radius"]))

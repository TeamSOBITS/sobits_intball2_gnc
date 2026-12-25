"""Focused unit tests for evaluation gates (capabilities, summary payload, presets, nominal/realistic contracts)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import sobits_intball2_gnc_cpp as cpp

from eval.headless.core.capabilities import (
    CAPABILITY_KEYS,
    format_capabilities_banner,
    get_cpp_capabilities,
)
from eval.headless.core.defaults import load_defaults
from eval.headless.core.esdf import JemEsdf
from eval.headless.core.method_presets import (
    ATTITUDE_MODES,
    LOOK_AT_COMPATIBLE_METHODS,
    get_method_preset,
    list_methods,
    validate_attitude_compatibility,
)
from eval.headless.core.scenarios import LEVEL_SPECS, build_scenario
from eval.headless.run_benchmark import build_summary_payload


def test_cpp_capabilities_helper_real_and_mocked():
    # Real loaded sobits_intball2_gnc_cpp module
    caps_real = get_cpp_capabilities()
    assert tuple(caps_real.keys()) == CAPABILITY_KEYS
    assert set(caps_real.keys()) == {"HAS_OMPL", "HAS_OSQP", "HAS_IPC_MPC"}
    assert caps_real["HAS_OSQP"] is bool(getattr(cpp, "HAS_OSQP", False))
    assert caps_real["HAS_IPC_MPC"] is bool(getattr(cpp, "HAS_IPC_MPC", False))
    assert caps_real["HAS_OMPL"] is bool(getattr(cpp, "HAS_OMPL", False))

    banner = format_capabilities_banner(caps_real)
    assert "HAS_OMPL=" in banner
    assert "HAS_OSQP=" in banner
    assert "HAS_IPC_MPC=" in banner

    # Mocked unavailable OSQP/IPC/OMPL
    fake_unavailable = SimpleNamespace(HAS_OMPL=False, HAS_OSQP=False, HAS_IPC_MPC=False)
    caps_unavail = get_cpp_capabilities(fake_unavailable)
    assert caps_unavail == {"HAS_OMPL": False, "HAS_OSQP": False, "HAS_IPC_MPC": False}

    # Mocked available OSQP/IPC/OMPL
    fake_avail = SimpleNamespace(HAS_OMPL=True, HAS_OSQP=True, HAS_IPC_MPC=True)
    caps_avail = get_cpp_capabilities(fake_avail)
    assert caps_avail == {"HAS_OMPL": True, "HAS_OSQP": True, "HAS_IPC_MPC": True}


def test_summary_payload_detects_method_mismatch_and_tracks_replan_failed():
    caps = {"HAS_OMPL": False, "HAS_OSQP": True, "HAS_IPC_MPC": True}

    # Missing 1 of 2 requested methods must NOT silently pass as 100%
    mismatch = build_summary_payload(
        [{"method": "replan_gcopter", "success": True, "replan_failed": 0}],
        requested_methods=["replan_gcopter", "replan_space_gcopter_wls"],
        requested_trial_count=2,
        capabilities=caps,
        profile="runtime_faithful",
    )
    meta = mismatch["metadata"]
    assert meta["capabilities"] == caps
    assert meta["profile"] == "runtime_faithful"
    assert meta["method_count_match"] is False
    assert meta["missing_methods"] == ["replan_space_gcopter_wls"]
    assert meta["success_rate"] == pytest.approx(0.5)
    assert meta["all_passed"] is False

    # All requested methods ran and succeeded, but replan_failed > 0 -> all_passed is False
    with_replan_fail = build_summary_payload(
        [
            {"method": "replan_gcopter", "success": True, "replan_failed": 0},
            {"method": "replan_space_gcopter_wls", "success": True, "replan_failed": 3},
        ],
        requested_methods=["replan_gcopter", "replan_space_gcopter_wls"],
        requested_trial_count=2,
        capabilities=caps,
    )
    assert with_replan_fail["metadata"]["method_count_match"] is True
    assert with_replan_fail["metadata"]["replan_failed_total"] == 3
    assert (
        with_replan_fail["metadata"]["replan_failed_by_method"]["replan_space_gcopter_wls"] == 3
    )
    assert with_replan_fail["metadata"]["all_passed"] is False

    # Clean 100% pass
    clean = build_summary_payload(
        [
            {"method": "replan_gcopter", "success": True, "replan_failed": 0},
            {"method": "replan_space_gcopter_wls", "success": True, "replan_failed": 0},
        ],
        requested_methods=["replan_gcopter", "replan_space_gcopter_wls"],
        requested_trial_count=2,
        capabilities=caps,
    )
    assert clean["metadata"]["method_count_match"] is True
    assert clean["metadata"]["all_passed"] is True
    assert clean["metadata"]["success_rate"] == pytest.approx(1.0)


def test_method_presets_reject_removed_legacy_methods_and_validate_attitude():
    removed = (
        "direct_dial_mpc",
        "direct_dial_mpc_x_wls",
        "direct_ipc",
        "direct_ipc_x_wls",
        "replan_gusto_x_wls",
        "replan_scvx_x_wls",
        "static_minco",
    )
    registered = set(list_methods())
    for legacy_name in removed:
        assert legacy_name not in registered
        with pytest.raises(KeyError, match="Unknown method preset"):
            get_method_preset(legacy_name)

    assert ATTITUDE_MODES == ("face_travel", "look_at")
    assert LOOK_AT_COMPATIBLE_METHODS == frozenset({"replan_rrt_star", "static_min_snap"})
    for method in sorted(registered):
        validate_attitude_compatibility(method, "face_travel")
        if method in LOOK_AT_COMPATIBLE_METHODS:
            validate_attitude_compatibility(method, "look_at")
        else:
            with pytest.raises(ValueError, match="does not support attitude_mode='look_at'"):
                validate_attitude_compatibility(method, "look_at")
        with pytest.raises(ValueError, match="Unknown attitude_mode"):
            validate_attitude_compatibility(method, "invalid_mode")


def test_method_preset_execution_request_and_control_chain_kwargs():
    ssot = load_defaults()
    sc = build_scenario(ssot, pattern="a", level="nominal", max_time_s=5.0, seed=0)

    preset_wls = get_method_preset("replan_space_gcopter_wls")
    req = preset_wls.build_execution_request(sc, ssot, async_replan=False)
    assert req.planner.trajectory_tracking_mode == "replan_space_gcopter"
    assert req.motion.target_speed == pytest.approx(float(ssot.max_vel_mps))
    assert req.motion.attitude_mode == "face_travel"
    assert req.motion.face_travel is True

    cc_kw = preset_wls.control_chain_kwargs()
    assert cc_kw["optimal_thrust_allocation"] is True
    assert cc_kw["trajectory_envelope_projection"] is True
    assert cc_kw["trajectory_envelope_rho"] == pytest.approx(0.98)
    assert cc_kw["trajectory_envelope_torque_rho"] == pytest.approx(0.72)
    assert cc_kw["trajectory_envelope_allocator_aware"] is False

    preset_so3 = get_method_preset("replan_space_gcopter_wls_so3")
    cc_so3 = preset_so3.control_chain_kwargs()
    assert cc_so3["optimal_thrust_allocation"] is True
    assert cc_so3["so3_attitude_enabled"] is True

    # Verify look_at request wiring for compatible preset
    sc_la = build_scenario(
        ssot,
        pattern="a",
        level="nominal",
        attitude_mode="look_at",
        look_at_target=[10.936, -6.0, 5.0],
        max_time_s=5.0,
        seed=0,
    )
    req_la = get_method_preset("replan_rrt_star").build_execution_request(sc_la, ssot)
    assert req_la.motion.attitude_mode == "look_at"
    assert req_la.motion.face_travel is False
    assert np.allclose(req_la.motion.look_at_target_position, [10.936, -6.0, 5.0])

    # static_min_snap flies the straight start -> goal line and keeps the look-at attitude
    req_snap = get_method_preset("static_min_snap").build_execution_request(sc_la, ssot)
    assert req_snap.motion.attitude_mode == "look_at"
    assert req_snap.motion.pre_align is True
    assert req_snap.motion.align_at_arrival is False
    assert req_snap.planner.global_planner == "straight"


def test_level3_and_level4_latency_defaults_are_deterministic():
    assert LEVEL_SPECS["nominal"].enable_compute_latency is False
    assert LEVEL_SPECS["realistic"].enable_compute_latency is True
    assert LEVEL_SPECS["realistic"].default_compute_latency_ms == pytest.approx(50.0)
    assert LEVEL_SPECS["nominal"].perception_mode == "camera"
    assert LEVEL_SPECS["realistic"].perception_mode == "camera"

    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)
    sc3 = build_scenario(ssot, pattern="a", level="nominal", seed=0)
    sc4 = build_scenario(ssot, pattern="a", level="realistic", seed=0)
    assert esdf.query(sc3.start) > 0.1
    assert esdf.query(sc4.start) > 0.1

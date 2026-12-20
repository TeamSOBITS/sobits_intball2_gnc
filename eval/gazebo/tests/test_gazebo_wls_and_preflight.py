"""Unit tests for Track B: direct /ctl/duty authority, WLS presets, trial_setup checks, patterns, timing logs, and launch overrides."""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import patch

import pytest

from eval.gazebo.core import scenario as sc
from eval.gazebo.recording.log_scan import parse_control_timing, scan_log
import sys
import types

try:
    import rcl_interfaces.srv  # noqa: F401
except ImportError:
    _ri = sys.modules.setdefault("rcl_interfaces", types.ModuleType("rcl_interfaces"))
    _srv = types.ModuleType("rcl_interfaces.srv")
    _srv.GetParameters = object
    _srv.SetParameters = object
    _ri.srv = _srv
    sys.modules["rcl_interfaces.srv"] = _srv

try:
    from eval.gazebo.ros import params as _params_mod  # noqa: F401
except ImportError:
    _params_mod = types.ModuleType("eval.gazebo.ros.params")
    _params_mod.get_parameter = lambda *a, **k: None
    _params_mod.set_parameters = lambda *a, **k: None
    sys.modules["eval.gazebo.ros.params"] = _params_mod

from eval.gazebo.ros import trial_setup
from eval.headless.core.scenarios import load_patterns
from sobits_intball2_gnc.common.utils.control_authority import (
    GNC,
    JAXA,
    NONE,
    UNKNOWN,
    judge_control_authority,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PATTERNS_YAML = REPO_ROOT / "eval" / "gazebo" / "configs" / "gazebo_verification_patterns.yaml"
GUIDANCE_LAUNCH = REPO_ROOT / "gnc_py" / "launch" / "guidance.launch.py"
CONTROL_LAUNCH = REPO_ROOT / "gnc_py" / "launch" / "control.launch.py"


class TestJudgeControlAuthorityDirectDuty:
    def test_default_mode_unchanged(self) -> None:
        assert judge_control_authority(True, 180.0, 0).authority == GNC
        assert judge_control_authority(True, 0.0, 0).authority == NONE
        assert judge_control_authority(False, 180.0, 0).authority == JAXA
        assert judge_control_authority(True, 0.0, 10).authority == JAXA
        assert judge_control_authority(True, None, 0).authority == UNKNOWN

    def test_direct_duty_active_judges_gnc_when_wrench_zero(self) -> None:
        verdict = judge_control_authority(
            node_present=True,
            wrench_rate_hz=0.0,
            ctl_status_type=0,
            duty_hz=42.0,
            expect_direct_duty=True,
        )
        assert verdict.authority == GNC
        assert "/ctl/duty 42.0 Hz" in verdict.detail

    def test_direct_duty_idle_when_no_duty_and_no_wrench(self) -> None:
        verdict = judge_control_authority(
            node_present=True,
            wrench_rate_hz=0.0,
            ctl_status_type=0,
            duty_hz=0.0,
            expect_direct_duty=True,
        )
        assert verdict.authority == NONE

    def test_direct_duty_jaxa_active_status_wins(self) -> None:
        verdict = judge_control_authority(
            node_present=True,
            wrench_rate_hz=0.0,
            ctl_status_type=10,
            duty_hz=42.0,
            expect_direct_duty=True,
        )
        assert verdict.authority == JAXA

    def test_direct_duty_unknown_when_neither_observed(self) -> None:
        verdict = judge_control_authority(
            node_present=True,
            wrench_rate_hz=None,
            ctl_status_type=0,
            duty_hz=0.0,
            expect_direct_duty=True,
        )
        assert verdict.authority == UNKNOWN


class TestWlsScenarioPresets:
    @pytest.mark.parametrize(
        "method,expected_flags",
        [
            ("replan_space_gcopter_wls", (False, 0.0)),
            ("replan_space_gcopter_wls_so3", (True, 0.0)),
            ("replan_space_gcopter_wls_delay", (False, sc.DELAY_ABLATION_S)),
            ("replan_gusto_x_wls", (False, 0.0)),
        ],
    )
    def test_wls_preset_control_parameters_and_explicit_resets(
        self, method: str, expected_flags: tuple[bool, float]
    ) -> None:
        assert method in sc.METHODS
        assert sc.requires_direct_duty(method) is True
        s = sc.Scenario(pattern="h2", method=method, speed_mps=0.24, max_depth_m=2.5)
        cp = sc.control_parameters(s)
        assert cp["trajectory_controller.trajectory_envelope_projection"] is True
        assert cp["trajectory_controller.trajectory_envelope_allocator_aware"] is False
        assert cp["trajectory_controller.so3_attitude_enabled"] is expected_flags[0]
        assert cp["trajectory_controller.delay_compensation_s"] == pytest.approx(expected_flags[1])
        assert "trajectory_controller.dob_enabled" not in cp
        assert "trajectory_controller.tracking_mpc_enabled" not in cp

    def test_replan_space_gcopter_and_v1_reset_step3_flags(self) -> None:
        assert sc.requires_direct_duty("replan_space_gcopter") is False
        assert sc.requires_direct_duty("replan_gcopter") is True
        assert sc.requires_direct_duty("replan_gcopter", v1_baseline=True) is False
        for method in sc.DIRECT_FORCE_METHODS:
            assert sc.requires_direct_duty(method) is False
        for method in ("replan_space_gcopter", "replan_gcopter"):
            s = sc.Scenario(pattern="h2", method=method, speed_mps=0.15, max_depth_m=2.5)
            cp = sc.control_parameters(s)
            assert cp["trajectory_controller.so3_attitude_enabled"] is False
            assert cp["trajectory_controller.delay_compensation_s"] == 0.0
            assert "trajectory_controller.dob_enabled" not in cp
            assert "trajectory_controller.tracking_mpc_enabled" not in cp

    def test_replan_gusto_x_wls_enables_clearance_flags(self) -> None:
        s = sc.Scenario(pattern="h2", method="replan_gusto_x_wls", speed_mps=0.15, max_depth_m=2.5)
        overrides = sc.method_parameters(s)[1]
        assert overrides["guidance.gusto_clearance_aware_astar"] is True
        assert overrides["guidance.gusto_clearance_preserving_shortcut"] is True

    def test_wls_methods_reject_look_at(self) -> None:
        with pytest.raises(ValueError, match="look_at"):
            sc.Scenario(
                pattern="h2",
                method="replan_space_gcopter_wls",
                speed_mps=0.15,
                attitude_mode="look_at",
                look_at_pos=(11.0, -5.0, 5.0),
            )

    def test_gusto_x_wls_speed_param(self) -> None:
        s = sc.Scenario(pattern="h2", method="replan_gusto_x_wls", speed_mps=0.24, max_depth_m=2.5)
        _, overrides = sc.method_parameters(s)
        assert overrides["guidance.trajectory_tracking_mode"] == "replan_gusto"
        assert overrides["guidance.gusto_local_max_vel"] == pytest.approx(0.24)
        assert overrides["guidance.safety_gatekeeper_enabled"] is True

    def test_wls_methods_map_to_valid_guidance_tracking_mode(self) -> None:
        for method in sc.REPLAN_SPACE_GCOPTER_WLS_METHODS:
            s = sc.Scenario(pattern="h2", method=method, speed_mps=0.15, max_depth_m=2.5)
            _, overrides = sc.method_parameters(s)
            assert overrides["guidance.trajectory_tracking_mode"] == "replan_space_gcopter"


class TestTrialSetupOptimalAllocCheck:
    def test_mismatch_raises_clear_error(self) -> None:
        s_wls = sc.Scenario(pattern="h2", method="replan_space_gcopter_wls", speed_mps=0.15, max_depth_m=2.5)
        with patch.object(trial_setup, "get_parameter", return_value=False):
            with pytest.raises(RuntimeError, match="control.launch.py"):
                trial_setup.check_optimal_alloc_mode(object(), s_wls)

    def test_matching_returns_actual_value(self) -> None:
        s_wls = sc.Scenario(pattern="h2", method="replan_space_gcopter_wls", speed_mps=0.15, max_depth_m=2.5)
        with patch.object(trial_setup, "get_parameter", return_value=True):
            assert trial_setup.check_optimal_alloc_mode(object(), s_wls) is True

        s_v1 = sc.Scenario(pattern="h2", method="replan_gcopter", speed_mps=0.15, max_depth_m=3.0)
        with patch.object(trial_setup, "get_parameter", return_value=True):
            assert trial_setup.check_optimal_alloc_mode(object(), s_v1) is True
        with patch.object(trial_setup, "get_parameter", return_value=False):
            assert trial_setup.check_optimal_alloc_mode(object(), s_v1, v1_baseline=True) is False


class TestVerificationPatternsYaml:
    def test_loads_expected_patterns(self) -> None:
        patterns = load_patterns(PATTERNS_YAML)
        assert {"gz_narrow_2h", "gz_patrol_1", "gz_cross_1"}.issubset(patterns.keys())
        for name in ("gz_narrow_2h", "gz_patrol_1", "gz_cross_1"):
            s = sc.Scenario(
                pattern=name,
                pattern_file=str(PATTERNS_YAML),
                method="replan_space_gcopter_wls",
                speed_mps=0.15,
                max_depth_m=2.5,
            )
            assert len(s.obstacles) >= 2


class TestControlTimingLogScan:
    def test_parse_control_timing_none_when_absent(self) -> None:
        assert parse_control_timing("jaxa-control: mode=HOLD (ok), /ctl/wrench msgs=10") is None

    def test_parse_control_timing_extracts_ctrl_and_mpc(self) -> None:
        log = (
            "[INFO] jaxa-control: mode=TRAJECTORY (ok), /ctl/duty msgs=80, held=0, "
            "ctrl_ms=1.20/2.50, mpc_ms=0.80/1.40\n"
            "[INFO] jaxa-control: mode=TRAJECTORY (ok), /ctl/duty msgs=80, held=0, "
            "ctrl_ms=1.60/4.10, mpc_ms=1.20/3.00\n"
        )
        res = parse_control_timing(log)
        assert res is not None
        assert res["ctrl_ms_avg"] == pytest.approx(1.40)
        assert res["ctrl_ms_max"] == pytest.approx(4.10)
        assert res["ctrl_samples"] == 2
        assert res["mpc_ms_avg"] == pytest.approx(1.00)
        assert res["mpc_ms_max"] == pytest.approx(3.00)
        assert res["mpc_samples"] == 2

    def test_scan_log_includes_control_timing(self, tmp_path: Path) -> None:
        log_file = tmp_path / "control.log"
        log_file.write_text(
            "[INFO] jaxa-control: mode=TRAJECTORY (ok), /ctl/duty msgs=40, ctrl_ms=0.90/1.80\n",
            encoding="utf-8",
        )
        scanned = scan_log(log_file)
        assert scanned["control_timing"] is not None
        assert scanned["control_timing"]["ctrl_ms_max"] == pytest.approx(1.80)


class TestLaunchOverrideParamsArg:
    @pytest.mark.parametrize("launch_path", [GUIDANCE_LAUNCH, CONTROL_LAUNCH])
    def test_declares_override_params_file(self, launch_path: Path) -> None:
        src = launch_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        assert tree is not None
        assert '"override_params_file"' in src
        assert 'default_value=""' in src



class TestControlConfigAndCrossPattern:
    def test_read_control_config_stage_c_and_stage_b(self) -> None:
        from eval.gazebo.run_trial import read_control_config

        cfg_c = read_control_config(
            None,
            applied_params={
                "control.optimal_thrust_allocation_enabled": True,
                "control.direct_fan_duty_topic": "/ctl/duty",
                "trajectory_controller.trajectory_envelope_projection": True,
                "trajectory_controller.trajectory_envelope_rho": 0.98,
                "trajectory_controller.trajectory_envelope_torque_rho": 0.72,
                "trajectory_controller.trajectory_envelope_allocator_aware": False,
            },
        )
        assert cfg_c["output_topic"] == "/ctl/duty"
        assert cfg_c["optimal_thrust_allocation_enabled"] is True
        assert cfg_c["direct_fan_duty_topic"] == "/ctl/duty"
        assert cfg_c["trajectory_envelope_allocator_aware"] is False

        cfg_b = read_control_config(
            None,
            applied_params={
                "control.optimal_thrust_allocation_enabled": False,
                "control.direct_fan_duty_topic": "/ctl/duty",
                "trajectory_controller.trajectory_envelope_projection": True,
                "trajectory_controller.trajectory_envelope_rho": 0.98,
                "trajectory_controller.trajectory_envelope_torque_rho": 0.98,
                "trajectory_controller.trajectory_envelope_allocator_aware": False,
            },
        )
        assert cfg_b["output_topic"] == "/ctl/wrench"
        assert cfg_b["optimal_thrust_allocation_enabled"] is False

    def test_gz_cross_1_dynamic_crossing_trigger_params(self) -> None:
        import yaml

        pat_path = Path(__file__).resolve().parents[1] / "configs" / "gazebo_verification_patterns.yaml"
        data = yaml.safe_load(pat_path.read_text(encoding="utf-8"))
        gz_cross = data["patterns"]["gz_cross_1"]
        dyn = next(o for o in gz_cross if o["slot"] == "dyn_cross_1")
        assert float(dyn["motion"]["trigger"]["within_m"]) == pytest.approx(1.1)
        assert float(dyn["motion"]["speed_mps"]) == pytest.approx(0.07)
        assert dyn["motion"]["loop"] is True


class TestStageCFlagIsolationAndV1BaselineOverride:
    @pytest.mark.parametrize(
        "method",
        [
            "replan_gcopter",
            "replan_gusto",
            "replan_scvx",
            "replan_minco",
            "replan_rrt_star",
            "direct_ipc",
            "direct_dial_mpc",
            "static_minco",
            "static_min_snap",
        ],
    )
    def test_non_replan_space_gcopter_methods_disable_stage_c_flags(self, method: str) -> None:
        s = sc.Scenario(pattern="h2", method=method, speed_mps=0.15, max_depth_m=3.0)
        _, overrides = sc.method_parameters(s)
        assert overrides["guidance.safety_gatekeeper_enabled"] is False
        assert overrides["guidance.smooth_low_speed_heading"] is False
        assert overrides["guidance.fov_alignment_enabled"] is False
        assert overrides["guidance.braking_cap_enabled"] is False
        if method == "replan_gusto":
            assert overrides["guidance.gusto_clearance_aware_astar"] is False
            assert overrides["guidance.gusto_clearance_preserving_shortcut"] is False
        if method == "replan_scvx":
            assert overrides["guidance.scvx_clearance_aware_astar"] is False
            assert overrides["guidance.scvx_clearance_preserving_shortcut"] is False

    def test_v1_baseline_override_yaml_restores_v1_defaults(self) -> None:
        import yaml

        v1_path = REPO_ROOT / "gnc_py" / "config" / "v1_baseline_override.yaml"
        assert v1_path.is_file()
        data = yaml.safe_load(v1_path.read_text(encoding="utf-8"))["/**"]["ros__parameters"]
        g = data["guidance"]
        assert g["esdf_startup_load"] is False
        assert g["obstacle_grid_separate_inflation"] is False
        assert g["safety_gatekeeper_enabled"] is False
        assert g["smooth_low_speed_heading"] is False
        assert g["fov_alignment_enabled"] is False
        assert g["braking_cap_enabled"] is False
        assert g["depth"]["wall_gate_enabled"] is False
        assert g["depth"]["init_unknown"] is False
        assert float(g["depth"]["ttl_s"]) == 0.0
        assert float(g["depth"]["max_range"]) == pytest.approx(3.0)
        assert data["control"]["optimal_thrust_allocation_enabled"] is False
        assert data["trajectory_controller"]["trajectory_envelope_projection"] is False

    @pytest.mark.parametrize(
        "method",
        [
            "replan_gcopter",
            "replan_minco",
            "replan_rrt_star",
            "replan_gusto",
            "replan_scvx",
            "direct_ipc",
            "direct_dial_mpc",
        ],
    )
    def test_trial_setup_static_check_covers_v1_baselines_and_hints_v1_override(
        self, method: str
    ) -> None:
        assert method in trial_setup.PHASE1A_STATIC_PARAMS_BY_METHOD
        s = sc.Scenario(pattern="h2", method=method, speed_mps=0.15, max_depth_m=3.0)
        stage_c_vals = {
            "guidance.esdf_startup_load": True,
            "guidance.obstacle_grid_separate_inflation": True,
            "guidance.depth.wall_gate_enabled": True,
            "guidance.depth.init_unknown": True,
            "guidance.depth.ttl_s": 4.5,
            "guidance.depth.max_range": 2.5,
        }
        with patch.object(trial_setup, "get_parameter", side_effect=lambda _n, _t, k: stage_c_vals[k]):
            with pytest.raises(RuntimeError, match="v1_baseline_override.yaml"):
                trial_setup.check_static_phase1a_params(object(), s)
        v1_vals = {
            "guidance.esdf_startup_load": False,
            "guidance.obstacle_grid_separate_inflation": False,
            "guidance.depth.wall_gate_enabled": False,
            "guidance.depth.init_unknown": False,
            "guidance.depth.ttl_s": 0.0,
            "guidance.depth.max_range": 3.0,
        }
        with patch.object(trial_setup, "get_parameter", side_effect=lambda _n, _t, k: v1_vals[k]):
            rb = trial_setup.check_static_phase1a_params(object(), s)
            assert rb["guidance.esdf_startup_load"] is False

    def test_pillar2_yaml_and_replan_space_gcopter_wiring(self) -> None:
        import yaml

        gnc_cfg = yaml.safe_load(
            (REPO_ROOT / "gnc_py" / "config" / "gnc_params.yaml").read_text(encoding="utf-8")
        )["/**"]["ros__parameters"]["guidance"]
        rx_cfg = yaml.safe_load(
            (REPO_ROOT / "gnc_py" / "config" / "replan_space_gcopter_override.yaml").read_text(encoding="utf-8")
        )["/**"]["ros__parameters"]["guidance"]
        assert gnc_cfg["fov_alignment_enabled"] is True
        assert gnc_cfg["braking_cap_enabled"] is True
        assert rx_cfg["fov_alignment_enabled"] is True
        assert rx_cfg["braking_cap_enabled"] is True

        s_rx = sc.Scenario(pattern="h2", method="replan_space_gcopter_wls", speed_mps=0.15, max_depth_m=3.0)
        _, ov_rx = sc.method_parameters(s_rx)
        assert ov_rx["guidance.fov_alignment_enabled"] is True
        assert ov_rx["guidance.braking_cap_enabled"] is True

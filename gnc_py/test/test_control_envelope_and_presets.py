"""Phase 1B unit tests: TRAJECTORY/HOLD 24-facet projection, integrator freeze,
default-OFF bit-for-bit parity, physical envelope cleanup, replan_space_gcopter vs replan_gcopter
presets, trial_setup /jaxa_control_node application, and eval/headless metrics.
"""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import yaml

from sobits_intball2_gnc.common.dynamics.wrench_envelope import (
    _parse_allocator_params,
    project_force_to_wrench_envelope,
    project_force_to_wrench_envelope_with_alpha,
    project_wrench_for_allocator,
    wrench_envelope_halfspaces,
    wrench_usage,
)
from sobits_intball2_gnc.control.controllers.jaxa_control_params import (
    extract_thrust_allocator_params,
    load_jaxa_control,
    make_thrust_allocator,
)
from sobits_intball2_gnc.control.allocators.thrust_allocator import ThrustAllocator
from sobits_intball2_gnc.control.controllers.tracking_controller import JaxaTrackingController
from sobits_intball2_gnc.guidance.executor.planning_context import PlanningContext
from sobits_intball2_gnc.guidance.executor.replan_local_builders import (
    _build_gcopter_config,
)
from sobits_intball2_gnc.guidance.executor.tracker_builder import (
    DEFAULT_TRACKER_BUILDERS,
    TRAJECTORY_TRACKING_MODES,
    TrackerBuilder,
)
from sobits_intball2_gnc.guidance.guidance_params import GUIDANCE_PARAM_DEFAULTS

REPO_ROOT = Path(__file__).resolve().parents[2]
GNC_PARAMS_YAML = REPO_ROOT / "gnc_py" / "config" / "gnc_params.yaml"
REPLAN_SPACE_GCOPTER_YAML = REPO_ROOT / "gnc_py" / "config" / "replan_space_gcopter_override.yaml"

Q0 = [0.0, 0.0, 0.0, 1.0]
G0 = [0.0, 0.0, 0.0]


def _load_physical_envelope():
    with GNC_PARAMS_YAML.open("r", encoding="utf-8") as f:
        ta = yaml.safe_load(f)["/**"]["ros__parameters"]["thrust_allocator"]
    fan_pos = np.asarray(ta["fan_positions"], dtype=float).reshape(-1, 3)
    fan_vec = np.asarray(ta["fan_vectors"], dtype=float).reshape(-1, 3)
    cg = np.asarray(ta["cg"], dtype=float)
    fj_max = float(ta["fj_max"])
    alloc = ThrustAllocator(fan_positions=fan_pos, fan_vectors=fan_vec, cg=cg, fj_max=fj_max)
    return wrench_envelope_halfspaces(alloc.A, fj_max, safety_margin=1.0)


class _MirrorPositionController:
    """Pure-Python mirror of C++ JaxaPositionController with freeze_integral support."""

    def __init__(self, mass: float = 3.216, kp: float = 0.6, ki: float = 0.05, kd: float = 1.1):
        self.mass = mass
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.s = np.zeros(3, dtype=float)
        self.ts: float | None = None
        self.freeze_integral = False
        self.freeze_history: list[bool] = []

    def reset(self) -> None:
        self.s = np.zeros(3, dtype=float)
        self.ts = None
        self.freeze_integral = False

    def set_freeze_integral(self, freeze: bool) -> None:
        self.freeze_integral = bool(freeze)
        self.freeze_history.append(self.freeze_integral)

    def force_command(self, t, r, v, q, r_ref, v_ref, a_ref):
        r_err = np.asarray(r_ref, dtype=float) - np.asarray(r, dtype=float)
        v_err = np.asarray(v_ref, dtype=float) - np.asarray(v, dtype=float)
        a_ref_arr = np.asarray(a_ref, dtype=float)
        if self.ts is not None:
            dt = float(t) - self.ts
            if dt > 0.0 and not self.freeze_integral:
                self.s = self.s + r_err * dt
        self.ts = float(t)
        f = self.mass * (a_ref_arr + self.kp * r_err + self.ki * self.s + self.kd * v_err)
        return f.tolist()


class _FixedAttitudeController:
    def __init__(self, torque=(0.0, 0.0, 0.0)):
        self._torque = [float(x) for x in torque]

    def torque_command(self, q, w, q_ref, w_ref):
        return list(self._torque)


def _setpoint(p):
    return {"p_des": list(p), "v_des": G0, "a_des": G0, "q_des": Q0, "omega_des": G0}


# ---------------------------------------------------------------------------
# (a) TRAJECTORY & HOLD 24-facet projection keeps output strictly inside
#     physical H @ w <= rho_ctl * g
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["TRAJECTORY", "HOLD"])
def test_trajectory_and_hold_projection_respects_physical_envelope(mode: str):
    H, g = _load_physical_envelope()
    rho = 0.98
    pos_ctl = _MirrorPositionController(kp=2.0, ki=0.2, kd=1.0)
    # Non-trivial attitude torque that narrows remaining force polytope
    att_ctl = _FixedAttitudeController(torque=(0.001, -0.001, 0.002))
    ctl = JaxaTrackingController(
        pos_ctl,
        att_ctl,
        wrench_envelope=(H, g),
        trajectory_envelope_projection=True,
        trajectory_envelope_rho=rho,
    )

    # First tick initializes TF state
    ctl.step(1.0, ([0.0, 0.0, 0.0], Q0, 1.0), G0, None, None)

    if mode == "TRAJECTORY":
        # Large position error -> raw force >> physical fan envelope
        f_out, t_out = ctl.step(
            1.02, ([0.0, 0.0, 0.0], Q0, 1.02), G0, _setpoint([1.0, 0.8, -0.6]), 1.02
        )
        assert ctl.mode.name == "TRAJECTORY"
    else:
        ctl.set_checkpoints([([1.0, 0.8, -0.6], Q0)])
        f_out, t_out = ctl.step(1.02, ([0.0, 0.0, 0.0], Q0, 1.02), G0, None, None)
        assert ctl.mode.name == "HOLD"

    w = np.concatenate([np.asarray(f_out, dtype=float), np.asarray(t_out, dtype=float)])
    assert np.all(H @ w <= rho * g + 1e-9), f"Violated H @ w <= rho * g: max={(H @ w - rho * g).max()}"
    assert wrench_usage(H, g, w) <= rho + 1e-6

    diag = ctl.projection_diagnostics()
    assert ctl.trajectory_envelope_projection is True
    assert ctl.trajectory_envelope_rho == pytest.approx(rho)
    assert diag["proj_steps"] >= 1
    assert diag["proj_triggered"] >= 1
    assert diag["proj_rate"] > 0.0
    assert diag["last_alpha"] < 1.0
    assert diag["wrench_usage_max"] <= rho + 1e-6


def test_project_force_to_wrench_envelope_with_alpha_consistency():
    H, g = _load_physical_envelope()
    f_raw = np.array([0.8, -0.5, 0.4], dtype=float)
    tau = np.array([0.0005, 0.0005, 0.001], dtype=float)
    f_proj, alpha = project_force_to_wrench_envelope_with_alpha(f_raw, tau, H, g * 0.98)
    f_legacy = project_force_to_wrench_envelope(f_raw, tau, H, g * 0.98)
    assert np.allclose(f_proj, f_legacy, atol=1e-12)
    assert 0.0 < alpha < 1.0
    assert np.linalg.norm(f_proj) > 0.0
    assert np.allclose(f_proj, alpha * f_raw, atol=1e-12)
    w = np.concatenate([f_proj, tau])
    assert np.all(H @ w <= 0.98 * g + 1e-9)


def test_jaxa_control_chain_projection_on_vs_off():
    cpp = pytest.importorskip("sobits_intball2_gnc_cpp")
    assert hasattr(cpp, "JaxaPositionController")
    from eval.headless.core.defaults import JaxaControlChain, load_defaults

    ssot = load_defaults(REPO_ROOT)
    rho = 0.98
    chain_off = JaxaControlChain(ssot, trajectory_envelope_projection=False, trajectory_envelope_rho=rho)
    chain_on = JaxaControlChain(ssot, trajectory_envelope_projection=True, trajectory_envelope_rho=rho)

    p0 = np.zeros(3, dtype=np.float64)
    v0 = np.zeros(3, dtype=np.float64)
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    w0 = np.zeros(3, dtype=np.float64)
    p_far = np.array([1.2, -0.9, 0.7], dtype=np.float64)

    # First tick initializes timestamps; second tick has large position error -> saturates envelope
    for t in (0.0, 0.02):
        out_off = chain_off.step(t, p0, v0, q0, w0, p_far, v0, q0)
        out_on = chain_on.step(t, p0, v0, q0, w0, p_far, v0, q0)

    assert out_off["proj_alpha"] == pytest.approx(1.0)
    assert out_off["proj_triggered"] is False
    assert chain_off.pos_ctl.freeze_integral is False

    assert 0.0 < out_on["proj_alpha"] < 1.0
    assert out_on["proj_triggered"] is True
    assert chain_on.pos_ctl.freeze_integral is True
    assert np.linalg.norm(out_on["force_body_cmd"]) > 0.0
    assert np.linalg.norm(out_on["force_body_cmd"]) < np.linalg.norm(out_off["force_body_cmd"])
    w_on = np.concatenate([out_on["force_body_cmd"], out_on["torque_body_cmd"]])
    assert np.all(ssot.wrench_H @ w_on <= rho * ssot.wrench_g + 1e-9)


def test_cpp_jaxa_position_controller_set_freeze_integral():
    cpp = pytest.importorskip("sobits_intball2_gnc_cpp")
    pos_ctl = cpp.JaxaPositionController(mass=3.216, kp=0.6, ki=0.5, kd=0.0, fi_max=10.0)
    assert pos_ctl.freeze_integral is False

    pos_ctl.force_command(0.00, [0.0, 0.0, 0.0], G0, Q0, [1.0, 0.0, 0.0], G0, G0)
    pos_ctl.force_command(0.10, [0.0, 0.0, 0.0], G0, Q0, [1.0, 0.0, 0.0], G0, G0)
    integ_after_run = list(pos_ctl.integral)
    assert abs(integ_after_run[0]) > 0.0

    pos_ctl.set_freeze_integral(True)
    assert pos_ctl.freeze_integral is True
    pos_ctl.force_command(0.20, [0.0, 0.0, 0.0], G0, Q0, [1.0, 0.0, 0.0], G0, G0)
    assert np.allclose(pos_ctl.integral, integ_after_run, atol=1e-12)

    pos_ctl.set_freeze_integral(False)
    assert pos_ctl.freeze_integral is False
    pos_ctl.force_command(0.30, [0.0, 0.0, 0.0], G0, Q0, [1.0, 0.0, 0.0], G0, G0)
    assert abs(pos_ctl.integral[0]) > abs(integ_after_run[0])


# ---------------------------------------------------------------------------
# (b) Integrator freezes when alpha < 1.0 and resumes when alpha == 1.0
# ---------------------------------------------------------------------------
def test_integrator_freezes_when_projection_triggers_and_unfreezes_when_clear():
    H, g = _load_physical_envelope()
    pos_ctl = _MirrorPositionController(kp=2.0, ki=0.5, kd=0.0)
    att_ctl = _FixedAttitudeController(torque=(0.0, 0.0, 0.0))
    ctl = JaxaTrackingController(
        pos_ctl,
        att_ctl,
        wrench_envelope=(H, g),
        trajectory_envelope_projection=True,
        trajectory_envelope_rho=0.98,
    )

    # Tick 0: init at origin
    ctl.step(1.00, ([0.0, 0.0, 0.0], Q0, 1.00), G0, None, None)

    # Tick 1: large error -> saturates -> alpha < 1 -> freeze_integral becomes True
    ctl.step(1.02, ([0.0, 0.0, 0.0], Q0, 1.02), G0, _setpoint([1.5, 0.0, 0.0]), 1.02)
    assert pos_ctl.freeze_integral is True
    s_after_sat1 = pos_ctl.s.copy()

    # Tick 2: still large error -> because freeze_integral was True, s MUST NOT grow
    ctl.step(1.04, ([0.0, 0.0, 0.0], Q0, 1.04), G0, _setpoint([1.5, 0.0, 0.0]), 1.04)
    assert pos_ctl.freeze_integral is True
    assert np.array_equal(pos_ctl.s, s_after_sat1)

    # Tick 3: tiny error -> unsaturated -> alpha == 1 -> freeze_integral resets to False
    ctl.step(1.06, ([0.0, 0.0, 0.0], Q0, 1.06), G0, _setpoint([0.001, 0.0, 0.0]), 1.06)
    assert pos_ctl.freeze_integral is False

    # Tick 4: tiny error again -> integral now advances normally
    s_before_resume = pos_ctl.s.copy()
    ctl.step(1.08, ([0.0, 0.0, 0.0], Q0, 1.08), G0, _setpoint([0.001, 0.0, 0.0]), 1.08)
    assert pos_ctl.s[0] > s_before_resume[0]


# ---------------------------------------------------------------------------
# (c) Default OFF matches v1.0 unprojected output bit-for-bit
# ---------------------------------------------------------------------------
def test_default_off_matches_v1_unprojected_bit_for_bit():
    H, g = _load_physical_envelope()
    pos_v1 = _MirrorPositionController(kp=2.0, ki=0.2, kd=1.0)
    pos_default = _MirrorPositionController(kp=2.0, ki=0.2, kd=1.0)
    att = _FixedAttitudeController(torque=(0.001, -0.001, 0.002))

    # v1.0 style: no wrench_envelope passed at all
    ctl_v1 = JaxaTrackingController(pos_v1, att)
    # Phase 1B with envelope wired, but default trajectory_envelope_projection=False
    ctl_default = JaxaTrackingController(pos_default, att, wrench_envelope=(H, g))

    steps = [
        (1.00, ([0.0, 0.0, 0.0], Q0, 1.00), None, None),
        (1.02, ([0.0, 0.0, 0.0], Q0, 1.02), _setpoint([1.0, 0.5, -0.4]), 1.02),
        (1.04, ([0.02, 0.01, -0.01], Q0, 1.04), _setpoint([1.0, 0.5, -0.4]), 1.04),
        (1.50, ([0.05, 0.02, -0.02], Q0, 1.50), None, None),  # HOLD mode
    ]
    for t, pose, sp, sp_t in steps:
        f1, t1 = ctl_v1.step(t, pose, G0, sp, sp_t)
        f2, t2 = ctl_default.step(t, pose, G0, sp, sp_t)
        assert np.array_equal(np.asarray(f1), np.asarray(f2))
        assert np.array_equal(np.asarray(t1), np.asarray(t2))

    assert pos_default.freeze_history == []
    diag = ctl_default.projection_diagnostics()
    assert ctl_default.trajectory_envelope_projection is False
    assert diag["proj_triggered"] == 0


# ---------------------------------------------------------------------------
# (d) replan_space_gcopter vs replan_gcopter preset loading (YAML, TrackerBuilder, Gazebo, Headless)
# ---------------------------------------------------------------------------
def test_gnc_params_yaml_defaults_all_phase1_off_and_replan_space_gcopter_override_enables():
    with GNC_PARAMS_YAML.open("r", encoding="utf-8") as f:
        base = yaml.safe_load(f)["/**"]["ros__parameters"]
    with REPLAN_SPACE_GCOPTER_YAML.open("r", encoding="utf-8") as f:
        ovr = yaml.safe_load(f)["/**"]["ros__parameters"]

    g_base = base["guidance"]
    tc_base = base["trajectory_controller"]
    # gnc_params.yaml defaults to Stage C (replan_space_gcopter_wls + WLS-QP /ctl/duty)
    assert g_base["trajectory_tracking_mode"] == "replan_space_gcopter"
    assert g_base["gcopter_use_physical_stop_envelope"] is True
    assert g_base["gcopter_strict_hold_clearance"] is True
    assert g_base["gcopter_rho_stop"] == pytest.approx(0.88)
    assert g_base["esdf_startup_load"] is True
    assert g_base["obstacle_grid_separate_inflation"] is True
    assert float(g_base["obstacle_grid_static_inflation"]) == pytest.approx(0.18)
    assert g_base["depth"]["wall_gate_enabled"] is True
    assert tc_base["trajectory_envelope_projection"] is True
    assert tc_base["trajectory_envelope_rho"] == pytest.approx(0.98)
    assert tc_base["trajectory_envelope_torque_rho"] == pytest.approx(0.72)
    assert tc_base["trajectory_envelope_allocator_aware"] is False

    # Matching in-code defaults in guidance_params.py (SSOT parity with gnc_params.yaml)
    assert GUIDANCE_PARAM_DEFAULTS["guidance.gcopter_use_physical_stop_envelope"] is True
    assert GUIDANCE_PARAM_DEFAULTS["guidance.gcopter_strict_hold_clearance"] is True
    assert GUIDANCE_PARAM_DEFAULTS["guidance.esdf_startup_load"] is True
    assert GUIDANCE_PARAM_DEFAULTS["guidance.obstacle_grid_separate_inflation"] is True
    assert GUIDANCE_PARAM_DEFAULTS["guidance.depth.wall_gate_enabled"] is True

    # replan_space_gcopter_override.yaml turns Phase 1 features ON
    g_ovr = ovr["guidance"]
    tc_ovr = ovr["trajectory_controller"]
    assert g_ovr["trajectory_tracking_mode"] == "replan_space_gcopter"
    assert g_ovr["gcopter_use_physical_stop_envelope"] is True
    assert g_ovr["gcopter_strict_hold_clearance"] is True
    assert g_ovr["esdf_startup_load"] is True
    assert g_ovr["obstacle_grid_separate_inflation"] is True
    assert g_ovr["depth"]["wall_gate_enabled"] is True
    assert tc_ovr["trajectory_envelope_projection"] is True
    assert tc_ovr["trajectory_envelope_rho"] == pytest.approx(0.98)
    assert tc_ovr["trajectory_envelope_torque_rho"] == pytest.approx(0.72)
    assert tc_ovr["trajectory_envelope_allocator_aware"] is True


def test_tracker_builder_replan_space_gcopter_vs_replan_gcopter_config(monkeypatch):
    import sys
    import types

    assert "replan_space_gcopter" in DEFAULT_TRACKER_BUILDERS
    assert "replan_space_gcopter" in TRAJECTORY_TRACKING_MODES

    if "sobits_intball2_gnc_cpp" not in sys.modules:
        monkeypatch.setitem(sys.modules, "sobits_intball2_gnc_cpp", types.ModuleType("sobits_intball2_gnc_cpp"))

    cfg_v1 = _build_gcopter_config({"sfc_backend": "box"})
    assert cfg_v1.use_physical_stop_envelope is False
    assert cfg_v1.strict_hold_clearance is False

    cfg_v2 = _build_gcopter_config(
        {
            "sfc_backend": "box",
            "use_physical_stop_envelope": True,
            "rho_stop": 0.88,
            "strict_hold_clearance": True,
        }
    )
    assert cfg_v2.use_physical_stop_envelope is True
    assert cfg_v2.rho_stop == pytest.approx(0.88)
    assert cfg_v2.strict_hold_clearance is True

    # PlanningContext carries physical_wrench_envelope separately from nominal wrench_envelope
    H, g = _load_physical_envelope()
    ctx = PlanningContext(
        p0=[0.0, 0.0, 0.0],
        q0=Q0,
        p_target=[1.0, 0.0, 0.0],
        wrench_envelope=(H, g * 0.7),
        physical_wrench_envelope=(H, g),
        wrench_envelope_safety_margin=0.7,
    )
    assert np.allclose(ctx.physical_wrench_envelope[1], g)
    assert np.allclose(ctx.wrench_envelope[1], g * 0.7)


def test_gazebo_scenario_and_trial_setup_control_node_params(monkeypatch):
    import sys
    import types

    from eval.gazebo.core.scenario import (
        METHODS,
        Scenario,
        control_parameters,
        method_parameters,
    )
    if "eval.gazebo.ros.params" not in sys.modules:
        stub_params = types.ModuleType("eval.gazebo.ros.params")
        stub_params.get_parameter = lambda *a, **kw: None
        stub_params.set_parameters = lambda *a, **kw: None
        monkeypatch.setitem(sys.modules, "eval.gazebo.ros.params", stub_params)
    from eval.gazebo.ros import trial_setup

    assert "replan_space_gcopter" in METHODS
    sc_x = Scenario("a", "replan_space_gcopter", 0.15)
    sc_v1 = Scenario("a", "replan_gcopter", 0.15)

    mp_x = method_parameters(sc_x)[1]
    assert mp_x["guidance.trajectory_tracking_mode"] == "replan_space_gcopter"
    assert mp_x["guidance.gcopter_use_physical_stop_envelope"] is True
    assert mp_x["guidance.gcopter_rho_stop"] == pytest.approx(0.88)
    assert mp_x["guidance.gcopter_strict_hold_clearance"] is True

    mp_v1 = method_parameters(sc_v1)[1]
    assert mp_v1["guidance.trajectory_tracking_mode"] == "replan_gcopter"
    assert mp_v1["guidance.gcopter_use_physical_stop_envelope"] is False
    assert mp_v1["guidance.gcopter_strict_hold_clearance"] is False

    cp_x = control_parameters(sc_x)
    assert cp_x["trajectory_controller.trajectory_envelope_projection"] is True
    assert cp_x["trajectory_controller.trajectory_envelope_rho"] == pytest.approx(0.98)
    assert cp_x["trajectory_controller.trajectory_envelope_torque_rho"] == pytest.approx(0.72)
    assert cp_x["trajectory_controller.trajectory_envelope_allocator_aware"] is True

    cp_v1 = control_parameters(sc_v1)
    assert cp_v1["trajectory_controller.trajectory_envelope_projection"] is False
    assert cp_v1["trajectory_controller.trajectory_envelope_torque_rho"] == pytest.approx(0.0)
    assert cp_v1["trajectory_controller.trajectory_envelope_allocator_aware"] is False

    # Verify trial_setup.apply_method verifies static Phase 1A params and applies /guidance_node + /jaxa_control_node
    stored: dict[tuple[str, str], object] = {
        (trial_setup.GUIDANCE_NODE, "guidance.esdf_startup_load"): True,
        (trial_setup.GUIDANCE_NODE, "guidance.obstacle_grid_separate_inflation"): True,
        (trial_setup.GUIDANCE_NODE, "guidance.depth.wall_gate_enabled"): True,
        (trial_setup.GUIDANCE_NODE, "guidance.depth.ttl_s"): 4.5,
        (trial_setup.GUIDANCE_NODE, "guidance.depth.max_range"): 2.5,
        (trial_setup.GUIDANCE_NODE, "guidance.depth.init_unknown"): True,
        (trial_setup.CONTROL_NODE, trial_setup.OPTIMAL_ALLOC_PARAM): False,
    }

    def fake_set(node, target_node, values):
        for k, v in values.items():
            stored[(target_node, k)] = v

    def fake_get(node, target_node, name):
        return stored[(target_node, name)]

    with mock.patch.object(trial_setup, "set_parameters", side_effect=fake_set), mock.patch.object(
        trial_setup, "get_parameter", side_effect=fake_get
    ):
        applied = trial_setup.apply_method(object(), sc_x)

    assert applied["guidance.trajectory_tracking_mode"] == "replan_space_gcopter"
    assert applied["guidance.esdf_startup_load"] is True
    assert applied["guidance.obstacle_grid_separate_inflation"] is True
    assert applied["guidance.depth.wall_gate_enabled"] is True
    assert applied["trajectory_controller.trajectory_envelope_projection"] is True
    assert applied["trajectory_controller.trajectory_envelope_rho"] == pytest.approx(0.98)
    assert applied["trajectory_controller.trajectory_envelope_torque_rho"] == pytest.approx(0.72)
    assert applied["trajectory_controller.trajectory_envelope_allocator_aware"] is True
    assert (trial_setup.CONTROL_NODE, "trajectory_controller.trajectory_envelope_projection") in stored
    assert stored[(trial_setup.CONTROL_NODE, "trajectory_controller.trajectory_envelope_torque_rho")] == pytest.approx(0.72)
    assert stored[(trial_setup.CONTROL_NODE, "trajectory_controller.trajectory_envelope_allocator_aware")] is True

    # Mismatched static Phase 1A config must raise RuntimeError (replan_gcopter on replan_space_gcopter node)
    with mock.patch.object(trial_setup, "set_parameters", side_effect=fake_set), mock.patch.object(
        trial_setup, "get_parameter", side_effect=fake_get
    ):
        with pytest.raises(RuntimeError, match="static Phase 1A parameter mismatch"):
            trial_setup.apply_method(object(), sc_v1)

    # Matching v1 static Phase 1A config applies default-OFF control params including new 2 params
    stored_v1: dict[tuple[str, str], object] = {
        (trial_setup.GUIDANCE_NODE, "guidance.esdf_startup_load"): False,
        (trial_setup.GUIDANCE_NODE, "guidance.obstacle_grid_separate_inflation"): False,
        (trial_setup.GUIDANCE_NODE, "guidance.depth.wall_gate_enabled"): False,
        (trial_setup.GUIDANCE_NODE, "guidance.depth.ttl_s"): 0.0,
        (trial_setup.GUIDANCE_NODE, "guidance.depth.max_range"): 3.0,
        (trial_setup.GUIDANCE_NODE, "guidance.depth.init_unknown"): False,
        (trial_setup.CONTROL_NODE, trial_setup.OPTIMAL_ALLOC_PARAM): True,
    }
    with mock.patch.object(
        trial_setup,
        "set_parameters",
        side_effect=lambda _n, target, vals: stored_v1.update({(target, k): v for k, v in vals.items()}),
    ), mock.patch.object(
        trial_setup,
        "get_parameter",
        side_effect=lambda _n, target, name: stored_v1[(target, name)],
    ):
        applied_v1 = trial_setup.apply_method(object(), sc_v1)
    assert applied_v1["trajectory_controller.trajectory_envelope_projection"] is False
    assert applied_v1["trajectory_controller.trajectory_envelope_torque_rho"] == pytest.approx(0.0)
    assert applied_v1["trajectory_controller.trajectory_envelope_allocator_aware"] is False
    assert stored_v1[(trial_setup.CONTROL_NODE, "trajectory_controller.trajectory_envelope_torque_rho")] == pytest.approx(0.0)
    assert stored_v1[(trial_setup.CONTROL_NODE, "trajectory_controller.trajectory_envelope_allocator_aware")] is False


def test_headless_metrics_new_phase1b_fields():
    from eval.headless.core.metrics import compute_trial_metrics

    H, g = _load_physical_envelope()

    class _DummySsot:
        wrench_H = H
        wrench_g = g
        max_vel_mps = 0.15
        main_camera = type("Cam", (), {"forward_axis": np.array([1.0, 0.0, 0.0])})()

    class _DummyEsdf:
        def query_batch(self, pts):
            return np.full(len(pts), 0.55, dtype=float)

    n = 10
    t = np.linspace(0.0, 0.18, n)
    pos = np.zeros((n, 3))
    vel = np.zeros((n, 3))
    quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (n, 1))
    omega = np.zeros((n, 3))
    f_cmd = np.full((n, 3), 0.02)
    tau_cmd = np.zeros((n, 3))
    f_act = np.full((n, 3), 0.015)
    tau_act = np.zeros((n, 3))
    duties = np.full((n, 8), 0.2)

    m = compute_trial_metrics(
        t=t,
        pos=pos,
        vel=vel,
        quat=quat,
        omega=omega,
        pos_des=pos,
        q_des=quat,
        force_body_cmd=f_cmd,
        torque_body_cmd=tau_cmd,
        duties=duties,
        goal=np.zeros(3),
        ssot=_DummySsot(),
        esdf=_DummyEsdf(),
        obstacles=(),
        force_body_act=f_act,
        torque_body_act=tau_act,
        proj_alpha_lt1_count=3,
        proj_step_count=10,
        n_relaxed_total=2,
        n_relaxed_by_layer={"corridor": 1, "minco": 1},
        wall_gate_blocked=4,
        wall_gate_total=20,
        emergency_brake_dwell_s=0.4,
    )
    assert m["min_wall_clearance_m"] == pytest.approx(0.45)
    assert m["min_human_clearance_m"] is None
    assert m["actual_wrench_usage_p95"] is not None
    assert m["actual_wrench_usage_max"] is not None
    assert m["proj_alpha_lt1_count"] == 3
    assert m["proj_alpha_lt1_rate"] == pytest.approx(0.3)
    assert m["n_relaxed_total"] == 2
    assert m["n_relaxed_by_layer"] == {"corridor": 1, "minco": 1}
    assert m["wall_gate_blocked"] == 4
    assert m["wall_gate_total"] == 20
    assert m["wall_gate_block_rate"] == pytest.approx(0.2)
    assert m["emergency_brake_dwell_s"] == pytest.approx(0.4)


# ---------------------------------------------------------------------------
# (e) Audit BLOCKER-2 / BLOCKER-3 / BLOCKER-4 regression tests
# ---------------------------------------------------------------------------
def test_blocker2_and_blocker4_replan_space_gcopter_defaults_and_depth_inflation(monkeypatch):
    from sobits_intball2_gnc.guidance.executor import tracker_builder as tb

    captured: dict[str, object] = {}

    class _FakePlanner:
        def __init__(
            self,
            route,
            grid,
            depth_bounds,
            wrench_envelope,
            mass,
            inertia,
            *,
            v_max=0.15,
            depth_inflation=0.0,
            config=None,
            physical_wrench_envelope=None,
        ):
            captured["depth_inflation"] = depth_inflation
            captured["config"] = config
            captured["physical_wrench_envelope"] = physical_wrench_envelope

    class _FakeTracker:
        last_replan_solve_seconds = 0.01

        def __init__(self, *args, **kwargs):
            pass

    class _FakeObsMap:
        uses_depth = True
        grid = object()
        depth_bounds = ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        inflation = 0.25
        depth_inflation = 0.275

    H, g = _load_physical_envelope()
    ctx = PlanningContext(
        p0=[0.0, 0.0, 0.0],
        q0=Q0,
        p_target=[1.0, 0.0, 0.0],
        attitude_mode="face_travel",
        reference_route=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        obstacle_map=_FakeObsMap(),
        wrench_envelope=(H, g * 0.7),
        physical_wrench_envelope=(H, g),
        mass=3.216,
        inertia=[0.02, 0.02, 0.02],
        pose_fn=lambda: ([0.0, 0.0, 0.0], Q0, 0.0),
        tf_fresh_fn=lambda: True,
    )

    from sobits_intball2_gnc.guidance.executor import replan_local_builders as rlb
    from sobits_intball2_gnc.guidance.trajectory_tracking import replan_trajectory_tracker

    monkeypatch.setattr(rlb, "_load_gcopter_planner", lambda: _FakePlanner)
    monkeypatch.setattr(replan_trajectory_tracker, "ReplanTrajectoryTracker", _FakeTracker)

    # Simulate guidance_executor passing None when not explicitly set -> replan_space_gcopter enables Phase 1B
    rlb._build_replan_space_gcopter(
        ctx,
        {
            "use_physical_stop_envelope": None,
            "rho_stop": 0.88,
            "strict_hold_clearance": None,
        },
    )
    assert captured["depth_inflation"] == pytest.approx(0.275)
    assert captured["config"].use_physical_stop_envelope is True
    assert captured["config"].strict_hold_clearance is True
    assert captured["config"].rho_stop == pytest.approx(0.88)
    assert captured["config"].sfc_backend == "box"
    assert captured["config"].sfc_fallback_to_box is True
    assert captured["config"].human_hard_floor_m == pytest.approx(0.25)
    assert captured["config"].clearance_aware_astar is True
    assert captured["config"].clearance_preserving_shortcut is True
    assert captured["config"].truncate_fix_stub is True

    # Explicit overrides on replan_space_gcopter (including switching sfc_backend to firi) are respected
    rlb._build_replan_space_gcopter(
        ctx,
        {
            "use_physical_stop_envelope": False,
            "rho_stop": 0.85,
            "strict_hold_clearance": False,
            "sfc_backend": "firi",
        },
    )
    assert captured["config"].use_physical_stop_envelope is False
    assert captured["config"].strict_hold_clearance is False
    assert captured["config"].rho_stop == pytest.approx(0.85)
    assert captured["config"].sfc_backend == "firi"

    # replan_gcopter with None keeps v1.0 default OFF
    rlb._build_replan_gcopter(
        ctx,
        {
            "use_physical_stop_envelope": None,
            "rho_stop": 0.88,
            "strict_hold_clearance": None,
        },
    )
    assert captured["config"].use_physical_stop_envelope is False
    assert captured["config"].strict_hold_clearance is False


def test_blocker3_replan_adapter_extracts_info_dict_metrics():
    from eval.headless.core.defaults import load_defaults
    from eval.headless.core.esdf import JemEsdf
    from eval.headless.core.executor_harness import (
        FakeClock,
        HarnessEventLogger,
        summarize_harness_events,
    )
    from eval.headless.core.metrics import compute_trial_metrics

    clock = FakeClock()
    ev_log = HarnessEventLogger(clock)
    ev_log.set_goal_id("g1")
    ev_log.emit(
        "replan",
        sim_t=1.2,
        ok=True,
        solve_s=0.012,
        lag_s=0.085,
        mode="hold",
        n_relaxed=3,
        n_relaxed_by_layer={"static": 1, "depth": 2},
    )
    ev_log.emit(
        "replan",
        sim_t=2.4,
        ok=True,
        solve_s=0.025,
        pending_lag_sim_s=0.140,
        n_relaxed=1,
        n_relaxed_by_layer={"depth": 1},
    )
    ev_log.emit(
        "gatekeeper_summary",
        sim_t=3.0,
        state="BACKUP_STOP",
        transition_count=2,
        backup_stop_dwell_s=0.75,
        emergency_brake_dwell_s=0.5,
        safe_hold_dwell_s=0.25,
        yield_dwell_s=0.1,
    )
    ev_summary = summarize_harness_events(ev_log.events, sim_t_end=3.0)
    assert ev_summary["replan_count"] == 2
    assert ev_summary["solve_times_ms"] == pytest.approx([12.0, 25.0])
    assert ev_summary["plan_lags_ms"] == pytest.approx([85.0, 140.0])
    assert ev_summary["n_relaxed_total"] == 4
    assert ev_summary["n_relaxed_by_layer"] == {"static": 1, "depth": 3}
    assert ev_summary["gk_final_state"] == "BACKUP_STOP"
    assert ev_summary["gk_transition_count"] == 2

    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)
    n = 3
    m = compute_trial_metrics(
        t=np.array([0.0, 0.5, 1.0]),
        pos=np.zeros((n, 3)),
        vel=np.zeros((n, 3)),
        quat=np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (n, 1)),
        omega=np.zeros((n, 3)),
        pos_des=np.zeros((n, 3)),
        q_des=np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (n, 1)),
        force_body_cmd=np.zeros((n, 3)),
        torque_body_cmd=np.zeros((n, 3)),
        duties=np.zeros((n, ssot.n_fans)),
        goal=np.array([0.0, 0.0, 0.0]),
        ssot=ssot,
        esdf=esdf,
        obstacles=[],
        arrival_tol_m=0.25,
        arrival_vel_tol_mps=0.05,
        solve_times_ms=ev_summary["solve_times_ms"],
        plan_lags_ms=ev_summary["plan_lags_ms"],
        replan_count=ev_summary["replan_count"],
        replan_failures=ev_summary["replan_failures"],
        n_relaxed_total=ev_summary["n_relaxed_total"],
        n_relaxed_by_layer=ev_summary["n_relaxed_by_layer"],
        emergency_brake_dwell_s=ev_summary["emergency_brake_dwell_s"],
        gatekeeper_emergency_brake_dwell_s=ev_summary["gatekeeper_emergency_brake_dwell_s"],
        backup_stop_dwell_s=ev_summary["backup_stop_dwell_s"],
        yield_dwell_s=ev_summary["yield_dwell_s"],
        safe_hold_dwell_s=ev_summary["safe_hold_dwell_s"],
        gk_final_state=ev_summary["gk_final_state"],
        gk_transition_count=ev_summary["gk_transition_count"],
    )
    assert m["n_relaxed_total"] == 4
    assert m["n_relaxed_by_layer"] == {"static": 1, "depth": 3}
    assert m["plan_lag_max_ms"] == pytest.approx(140.0)
    assert m["emergency_brake_dwell_s"] == pytest.approx(0.5)
    assert m["backup_stop_dwell_s"] == pytest.approx(0.75)
    assert m["safe_hold_dwell_s"] == pytest.approx(0.25)
    assert m["yield_dwell_s"] == pytest.approx(0.1)
    assert m["gk_final_state"] == "BACKUP_STOP"
    assert m["gk_transition_count"] == 2


# ---------------------------------------------------------------------------
# (f) Two-step allocator-aware projection (torque_rho + Wp/Wm bisection)
# ---------------------------------------------------------------------------
def test_excessive_torque_with_torque_rho_preserves_nonzero_force():
    cpp = pytest.importorskip("sobits_intball2_gnc_cpp")
    assert hasattr(cpp, "JaxaThrustAllocator")
    H, g = _load_physical_envelope()
    jaxa_cfg = load_jaxa_control(str(REPO_ROOT / "gnc_py" / "config" / "jaxa_control.yaml"))
    alloc_params = extract_thrust_allocator_params(jaxa_cfg)
    thrust_alloc = make_thrust_allocator(jaxa_cfg)

    f_raw = np.array([0.20, 0.15, -0.10], dtype=float)
    # Huge torque that alone saturates both 24-facet and allocator -> alpha_old == 0
    tau_huge = np.array([0.05, 0.04, 0.06], dtype=float)

    f_old, alpha_old = project_force_to_wrench_envelope_with_alpha(
        f_raw, tau_huge, H, g * 0.98
    )
    assert alpha_old == pytest.approx(0.0)
    assert np.allclose(f_old, 0.0)

    f_proj, tau_proj, alpha, beta = project_wrench_for_allocator(
        f_raw,
        tau_huge,
        H,
        g,
        rho_ctl=0.98,
        torque_rho=0.72,
        allocator_aware=True,
        allocator_params=alloc_params,
    )
    assert 0.0 < beta < 1.0
    assert np.allclose(tau_proj, beta * tau_huge, atol=1e-12)
    assert 0.0 < alpha <= 1.0
    assert np.linalg.norm(f_proj) > 0.0
    assert np.allclose(f_proj, alpha * f_raw, atol=1e-12)
    # Torque alone stays within 0.72 of both 24-facet and allocator
    assert wrench_usage(H, g * 0.72, np.concatenate([np.zeros(3), tau_proj])) <= 1.0 + 1e-9
    duties_tau_only = np.asarray(thrust_alloc.duty([0.0, 0.0, 0.0], tau_proj.tolist()), dtype=float)
    assert np.max(duties_tau_only) <= 0.72 * alloc_params["pwm_max"] + 1e-9
    # Combined wrench stays non-saturated in JaxaThrustAllocator
    duties = np.asarray(thrust_alloc.duty(f_proj.tolist(), tau_proj.tolist()), dtype=float)
    assert np.all(duties < alloc_params["pwm_max"])
    assert np.max(duties) <= 0.98 * alloc_params["pwm_max"] + 1e-6
    assert thrust_alloc.last_saturated_count == 0


@pytest.mark.parametrize(
    "f_raw,tau_raw",
    [
        ([0.15, 0.15, 0.15], [0.001, -0.001, 0.001]),
        ([-0.18, 0.12, -0.14], [0.003, 0.002, -0.004]),
        ([0.08, -0.09, 0.07], [0.02, 0.015, 0.01]),
    ],
)
def test_allocator_aware_prevents_internal_fan_saturation(f_raw, tau_raw):
    cpp = pytest.importorskip("sobits_intball2_gnc_cpp")
    assert hasattr(cpp, "JaxaThrustAllocator")
    H, g = _load_physical_envelope()
    jaxa_cfg = load_jaxa_control(str(REPO_ROOT / "gnc_py" / "config" / "jaxa_control.yaml"))
    alloc_params = extract_thrust_allocator_params(jaxa_cfg)
    thrust_alloc = make_thrust_allocator(jaxa_cfg)

    f_proj, tau_proj, alpha, beta = project_wrench_for_allocator(
        np.asarray(f_raw, dtype=float),
        np.asarray(tau_raw, dtype=float),
        H,
        g,
        rho_ctl=0.98,
        torque_rho=0.72,
        allocator_aware=True,
        allocator_params=alloc_params,
    )
    duties = np.asarray(thrust_alloc.duty(f_proj.tolist(), tau_proj.tolist()), dtype=float)
    assert np.all(duties < alloc_params["pwm_max"])
    assert np.max(duties) <= 0.98 * alloc_params["pwm_max"] + 1e-6
    assert thrust_alloc.last_saturated_count == 0
    assert 0.0 < alpha <= 1.0
    assert 0.0 < beta <= 1.0


def test_project_wrench_for_allocator_default_off_matches_phase1_exactly():
    H, g = _load_physical_envelope()
    f_raw = np.array([0.8, -0.5, 0.4], dtype=float)
    tau = np.array([0.0005, 0.0005, 0.001], dtype=float)

    f_p1, alpha_p1 = project_force_to_wrench_envelope_with_alpha(f_raw, tau, H, g * 0.98)
    f_p2, tau_p2, alpha_p2, beta_p2 = project_wrench_for_allocator(
        f_raw, tau, H, g, rho_ctl=0.98, torque_rho=0.0, allocator_aware=False
    )
    assert np.array_equal(f_p1, f_p2)
    assert np.array_equal(tau, tau_p2)
    assert alpha_p1 == alpha_p2
    assert beta_p2 == 1.0


def test_tracking_controller_and_chain_torque_projection_and_default_off():
    cpp = pytest.importorskip("sobits_intball2_gnc_cpp")
    assert hasattr(cpp, "JaxaThrustAllocator")
    from eval.headless.core.defaults import JaxaControlChain, load_defaults
    from eval.headless.core.method_presets import get_method_preset

    gcopter_preset = get_method_preset("replan_gcopter")
    space_preset = get_method_preset("replan_space_gcopter")
    assert gcopter_preset.control_envelope_torque_rho == pytest.approx(0.0)
    assert gcopter_preset.control_envelope_allocator_aware is False
    assert space_preset.control_envelope_torque_rho == pytest.approx(0.72)
    assert space_preset.control_envelope_allocator_aware is True

    H, g = _load_physical_envelope()
    jaxa_cfg = load_jaxa_control(str(REPO_ROOT / "gnc_py" / "config" / "jaxa_control.yaml"))
    alloc_params = extract_thrust_allocator_params(jaxa_cfg)
    thrust_alloc = make_thrust_allocator(jaxa_cfg)

    pos_ctl = _MirrorPositionController(kp=2.0, ki=0.2, kd=1.0)
    att_ctl = _FixedAttitudeController(torque=(0.03, -0.02, 0.04))
    ctl = JaxaTrackingController(
        pos_ctl,
        att_ctl,
        wrench_envelope=(H, g),
        trajectory_envelope_projection=True,
        trajectory_envelope_rho=0.98,
        trajectory_envelope_torque_rho=0.72,
        trajectory_envelope_allocator_aware=True,
        allocator_params=alloc_params,
    )
    ctl.step(1.0, ([0.0, 0.0, 0.0], Q0, 1.0), G0, None, None)
    f_out, t_out = ctl.step(
        1.02, ([0.0, 0.0, 0.0], Q0, 1.02), G0, _setpoint([1.0, 0.8, -0.6]), 1.02
    )
    assert np.linalg.norm(f_out) > 0.0
    assert np.linalg.norm(t_out) < np.linalg.norm([0.03, -0.02, 0.04])
    duties = np.asarray(thrust_alloc.duty(f_out, t_out), dtype=float)
    assert np.all(duties < alloc_params["pwm_max"])
    assert thrust_alloc.last_saturated_count == 0
    diag = ctl.projection_diagnostics()
    assert 0.0 < diag["last_beta"] < 1.0

    # JaxaControlChain with replan_space_gcopter settings keeps all 8 fans below pwm_max
    ssot = load_defaults(REPO_ROOT)
    chain_x = JaxaControlChain(
        ssot,
        trajectory_envelope_projection=True,
        trajectory_envelope_rho=0.98,
        trajectory_envelope_torque_rho=0.72,
        trajectory_envelope_allocator_aware=True,
    )
    q_tilted = np.array([0.25, -0.20, 0.15, 0.93541435], dtype=np.float64)
    q_tilted /= np.linalg.norm(q_tilted)
    p_far = np.array([1.2, -0.9, 0.7], dtype=np.float64)
    for t in (0.0, 0.02):
        out = chain_x.step(
            t,
            np.zeros(3),
            np.zeros(3),
            q_tilted,
            np.zeros(3),
            p_far,
            np.zeros(3),
            np.array(Q0, dtype=np.float64),
        )
    assert out["proj_alpha"] > 0.0
    assert 0.0 < out["proj_beta"] < 1.0
    assert np.all(out["duties"] < alloc_params["pwm_max"])
    assert np.max(out["duties"]) <= 0.98 * alloc_params["pwm_max"] + 1e-6


def test_same_input_allocator_aware_false_saturates_while_true_shrinks_and_avoids_saturation():
    cpp = pytest.importorskip("sobits_intball2_gnc_cpp")
    assert hasattr(cpp, "JaxaThrustAllocator")
    H, g = _load_physical_envelope()
    jaxa_cfg = load_jaxa_control(str(REPO_ROOT / "gnc_py" / "config" / "jaxa_control.yaml"))
    alloc_params = extract_thrust_allocator_params(jaxa_cfg)
    thrust_alloc = make_thrust_allocator(jaxa_cfg)

    # Same wrench input: 24-facet allows alpha_24 that saturates Wp/Wm allocator;
    # allocator_aware=True shrinks alpha < alpha_24 so all 8 fans stay < pwm_max.
    f_raw = np.array([0.25, 0.25, 0.0], dtype=float)
    tau_raw = np.array([0.01, -0.01, 0.01], dtype=float)

    f_24, tau_24, alpha_24, beta_24 = project_wrench_for_allocator(
        f_raw,
        tau_raw,
        H,
        g,
        rho_ctl=0.98,
        torque_rho=0.72,
        allocator_aware=False,
        allocator_params=alloc_params,
    )
    duties_24 = np.asarray(thrust_alloc.duty(f_24.tolist(), tau_24.tolist()), dtype=float)
    sat_24 = thrust_alloc.last_saturated_count

    f_aw, tau_aw, alpha_aw, beta_aw = project_wrench_for_allocator(
        f_raw,
        tau_raw,
        H,
        g,
        rho_ctl=0.98,
        torque_rho=0.72,
        allocator_aware=True,
        allocator_params=alloc_params,
    )
    duties_aw = np.asarray(thrust_alloc.duty(f_aw.tolist(), tau_aw.tolist()), dtype=float)
    sat_aw = thrust_alloc.last_saturated_count

    assert sat_24 > 0
    assert np.max(duties_24) >= alloc_params["pwm_max"] - 1e-9
    assert alpha_aw < alpha_24
    assert np.all(duties_aw < alloc_params["pwm_max"])
    assert np.max(duties_aw) <= 0.98 * alloc_params["pwm_max"] + 1e-6
    assert sat_aw == 0


def test_allocator_edge_cases_fj0_kj0_headroom_neg_and_validation():
    H, g = _load_physical_envelope()
    jaxa_cfg = load_jaxa_control(str(REPO_ROOT / "gnc_py" / "config" / "jaxa_control.yaml"))
    base_alloc = extract_thrust_allocator_params(jaxa_cfg)
    f_raw = np.array([0.10, -0.08, 0.06], dtype=float)
    tau_raw = np.array([0.02, 0.015, -0.01], dtype=float)

    # (1) Negative wp / wm / kj / fj0 must be rejected by _parse_allocator_params & raise ValueError
    for key in ("wp", "wm", "kj", "fj0"):
        bad = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in base_alloc.items()}
        bad[key].flat[0] = -1e-4
        assert _parse_allocator_params(bad) is None
        with pytest.raises(ValueError, match="allocator_aware=True"):
            project_wrench_for_allocator(
                f_raw, tau_raw, H, g, rho_ctl=0.98, torque_rho=0.72,
                allocator_aware=True, allocator_params=bad,
            )

    # (2) allocator_aware=True with allocator_params=None must raise ValueError (no silent degrade)
    with pytest.raises(ValueError, match="allocator_aware=True"):
        project_wrench_for_allocator(
            f_raw, tau_raw, H, g, rho_ctl=0.98, torque_rho=0.72,
            allocator_aware=True, allocator_params=None,
        )

    # (3) Pre-parsed object & 5-tuple accepted identically
    parsed = _parse_allocator_params(base_alloc)
    assert _parse_allocator_params(parsed) is parsed
    tup = (base_alloc["wp"], base_alloc["wm"], base_alloc["kj"], base_alloc["fj0"], base_alloc["pwm_max"])
    res_dict = project_wrench_for_allocator(
        f_raw, tau_raw, H, g, rho_ctl=0.98, torque_rho=0.72, allocator_aware=True, allocator_params=parsed
    )
    res_tup = project_wrench_for_allocator(
        f_raw, tau_raw, H, g, rho_ctl=0.98, torque_rho=0.72, allocator_aware=True, allocator_params=tup
    )
    assert np.allclose(res_dict[0], res_tup[0])
    assert np.allclose(res_dict[1], res_tup[1])
    assert res_dict[2] == pytest.approx(res_tup[2])
    assert res_dict[3] == pytest.approx(res_tup[3])

    # (4) fj0 > 0 reduces headroom and shrinks beta further
    alloc_fj0 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in base_alloc.items()}
    # Small positive bias within headroom
    alloc_fj0["fj0"] = np.full_like(alloc_fj0["fj0"], 0.01)
    _, _, _, beta_zero_fj0 = project_wrench_for_allocator(
        f_raw, tau_raw, H, g, rho_ctl=0.98, torque_rho=0.72, allocator_aware=True, allocator_params=base_alloc
    )
    _, _, _, beta_pos_fj0 = project_wrench_for_allocator(
        f_raw, tau_raw, H, g, rho_ctl=0.98, torque_rho=0.72, allocator_aware=True, allocator_params=alloc_fj0
    )
    assert 0.0 < beta_pos_fj0 < beta_zero_fj0

    # (5) headroom < 0 (fj0 exceeds torque_rho thrust limit) -> beta == 0.0, finite output
    alloc_neg_hr = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in base_alloc.items()}
    alloc_neg_hr["fj0"] = np.full_like(alloc_neg_hr["fj0"], 10.0)
    f_nh, tau_nh, alpha_nh, beta_nh = project_wrench_for_allocator(
        f_raw, tau_raw, H, g, rho_ctl=0.98, torque_rho=0.72, allocator_aware=True, allocator_params=alloc_neg_hr
    )
    assert beta_nh == 0.0
    assert np.allclose(tau_nh, 0.0)
    assert np.all(np.isfinite(f_nh)) and np.isfinite(alpha_nh)

    # (6) kj == 0 imposes no bound and produces no NaN/Inf
    alloc_kj0 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in base_alloc.items()}
    alloc_kj0["kj"][0] = 0.0
    alloc_kj0["kj"][3] = 0.0
    f_k0, tau_k0, alpha_k0, beta_k0 = project_wrench_for_allocator(
        f_raw, tau_raw, H, g, rho_ctl=0.98, torque_rho=0.72, allocator_aware=True, allocator_params=alloc_kj0
    )
    assert np.all(np.isfinite(f_k0)) and np.all(np.isfinite(tau_k0))
    assert 0.0 < beta_k0 <= 1.0 and 0.0 <= alpha_k0 <= 1.0

    # (7) allocator_aware=False & torque_rho > 0 follows 24-facet ONLY (ignores allocator_params even if restrictive)
    res_no_alloc = project_wrench_for_allocator(
        f_raw, tau_raw, H, g, rho_ctl=0.98, torque_rho=0.72, allocator_aware=False, allocator_params=None
    )
    res_ignored_alloc = project_wrench_for_allocator(
        f_raw, tau_raw, H, g, rho_ctl=0.98, torque_rho=0.72, allocator_aware=False, allocator_params=alloc_neg_hr
    )
    assert np.array_equal(res_no_alloc[0], res_ignored_alloc[0])
    assert np.array_equal(res_no_alloc[1], res_ignored_alloc[1])
    assert res_no_alloc[2] == res_ignored_alloc[2]
    assert res_no_alloc[3] == res_ignored_alloc[3]
    assert res_no_alloc[3] > 0.0

    # (8) Direct call with torque_rho > rho_ctl clamps eff_t_rho = min(torque_rho, rho_ctl)
    res_clamped = project_wrench_for_allocator(
        f_raw, tau_raw, H, g, rho_ctl=0.60, torque_rho=0.90, allocator_aware=True, allocator_params=base_alloc
    )
    res_equal = project_wrench_for_allocator(
        f_raw, tau_raw, H, g, rho_ctl=0.60, torque_rho=0.60, allocator_aware=True, allocator_params=base_alloc
    )
    assert np.allclose(res_clamped[0], res_equal[0])
    assert np.allclose(res_clamped[1], res_equal[1])
    assert res_clamped[2] == pytest.approx(res_equal[2])
    assert res_clamped[3] == pytest.approx(res_equal[3])


def test_torque_rho_gt_rho_ctl_rejected_and_setter_is_atomic():
    H, g = _load_physical_envelope()
    jaxa_cfg = load_jaxa_control(str(REPO_ROOT / "gnc_py" / "config" / "jaxa_control.yaml"))
    alloc_params = extract_thrust_allocator_params(jaxa_cfg)

    # JaxaTrackingController.__init__ rejects torque_rho > rho_ctl
    with pytest.raises(ValueError, match="trajectory_envelope_torque_rho"):
        JaxaTrackingController(
            _MirrorPositionController(),
            _FixedAttitudeController(),
            wrench_envelope=(H, g),
            trajectory_envelope_projection=True,
            trajectory_envelope_rho=0.70,
            trajectory_envelope_torque_rho=0.80,
        )

    # JaxaTrackingController.__init__ rejects allocator_aware=True without allocator_params
    with pytest.raises(ValueError, match="allocator_params"):
        JaxaTrackingController(
            _MirrorPositionController(),
            _FixedAttitudeController(),
            wrench_envelope=(H, g),
            trajectory_envelope_projection=True,
            trajectory_envelope_allocator_aware=True,
            allocator_params=None,
        )

    # set_trajectory_envelope_projection validates all args atomically before mutating any field
    ctl = JaxaTrackingController(
        _MirrorPositionController(),
        _FixedAttitudeController(),
        wrench_envelope=(H, g),
        trajectory_envelope_projection=False,
        trajectory_envelope_rho=0.95,
        trajectory_envelope_torque_rho=0.50,
        trajectory_envelope_allocator_aware=False,
        allocator_params=alloc_params,
    )
    with pytest.raises(ValueError, match="trajectory_envelope_torque_rho"):
        ctl.set_trajectory_envelope_projection(
            True, rho=0.80, torque_rho=0.85, allocator_aware=True
        )
    # None of the 4 fields may have been partially mutated
    assert ctl.trajectory_envelope_projection is False
    assert ctl.trajectory_envelope_rho == pytest.approx(0.95)
    assert ctl.trajectory_envelope_torque_rho == pytest.approx(0.50)
    assert ctl.trajectory_envelope_allocator_aware is False

    # Lowering rho below existing torque_rho (without passing torque_rho) also fails atomically
    with pytest.raises(ValueError, match="trajectory_envelope_torque_rho"):
        ctl.set_trajectory_envelope_projection(True, rho=0.40, allocator_aware=True)
    assert ctl.trajectory_envelope_projection is False
    assert ctl.trajectory_envelope_rho == pytest.approx(0.95)
    assert ctl.trajectory_envelope_allocator_aware is False

    # JaxaControlChain.__init__ rejects torque_rho > rho_ctl and handles partial fan dict when OFF
    from eval.headless.core.defaults import JaxaControlChain, load_defaults

    ssot = load_defaults(REPO_ROOT)
    with pytest.raises(ValueError, match="trajectory_envelope_torque_rho"):
        JaxaControlChain(
            ssot,
            trajectory_envelope_projection=True,
            trajectory_envelope_rho=0.70,
            trajectory_envelope_torque_rho=0.85,
        )


def test_jaxa_control_node_on_set_parameters_valid_invalid_and_batch_rollback():
    pytest.importorskip("rcl_interfaces.msg")
    from types import SimpleNamespace
    from sobits_intball2_gnc.control.control import (
        JaxaControlNode,
        TRAJ_ENVELOPE_ALLOC_AWARE_PARAM,
        TRAJ_ENVELOPE_PROJ_PARAM,
        TRAJ_ENVELOPE_RHO_PARAM,
        TRAJ_ENVELOPE_TORQUE_RHO_PARAM,
    )

    H, g = _load_physical_envelope()
    jaxa_cfg = load_jaxa_control(str(REPO_ROOT / "gnc_py" / "config" / "jaxa_control.yaml"))
    alloc_params = extract_thrust_allocator_params(jaxa_cfg)

    class _DummyLogger:
        def info(self, _msg):
            pass

    ctl = JaxaTrackingController(
        _MirrorPositionController(),
        _FixedAttitudeController(),
        wrench_envelope=(H, g),
        trajectory_envelope_projection=False,
        trajectory_envelope_rho=0.98,
        trajectory_envelope_torque_rho=0.0,
        trajectory_envelope_allocator_aware=False,
        allocator_params=alloc_params,
    )
    fake_node = SimpleNamespace(_ctrl=ctl, get_logger=lambda: _DummyLogger())

    # 1. Valid batch update of all 4 params
    res = JaxaControlNode._on_set_parameters(
        fake_node,
        [
            SimpleNamespace(name=TRAJ_ENVELOPE_PROJ_PARAM, value=True),
            SimpleNamespace(name=TRAJ_ENVELOPE_RHO_PARAM, value=0.92),
            SimpleNamespace(name=TRAJ_ENVELOPE_TORQUE_RHO_PARAM, value=0.72),
            SimpleNamespace(name=TRAJ_ENVELOPE_ALLOC_AWARE_PARAM, value=True),
        ],
    )
    assert res.successful is True
    assert ctl.trajectory_envelope_projection is True
    assert ctl.trajectory_envelope_rho == pytest.approx(0.92)
    assert ctl.trajectory_envelope_torque_rho == pytest.approx(0.72)
    assert ctl.trajectory_envelope_allocator_aware is True

    # 2. Invalid single values rejected
    for bad_param in (
        SimpleNamespace(name=TRAJ_ENVELOPE_PROJ_PARAM, value="true"),
        SimpleNamespace(name=TRAJ_ENVELOPE_RHO_PARAM, value=0.0),
        SimpleNamespace(name=TRAJ_ENVELOPE_RHO_PARAM, value=1.5),
        SimpleNamespace(name=TRAJ_ENVELOPE_RHO_PARAM, value=True),
        SimpleNamespace(name=TRAJ_ENVELOPE_TORQUE_RHO_PARAM, value=-0.1),
        SimpleNamespace(name=TRAJ_ENVELOPE_TORQUE_RHO_PARAM, value=0.95),  # > current rho (0.92)
        SimpleNamespace(name=TRAJ_ENVELOPE_ALLOC_AWARE_PARAM, value=1),
    ):
        r = JaxaControlNode._on_set_parameters(fake_node, [bad_param])
        assert r.successful is False

    # 3. Batch update failure rollback: valid earlier params do not stick when later param fails
    res_fail_batch = JaxaControlNode._on_set_parameters(
        fake_node,
        [
            SimpleNamespace(name=TRAJ_ENVELOPE_PROJ_PARAM, value=False),
            SimpleNamespace(name=TRAJ_ENVELOPE_RHO_PARAM, value=0.80),
            SimpleNamespace(name=TRAJ_ENVELOPE_TORQUE_RHO_PARAM, value=0.85),  # > 0.80
            SimpleNamespace(name=TRAJ_ENVELOPE_ALLOC_AWARE_PARAM, value=False),
        ],
    )
    assert res_fail_batch.successful is False
    assert ctl.trajectory_envelope_projection is True
    assert ctl.trajectory_envelope_rho == pytest.approx(0.92)
    assert ctl.trajectory_envelope_torque_rho == pytest.approx(0.72)
    assert ctl.trajectory_envelope_allocator_aware is True

    # 4. Reject allocator_aware=True when controller has no allocator_params
    ctl_no_alloc = JaxaTrackingController(
        _MirrorPositionController(),
        _FixedAttitudeController(),
        wrench_envelope=(H, g),
        trajectory_envelope_projection=False,
        trajectory_envelope_rho=0.98,
        trajectory_envelope_torque_rho=0.0,
        trajectory_envelope_allocator_aware=False,
        allocator_params=None,
    )
    fake_node_no_alloc = SimpleNamespace(_ctrl=ctl_no_alloc, get_logger=lambda: _DummyLogger())
    res_no_alloc = JaxaControlNode._on_set_parameters(
        fake_node_no_alloc,
        [
            SimpleNamespace(name=TRAJ_ENVELOPE_PROJ_PARAM, value=True),
            SimpleNamespace(name=TRAJ_ENVELOPE_ALLOC_AWARE_PARAM, value=True),
        ],
    )
    assert res_no_alloc.successful is False
    assert ctl_no_alloc.trajectory_envelope_projection is False
    assert ctl_no_alloc.trajectory_envelope_allocator_aware is False

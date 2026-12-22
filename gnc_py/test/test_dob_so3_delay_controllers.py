"""Unit & integration tests for SO3AttitudeController and StateDelayPredictor."""
from __future__ import annotations

import math
import os

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from sobits_intball2_gnc.control.controllers.control_mode_manager import ControlMode
from sobits_intball2_gnc.control.controllers.delay_predictor import (
    DEFAULT_DELAY_COMPENSATION_S,
    MAX_DELAY_COMPENSATION_S,
    StateDelayPredictor,
)
from sobits_intball2_gnc.control.controllers.jaxa_control_params import (
    load_jaxa_control,
    make_attitude_controller,
    make_position_controller,
)
from sobits_intball2_gnc.control.controllers.so3_attitude_controller import (
    DEFAULT_SO3_ATTITUDE_ENABLED,
    DEFAULT_SO3_MAX_TORQUE,
    SO3AttitudeController,
    quat_to_rotmat,
)
from sobits_intball2_gnc.control.controllers.tracking_controller import (
    JaxaTrackingController,
)

CONFIG_DIR = os.path.join(os.path.dirname(__file__), "..", "config")
CFG = load_jaxa_control(os.path.join(CONFIG_DIR, "jaxa_control.yaml"))
GNC_PARAMS = yaml.safe_load(
    open(os.path.join(CONFIG_DIR, "gnc_params.yaml"), encoding="utf-8")
)["/**"]["ros__parameters"]

MASS = float(CFG["ctl_body"]["mass"])
Q0 = [0.0, 0.0, 0.0, 1.0]
G0 = [0.0, 0.0, 0.0]


def _setpoint(p, v=None, a=None, q=None, w=None):
    return {
        "p_des": list(p),
        "v_des": list(G0 if v is None else v),
        "a_des": list(G0 if a is None else a),
        "q_des": list(Q0 if q is None else q),
        "omega_des": list(G0 if w is None else w),
    }


# ---------------------------------------------------------------------------
# 1. SO3AttitudeController tests
# ---------------------------------------------------------------------------


def test_so3_matches_jaxa_attitude_controller_in_small_angle_limit():
    jaxa_att = make_attitude_controller(CFG)
    so3_att = SO3AttitudeController.from_jaxa_config(CFG)
    rng = np.random.default_rng(42)
    for _ in range(50):
        q_ref = Rotation.random(random_state=int(rng.integers(1 << 31))).as_quat()
        # Small rotation perturbation (~0.5 deg)
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        dq = Rotation.from_rotvec(axis * math.radians(0.5))
        q = (Rotation.from_quat(q_ref) * dq).as_quat()
        w = rng.normal(0.0, 0.1, 3)
        w_ref = rng.normal(0.0, 0.1, 3)

        tau_jaxa = np.asarray(jaxa_att.torque_command(q, w, q_ref, w_ref))
        tau_so3 = np.asarray(so3_att.torque_command(q, w, q_ref, w_ref))
        # sin(theta) vs 2*sin(theta/2) differs by O(theta^3) < 1e-6 at 0.5 deg.
        np.testing.assert_allclose(tau_so3, tau_jaxa, rtol=1e-4, atol=1e-7)


def test_so3_double_cover_invariance_and_smoothness_near_180_deg():
    jaxa_att = make_attitude_controller(CFG)
    so3_att = SO3AttitudeController.from_jaxa_config(CFG)

    # Double-cover invariance: q and -q produce bit-identical rotation & torque.
    q = Rotation.from_rotvec([0.4, -0.7, 0.2]).as_quat()
    tau_pos = np.asarray(so3_att.torque_command(q, [0.1, -0.05, 0.02], Q0, G0))
    tau_neg = np.asarray(so3_att.torque_command(-q, [0.1, -0.05, 0.02], Q0, G0))
    np.testing.assert_allclose(tau_pos, tau_neg, atol=1e-15)

    # Smoothness across 180 deg (179 deg -> 181 deg around Z):
    q_179 = Rotation.from_rotvec([0.0, 0.0, math.radians(179.0)]).as_quat()
    q_181 = Rotation.from_rotvec([0.0, 0.0, math.radians(181.0)]).as_quat()
    tau_so3_179 = np.asarray(so3_att.torque_command(q_179, G0, Q0, G0))
    tau_so3_181 = np.asarray(so3_att.torque_command(q_181, G0, Q0, G0))
    tau_jaxa_179 = np.asarray(jaxa_att.torque_command(q_179, G0, Q0, G0))
    tau_jaxa_181 = np.asarray(jaxa_att.torque_command(q_181, G0, Q0, G0))

    # JAXA has a huge sign-flip discontinuity (~4 * kp * Is); SO(3) is smooth & small.
    jaxa_jump = float(np.linalg.norm(tau_jaxa_181 - tau_jaxa_179))
    so3_jump = float(np.linalg.norm(tau_so3_181 - tau_so3_179))
    assert jaxa_jump > 0.1
    assert so3_jump < 0.005


def test_so3_180_deg_escape_and_max_torque_norm_cap():
    so3_att = SO3AttitudeController.from_jaxa_config(CFG, max_torque_norm=0.006)
    # Exact 180-degree rotation around Y axis.
    q_180 = np.array([0.0, 1.0, 0.0, 0.0])
    tau = np.asarray(so3_att.torque_command(q_180, G0, Q0, G0))
    # Must NOT be zero deadlock; must be clamped to max_torque_norm=0.006.
    assert float(np.linalg.norm(tau)) == pytest.approx(0.006, rel=1e-6)
    assert abs(tau[1]) == pytest.approx(0.006, rel=1e-6)
    diag = so3_att.diagnostics()
    assert diag["singularity_escape_count"] == 1
    assert diag["clamp_count"] == 1


def test_so3_validation_and_quat_to_rotmat():
    q = Rotation.from_euler("xyz", [0.3, -0.5, 0.8]).as_quat()
    np.testing.assert_allclose(quat_to_rotmat(q), Rotation.from_quat(q).as_matrix(), atol=1e-14)
    with pytest.raises(ValueError):
        SO3AttitudeController(0.0136, kp=-1.0, kd=1.0)
    with pytest.raises(ValueError):
        SO3AttitudeController(0.0136, kp=1.0, kd=0.0)
    with pytest.raises(ValueError):
        SO3AttitudeController(0.0136, kp=1.0, kd=1.0, max_torque_norm=-0.01)


# ---------------------------------------------------------------------------
# 3. StateDelayPredictor tests
# ---------------------------------------------------------------------------


def test_delay_predictor_exact_constant_acceleration_kinematics():
    tau = 0.06
    pred = StateDelayPredictor(delay_s=tau)
    a_const = np.array([0.04, -0.02, 0.01])
    for k in range(10):
        pred.record(k * 0.02, a_const)

    pos = np.array([1.0, -2.0, 0.5])
    vel = np.array([0.1, 0.05, -0.02])
    pos_p, vel_p = pred.predict(0.20, pos, vel)

    expected_pos = pos + vel * tau + 0.5 * a_const * (tau ** 2)
    expected_vel = vel + a_const * tau
    np.testing.assert_allclose(pos_p, expected_pos, atol=1e-12)
    np.testing.assert_allclose(vel_p, expected_vel, atol=1e-12)

    # Also verify with external disturbance acceleration d_hat.
    d_hat = np.array([-0.01, 0.005, 0.0])
    pos_pd, vel_pd = pred.predict(0.20, pos, vel, d_hat=d_hat)
    a_tot = a_const + d_hat
    np.testing.assert_allclose(pos_pd, pos + vel * tau + 0.5 * a_tot * (tau ** 2), atol=1e-12)
    np.testing.assert_allclose(vel_pd, vel + a_tot * tau, atol=1e-12)


def test_delay_predictor_empty_partial_buffer_and_reset():
    tau = 0.05
    pred = StateDelayPredictor(delay_s=tau)
    pos = np.array([0.0, 0.0, 0.0])
    vel = np.array([0.2, 0.0, 0.0])

    # Empty buffer: pure coasting.
    pos_e, vel_e = pred.predict(1.0, pos, vel)
    np.testing.assert_allclose(pos_e, [0.2 * tau, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(vel_e, vel, atol=1e-12)

    # Partial buffer: command starts 0.02 s before stamp -> 0.03 s coast + 0.02 s accel.
    a = np.array([0.05, 0.0, 0.0])
    pred.record(0.98, a)
    pos_p, vel_p = pred.predict(1.0, pos, vel)
    p1 = pos + vel * 0.03
    p2 = p1 + vel * 0.02 + 0.5 * a * (0.02 ** 2)
    v2 = vel + a * 0.02
    np.testing.assert_allclose(pos_p, p2, atol=1e-12)
    np.testing.assert_allclose(vel_p, v2, atol=1e-12)

    # Reset empties buffer.
    pred.reset()
    assert pred.diagnostics()["buffer_len"] == 0


def test_delay_predictor_validation():
    with pytest.raises(ValueError):
        StateDelayPredictor(delay_s=-0.01)
    with pytest.raises(ValueError):
        StateDelayPredictor(delay_s=MAX_DELAY_COMPENSATION_S + 0.01)
    with pytest.raises(ValueError):
        StateDelayPredictor(delay_s=float("nan"))


# ---------------------------------------------------------------------------
# 4. JaxaTrackingController integration & bit-for-bit parity tests
# ---------------------------------------------------------------------------


def test_tracking_controller_default_off_bit_for_bit_parity():
    base = JaxaTrackingController(
        make_position_controller(CFG),
        make_attitude_controller(CFG),
        trajectory_envelope_projection=True,
        optimal_thrust_allocation_enabled=True,
    )
    explicit_off = JaxaTrackingController(
        make_position_controller(CFG),
        make_attitude_controller(CFG),
        trajectory_envelope_projection=True,
        optimal_thrust_allocation_enabled=True,
        mass=MASS,
        delay_compensation_s=0.0,
    )

    q = Rotation.from_euler("xyz", [0.1, -0.2, 0.3]).as_quat().tolist()
    for k in range(30):
        t = 1.0 + k * 0.02
        pos = [0.01 * k, -0.005 * k, 0.002 * k]
        sp = _setpoint([0.01 * k + 0.05, 0.0, 0.0], [0.1, 0.0, 0.0], [0.01, 0.0, 0.0], q)
        f1, tau1 = base.step(t, (pos, q, t), [0.01, -0.02, 0.03], sp, t, setpoint_stamp=t)
        f2, tau2 = explicit_off.step(t, (pos, q, t), [0.01, -0.02, 0.03], sp, t, setpoint_stamp=t)
        assert f1 == f2
        assert tau1 == tau2


def test_tracking_controller_so3_delay_combined():
    # Combined: SO(3) + DelayPredictor + WLS-QP + envelope projection.
    so3 = SO3AttitudeController.from_jaxa_config(CFG, max_torque_norm=0.008)
    c_all = JaxaTrackingController(
        make_position_controller(CFG),
        so3,
        mass=MASS,
        trajectory_envelope_projection=True,
        optimal_thrust_allocation_enabled=True,
        delay_compensation_s=0.05,
    )
    for k in range(15):
        t = 1.0 + k * 0.02
        sp = _setpoint([0.2, 0.0, 0.0], [0.1, 0.0, 0.0], [0.01, 0.0, 0.0], Q0)
        f, tau = c_all.step(t, ([0.002 * k, 0.0, 0.0], Q0, t), G0, sp, t, setpoint_stamp=t)
        assert np.all(np.isfinite(f))
        assert np.all(np.isfinite(tau))
    assert c_all.delay_predictor_diagnostics()["predict_count"] == 15
    assert c_all.last_allocation is not None


def test_gnc_params_yaml_step3_defaults_are_off():
    tc = GNC_PARAMS["trajectory_controller"]
    assert "dob_enabled" not in tc
    assert "dob_cutoff_hz" not in tc
    assert "dob_max_force" not in tc
    assert "tracking_mpc_enabled" not in tc
    assert tc["so3_attitude_enabled"] is DEFAULT_SO3_ATTITUDE_ENABLED is False
    assert tc["so3_max_torque"] == pytest.approx(DEFAULT_SO3_MAX_TORQUE)
    assert tc["delay_compensation_s"] == pytest.approx(DEFAULT_DELAY_COMPENSATION_S)


def test_headless_control_chain_and_ablation_adapters():
    from eval.headless.core.defaults import JaxaControlChain, load_defaults
    from eval.headless.core.method_presets import get_method_preset, list_methods

    ssot = load_defaults()
    # Bit-for-bit parity when default OFF
    c_off1 = JaxaControlChain(ssot, optimal_thrust_allocation=True)
    c_off2 = JaxaControlChain(
        ssot,
        optimal_thrust_allocation=True,
        so3_attitude_enabled=False,
        delay_compensation_s=0.0,
    )
    out1 = c_off1.step(
        0.02,
        np.array([0.0, 0.0, 0.0]),
        np.array([0.05, 0.0, 0.0]),
        np.array(Q0),
        np.zeros(3),
        np.array([0.1, 0.0, 0.0]),
        np.zeros(3),
        np.array(Q0),
    )
    out2 = c_off2.step(
        0.02,
        np.array([0.0, 0.0, 0.0]),
        np.array([0.05, 0.0, 0.0]),
        np.array(Q0),
        np.zeros(3),
        np.array([0.1, 0.0, 0.0]),
        np.zeros(3),
        np.array(Q0),
    )
    np.testing.assert_array_equal(out1["force_body_cmd"], out2["force_body_cmd"])
    np.testing.assert_array_equal(out1["torque_body_cmd"], out2["torque_body_cmd"])
    np.testing.assert_array_equal(out1["duties"], out2["duties"])

    # SO(3) + Delay ON chain runs cleanly
    c_full = JaxaControlChain(
        ssot,
        optimal_thrust_allocation=True,
        so3_attitude_enabled=True,
        delay_compensation_s=0.05,
    )
    assert isinstance(c_full.att_ctl, SO3AttitudeController)
    assert c_full.delay_predictor is not None
    out_full = c_full.step(
        0.02,
        np.array([0.0, 0.0, 0.0]),
        np.array([0.05, 0.0, 0.0]),
        np.array(Q0),
        np.zeros(3),
        np.array([0.1, 0.0, 0.0]),
        np.zeros(3),
        np.array(Q0),
    )
    assert np.all(np.isfinite(out_full["duties"]))

    # Preserved ablation presets registered cleanly; removed presets absent
    methods = list_methods()
    assert "replan_space_gcopter_wls_so3" in methods
    assert "replan_space_gcopter_wls_dob" not in methods
    assert "replan_space_gcopter_wls_mpc" not in methods
    assert "replan_space_gcopter_wls_full" not in methods
    wls_preset = get_method_preset("replan_space_gcopter_wls")
    wls_so3_preset = get_method_preset("replan_space_gcopter_wls_so3")
    assert wls_preset.trajectory_tracking_mode == "replan_space_gcopter"
    assert wls_so3_preset.trajectory_tracking_mode == "replan_space_gcopter"
    assert wls_preset.optimal_thrust_allocation is True
    assert wls_so3_preset.optimal_thrust_allocation is True
    assert wls_preset.so3_attitude_enabled is False
    assert wls_preset.delay_compensation_s == 0.0
    assert wls_so3_preset.so3_attitude_enabled is True


# ---------------------------------------------------------------------------
# 4. Step 3 Audit Follow-up Tests (Dynamic toggling, reset, SO(3) inertia)
# ---------------------------------------------------------------------------


def test_on_set_parameters_dynamic_toggling_step3_upgrades():
    """Dynamic _on_set_parameters toggling for SO(3) and delay compensation."""
    pytest.importorskip("rcl_interfaces.msg")
    from types import SimpleNamespace
    from sobits_intball2_gnc.control.control import (
        DELAY_COMPENSATION_S_PARAM,
        JaxaControlNode,
        SO3_ATTITUDE_ENABLED_PARAM,
        SO3_MAX_TORQUE_PARAM,
    )

    class _DummyLogger:
        def info(self, _msg):
            pass

        def warn(self, _msg):
            pass

    jaxa_att = make_attitude_controller(CFG)
    so3_att = SO3AttitudeController.from_jaxa_config(CFG)
    ctl = JaxaTrackingController(
        make_position_controller(CFG),
        jaxa_att,
        mass=MASS,
    )
    fake_node = SimpleNamespace(
        _ctrl=ctl,
        _jaxa_att_ctl=jaxa_att,
        _so3_att_ctl=so3_att,
        _so3_attitude_enabled=False,
        _so3_max_torque=0.0,
        _jaxa_cfg=CFG,
        get_logger=lambda: _DummyLogger(),
    )

    # Enable both upgrades dynamically in one batch.
    res = JaxaControlNode._on_set_parameters(
        fake_node,
        [
            SimpleNamespace(name=SO3_ATTITUDE_ENABLED_PARAM, value=True),
            SimpleNamespace(name=SO3_MAX_TORQUE_PARAM, value=0.007),
            SimpleNamespace(name=DELAY_COMPENSATION_S_PARAM, value=0.05),
        ],
    )
    assert res.successful is True
    assert ctl.attitude_controller is so3_att
    assert so3_att.max_torque_norm == pytest.approx(0.007)
    assert ctl.delay_compensation_s == pytest.approx(0.05)

    # Invalid values must be rejected without corrupting current state.
    for bad in (
        SimpleNamespace(name=SO3_ATTITUDE_ENABLED_PARAM, value=1),
        SimpleNamespace(name=SO3_MAX_TORQUE_PARAM, value=-1.0),
        SimpleNamespace(name=DELAY_COMPENSATION_S_PARAM, value=MAX_DELAY_COMPENSATION_S + 0.1),
    ):
        r_bad = JaxaControlNode._on_set_parameters(fake_node, [bad])
        assert r_bad.successful is False

    # Disable both upgrades back to defaults.
    res_off = JaxaControlNode._on_set_parameters(
        fake_node,
        [
            SimpleNamespace(name=SO3_ATTITUDE_ENABLED_PARAM, value=False),
            SimpleNamespace(name=DELAY_COMPENSATION_S_PARAM, value=0.0),
        ],
    )
    assert res_off.successful is True
    assert ctl.attitude_controller is jaxa_att
    assert ctl.delay_compensation_s == pytest.approx(0.0)


def test_reset_on_free_drift_fault_stop_and_stamp_rewound():
    """DelayPredictor resets on FREE_DRIFT, FAULT_STOP, and stamp_rewound."""
    ctl = JaxaTrackingController(
        make_position_controller(CFG),
        make_attitude_controller(CFG),
        mass=MASS,
        delay_compensation_s=0.05,
    )

    def _warm_up(t_start: float):
        for k in range(6):
            t = t_start + k * 0.02
            sp = _setpoint([0.3, -0.2, 0.1], [0.05, 0.0, 0.0], [0.01, 0.0, 0.0], Q0)
            ctl.step(t, ([0.002 * k, 0.0, 0.0], Q0, t), G0, sp, t, setpoint_stamp=t)
        assert ctl.delay_predictor_diagnostics()["buffer_len"] > 0

    # 1. FREE_DRIFT resets delay predictor.
    _warm_up(1.0)
    ctl.step(1.20, ([0.02, 0.0, 0.0], Q0, 1.20), G0, _setpoint([0.3, 0.0, 0.0]), 1.20, free_drift=True)
    assert ctl.mode == ControlMode.FREE_DRIFT
    assert ctl.delay_predictor_diagnostics()["buffer_len"] == 0

    # 2. FAULT_STOP (missing TF pose) resets delay predictor.
    _warm_up(2.0)
    ctl.step(2.20, None, G0, _setpoint([0.3, 0.0, 0.0]), 2.20)
    assert ctl.mode == ControlMode.FAULT_STOP
    assert ctl.delay_predictor_diagnostics()["buffer_len"] == 0

    # 3. stamp_rewound resets delay predictor before computing the new step.
    _warm_up(5.0)
    ctl.step(
        1.0,
        ([0.0, 0.0, 0.0], Q0, 1.0),
        G0,
        _setpoint([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], Q0),
        1.0,
        setpoint_stamp=1.0,
    )
    assert ctl.delay_predictor_diagnostics()["buffer_len"] == 1


def test_so3_non_isotropic_inertia_tensor_and_gyroscopic_coupling():
    """WARNING 1: SO3AttitudeController with non-isotropic and off-diagonal 3x3 inertia."""
    I_diag = np.diag([0.010, 0.022, 0.035])
    I_full = np.array(
        [
            [0.012, 0.0015, -0.0008],
            [0.0015, 0.020, 0.0012],
            [-0.0008, 0.0012, 0.031],
        ],
        dtype=float,
    )
    kp, kd = 0.6, 0.4
    q = Rotation.from_euler("xyz", [0.25, -0.40, 0.55]).as_quat()
    q_ref = Rotation.from_euler("xyz", [-0.10, 0.15, -0.20]).as_quat()
    w = np.array([0.4, -0.3, 0.5], dtype=float)
    w_ref = np.array([0.1, 0.05, -0.1], dtype=float)

    for I_mat in (I_diag, I_full):
        ctl = SO3AttitudeController(I_mat, kp=kp, kd=kd)
        tau = np.asarray(ctl.torque_command(q, w, q_ref, w_ref), dtype=float)

        R = quat_to_rotmat(q)
        R_d = quat_to_rotmat(q_ref)
        R_e = R_d.T @ R
        e_R = 0.5 * np.array([R_e[2, 1] - R_e[1, 2], R_e[0, 2] - R_e[2, 0], R_e[1, 0] - R_e[0, 1]])
        e_w = w - R_e.T @ w_ref
        gyro_term = np.cross(w, I_mat @ w)
        assert float(np.linalg.norm(gyro_term)) > 1e-4  # non-trivial gyroscopic coupling
        expected_tau = I_mat @ (-kp * e_R - kd * e_w) + gyro_term
        np.testing.assert_allclose(tau, expected_tau, atol=1e-12)


# ---------------------------------------------------------------------------
# 6. Commit C Polish Tests (W3 reference advancement, W6 golden regression)
# ---------------------------------------------------------------------------


def test_delay_compensation_constant_velocity_zero_steady_state_lag():
    """W3: Constant-velocity tracking with delay_compensation_s > 0 has zero v_ref * tau lag."""
    from eval.headless.core.defaults import JaxaControlChain, load_defaults

    tau = 0.06
    dt = 0.02
    v_const = np.array([0.12, -0.05, 0.03], dtype=float)

    # 1) JaxaTrackingController (ROS-agnostic): once EMA velocity converges to v_const,
    #    a vehicle moving exactly on the constant-velocity reference must command ~0 force.
    ctl = JaxaTrackingController(
        make_position_controller(CFG),
        make_attitude_controller(CFG),
        mass=MASS,
        delay_compensation_s=tau,
    )
    last_f = None
    for k in range(80):  # 1.6 s: EMA velocity converges to v_const to < 1e-10
        t = 1.0 + k * dt
        p_t = v_const * (t - 1.0)
        sp = _setpoint(p_t.tolist(), v_const.tolist(), [0.0, 0.0, 0.0], Q0)
        f, _ = ctl.step(t, (p_t.tolist(), Q0, t), G0, sp, t, setpoint_stamp=t)
        last_f = np.asarray(f, dtype=float)
    np.testing.assert_allclose(last_f, np.zeros(3), atol=1e-5)

    # 2) Headless JaxaControlChain: raw velocity equals v_const immediately -> exact zero force.
    ssot = load_defaults()
    chain = JaxaControlChain(
        ssot,
        optimal_thrust_allocation=True,
        delay_compensation_s=tau,
    )
    for k in range(10):
        t = k * dt
        p_t = v_const * t
        out = chain.step(
            t,
            p_t,
            v_const,
            np.array(Q0, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            p_t,
            v_const,
            np.array(Q0, dtype=np.float64),
            acc_des_world=np.zeros(3, dtype=np.float64),
        )
    np.testing.assert_allclose(out["force_body_cmd"], np.zeros(3), atol=1e-12)


def test_tracking_controller_default_off_golden_regression_vs_0ac88476():
    """W6: Deterministic golden-value regression against commit 0ac88476 across all 4 modes."""
    ctl = JaxaTrackingController(
        make_position_controller(CFG),
        make_attitude_controller(CFG),
    )

    q = [0.06407134625113301, -0.09115754524722854, 0.15343929785675845, 0.9818561717597461]
    q_df = [0.005, -0.004, 0.006, 0.9999614992588464]
    q_ref = [0.0, 0.0, 0.0, 1.0]
    gyro = [0.02, -0.015, 0.03]

    # Exact baseline outputs extracted from commit 0ac88476:
    # gnc_py/sobits_intball2_gnc/control/controllers/tracking_controller.py
    golden_hold = [
        (
            [0.16624502628663795, -0.15315720438010763, 0.022517340309658563],
            [-0.005442888412066483, 0.007151704682560117, -0.012247097179550795],
        ),
        (
            [0.07237771533242278, -0.06824689110712613, 0.004512283185815299],
            [-0.005442888412066483, 0.007151704682560117, -0.012247097179550795],
        ),
        (
            [0.0056612071662717044, -0.007896599282633116, -0.008284871951832364],
            [-0.005442888412066483, 0.007151704682560117, -0.012247097179550795],
        ),
    ]
    golden_traj = [
        (
            [0.1622074793302915, -0.16595182720755886, -0.2532463133841312],
            [-0.005154599719366281, 0.00624700143587974, -0.011538083075261468],
        ),
        (
            [0.11226033730749142, -0.16985689341668211, -0.10051049218000313],
            [-0.005154599719366281, 0.00624700143587974, -0.011538083075261468],
        ),
        (
            [0.07774494383015501, -0.17331571435210574, 0.006693806310297325],
            [-0.005154599719366281, 0.00624700143587974, -0.011538083075261468],
        ),
        (
            [0.054031774334643304, -0.17646216359593958, 0.08202603890091839],
            [-0.005154599719366281, 0.00624700143587974, -0.011538083075261468],
        ),
        (
            [0.03788016162640871, -0.17938995265566063, 0.13504782536176388],
            [-0.005154599719366281, 0.00624700143587974, -0.011538083075261468],
        ),
    ]
    golden_df = [
        (
            [0.039837246160118585, -0.020379625369718362, 0.009882544620088939],
            [-0.0005761164, 0.00041688215999999994, -0.0005152958399999999],
        ),
        (
            [0.039837246160118585, -0.020379625369718362, 0.009882544620088939],
            [-0.0005761164, 0.00041688215999999994, -0.0005152958399999999],
        ),
    ]

    # 1. HOLD mode
    ctl.set_checkpoints([([0.5, -0.3, 0.2], q_ref)])
    for k, (f_exp, tau_exp) in enumerate(golden_hold):
        t = 1.0 + k * 0.02
        pos = [0.4 + 0.002 * k, -0.25 - 0.001 * k, 0.18 + 0.0005 * k]
        f, tau = ctl.step(t, (pos, q, t), gyro, None, None)
        assert ctl.mode == ControlMode.HOLD
        np.testing.assert_allclose(f, f_exp, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(tau, tau_exp, rtol=0.0, atol=1e-15)

    # 2. TRAJECTORY mode
    for k, (f_exp, tau_exp) in enumerate(golden_traj):
        t = 1.10 + k * 0.02
        pos = [0.41 + 0.003 * k, -0.25 + 0.001 * k, 0.19 - 0.0005 * k]
        sp = {
            "p_des": [0.45 + 0.004 * k, -0.20, 0.22],
            "v_des": [0.12, -0.03, 0.02],
            "a_des": [0.01, -0.005, 0.002],
            "q_des": q_ref,
            "omega_des": [0.01, -0.02, 0.015],
        }
        f, tau = ctl.step(t, (pos, q, t), gyro, sp, t, setpoint_stamp=t)
        assert ctl.mode == ControlMode.TRAJECTORY
        np.testing.assert_allclose(f, f_exp, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(tau, tau_exp, rtol=0.0, atol=1e-15)

    # 3. DIRECT_FORCE mode
    ctl.release()
    for k, (f_exp, tau_exp) in enumerate(golden_df):
        t = 2.0 + k * 0.02
        pos = [0.43 + 0.002 * k, -0.24, 0.19]
        sp = {
            "p_des": [0.45, -0.20, 0.22],
            "v_des": [0.0, 0.0, 0.0],
            "a_des": [0.0, 0.0, 0.0],
            "q_des": q_ref,
            "omega_des": [0.0, 0.0, 0.0],
        }
        f, tau = ctl.step(
            t,
            (pos, q_df, t),
            [0.005, -0.003, 0.002],
            sp,
            t,
            setpoint_stamp=t,
            direct_force=[0.04, -0.02, 0.01],
            direct_force_t=t,
            direct_force_stamp=t,
        )
        assert ctl.mode == ControlMode.DIRECT_FORCE
        np.testing.assert_allclose(f, f_exp, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(tau, tau_exp, rtol=0.0, atol=1e-15)

    # 4. FREE_DRIFT mode
    t = 2.06
    f, tau = ctl.step(t, ([0.44, -0.24, 0.19], q, t), gyro, None, None, free_drift=True)
    assert ctl.mode == ControlMode.FREE_DRIFT
    assert f == [0.0, 0.0, 0.0]
    assert tau == [0.0, 0.0, 0.0]

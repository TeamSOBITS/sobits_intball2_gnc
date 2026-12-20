"""Unit tests for IDEA-C4 Step 1: OptimalThrustAllocator and control wiring."""
import os
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from sobits_intball2_gnc.common.dynamics.wrench_envelope import (
    wrench_envelope_halfspaces,
    wrench_usage,
)
from sobits_intball2_gnc.control.allocators.optimal_thrust_allocator import (
    AllocationResult,
    DEFAULT_FORCE_WEIGHT,
    DEFAULT_REG_LAMBDA,
    DEFAULT_TORQUE_WEIGHT,
    OptimalThrustAllocator,
    build_wrench_matrix,
)
from sobits_intball2_gnc.control.controllers.jaxa_control_params import (
    extract_thrust_allocator_params,
    load_jaxa_control,
)
from sobits_intball2_gnc.control.allocators.thrust_allocator import ThrustAllocator
from sobits_intball2_gnc.control.controllers.tracking_controller import JaxaTrackingController

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
GNC_PARAMS_YAML = CONFIG_DIR / "gnc_params.yaml"
JAXA_CONTROL_YAML = CONFIG_DIR / "jaxa_control.yaml"


def _jaxa_wp_wm_allocate_and_saturate(force, torque, alloc_params, n_saturation=4):
    """Exact mirror of C++ ``JaxaThrustAllocator::allocate`` + ``duty`` + ``saturation``."""
    y = np.concatenate([np.asarray(force, dtype=float), np.asarray(torque, dtype=float)])
    pp = np.where(y > 0.0, y, 0.0)
    pm = np.where(y < 0.0, -y, 0.0)
    u_raw = alloc_params["wp"] @ pp + alloc_params["wm"] @ pm
    u_raw = u_raw - float(np.min(u_raw))
    fj = np.maximum(0.0, u_raw + alloc_params["fj0"])
    pwm = alloc_params["kj"] * np.sqrt(fj)
    sat_count = int(np.sum(pwm > alloc_params["pwm_max"]))
    if sat_count >= n_saturation:
        order = np.argsort(-pwm)
        pwm_sat = np.zeros_like(pwm)
        pwm_sat[order[:n_saturation]] = alloc_params["pwm_max"]
    else:
        pwm_sat = np.minimum(pwm, alloc_params["pwm_max"])
    u_achieved = np.maximum(0.0, (pwm_sat / alloc_params["kj"]) ** 2 - alloc_params["fj0"])
    return u_raw, u_achieved, pwm_sat, sat_count


class _DummyPositionController:
    """Deterministic lightweight PD position controller (no C++ extension required)."""

    def __init__(self, mass=3.216, kp=0.6219, kd=1.1152):
        self.mass = mass
        self.kp = kp
        self.kd = kd
        self.frozen = False

    def reset(self):
        pass

    def set_freeze_integral(self, freeze: bool):
        self.frozen = bool(freeze)

    def force_command(self, stamp, pos, vel, quat, r_ref, v_ref, a_ref):
        p_err = np.asarray(r_ref, dtype=float) - np.asarray(pos, dtype=float)
        v_err = np.asarray(v_ref, dtype=float) - np.asarray(vel, dtype=float)
        f = self.mass * (self.kp * p_err + self.kd * v_err + np.asarray(a_ref, dtype=float))
        return f.tolist()


class _DummyAttitudeController:
    """Deterministic lightweight attitude PD controller (no C++ extension required)."""

    def __init__(self, inertia=0.0136, kp=2.6181, kd=3.2361):
        self.inertia = inertia
        self.kp = kp
        self.kd = kd

    def torque_command(self, quat, gyro, q_ref, w_ref):
        q = np.asarray(quat, dtype=float)
        qr = np.asarray(q_ref, dtype=float)
        # Small-angle vector error approximation for unit testing
        q_err_vec = qr[:3] - q[:3]
        w_err = np.asarray(w_ref, dtype=float) - np.asarray(gyro, dtype=float)
        tau = self.inertia * (self.kp * q_err_vec + self.kd * w_err)
        return tau.tolist()


def test_physical_model_matches_thrust_allocator_and_jaxa_params():
    """B matrix, kj, fj_max, fj0, pwm_max match ThrustAllocator and jaxa_control.yaml."""
    ta = ThrustAllocator()
    jc = load_jaxa_control(str(JAXA_CONTROL_YAML))
    jp = extract_thrust_allocator_params(jc)

    opt = OptimalThrustAllocator.from_thrust_allocator(
        ta, fj0=jp["fj0"], pwm_max=jp["pwm_max"]
    )
    assert opt.B.shape == (6, 8)
    assert np.allclose(opt.B, ta.A, atol=1e-15)
    assert np.allclose(opt.B, build_wrench_matrix(), atol=1e-15)
    assert np.allclose(opt.kj, jp["kj"], atol=1e-9)
    assert np.allclose(opt.u_max, jc["fan"]["Fmax"], atol=1e-12)
    assert np.allclose(opt.fj0, jp["fj0"], atol=1e-12)
    assert opt.pwm_max == pytest.approx(jp["pwm_max"])

    # Round-trip thrust <-> duty consistency
    u_sample = np.linspace(0.0, 0.06, 8)
    duty = opt.thrust_to_duty(u_sample)
    assert np.all((duty >= 0.0) & (duty <= 1.0))
    u_back = opt.duty_to_thrust(duty)
    assert np.allclose(u_back, u_sample, atol=1e-7)


def test_box_constraints_and_kkt_optimality_random_200_points():
    """1. Strict 8-fan box constraints u_min <= u_i <= u_max across 200 random wrenches."""
    opt = OptimalThrustAllocator()
    rng = np.random.default_rng(20261216)

    # 100 interior feasible points + 100 wide-range (mostly infeasible) points
    for idx in range(200):
        if idx < 100:
            u_true = rng.uniform(0.0, 0.06, size=8)
            w_des = opt.B @ u_true
            f_des, tau_des = w_des[:3], w_des[3:]
        else:
            f_des = rng.uniform(-0.30, 0.30, size=3)
            tau_des = rng.uniform(-0.02, 0.02, size=3)
            w_des = np.concatenate([f_des, tau_des])

        res = opt.allocate(f_des, tau_des)
        assert isinstance(res, AllocationResult)
        assert res.u_thrust.shape == (8,)
        assert res.duty.shape == (8,)
        assert res.wrench_achieved.shape == (6,)
        assert res.wrench_error.shape == (6,)

        # Strict box constraints
        assert np.all(res.u_thrust >= opt.u_min - 1e-12)
        assert np.all(res.u_thrust <= opt.u_max + 1e-12)
        assert np.all(res.duty >= 0.0)
        assert np.all(res.duty <= opt.pwm_max)

        # Consistency of derived fields
        assert np.allclose(res.wrench_achieved, opt.B @ res.u_thrust, atol=1e-12)
        assert np.allclose(res.wrench_error, res.wrench_achieved - w_des, atol=1e-12)
        assert res.power_l2 == pytest.approx(float(np.dot(res.u_thrust, res.u_thrust)), abs=1e-15)
        assert res.saturated == bool(np.any(res.saturated_upper_mask))
        assert res.converged is True

        # KKT optimality check for min 0.5 u^T H u - g^T u s.t. u_min <= u <= u_max
        g = opt._BtW2 @ w_des
        grad = opt._H @ res.u_thrust - g
        at_lo = res.u_thrust <= opt.u_min + 1e-10
        at_hi = res.u_thrust >= opt.u_max - 1e-10
        kkt = np.where(at_lo, np.minimum(grad, 0.0), np.where(at_hi, np.maximum(grad, 0.0), grad))
        assert float(np.max(np.abs(kkt))) < 1e-8


def test_beats_jaxa_wp_wm_on_oblique_and_combined_wrenches():
    """2. Where JAXA Wp/Wm saturates on oblique/combined wrenches inside the physical
    envelope, OptimalThrustAllocator stays unsaturated, tracks accurately, and saves power.
    """
    jc = load_jaxa_control(str(JAXA_CONTROL_YAML))
    jp = extract_thrust_allocator_params(jc)
    opt = OptimalThrustAllocator()
    H, g = wrench_envelope_halfspaces(opt.B, float(opt.u_max[0]))

    cases = [
        ("oblique_force", np.array([0.09, 0.04, 0.04]), np.array([0.0, 0.0, 0.0])),
        ("oblique_plus_tz", np.array([0.08, 0.04, 0.03]), np.array([0.0, 0.0, 0.0015])),
        ("diag_force", np.array([0.08, 0.045, 0.045]), np.array([0.0, 0.0, 0.0])),
    ]

    for name, f_des, tau_des in cases:
        w_des = np.concatenate([f_des, tau_des])
        # Verify test case lies strictly inside the true 24-facet physical envelope
        assert wrench_usage(H, g, w_des) < 0.98, f"{name} should be strictly interior"

        _, u_jaxa, _, jaxa_sat_cnt = _jaxa_wp_wm_allocate_and_saturate(
            f_des, tau_des, jp, n_saturation=jc["fan"]["n_saturation"]
        )
        w_jaxa = opt.B @ u_jaxa
        jaxa_f_err = float(np.linalg.norm(w_jaxa[:3] - f_des))

        res = opt.allocate(f_des, tau_des)
        opt_f_err = float(np.linalg.norm(res.wrench_error[:3]))
        opt_t_err = float(np.linalg.norm(res.wrench_error[3:]))

        assert jaxa_sat_cnt >= 1, f"Expected JAXA Wp/Wm to saturate on {name}"
        assert not res.saturated, f"OptimalThrustAllocator should not saturate on {name}"
        assert opt_f_err < 1.0e-3, f"{name}: opt_f_err={opt_f_err}"
        assert opt_t_err < 1.0e-5, f"{name}: opt_t_err={opt_t_err}"
        assert opt_f_err < jaxa_f_err * 0.1, (
            f"{name}: expected much smaller force error ({opt_f_err} vs {jaxa_f_err})"
        )

    # Power comparison on 50 random interior wrenches that JAXA can achieve without saturation
    rng = np.random.default_rng(7)
    opt_powers = []
    jaxa_powers = []
    for _ in range(50):
        u_feas = rng.uniform(0.0, 0.025, size=8)
        w = opt.B @ u_feas
        _, u_jaxa, _, sat_cnt = _jaxa_wp_wm_allocate_and_saturate(w[:3], w[3:], jp)
        if sat_cnt == 0:
            res = opt.allocate(w[:3], w[3:])
            opt_powers.append(res.power_l2)
            jaxa_powers.append(float(np.dot(u_jaxa, u_jaxa)))
    assert len(opt_powers) >= 10
    assert float(np.mean(opt_powers)) <= float(np.mean(jaxa_powers)) + 1e-9


def test_attitude_torque_priority_outside_physical_envelope():
    """3. Under excessive out-of-envelope wrench, attitude torque is preserved over force."""
    opt = OptimalThrustAllocator(force_weight=1.0, torque_weight=100.0, reg_lambda=1e-4)

    # Excessive translational force (~1.5-2x ceiling) + feasible 3-axis torque
    f_des = np.array([0.22, 0.08, 0.08])
    tau_des = np.array([0.0008, -0.0010, 0.0020])
    res = opt.allocate(f_des, tau_des)

    assert res.saturated
    # Torque is preserved with much smaller relative error while translational force absorbs saturation
    tau_rel_err = float(np.linalg.norm(res.wrench_error[3:])) / float(np.linalg.norm(tau_des))
    f_rel_err = float(np.linalg.norm(res.wrench_error[:3])) / float(np.linalg.norm(f_des))
    assert tau_rel_err < 0.10, f"Expected torque preserved (tau_rel_err={tau_rel_err:.4f})"
    assert f_rel_err > 0.30, f"Expected force to absorb saturation (f_rel_err={f_rel_err:.4f})"
    assert tau_rel_err < f_rel_err * 0.25

    # Compare against low torque weight to confirm weighting drives torque priority
    opt_low_wt = OptimalThrustAllocator(force_weight=1.0, torque_weight=1.0, reg_lambda=1e-4)
    res_low_wt = opt_low_wt.allocate(f_des, tau_des)
    assert float(np.linalg.norm(res.wrench_error[3:])) < float(
        np.linalg.norm(res_low_wt.wrench_error[3:])
    )


def test_zero_nan_inf_safety_and_runtime_performance():
    """4. Safe handling of zero, NaN, Inf, malformed inputs, and < 1 ms per-step runtime."""
    opt = OptimalThrustAllocator()

    # Zero wrench
    res0 = opt.allocate([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    assert np.all(res0.u_thrust == 0.0)
    assert np.all(res0.duty == 0.0)
    assert np.all(res0.wrench_achieved == 0.0)
    assert np.all(res0.wrench_error == 0.0)
    assert not res0.saturated
    assert res0.power_l2 == 0.0
    assert res0.iterations == 0

    # NaN / Inf / wrong shape degrade safely to zero thrust and zero duty
    for bad_f, bad_tau in [
        ([np.nan, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ([0.05, 0.0, 0.0], [0.0, np.inf, 0.0]),
        ([-np.inf, 0.0, 0.0], [0.0, 0.0, 0.001]),
        ([0.05, 0.0], [0.0, 0.0, 0.0]),
    ]:
        res_bad = opt.allocate(bad_f, bad_tau)
        assert np.all(np.isfinite(res_bad.u_thrust))
        assert np.all(np.isfinite(res_bad.duty))
        assert np.all(res_bad.u_thrust == 0.0)
        assert np.all(res_bad.duty == 0.0)
        assert not res_bad.saturated

    # Performance benchmark: 200 random calls must average well under 1.0 ms/step
    rng = np.random.default_rng(123)
    samples = [
        (rng.uniform(-0.20, 0.20, size=3), rng.uniform(-0.01, 0.01, size=3))
        for _ in range(200)
    ]
    # Warm-up
    for f, tau in samples[:10]:
        opt.allocate(f, tau)
    t0 = time.perf_counter()
    for f, tau in samples:
        opt.allocate(f, tau)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(samples)
    assert elapsed_ms < 1.0, f"Mean allocation time {elapsed_ms:.3f} ms >= 1.0 ms"


def test_gnc_params_yaml_defaults_stage_c_and_tracking_controller_bit_identical():
    """5. Stage C default ON in gnc_params.yaml and bit-for-bit identical OFF control output."""
    cfg = yaml.safe_load(GNC_PARAMS_YAML.read_text(encoding="utf-8"))["/**"]["ros__parameters"]
    ctrl_cfg = cfg["control"]
    assert ctrl_cfg["optimal_thrust_allocation_enabled"] is True
    assert float(ctrl_cfg["optimal_thrust_force_weight"]) == pytest.approx(DEFAULT_FORCE_WEIGHT)
    assert float(ctrl_cfg["optimal_thrust_torque_weight"]) == pytest.approx(DEFAULT_TORQUE_WEIGHT)
    assert float(ctrl_cfg["optimal_thrust_reg_lambda"]) == pytest.approx(DEFAULT_REG_LAMBDA)
    assert ctrl_cfg["direct_fan_duty_topic"] == "/ctl/duty"

    # Bit-for-bit parity between default JaxaTrackingController and explicit OFF
    q0 = [0.0, 0.0, 0.0, 1.0]
    g0 = [0.0, 0.0, 0.0]
    c_default = JaxaTrackingController(_DummyPositionController(), _DummyAttitudeController())
    c_off = JaxaTrackingController(
        _DummyPositionController(),
        _DummyAttitudeController(),
        optimal_thrust_allocation_enabled=False,
    )
    assert not c_default.optimal_thrust_allocation_enabled
    assert c_default.last_allocation is None

    setpoint = {
        "p_des": [0.15, -0.08, 0.05],
        "v_des": [0.02, 0.0, 0.0],
        "a_des": [0.01, 0.005, 0.0],
        "q_des": [0.02, -0.01, 0.03, 0.9993],
        "omega_des": [0.0, 0.0, 0.01],
    }
    for k in range(10):
        t = 1.0 + 0.02 * k
        pose = ([0.01 * k, -0.005 * k, 0.0], q0, t)
        out_def = c_default.step(t, pose, g0, setpoint, t)
        out_off = c_off.step(t, pose, g0, setpoint, t)
        assert out_def == out_off
        assert c_default.last_allocation is None
        assert c_off.last_allocation is None


def test_tracking_controller_optimal_allocation_on_and_24facet_alignment():
    """When ON, JaxaTrackingController computes 8-fan duty and aligns with 24-facet projection."""
    ta = ThrustAllocator()
    envelope = wrench_envelope_halfspaces(ta.A, ta.fj_max)
    opt = OptimalThrustAllocator.from_thrust_allocator(ta)

    ctrl = JaxaTrackingController(
        _DummyPositionController(),
        _DummyAttitudeController(),
        wrench_envelope=envelope,
        trajectory_envelope_projection=True,
        trajectory_envelope_rho=0.95,
        trajectory_envelope_allocator_aware=False,
        optimal_thrust_allocation_enabled=True,
        optimal_thrust_allocator=opt,
    )
    q0 = [0.0, 0.0, 0.0, 1.0]
    g0 = [0.0, 0.0, 0.0]
    # Large oblique position error that triggers 24-facet projection onto rho=0.95 envelope
    setpoint = {
        "p_des": [0.5, 0.25, 0.25],
        "v_des": [0.0, 0.0, 0.0],
        "a_des": [0.0, 0.0, 0.0],
        "q_des": q0,
        "omega_des": g0,
    }
    f_cmd, tau_cmd = ctrl.step(1.0, ([0.0, 0.0, 0.0], q0, 1.0), g0, setpoint, 1.0)
    res = ctrl.last_allocation
    assert res is not None
    assert res.duty.shape == (8,)
    assert np.all((res.duty >= 0.0) & (res.duty <= 1.0))
    # Because 24-facet projection scales into rho=0.95 of the physical envelope,
    # OptimalThrustAllocator realizes the projected wrench without saturation.
    assert not res.saturated
    assert np.allclose(res.wrench_achieved[:3], f_cmd, atol=1e-3)
    assert np.allclose(res.wrench_achieved[3:], tau_cmd, atol=1e-5)

    diag = ctrl.allocation_diagnostics()
    assert diag["alloc_steps"] == 1
    assert diag["alloc_saturated_steps"] == 0
    assert diag["alloc_sat_rate"] == 0.0
    assert diag["power_l2_mean"] > 0.0
    assert diag["last_iterations"] >= 1

    # Free drift / missing TF -> zero duty
    f_zero, tau_zero = ctrl.step(1.02, None, g0, setpoint, 1.0, free_drift=True)
    assert f_zero == [0.0, 0.0, 0.0]
    assert tau_zero == [0.0, 0.0, 0.0]
    assert np.all(ctrl.last_allocation.duty == 0.0)


def _load_fan_duty_publisher_class(monkeypatch):
    """Import FanDutyPublisher, stubbing rclpy/msgs only when ROS 2 is absent."""
    import importlib
    import sys
    import types

    try:
        mod = importlib.import_module("sobits_intball2_gnc.control.ros.fan_duty_publisher")
        return mod.FanDutyPublisher
    except ModuleNotFoundError:
        pass

    rclpy_mod = types.ModuleType("rclpy")
    rclpy_node_mod = types.ModuleType("rclpy.node")
    rclpy_node_mod.Node = object
    rclpy_qos_mod = types.ModuleType("rclpy.qos")
    rclpy_qos_mod.QoSProfile = lambda **kwargs: kwargs
    rcl_if_mod = types.ModuleType("rcl_interfaces")
    rcl_if_msg_mod = types.ModuleType("rcl_interfaces.msg")
    rcl_if_msg_mod.ParameterDescriptor = lambda **kwargs: kwargs
    std_msgs_mod = types.ModuleType("std_msgs")
    std_msgs_msg_mod = types.ModuleType("std_msgs.msg")
    std_msgs_msg_mod.Float64MultiArray = object
    std_msgs_msg_mod.MultiArrayDimension = object

    import importlib.util

    for name, mod in (
        ("rclpy", rclpy_mod),
        ("rclpy.node", rclpy_node_mod),
        ("rclpy.qos", rclpy_qos_mod),
        ("rcl_interfaces", rcl_if_mod),
        ("rcl_interfaces.msg", rcl_if_msg_mod),
        ("std_msgs", std_msgs_mod),
        ("std_msgs.msg", std_msgs_msg_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    mod_path = (
        Path(__file__).resolve().parent.parent
        / "sobits_intball2_gnc"
        / "control"
        / "ros"
        / "fan_duty_publisher.py"
    )
    spec = importlib.util.spec_from_file_location("_fan_duty_publisher_stubbed", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.FanDutyPublisher


def test_fan_duty_publisher_clamp_non_finite_degrades_to_zero(monkeypatch):
    """FanDutyPublisher._clamp() safely clamps NaN, +inf, and -inf to 0.0."""
    FanDutyPublisher = _load_fan_duty_publisher_class(monkeypatch)
    warnings = []

    class _FakeLogger:
        def warn(self, msg):
            warnings.append(str(msg))

    class _FakeNode:
        def get_logger(self):
            return _FakeLogger()

    pub = FanDutyPublisher.__new__(FanDutyPublisher)
    pub._node = _FakeNode()

    assert pub._clamp(float("nan")) == 0.0
    assert pub._clamp(float("inf"), fan_id=1) == 0.0
    assert pub._clamp(float("-inf"), fan_id=2) == 0.0
    assert len(warnings) == 3

    # Sanity check finite clamping still works as expected
    assert pub._clamp(-0.5) == 0.0
    assert pub._clamp(1.5) == 1.0
    assert pub._clamp(0.42) == pytest.approx(0.42)


def test_overflow_wrench_degrades_to_zero_without_nan_or_full_throttle():
    """Excessive wrench (1e200 / 1e308) degrades to zero thrust & duty, never NaN or full throttle."""
    opt = OptimalThrustAllocator()
    for mag in (1e200, 1e308):
        for f_des, tau_des in (
            ([mag, 0.0, 0.0], [0.0, 0.0, 0.0]),
            ([mag, mag, mag], [mag, mag, mag]),
        ):
            res = opt.allocate(f_des, tau_des)
            assert np.all(np.isfinite(res.u_thrust))
            assert np.all(np.isfinite(res.duty))
            assert np.all(res.u_thrust == 0.0)
            assert np.all(res.duty == 0.0)
            assert not res.saturated
            assert res.converged is False


def test_nan_input_with_positive_fj0_and_u_min_degrades_to_zero_duty():
    """When fj0 > 0 or u_min > 0, NaN input still degrades unconditionally to zero thrust and duty."""
    opt_fj0 = OptimalThrustAllocator(fj0=0.005)
    res_fj0 = opt_fj0.allocate([float("nan"), 0.0, 0.0], [0.0, 0.0, 0.0])
    assert np.all(res_fj0.u_thrust == 0.0)
    assert np.all(res_fj0.duty == 0.0)
    assert res_fj0.converged is False

    opt_umin = OptimalThrustAllocator(u_min=0.002, fj0=0.005)
    res_umin = opt_umin.allocate([0.0, float("inf"), 0.0], [0.0, 0.0, 0.0])
    assert np.all(res_umin.u_thrust == 0.0)
    assert np.all(res_umin.duty == 0.0)
    assert res_umin.converged is False


def test_allocation_result_converged_true_on_normal_solutions():
    """AllocationResult.converged is True for nominal, saturated, and zero-wrench solves."""
    opt = OptimalThrustAllocator()
    res_zero = opt.allocate([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    assert res_zero.converged is True

    res_interior = opt.allocate([0.05, -0.02, 0.01], [0.0005, -0.0003, 0.0004])
    assert res_interior.converged is True

    res_sat = opt.allocate([0.25, 0.10, 0.10], [0.001, -0.001, 0.002])
    assert res_sat.saturated is True
    assert res_sat.converged is True

"""Unit tests for ControlModeManager and JaxaTrackingController DirectForce integration."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from sobits_intball2_gnc.common.dynamics.wrench_envelope import (
    wrench_envelope_halfspaces,
    wrench_usage,
)
from sobits_intball2_gnc.control.ros.direct_force_subscriber import (
    stamp_to_ns,
    stamp_to_sec,
)
from sobits_intball2_gnc.control.controllers.control_mode_manager import (
    ControlMode,
    ControlModeManager,
)
from sobits_intball2_gnc.control.controllers.jaxa_control_params import (
    load_jaxa_control,
    make_attitude_controller,
    make_position_controller,
)
from sobits_intball2_gnc.control.controllers.tracking_controller import (
    JaxaTrackingController,
)
from sobits_intball2_gnc.control.allocators.thrust_allocator import ThrustAllocator

CFG = load_jaxa_control(
    os.path.join(os.path.dirname(__file__), "..", "config", "jaxa_control.yaml")
)
Q0 = [0.0, 0.0, 0.0, 1.0]
G0 = [0.0, 0.0, 0.0]
_ALLOC = ThrustAllocator()
_H, _G = wrench_envelope_halfspaces(_ALLOC.A, _ALLOC.fj_max)


class _SpyPositionController:
    """Wraps a real JaxaPositionController to count reset() calls."""

    def __init__(self, inner):
        self._inner = inner
        self.reset_count = 0

    def reset(self):
        self.reset_count += 1
        return self._inner.reset()

    def force_command(self, *args, **kwargs):
        return self._inner.force_command(*args, **kwargs)


def _setpoint(p, q=None):
    return {
        "p_des": list(p),
        "v_des": list(G0),
        "a_des": list(G0),
        "q_des": list(Q0 if q is None else q),
        "omega_des": list(G0),
    }


def _make_controller(with_spy=False):
    pos = make_position_controller(CFG)
    if with_spy:
        pos = _SpyPositionController(pos)
    att = make_attitude_controller(CFG)
    ctrl = JaxaTrackingController(
        pos,
        att,
        vel_filter_alpha=0.3,
        trajectory_timeout=0.2,
        tf_timeout=1.0,
        imu_timeout=1.0,
        direct_force_timeout=0.15,
        stamp_tolerance=0.05,
        max_force_norm=0.25,
        hold_latch_speed=0.005,
        wrench_envelope=(_H, _G),
    )
    return (ctrl, pos) if with_spy else ctrl


def test_mode_priority_hierarchy():
    mgr = ControlModeManager()
    # FREE_DRIFT beats FAULT_STOP, DIRECT_FORCE, TRAJECTORY, HOLD.
    d = mgr.evaluate(
        1.0,
        free_drift=True,
        tf_ok=False,
        imu_ok=False,
        traj_live=True,
        traj_stamp=1.0,
        direct_force=[0.05, 0.0, 0.0],
        direct_force_t=1.0,
        direct_force_stamp=1.0,
    )
    assert d.mode == ControlMode.FREE_DRIFT

    # FAULT_STOP beats DIRECT_FORCE, TRAJECTORY, HOLD.
    d = mgr.evaluate(
        1.0,
        free_drift=False,
        tf_ok=False,
        imu_ok=True,
        traj_live=True,
        traj_stamp=1.0,
        direct_force=[0.05, 0.0, 0.0],
        direct_force_t=1.0,
        direct_force_stamp=1.0,
    )
    assert d.mode == ControlMode.FAULT_STOP

    # DIRECT_FORCE beats TRAJECTORY and HOLD.
    d = mgr.evaluate(
        1.0,
        free_drift=False,
        tf_ok=True,
        imu_ok=True,
        traj_live=True,
        traj_stamp=1.0,
        direct_force=[0.05, 0.0, 0.0],
        direct_force_t=1.0,
        direct_force_stamp=1.0,
    )
    assert d.mode == ControlMode.DIRECT_FORCE

    # TRAJECTORY beats HOLD when direct_force is stale.
    d = mgr.evaluate(
        1.20,
        free_drift=False,
        tf_ok=True,
        imu_ok=True,
        traj_live=True,
        traj_stamp=1.20,
    )
    assert d.mode == ControlMode.TRAJECTORY

    # HOLD when neither direct_force nor trajectory is live.
    d = mgr.evaluate(1.50, free_drift=False, tf_ok=True, imu_ok=True, traj_live=False)
    assert d.mode == ControlMode.HOLD


def test_stamp_50ms_boundary_49ms_ok_50ms_ok_51ms_ng():
    mgr = ControlModeManager(stamp_tolerance=0.05, direct_force_reentry_dwell_s=0.0)

    # 49 ms diff -> DIRECT_FORCE allowed.
    d49 = mgr.evaluate(
        2.0,
        traj_live=True,
        traj_stamp=2.000,
        direct_force=[0.05, 0.0, 0.0],
        direct_force_t=2.0,
        direct_force_stamp=2.049,
    )
    assert d49.mode == ControlMode.DIRECT_FORCE

    # 50 ms exact diff -> DIRECT_FORCE allowed.
    d50 = mgr.evaluate(
        2.02,
        traj_live=True,
        traj_stamp=2.000,
        direct_force=[0.05, 0.0, 0.0],
        direct_force_t=2.02,
        direct_force_stamp=2.050,
    )
    assert d50.mode == ControlMode.DIRECT_FORCE

    # 51 ms diff -> safe fallback to TRAJECTORY with reset flag.
    d51 = mgr.evaluate(
        2.04,
        traj_live=True,
        traj_stamp=2.000,
        direct_force=[0.05, 0.0, 0.0],
        direct_force_t=2.04,
        direct_force_stamp=2.051,
    )
    assert d51.mode == ControlMode.TRAJECTORY
    assert d51.reason == "stamp_mismatch"
    assert d51.needs_pos_reset is True


def test_stamp_negative_delta_and_exact_50ms_nanosecond_boundary():
    mgr = ControlModeManager(stamp_tolerance=0.05, direct_force_reentry_dwell_s=0.0)

    # Negative delta (df_stamp < traj_stamp) within 50 ms (-49 ms and exact -50.000 ms).
    d_neg49 = mgr.evaluate(
        2.0,
        traj_live=True,
        traj_stamp=2.000,
        direct_force=[0.05, 0.0, 0.0],
        direct_force_t=2.0,
        direct_force_stamp=1.951,
    )
    assert d_neg49.mode == ControlMode.DIRECT_FORCE

    d_neg50 = mgr.evaluate(
        2.02,
        traj_live=True,
        traj_stamp=2.000,
        direct_force=[0.05, 0.0, 0.0],
        direct_force_t=2.02,
        direct_force_stamp=1.950,
    )
    assert d_neg50.mode == ControlMode.DIRECT_FORCE

    # Negative delta outside 50 ms (-51 ms) -> rejected.
    d_neg51 = mgr.evaluate(
        2.04,
        traj_live=True,
        traj_stamp=2.000,
        direct_force=[0.05, 0.0, 0.0],
        direct_force_t=2.04,
        direct_force_stamp=1.949,
    )
    assert d_neg51.mode == ControlMode.TRAJECTORY
    assert d_neg51.reason == "stamp_mismatch"

    # Exact 50.000000 ms vs 50.000001 ms at Unix epoch scale using integer ns.
    base_ns = 1_700_000_000_000_000_000
    d_exact_ns = mgr.evaluate(
        2.06,
        traj_live=True,
        traj_stamp_ns=base_ns,
        direct_force=[0.05, 0.0, 0.0],
        direct_force_t=2.06,
        direct_force_stamp_ns=base_ns + 50_000_000,
    )
    assert d_exact_ns.mode == ControlMode.DIRECT_FORCE

    d_over_1ns = mgr.evaluate(
        2.08,
        traj_live=True,
        traj_stamp_ns=base_ns,
        direct_force=[0.05, 0.0, 0.0],
        direct_force_t=2.08,
        direct_force_stamp_ns=base_ns + 50_000_001,
    )
    assert d_over_1ns.mode == ControlMode.TRAJECTORY
    assert d_over_1ns.reason == "stamp_mismatch"


@pytest.mark.parametrize(
    "df_stamp,traj_stamp",
    [
        (0.0, 0.0),
        (0.0, 2.0),
        (2.0, 0.0),
        (-1.0, 2.0),
        (2.0, -1.0),
    ],
)
def test_zero_or_negative_timestamps_never_enter_direct_force(df_stamp, traj_stamp):
    mgr = ControlModeManager(stamp_tolerance=0.05)
    d = mgr.evaluate(
        2.0,
        traj_live=True,
        traj_stamp=traj_stamp,
        direct_force=[0.05, 0.0, 0.0],
        direct_force_t=2.0,
        direct_force_stamp=df_stamp,
    )
    assert d.mode == ControlMode.TRAJECTORY
    assert d.reason == "stamp_missing"


def test_zero_ros_stamp_converted_via_subscriber_helpers_rejected():
    zero_stamp = SimpleNamespace(sec=0, nanosec=0)
    mgr = ControlModeManager(stamp_tolerance=0.05)
    d = mgr.evaluate(
        2.0,
        traj_live=True,
        traj_stamp=stamp_to_sec(zero_stamp),
        traj_stamp_ns=stamp_to_ns(zero_stamp),
        direct_force=[0.05, 0.0, 0.0],
        direct_force_t=2.0,
        direct_force_stamp=stamp_to_sec(zero_stamp),
        direct_force_stamp_ns=stamp_to_ns(zero_stamp),
    )
    assert d.mode == ControlMode.TRAJECTORY
    assert d.reason == "stamp_missing"


def test_negative_age_sim_time_reset_rejects_stale_direct_force():
    mgr = ControlModeManager(direct_force_timeout=0.15, stamp_tolerance=0.05)

    # Active DIRECT_FORCE at t=10.0.
    d1 = mgr.evaluate(
        10.0,
        traj_live=True,
        traj_stamp=10.0,
        direct_force=[0.05, 0.0, 0.0],
        direct_force_t=10.0,
        direct_force_stamp=10.0,
    )
    assert d1.mode == ControlMode.DIRECT_FORCE

    # Sim clock resets backward to t=0.5 with no new direct_force sample -> negative age rejected.
    d_reset = mgr.evaluate(
        0.5,
        traj_live=True,
        traj_stamp=10.0,
    )
    assert d_reset.mode == ControlMode.TRAJECTORY
    assert d_reset.reason == "direct_force_clock_reset"
    assert d_reset.needs_pos_reset is True
    assert mgr.last_valid_direct_force is None

    # Advancing time back to t=10.0 without a new sample must NOT resurrect the old cache.
    d_later = mgr.evaluate(
        10.0,
        traj_live=True,
        traj_stamp=10.0,
    )
    assert d_later.mode == ControlMode.TRAJECTORY


def test_single_invalid_sample_resilience_and_015s_watchdog_timeout():
    mgr = ControlModeManager(direct_force_timeout=0.15, stamp_tolerance=0.05, max_force_norm=0.25)

    # Valid sample at t=1.00.
    d = mgr.evaluate(
        1.00,
        traj_live=True,
        traj_stamp=1.00,
        direct_force=[0.06, -0.02, 0.01],
        direct_force_t=1.00,
        direct_force_stamp=1.00,
    )
    assert d.mode == ControlMode.DIRECT_FORCE
    assert d.direct_force == [0.06, -0.02, 0.01]

    # Single NaN sample at t=1.05 -> retains previous valid value and stays DIRECT_FORCE.
    d_nan = mgr.evaluate(
        1.05,
        traj_live=True,
        traj_stamp=1.02,
        direct_force=[float("nan"), 0.0, 0.0],
        direct_force_t=1.05,
        direct_force_stamp=1.02,
    )
    assert d_nan.mode == ControlMode.DIRECT_FORCE
    assert d_nan.direct_force == [0.06, -0.02, 0.01]

    # Oversized sample at t=1.10 -> still within 0.15s of t=1.00, retains previous valid value.
    d_big = mgr.evaluate(
        1.10,
        traj_live=True,
        traj_stamp=1.03,
        direct_force=[0.30, 0.0, 0.0],
        direct_force_t=1.10,
        direct_force_stamp=1.03,
    )
    assert d_big.mode == ControlMode.DIRECT_FORCE
    assert d_big.direct_force == [0.06, -0.02, 0.01]

    # Still no valid recovery past 0.15s (t=1.16, age=0.16 > 0.15) -> watchdog timeout -> TRAJECTORY.
    d_to = mgr.evaluate(
        1.16,
        traj_live=True,
        traj_stamp=1.03,
        direct_force=[float("inf"), 0.0, 0.0],
        direct_force_t=1.16,
        direct_force_stamp=1.03,
    )
    assert d_to.mode == ControlMode.TRAJECTORY
    assert d_to.reason == "direct_force_timeout"
    assert d_to.needs_pos_reset is True


def test_direct_force_to_trajectory_calls_position_controller_reset():
    ctrl, pos_spy = _make_controller(with_spy=True)
    sp = _setpoint([0.2, 0.0, 0.0])

    # Enter DIRECT_FORCE.
    ctrl.step(
        1.00,
        ([0.0, 0.0, 0.0], Q0, 1.00),
        G0,
        sp,
        1.00,
        setpoint_stamp=1.00,
        direct_force=[0.05, 0.0, 0.0],
        direct_force_t=1.00,
        direct_force_stamp=1.00,
        imu_t=1.00,
    )
    assert ctrl.mode == ControlMode.DIRECT_FORCE
    resets_before = pos_spy.reset_count

    # Trigger DIRECT_FORCE -> TRAJECTORY via 51 ms stamp mismatch.
    ctrl.step(
        1.02,
        ([0.0, 0.0, 0.0], Q0, 1.02),
        G0,
        sp,
        1.02,
        setpoint_stamp=1.00,
        direct_force=[0.05, 0.0, 0.0],
        direct_force_t=1.02,
        direct_force_stamp=1.051,
        imu_t=1.02,
    )
    assert ctrl.mode == ControlMode.TRAJECTORY
    assert pos_spy.reset_count == resets_before + 1


def test_direct_force_applies_6dof_wrench_projection_with_attitude_torque():
    ctrl = _make_controller()
    # Small attitude error (~2.3 deg) yields achievable nonzero torque;
    # direct force [0, 0.24, 0] exceeds pure +Y max (~0.10 N) and is radially projected.
    q_small = [0.02, 0.0, 0.0, np.sqrt(1.0 - 0.02 ** 2)]
    sp = _setpoint([0.0, 0.0, 0.0], q=q_small)
    f, tau = ctrl.step(
        1.00,
        ([0.0, 0.0, 0.0], Q0, 1.00),
        G0,
        sp,
        1.00,
        setpoint_stamp=1.00,
        direct_force=[0.0, 0.24, 0.0],
        direct_force_t=1.00,
        direct_force_stamp=1.00,
        imu_t=1.00,
    )
    assert ctrl.mode == ControlMode.DIRECT_FORCE
    assert np.linalg.norm(tau) > 0.0
    assert 0.0 < f[1] < 0.24 and abs(f[0]) < 1e-9 and abs(f[2]) < 1e-9
    assert wrench_usage(_H, _G, np.concatenate([f, tau])) == pytest.approx(1.0, abs=1e-9)

    # Large attitude error (~29 deg) saturates torque envelope -> force safely degrades to 0.
    q_large = [0.25, 0.0, 0.0, np.sqrt(1.0 - 0.25 ** 2)]
    f_sat, tau_sat = ctrl.step(
        1.02,
        ([0.0, 0.0, 0.0], Q0, 1.02),
        G0,
        _setpoint([0.0, 0.0, 0.0], q=q_large),
        1.02,
        setpoint_stamp=1.02,
        direct_force=[0.0, 0.24, 0.0],
        direct_force_t=1.02,
        direct_force_stamp=1.02,
        imu_t=1.02,
    )
    assert ctrl.mode == ControlMode.DIRECT_FORCE
    assert np.linalg.norm(tau_sat) > 0.0
    assert np.allclose(f_sat, 0.0)


def test_falling_edge_both_topics_stop_decelerates_then_latches_hold():
    ctrl = _make_controller()
    sp = _setpoint([1.0, 0.0, 0.0])

    # Build up forward velocity along +X during DIRECT_FORCE.
    for k in range(10):
        t = 1.00 + 0.02 * k
        x = 0.20 * (t - 1.00)  # v_x = 0.20 m/s
        ctrl.step(
            t,
            ([x, 0.0, 0.0], Q0, t),
            G0,
            sp,
            t,
            setpoint_stamp=t,
            direct_force=[0.05, 0.0, 0.0],
            direct_force_t=t,
            direct_force_stamp=t,
            imu_t=t,
        )
    assert ctrl.mode == ControlMode.DIRECT_FORCE
    assert ctrl.velocity[0] > 0.15

    # Both topics stop (t = 1.50, > 0.2s after last trajectory & > 0.15s after last direct_force).
    # Vehicle coasts further forward from x=0.18 to x=0.25 while still moving.
    f_brake, _ = ctrl.step(
        1.50,
        ([0.25, 0.0, 0.0], Q0, 1.50),
        G0,
        sp,
        1.18,
        setpoint_stamp=1.18,
        imu_t=1.50,
    )
    assert ctrl.mode == ControlMode.HOLD
    assert ctrl.hold_braking is True
    # Pure velocity damping (no pull-back to falling-edge position x=0.18 or start x=0.0).
    m, kd = CFG["ctl_body"]["mass"], CFG["pos_ctl"]["kd"]
    assert f_brake[0] == pytest.approx(-m * kd * ctrl.velocity[0], abs=1e-9)

    # Vehicle coasts further to x=0.30 and comes to rest there.
    for k in range(1, 30):
        t = 1.50 + 0.02 * k
        x = 0.30
        ctrl.step(t, ([x, 0.0, 0.0], Q0, t), G0, sp, 1.18, setpoint_stamp=1.18, imu_t=t)

    assert ctrl.hold_braking is False
    assert ctrl.hold_target is not None
    assert ctrl.hold_target[0][0] == pytest.approx(0.30, abs=1e-9)

    # Perturbing away from latched x=0.30 produces restoring force toward x=0.30 (not 0.18).
    f_restore, _ = ctrl.step(
        2.20, ([0.28, 0.0, 0.0], Q0, 2.20), G0, sp, 1.18, setpoint_stamp=1.18, imu_t=2.20
    )
    assert f_restore[0] > 0.0


def test_fault_stop_during_trajectory_does_not_pull_back_to_pre_motion_hold():
    ctrl = _make_controller()
    sp = _setpoint([1.0, 0.0, 0.0])

    # Initial HOLD latches start position x=0.0.
    ctrl.step(1.00, ([0.0, 0.0, 0.0], Q0, 1.00), G0, None, None, imu_t=1.00)
    assert ctrl.mode == ControlMode.HOLD
    assert ctrl.hold_target[0] == [0.0, 0.0, 0.0]

    # Move in TRAJECTORY to x=0.5.
    ctrl.step(1.02, ([0.5, 0.0, 0.0], Q0, 1.02), G0, sp, 1.02, setpoint_stamp=1.02, imu_t=1.02)
    assert ctrl.mode == ControlMode.TRAJECTORY

    # FAULT_STOP (TF missing) during trajectory.
    f_fault, t_fault = ctrl.step(1.04, None, G0, sp, 1.02, setpoint_stamp=1.02, imu_t=1.04)
    assert ctrl.mode == ControlMode.FAULT_STOP
    assert f_fault == [0.0, 0.0, 0.0] and t_fault == [0.0, 0.0, 0.0]

    # Recover into HOLD at x=0.8 (trajectory now stale): must latch x=0.8 with zero pullback.
    f_hold, t_hold = ctrl.step(1.50, ([0.8, 0.0, 0.0], Q0, 1.50), G0, None, None, imu_t=1.50)
    assert ctrl.mode == ControlMode.HOLD
    assert ctrl.hold_target[0] == pytest.approx([0.8, 0.0, 0.0])
    assert np.allclose(f_hold, 0.0) and np.allclose(t_hold, 0.0)


def test_fault_stop_during_direct_force_does_not_pull_back_to_pre_motion_hold():
    ctrl = _make_controller()
    sp = _setpoint([1.0, 0.0, 0.0])

    # Initial HOLD latches start position x=0.0.
    ctrl.step(1.00, ([0.0, 0.0, 0.0], Q0, 1.00), G0, None, None, imu_t=1.00)
    assert ctrl.mode == ControlMode.HOLD
    assert ctrl.hold_target[0] == [0.0, 0.0, 0.0]

    # Move in DIRECT_FORCE to x=0.6.
    ctrl.step(
        1.02,
        ([0.6, 0.0, 0.0], Q0, 1.02),
        G0,
        sp,
        1.02,
        setpoint_stamp=1.02,
        direct_force=[0.05, 0.0, 0.0],
        direct_force_t=1.02,
        direct_force_stamp=1.02,
        imu_t=1.02,
    )
    assert ctrl.mode == ControlMode.DIRECT_FORCE

    # FAULT_STOP (IMU missing) during DIRECT_FORCE.
    f_fault, t_fault = ctrl.step(
        1.04,
        ([0.65, 0.0, 0.0], Q0, 1.04),
        None,
        sp,
        1.02,
        setpoint_stamp=1.02,
        direct_force=[0.05, 0.0, 0.0],
        direct_force_t=1.02,
        direct_force_stamp=1.02,
    )
    assert ctrl.mode == ControlMode.FAULT_STOP
    assert f_fault == [0.0, 0.0, 0.0] and t_fault == [0.0, 0.0, 0.0]

    # Recover into HOLD at x=0.9 (both topics stale): must latch x=0.9 with zero pullback.
    f_hold, t_hold = ctrl.step(1.50, ([0.9, 0.0, 0.0], Q0, 1.50), G0, None, None, imu_t=1.50)
    assert ctrl.mode == ControlMode.HOLD
    assert ctrl.hold_target[0] == pytest.approx([0.9, 0.0, 0.0])
    assert np.allclose(f_hold, 0.0) and np.allclose(t_hold, 0.0)


def test_fault_stop_during_hold_braking_does_not_pull_back_to_pre_motion_hold():
    ctrl = _make_controller()
    sp = _setpoint([1.0, 0.0, 0.0])

    # Initial HOLD latches start position x=0.0.
    ctrl.step(0.98, ([0.0, 0.0, 0.0], Q0, 0.98), G0, None, None, imu_t=0.98)
    assert ctrl.mode == ControlMode.HOLD

    # Build up velocity along +X during DIRECT_FORCE.
    for k in range(10):
        t = 1.00 + 0.02 * k
        x = 0.20 * (t - 1.00)
        ctrl.step(
            t,
            ([x, 0.0, 0.0], Q0, t),
            G0,
            sp,
            t,
            setpoint_stamp=t,
            direct_force=[0.05, 0.0, 0.0],
            direct_force_t=t,
            direct_force_stamp=t,
            imu_t=t,
        )
    assert ctrl.mode == ControlMode.DIRECT_FORCE

    # Both topics stop -> enter HOLD_BRAKING while moving at x=0.25.
    ctrl.step(1.50, ([0.25, 0.0, 0.0], Q0, 1.50), G0, sp, 1.18, setpoint_stamp=1.18, imu_t=1.50)
    assert ctrl.mode == ControlMode.HOLD
    assert ctrl.hold_braking is True

    # FAULT_STOP (TF missing) during HOLD_BRAKING.
    ctrl.step(1.52, None, G0, None, None, imu_t=1.52)
    assert ctrl.mode == ControlMode.FAULT_STOP
    assert ctrl.hold_braking is False

    # Recover into HOLD at x=0.45: must latch x=0.45 with zero pullback to x=0.0.
    f_hold, t_hold = ctrl.step(1.60, ([0.45, 0.0, 0.0], Q0, 1.60), G0, None, None, imu_t=1.60)
    assert ctrl.mode == ControlMode.HOLD
    assert ctrl.hold_target[0] == pytest.approx([0.45, 0.0, 0.0])
    assert np.allclose(f_hold, 0.0) and np.allclose(t_hold, 0.0)


def test_trajectory_and_hold_behavior_unchanged_without_direct_force():
    ctrl = _make_controller()
    sp = _setpoint([0.0, 0.2, 0.0])
    f_hold, t_hold = ctrl.step(1.0, ([0.0, 0.0, 0.0], Q0, 1.0), G0, None, None)
    assert ctrl.mode == ControlMode.HOLD
    assert np.allclose(f_hold, 0.0) and np.allclose(t_hold, 0.0)

    f_traj, _ = ctrl.step(1.02, ([0.0, 0.0, 0.0], Q0, 1.02), G0, sp, 1.02)
    assert ctrl.mode == ControlMode.TRAJECTORY
    assert ctrl.trajectory_active and f_traj[1] > 0.0


def test_trajectory_to_direct_force_hysteresis_prevents_thrashing():
    mgr = ControlModeManager(
        direct_force_timeout=0.15,
        stamp_tolerance=0.05,
        direct_force_reentry_dwell_s=0.08,
        direct_force_reentry_timeout=0.10,
    )
    # Initial entry from HOLD -> DIRECT_FORCE is immediate.
    d0 = mgr.evaluate(
        1.00,
        traj_live=True,
        traj_stamp=1.00,
        direct_force=[0.05, 0.0, 0.0],
        direct_force_t=1.00,
        direct_force_stamp=1.00,
    )
    assert d0.mode == ControlMode.DIRECT_FORCE

    # Timeout at t=1.16 -> TRAJECTORY.
    d1 = mgr.evaluate(1.16, traj_live=True, traj_stamp=1.16)
    assert d1.mode == ControlMode.TRAJECTORY

    # Brief valid sample at t=1.18..1.24 stays in TRAJECTORY during 0.08 s dwell.
    for t_step in (1.18, 1.20, 1.22, 1.24):
        d_wait = mgr.evaluate(
            t_step,
            traj_live=True,
            traj_stamp=t_step,
            direct_force=[0.05, 0.0, 0.0],
            direct_force_t=t_step,
            direct_force_stamp=t_step,
        )
        assert d_wait.mode == ControlMode.TRAJECTORY
        assert d_wait.reason == "direct_force_reentry_dwell"

    # After 0.08 s continuous valid dwell (t=1.26), re-enters DIRECT_FORCE.
    d_ok = mgr.evaluate(
        1.26,
        traj_live=True,
        traj_stamp=1.26,
        direct_force=[0.05, 0.0, 0.0],
        direct_force_t=1.26,
        direct_force_stamp=1.26,
    )
    assert d_ok.mode == ControlMode.DIRECT_FORCE

"""Unit tests for guidance/evaluation/wrench_evaluation.py (plain-value, no ROS)."""
import numpy as np
import pytest

from sobits_intball2_gnc.control.utils.quat_math import quat_exp, quat_mul
from sobits_intball2_gnc.control.allocators.thrust_allocator import ThrustAllocator
from sobits_intball2_gnc.common.dynamics.wrench_envelope import (
    wrench_envelope_halfspaces,
)
from sobits_intball2_gnc.guidance.evaluation import (
    angular_rates_from_quaternions,
    compute_body_wrenches,
    evaluate_3dof_wrench_usage,
    evaluate_6dof_wrench_usage,
    evaluate_trajectory_6dof_wrench_usage,
)
from sobits_intball2_gnc.guidance.planners.min_snap.min_snap_trajectory import (
    MinSnapTrajectory,
)

_ALLOC = ThrustAllocator()
_F, _G = wrench_envelope_halfspaces(_ALLOC.A, _ALLOC.fj_max)
_MASS = 3.216
_INERTIA = 0.0136


def test_angular_rates_from_quaternions_recovers_constant_omega():
    times = np.linspace(0.0, 2.0, 41)
    q0 = np.array([0.1, -0.2, 0.3, np.sqrt(1.0 - 0.1**2 - 0.2**2 - 0.3**2)])
    omega_true = np.array([0.2, -0.4, 0.3])
    quats = np.array([quat_mul(q0, quat_exp(omega_true * t)) for t in times])

    omegas, omega_dots = angular_rates_from_quaternions(times, quats)
    assert np.allclose(omegas, omega_true[None, :], atol=1e-6)
    assert np.allclose(omega_dots, 0.0, atol=1e-6)


def test_angular_rates_from_quaternions_recovers_constant_angular_accel_past_pi():
    # Exceeds pi rad cumulative rotation so unwrap_rotvec is exercised.
    times = np.linspace(0.0, 3.0, 121)
    axis = np.array([0.0, 0.0, 1.0])
    alpha_true = 0.9 * axis  # 0.5 * 0.9 * 9 = 4.05 rad > pi
    quats = np.array([quat_exp(0.5 * alpha_true * t * t) for t in times])

    omegas, omega_dots = angular_rates_from_quaternions(times, quats)
    expected_omegas = times[:, None] * alpha_true[None, :]
    assert np.allclose(omegas[2:-2], expected_omegas[2:-2], atol=1e-3)
    assert np.allclose(omega_dots[2:-2], alpha_true[None, :], atol=1e-2)


def test_angular_rates_from_quaternions_handles_single_sample_and_rejects_bad_times():
    omegas, omega_dots = angular_rates_from_quaternions([0.0], [[0.0, 0.0, 0.0, 1.0]])
    assert np.allclose(omegas, 0.0)
    assert np.allclose(omega_dots, 0.0)

    with pytest.raises(ValueError, match="strictly increasing"):
        angular_rates_from_quaternions(
            [0.0, 0.0],
            [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
        )


def test_compute_body_wrenches_rotates_world_accel_and_includes_gyroscopic_torque():
    # 90 deg yaw: body +X points world +Y, so world +Y accel is body +X force.
    q_yaw90 = quat_exp([0.0, 0.0, np.pi / 2.0])
    a_world = np.array([0.0, 1.0, 0.0])
    omega = np.array([1.0, 2.0, 0.0])
    omega_dot = np.array([0.0, 0.0, 0.5])
    inertia_diag = np.array([0.01, 0.02, 0.03])

    wrench = compute_body_wrenches(a_world, q_yaw90, omega, omega_dot, 2.0, inertia_diag)
    assert wrench.shape == (6,)
    assert np.allclose(wrench[:3], [2.0, 0.0, 0.0], atol=1e-9)
    expected_torque = inertia_diag * omega_dot + np.cross(omega, inertia_diag * omega)
    assert np.allclose(wrench[3:], expected_torque, atol=1e-9)


def test_evaluate_3dof_wrench_usage_matches_envelope_boundary():
    q_id = np.array([0.0, 0.0, 0.0, 1.0])
    # Zero acceleration -> zero usage.
    assert evaluate_3dof_wrench_usage(_F, _G, [0.0, 0.0, 0.0], q_id, _MASS) == pytest.approx(0.0)
    # Batch input returns array matching single-sample scaling.
    accels = np.array([[0.01, 0.0, 0.0], [0.02, 0.0, 0.0]])
    usages = evaluate_3dof_wrench_usage(_F, _G, accels, q_id, _MASS)
    assert usages.shape == (2,)
    assert usages[1] == pytest.approx(2.0 * usages[0], rel=1e-9)


def test_evaluate_6dof_wrench_usage_derives_rates_when_omitted():
    times = np.linspace(0.0, 1.0, 21)
    accels = np.tile([0.01, 0.0, 0.0], (times.size, 1))
    alpha = np.array([0.0, 0.0, 0.2])
    quats = np.array([quat_exp(0.5 * alpha * t * t) for t in times])
    omegas_exact = times[:, None] * alpha[None, :]
    omega_dots_exact = np.tile(alpha, (times.size, 1))

    u_explicit = evaluate_6dof_wrench_usage(
        _F, _G, times, accels, quats, _MASS, _INERTIA,
        omegas_body=omegas_exact, omega_dots_body=omega_dots_exact,
    )
    u_derived = evaluate_6dof_wrench_usage(
        _F, _G, times, accels, quats, _MASS, _INERTIA,
    )
    assert np.allclose(u_derived[2:-2], u_explicit[2:-2], atol=1e-3)


def test_evaluate_trajectory_6dof_wrench_usage_supports_min_snap_and_quat_only_traj():
    traj = MinSnapTrajectory(
        [[0.0, 0.0, 0.0], [1.0, 0.5, 0.0]],
        [0.0, 0.0, 0.0, 1.0],
        max_vel=0.3,
        max_accel=0.02,
    )
    peak_ms = evaluate_trajectory_6dof_wrench_usage(traj, _F, _G, _MASS, _INERTIA, step_s=0.1)
    assert peak_ms > 0.0
    assert np.isfinite(peak_ms)

    class _QuatOnlyTraj:
        global_total_duration = 1.0

        def sample(self, t):
            q = quat_exp([0.0, 0.0, 0.1 * t * t])
            return np.zeros(3), np.zeros(3), np.array([0.01, 0.0, 0.0]), q

    peak_q = evaluate_trajectory_6dof_wrench_usage(_QuatOnlyTraj(), _F, _G, _MASS, _INERTIA, step_s=0.1)
    assert peak_q > 0.0
    assert np.isfinite(peak_q)


def test_evaluate_trajectory_6dof_wrench_usage_uses_sample_body_angular_when_present():
    class _AnalyticTraj:
        global_total_duration = 1.0

        def sample(self, t):
            q = quat_exp([0.0, 0.0, 0.1 * t * t])
            return np.zeros(3), np.zeros(3), np.array([0.01, 0.0, 0.0]), q

        def sample_body_angular(self, t):
            return np.array([0.0, 0.0, 0.2 * t]), np.array([0.0, 0.0, 0.2])

    peak = evaluate_trajectory_6dof_wrench_usage(
        _AnalyticTraj(), _F, _G, _MASS, _INERTIA, step_s=0.1
    )
    assert peak > 0.0
    assert np.isfinite(peak)

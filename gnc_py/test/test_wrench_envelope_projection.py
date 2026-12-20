"""Unit tests for common/dynamics/wrench_envelope.py and 6-DoF radial force projection."""
import math

import numpy as np
import pytest

from sobits_intball2_gnc.common.dynamics.wrench_envelope import (
    project_force_to_wrench_envelope,
    rotate_and_project_force,
    wrench_envelope_halfspaces,
    wrench_usage,
)
from sobits_intball2_gnc.control.allocators.thrust_allocator import ThrustAllocator
_ALLOC = ThrustAllocator()
_H, _G = wrench_envelope_halfspaces(_ALLOC.A, _ALLOC.fj_max)


def test_common_wrench_envelope_shapes():
    assert _H.shape == (24, 6)
    assert _G.shape == (24,)


def test_inside_envelope_force_is_unchanged():
    f_body = np.array([0.02, -0.01, 0.01])
    tau_body = np.array([0.0003, -0.0003, 0.0002])
    assert wrench_usage(_H, _G, np.concatenate([f_body, tau_body])) < 1.0
    f_proj = project_force_to_wrench_envelope(f_body, tau_body, _H, _G)
    assert np.allclose(f_proj, f_body, atol=1e-12)
    assert wrench_usage(_H, _G, np.concatenate([f_proj, tau_body])) <= 1.0 + 1e-9


def test_outside_envelope_force_is_radially_projected_preserving_direction():
    f_body = np.array([0.5, 0.3, -0.2])
    tau_body = np.array([0.001, 0.0, -0.0005])
    f_proj = project_force_to_wrench_envelope(f_body, tau_body, _H, _G)

    norm_raw = np.linalg.norm(f_body)
    norm_proj = np.linalg.norm(f_proj)
    assert 0.0 < norm_proj < norm_raw
    # Direction strictly preserved.
    assert np.allclose(f_proj / norm_proj, f_body / norm_raw, atol=1e-12)
    # Tight on the 6-DoF boundary: H_f @ f_proj <= g - H_tau @ tau and max usage == 1.
    w = np.concatenate([f_proj, tau_body])
    assert np.all(_H @ w <= _G + 1e-9)
    assert wrench_usage(_H, _G, w) == pytest.approx(1.0, abs=1e-9)


def test_nonzero_attitude_torque_reduces_available_force_budget():
    f_body = np.array([0.3, 0.0, 0.0])
    tau_body = np.array([0.001, 0.001, 0.0])
    assert wrench_usage(_H, _G, np.concatenate([np.zeros(3), tau_body])) < 1.0
    f_zero_tau = project_force_to_wrench_envelope(f_body, np.zeros(3), _H, _G)
    f_with_tau = project_force_to_wrench_envelope(f_body, tau_body, _H, _G)
    assert 0.0 < np.linalg.norm(f_with_tau) < np.linalg.norm(f_zero_tau)
    assert np.all(_H @ np.concatenate([f_with_tau, tau_body]) <= _G + 1e-9)


def test_large_torque_exceeding_envelope_degrades_to_zero_force():
    f_body = np.array([0.05, 0.05, 0.05])
    huge_tau = np.array([1.0, 0.0, 0.0])
    f_proj = project_force_to_wrench_envelope(f_body, huge_tau, _H, _G)
    assert np.allclose(f_proj, 0.0)


def test_zero_force_returns_zero():
    f_proj = project_force_to_wrench_envelope(np.zeros(3), np.array([0.001, 0.0, 0.0]), _H, _G)
    assert np.allclose(f_proj, 0.0)


def test_empty_halfspaces_degrade_to_zero():
    f_proj = project_force_to_wrench_envelope(
        np.array([0.05, 0.0, 0.0]),
        np.zeros(3),
        np.empty((0, 6)),
        np.empty((0,)),
    )
    assert np.allclose(f_proj, 0.0)


@pytest.mark.parametrize(
    "f_bad,tau_bad",
    [
        ([float("nan"), 0.0, 0.0], [0.0, 0.0, 0.0]),
        ([float("inf"), 0.0, 0.0], [0.0, 0.0, 0.0]),
        ([0.05, 0.0, 0.0], [0.0, float("nan"), 0.0]),
        ([0.05, 0.0, 0.0], [0.0, 0.0, float("-inf")]),
    ],
)
def test_non_finite_inputs_degrade_to_zero(f_bad, tau_bad):
    f_proj = project_force_to_wrench_envelope(f_bad, tau_bad, _H, _G)
    assert np.allclose(f_proj, 0.0)


def test_rotate_and_project_force_rotates_iss_to_body_before_projection():
    # +90 deg rotation around Z: body +X aligns with iss_body +Y.
    # Therefore a force along iss_body +Y maps to body +X.
    s = math.sqrt(0.5)
    q_yaw_90 = [0.0, 0.0, s, s]
    f_iss = [0.0, 0.05, 0.0]
    f_proj = rotate_and_project_force(f_iss, q_yaw_90, [0.0, 0.0, 0.0], _H, _G)
    assert np.allclose(f_proj, [0.05, 0.0, 0.0], atol=1e-12)

    # Degenerate / NaN quaternion degrades safely to zero.
    assert np.allclose(rotate_and_project_force(f_iss, [0.0, 0.0, 0.0, 0.0], [0.0] * 3, _H, _G), 0.0)
    assert np.allclose(rotate_and_project_force(f_iss, [float("nan"), 0.0, 0.0, 1.0], [0.0] * 3, _H, _G), 0.0)

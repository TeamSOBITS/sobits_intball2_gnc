"""Contract tests for the ipc_mpc C++ pybind11 bindings."""
from __future__ import annotations

import numpy as np
import pytest

cpp = pytest.importorskip("sobits_intball2_gnc_cpp")
HAS_IPC_MPC = bool(getattr(cpp, "HAS_IPC_MPC", False))


def _box_envelope(f_max=(0.18, 0.10, 0.12)):
    H = np.vstack([np.eye(3, dtype=float), -np.eye(3, dtype=float)])
    h = np.array(
        [f_max[0], f_max[1], f_max[2], f_max[0], f_max[1], f_max[2]], dtype=float
    )
    return H, h


def _assert_array_shape_and_strides(arr, expected_shape):
    np_arr = np.asarray(arr)
    assert np_arr.shape == expected_shape
    assert np_arr.dtype == np.float64
    assert np_arr.flags["C_CONTIGUOUS"]
    assert all(s > 0 for s in np_arr.strides)
    expected_strides = (expected_shape[1] * np_arr.itemsize, np_arr.itemsize)
    assert np_arr.strides == expected_strides
    return np_arr


def test_has_ipc_mpc_feature_flag() -> None:
    assert hasattr(cpp, "HAS_IPC_MPC")
    assert isinstance(cpp.HAS_IPC_MPC, bool)
    assert cpp.HAS_IPC_MPC is bool(getattr(cpp, "HAS_OSQP", False))
    assert hasattr(cpp, "solve_ipc_mpc") is cpp.HAS_IPC_MPC


@pytest.mark.skipif(not HAS_IPC_MPC, reason="OSQP / ipc_mpc C++ bindings are not built")
def test_solve_ipc_mpc_freespace_and_output_strides() -> None:
    N = 25
    dt = 0.30
    mass = 3.216
    p0 = np.zeros(3, dtype=float)
    v0 = np.zeros(3, dtype=float)
    a0 = np.zeros(3, dtype=float)
    goal = np.array([0.6, 0.2, -0.1], dtype=float)
    p_ref = np.asfortranarray(np.tile(goal, (N, 1)))
    v_ref = np.asfortranarray(np.zeros((N, 3), dtype=float))
    Hw, h_env = _box_envelope()

    res = cpp.solve_ipc_mpc(
        p0=p0,
        v0=v0,
        a0=a0,
        p_ref=p_ref,
        v_ref=v_ref,
        corridors=[],
        seg_indices=[],
        wrench_H_world=Hw,
        wrench_h=h_env,
        dt=dt,
        mass=mass,
        v_cap=0.24,
        j_max=0.15,
    )

    assert res["success"] is True, f"OSQP failed: {res['status']}"
    assert isinstance(res["status"], str)
    U = _assert_array_shape_and_strides(res["U"], (N, 3))
    P = _assert_array_shape_and_strides(res["P"], (N + 1, 3))
    V = _assert_array_shape_and_strides(res["V"], (N + 1, 3))
    A = _assert_array_shape_and_strides(res["A"], (N + 1, 3))
    assert res["solve_time_ms"] >= 0.0
    assert res["max_slack"] == pytest.approx(0.0, abs=1e-5)

    dist_start = float(np.linalg.norm(goal - p0))
    dist_end = float(np.linalg.norm(goal - P[-1]))
    assert dist_end < 0.15 * dist_start
    assert float(np.max(np.abs(U))) <= 0.15 + 1e-4
    assert float(np.max(np.abs(V))) <= 0.24 + 1e-3

    # Verify thrust envelope compliance across all predicted accelerations.
    F = mass * A
    viol = F @ Hw.T - h_env[None, :]
    assert float(np.max(viol)) <= 5e-4


@pytest.mark.skipif(not HAS_IPC_MPC, reason="OSQP / ipc_mpc C++ bindings are not built")
def test_solve_ipc_mpc_corridor_halfspace_and_warm_start() -> None:
    N = 20
    dt = 0.35
    p0 = np.zeros(3, dtype=float)
    v0 = np.zeros(3, dtype=float)
    a0 = np.zeros(3, dtype=float)
    p_ref = np.tile(np.array([0.5, 0.5, 0.0], dtype=float), (N, 1))
    v_ref = np.zeros((N, 3), dtype=float)

    # Half-space: n^T p >= n^T q with n = [0, -1, 0], q = [0, 0.15, 0] => y <= 0.15
    # Pass mix of numpy arrays and Python lists to test ABI-safe sequence conversion.
    corridors = [
        (
            [-0.2, -0.2, -0.2],
            np.array([0.8, 0.4, 0.2], dtype=np.float32),
            [
                (np.array([0.0, 0.15, 0.0]), [0.0, -1.0, 0.0]),
                (np.zeros(3), np.zeros(3)),  # degenerate zero-normal plane skipped
            ],
        )
    ]
    seg_indices = [0] * N
    Hw, h_env = _box_envelope()

    res = cpp.solve_ipc_mpc(
        p0=p0,
        v0=v0,
        a0=a0,
        p_ref=p_ref,
        v_ref=v_ref,
        corridors=corridors,
        seg_indices=seg_indices,
        wrench_H_world=Hw,
        wrench_h=h_env,
        dt=dt,
    )
    assert res["success"] is True, f"OSQP failed: {res['status']}"
    P = _assert_array_shape_and_strides(res["P"], (N + 1, 3))
    assert float(np.max(P[1:, 1])) <= 0.15 + 2e-3
    assert float(np.max(P[1:, 0])) <= 0.80 + 2e-3
    assert float(np.min(P[1:, 2])) >= -0.20 - 2e-3
    assert res["max_slack"] < 2e-3

    # Warm-started re-solve with previous U should also succeed cleanly.
    res_warm = cpp.solve_ipc_mpc(
        p0=p0,
        v0=v0,
        a0=a0,
        p_ref=p_ref,
        v_ref=v_ref,
        corridors=corridors,
        seg_indices=seg_indices,
        wrench_H_world=Hw,
        wrench_h=h_env,
        dt=dt,
        warm_start_u=res["U"],
    )
    assert res_warm["success"] is True
    np.testing.assert_allclose(res_warm["P"], P, atol=1e-3)


@pytest.mark.skipif(not HAS_IPC_MPC, reason="OSQP / ipc_mpc C++ bindings are not built")
def test_default_slack_weights_match_cpp_config() -> None:
    """Verify binding defaults w_s1=1e3, w_s2=5e3 match ipc_mpc_solver.hpp."""
    N = 15
    p0 = np.array([0.0, 0.25, 0.0], dtype=float)
    v0 = np.array([0.0, 0.02, 0.0], dtype=float)
    a0 = np.zeros(3, dtype=float)
    p_ref = np.tile(np.array([0.5, 0.2, 0.0], dtype=float), (N, 1))
    v_ref = np.zeros((N, 3), dtype=float)
    corridors = [
        (
            np.array([-0.5, -0.5, -0.5]),
            np.array([1.0, 0.0, 0.5]),
            [(np.array([0.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]))],
        )
    ]
    Hw, h_env = _box_envelope()

    common_kwargs = dict(
        p0=p0,
        v0=v0,
        a0=a0,
        p_ref=p_ref,
        v_ref=v_ref,
        corridors=corridors,
        seg_indices=[0] * N,
        wrench_H_world=Hw,
        wrench_h=h_env,
    )
    res_default = cpp.solve_ipc_mpc(**common_kwargs)
    res_expected = cpp.solve_ipc_mpc(**common_kwargs, w_s1=1e3, w_s2=5e3)

    assert res_default["success"] is True
    assert res_expected["success"] is True
    np.testing.assert_allclose(res_default["U"], res_expected["U"], atol=1e-12)
    np.testing.assert_allclose(res_default["P"], res_expected["P"], atol=1e-12)
    assert res_default["max_slack"] == pytest.approx(res_expected["max_slack"], abs=1e-12)


@pytest.mark.skipif(not HAS_IPC_MPC, reason="OSQP / ipc_mpc C++ bindings are not built")
def test_invalid_inputs_shapes_and_configs_rejected() -> None:
    N = 10
    z3 = np.zeros(3, dtype=float)
    p_ref = np.zeros((N, 3), dtype=float)
    v_ref = np.zeros((N, 3), dtype=float)
    empty_H = np.zeros((0, 3), dtype=float)
    empty_h = np.zeros((0,), dtype=float)

    # Wrong p0 size
    with pytest.raises(ValueError):
        cpp.solve_ipc_mpc(np.zeros(2), z3, z3, p_ref, v_ref, [], [], empty_H, empty_h)
    # Zero-row p_ref (horizon <= 0)
    with pytest.raises(ValueError):
        cpp.solve_ipc_mpc(
            z3, z3, z3, np.zeros((0, 3)), np.zeros((0, 3)), [], [], empty_H, empty_h
        )
    # Wrong p_ref columns
    with pytest.raises(ValueError):
        cpp.solve_ipc_mpc(z3, z3, z3, np.zeros((N, 2)), v_ref, [], [], empty_H, empty_h)
    # Mismatched p_ref and v_ref rows
    with pytest.raises(ValueError):
        cpp.solve_ipc_mpc(z3, z3, z3, p_ref, np.zeros((N - 1, 3)), [], [], empty_H, empty_h)
    # Mismatched wrench_H_world and wrench_h
    with pytest.raises(ValueError):
        cpp.solve_ipc_mpc(z3, z3, z3, p_ref, v_ref, [], [], np.ones((4, 3)), np.ones(3))
    # Invalid dt <= 0
    with pytest.raises(ValueError):
        cpp.solve_ipc_mpc(z3, z3, z3, p_ref, v_ref, [], [], empty_H, empty_h, dt=0.0)
    # NaN in p0
    with pytest.raises(ValueError):
        cpp.solve_ipc_mpc(
            np.array([np.nan, 0.0, 0.0]), z3, z3, p_ref, v_ref, [], [], empty_H, empty_h
        )
    # Inf in p_ref
    bad_pref = p_ref.copy()
    bad_pref[0, 1] = np.inf
    with pytest.raises(ValueError):
        cpp.solve_ipc_mpc(z3, z3, z3, bad_pref, v_ref, [], [], empty_H, empty_h)
    # Malformed corridor tuple
    with pytest.raises(ValueError):
        cpp.solve_ipc_mpc(z3, z3, z3, p_ref, v_ref, [(z3, z3)], [], empty_H, empty_h)
    # Inverted corridor AABB (lo > hi)
    with pytest.raises(ValueError):
        cpp.solve_ipc_mpc(
            z3, z3, z3, p_ref, v_ref,
            [(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 1.0]), [])],
            [0] * N,
            empty_H, empty_h,
        )
    # Wrong warm_start_u shape
    with pytest.raises(ValueError):
        cpp.solve_ipc_mpc(
            z3, z3, z3, p_ref, v_ref, [], [], empty_H, empty_h,
            warm_start_u=np.zeros((N - 1, 3)),
        )
    # Negative weight
    with pytest.raises(ValueError):
        cpp.solve_ipc_mpc(z3, z3, z3, p_ref, v_ref, [], [], empty_H, empty_h, w_p=-1.0)


@pytest.mark.skipif(not HAS_IPC_MPC, reason="OSQP / ipc_mpc C++ bindings are not built")
def test_horizon_one_empty_seg_indices_and_oob_rejected() -> None:
    z3 = np.zeros(3, dtype=float)
    empty_H = np.zeros((0, 3), dtype=float)
    empty_h = np.zeros((0,), dtype=float)

    # N == 1 solves cleanly
    res1 = cpp.solve_ipc_mpc(
        z3, z3, z3, np.array([[0.2, 0.0, 0.0]]), np.zeros((1, 3)), [], [], empty_H, empty_h
    )
    assert res1["success"] is True
    assert np.asarray(res1["U"]).shape == (1, 3)
    assert np.asarray(res1["P"]).shape == (2, 3)

    # Empty seg_indices with non-empty corridors falls back to corridor 0
    N = 6
    p_ref = np.tile(np.array([0.3, 0.0, 0.0]), (N, 1))
    v_ref = np.zeros((N, 3), dtype=float)
    cor = [([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], [])]
    res_fb = cpp.solve_ipc_mpc(z3, z3, z3, p_ref, v_ref, cor, [], empty_H, empty_h)
    assert res_fb["success"] is True

    # Wrong length or OOB seg_indices rejected
    with pytest.raises(ValueError):
        cpp.solve_ipc_mpc(z3, z3, z3, p_ref, v_ref, cor, [0, 0], empty_H, empty_h)
    with pytest.raises(ValueError):
        cpp.solve_ipc_mpc(z3, z3, z3, p_ref, v_ref, cor, [-1] + [0] * (N - 1), empty_H, empty_h)
    with pytest.raises(ValueError):
        cpp.solve_ipc_mpc(z3, z3, z3, p_ref, v_ref, cor, [0] * (N - 1) + [1], empty_H, empty_h)

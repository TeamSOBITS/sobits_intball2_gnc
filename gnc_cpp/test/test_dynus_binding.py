"""Smoke and ABI tests for sobits_intball2_gnc_cpp dynus bindings."""

import numpy as np
import pytest

import sobits_intball2_gnc_cpp as gnc_cpp


def test_dynus_flag_matches_osqp():
    assert hasattr(gnc_cpp, "HAS_DYNUS")
    assert gnc_cpp.HAS_DYNUS is gnc_cpp.HAS_OSQP
    names = (
        "dynus_bezier_to_minvo_matrix",
        "solve_dynus_traj",
        "solve_dynus_safe_closed_form",
        "solve_dynus_yaw",
    )
    for name in names:
        if gnc_cpp.HAS_DYNUS:
            assert hasattr(gnc_cpp, name)
        else:
            assert not hasattr(gnc_cpp, name)


@pytest.mark.skipif(not gnc_cpp.HAS_DYNUS, reason="Built without OSQP")
def test_dynus_bezier_to_minvo_matrix():
    M = gnc_cpp.dynus_bezier_to_minvo_matrix()
    assert isinstance(M, np.ndarray)
    assert M.shape == (4, 4)
    assert M.dtype == np.float64
    assert np.all(np.isfinite(M))
    assert np.allclose(M.sum(axis=1), 1.0, atol=1e-12)


@pytest.mark.skipif(not gnc_cpp.HAS_DYNUS, reason="Built without OSQP")
def test_dynus_traj_safe_and_yaw_bindings():
    waypoints = np.array(
        [[0.0, 0.0, 0.0], [0.5, 0.05, 0.0], [1.0, 0.0, 0.05]], dtype=np.float64
    )
    seg_times = [4.0, 4.0]
    corridors = [
        (
            np.array([-0.3, -0.4, -0.4]),
            np.array([0.8, 0.5, 0.4]),
            [(np.array([0.2, -0.3, 0.0]), np.array([0.0, 1.0, 0.0]))],
        ),
        (
            np.array([0.2, -0.4, -0.4]),
            np.array([1.3, 0.5, 0.5]),
            [],
        ),
    ]
    H_force = np.vstack([np.eye(3), -np.eye(3)])
    h_env = np.array([0.181, 0.0996, 0.122, 0.181, 0.0996, 0.122], dtype=np.float64) * 0.70

    ok, status, factor, out_times, bezier_flat, minvo_flat, a0_used, decays = (
        gnc_cpp.solve_dynus_traj(
            waypoints,
            seg_times,
            corridors,
            np.array([0.04, 0.0, 0.0]),
            np.zeros(3),
            np.zeros(3),
            v_max=0.20,
            wrench_H_world=H_force,
            wrench_h=h_env,
        )
    )
    assert ok, f"solve_dynus_traj failed: {status}"
    assert factor > 0.0
    assert len(out_times) == 2
    assert len(bezier_flat) == 2 * 12
    assert len(minvo_flat) == 2 * 12
    assert isinstance(a0_used, np.ndarray) and a0_used.shape == (3,)
    assert decays >= 0

    s_ok, s_free, s_cont, s_idx, s_clr, s_T, s_pf, s_ts, s_cps = (
        gnc_cpp.solve_dynus_safe_closed_form(
            np.zeros(3),
            np.array([0.10, 0.0, 0.0]),
            np.zeros(3),
            np.array([1.0, 0.0, 0.0]),
            H_force,
            h_env,
            np.zeros((0, 3)),
        )
    )
    assert s_ok and s_free and not s_cont and s_idx == 0
    assert s_T > 0.0 and len(s_ts) == 3 and len(s_cps) == 36
    assert isinstance(s_pf, np.ndarray) and s_pf.shape == (3,)

    times = [0.25 * k for k in range(17)]
    pos = np.column_stack([0.1 * np.array(times), np.zeros(17), np.zeros(17)])
    vel = np.tile([0.1, 0.0, 0.0], (17, 1))
    y_ok, y_st, yaws, rates, cpts, astar = gnc_cpp.solve_dynus_yaw(
        times,
        pos,
        vel,
        0.0,
        np.array([[0.8, 0.3, 0.0]]),
        mode="face_travel",
    )
    assert y_ok, f"solve_dynus_yaw(face_travel) failed: {y_st}"
    assert len(yaws) == 17 and len(rates) == 17 and len(cpts) == 9 and len(astar) == 9
    assert np.max(np.abs(rates)) <= 0.18 + 2e-3

    y_ok2, y_st2, yaws2, rates2, _, _ = gnc_cpp.solve_dynus_yaw(
        times,
        pos,
        vel,
        0.0,
        mode="look_at",
        look_at_target=np.array([1.0, 1.0, 0.0]),
    )
    assert y_ok2, f"solve_dynus_yaw(look_at) failed: {y_st2}"
    assert yaws2[-1] > yaws2[0]
    assert np.max(np.abs(rates2)) <= 0.18 + 2e-3


@pytest.mark.skipif(not gnc_cpp.HAS_DYNUS, reason="Built without OSQP")
def test_dynus_rejects_bad_inputs():
    waypoints = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    corridors = [(np.array([-1.0, -1.0, -1.0]), np.array([2.0, 1.0, 1.0]), [])]
    with pytest.raises(ValueError):
        gnc_cpp.solve_dynus_traj(
            waypoints, [0.0], corridors, np.zeros(3), np.zeros(3), np.zeros(3)
        )
    with pytest.raises(ValueError):
        gnc_cpp.solve_dynus_traj(
            np.array([[np.nan, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            [4.0],
            corridors,
            np.zeros(3),
            np.zeros(3),
            np.zeros(3),
        )
    with pytest.raises(ValueError):
        gnc_cpp.solve_dynus_yaw(
            [0.0, 1.0], np.zeros((2, 3)), np.zeros((2, 3)), 0.0, mode="bogus"
        )

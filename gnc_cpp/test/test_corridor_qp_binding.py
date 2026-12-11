"""Smoke and ABI tests for sobits_intball2_gnc_cpp corridor_qp bindings."""

import numpy as np
import pytest

import sobits_intball2_gnc_cpp as gnc_cpp


def test_corridor_qp_flag_matches_osqp():
    assert hasattr(gnc_cpp, "HAS_CORRIDOR_QP")
    assert gnc_cpp.HAS_CORRIDOR_QP is gnc_cpp.HAS_OSQP
    if gnc_cpp.HAS_CORRIDOR_QP:
        assert hasattr(gnc_cpp, "solve_corridor_qp")
        assert hasattr(gnc_cpp, "solve_corridor_qp_with_retry")
    else:
        assert not hasattr(gnc_cpp, "solve_corridor_qp")
        assert not hasattr(gnc_cpp, "solve_corridor_qp_with_retry")


@pytest.mark.skipif(not gnc_cpp.HAS_CORRIDOR_QP, reason="Built without OSQP")
def test_corridor_qp_solve_and_retry():
    waypoints = np.array([[0.0, 0.0, 0.0], [0.5, 0.1, 0.0], [1.0, 0.0, 0.1]], dtype=np.float64)
    seg_times = [6.0, 6.0]
    corridors = [
        (np.array([-0.2, -0.5, -0.5]), np.array([0.8, 0.5, 0.5]),
         [(np.array([0.0, -0.3, 0.0]), np.array([0.0, 1.0, 0.0]))]),
        (np.array([0.2, -0.5, -0.5]), np.array([1.3, 0.5, 0.5]), []),
    ]
    H = np.vstack([np.eye(3), -np.eye(3)])
    h = np.array([0.05, 0.03, 0.035, 0.05, 0.03, 0.035], dtype=np.float64)

    ok, status, coeffs = gnc_cpp.solve_corridor_qp(
        waypoints, seg_times, corridors,
        np.array([0.04, 0.0, 0.0]), np.zeros(3), np.zeros(3),
        np.array([0.05, 0.03, 0.035]), 0.20, H, h,
    )
    assert ok, f"solve_corridor_qp failed: {status}"
    assert len(coeffs) == 3 * 2 * 6
    c = np.asarray(coeffs, dtype=np.float64).reshape(3, 2, 6)
    assert np.allclose(c[:, 0, 0], waypoints[0], atol=1e-3)
    assert np.allclose(np.sum(c[:, 1, :], axis=1), waypoints[2], atol=1e-3)

    ok_r, status_r, coeffs_r, final_t, final_a0, n_retries = gnc_cpp.solve_corridor_qp_with_retry(
        waypoints, [1.5, 1.5], corridors,
        np.zeros(3), np.zeros(3), np.zeros(3),
        np.array([0.04, 0.03, 0.03]), 0.15,
        np.zeros((0, 3)), np.zeros(0),
        max_retries=4, time_stretch=1.8, total_time_budget_s=2.0,
    )
    assert ok_r, f"solve_corridor_qp_with_retry failed: {status_r}"
    assert len(coeffs_r) == 3 * 2 * 6
    assert len(final_t) == 2 and final_t[0] > 1.5
    assert isinstance(final_a0, np.ndarray) and final_a0.shape == (3,)
    assert n_retries >= 1


@pytest.mark.skipif(not gnc_cpp.HAS_CORRIDOR_QP, reason="Built without OSQP")
def test_corridor_qp_rejects_bad_inputs():
    waypoints = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    corridors = [(np.array([-1.0, -1.0, -1.0]), np.array([2.0, 1.0, 1.0]), [])]
    with pytest.raises(ValueError):
        gnc_cpp.solve_corridor_qp(
            waypoints, [0.0], corridors,
            np.zeros(3), np.zeros(3), np.zeros(3),
            np.array([0.05, 0.03, 0.035]), 0.2,
            np.zeros((0, 3)), np.zeros(0),
        )
    with pytest.raises(ValueError):
        gnc_cpp.solve_corridor_qp(
            np.array([[np.nan, 0.0, 0.0], [1.0, 0.0, 0.0]]), [5.0], corridors,
            np.zeros(3), np.zeros(3), np.zeros(3),
            np.array([0.05, 0.03, 0.035]), 0.2,
            np.zeros((0, 3)), np.zeros(0),
        )

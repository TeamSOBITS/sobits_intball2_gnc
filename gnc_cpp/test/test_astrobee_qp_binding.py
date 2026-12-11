"""Smoke and ABI tests for sobits_intball2_gnc_cpp astrobee_qp bindings."""

import numpy as np
import pytest

import sobits_intball2_gnc_cpp as gnc_cpp


def test_astrobee_qp_flag_matches_osqp():
    assert hasattr(gnc_cpp, "HAS_ASTROBEE_QP")
    assert gnc_cpp.HAS_ASTROBEE_QP is gnc_cpp.HAS_OSQP
    if gnc_cpp.HAS_ASTROBEE_QP:
        assert hasattr(gnc_cpp, "solve_astrobee_qp")
    else:
        assert not hasattr(gnc_cpp, "solve_astrobee_qp")


@pytest.mark.skipif(not gnc_cpp.HAS_ASTROBEE_QP, reason="Built without OSQP")
def test_astrobee_qp_solve_and_warm_start():
    seg_times = [6.0, 6.0]
    corridors = [
        (np.array([-0.2, -0.5, -0.5]), np.array([0.8, 0.5, 0.5]),
         [(np.array([0.0, -0.3, 0.0]), np.array([0.0, 1.0, 0.0]))]),
        (np.array([0.2, -0.5, -0.5]), np.array([1.3, 0.5, 0.5]), []),
    ]
    H = np.vstack([np.eye(3), -np.eye(3)])
    h = np.array([0.05, 0.03, 0.035, 0.05, 0.03, 0.035], dtype=np.float64)
    p0 = np.array([0.0, 0.0, 0.0])
    v0 = np.array([0.03, 0.0, 0.0])
    a0 = np.zeros(3)
    p_end = np.array([1.0, 0.0, 0.1])
    v_tail = np.zeros(3)

    ok, status, knot_vals, coeffs = gnc_cpp.solve_astrobee_qp(
        seg_times, corridors, p0, v0, a0, p_end, v_tail, H, h,
    )
    assert ok, f"solve_astrobee_qp failed: {status}"
    assert len(knot_vals) == 3 * 3 * 4
    assert len(coeffs) == 3 * 2 * 8
    c = np.asarray(coeffs, dtype=np.float64).reshape(3, 2, 8)
    assert np.allclose(c[:, 0, 0], p0, atol=1e-3)
    assert np.allclose(np.sum(c[:, 1, :], axis=1), p_end, atol=1e-3)

    ok2, status2, _, _ = gnc_cpp.solve_astrobee_qp(
        seg_times, corridors, p0, v0, a0, p_end, v_tail, H, h,
        warm_knot_vals=knot_vals,
    )
    assert ok2, f"warm-started solve_astrobee_qp failed: {status2}"


@pytest.mark.skipif(not gnc_cpp.HAS_ASTROBEE_QP, reason="Built without OSQP")
def test_astrobee_qp_rejects_bad_inputs():
    corridors = [(np.array([-1.0, -1.0, -1.0]), np.array([2.0, 1.0, 1.0]), [])]
    with pytest.raises(ValueError):
        gnc_cpp.solve_astrobee_qp(
            [0.0], corridors,
            np.zeros(3), np.zeros(3), np.zeros(3), np.array([1.0, 0.0, 0.0]), np.zeros(3),
            np.zeros((0, 3)), np.zeros(0),
        )
    with pytest.raises(ValueError):
        gnc_cpp.solve_astrobee_qp(
            [5.0], corridors,
            np.array([np.nan, 0.0, 0.0]), np.zeros(3), np.zeros(3),
            np.array([1.0, 0.0, 0.0]), np.zeros(3),
            np.zeros((0, 3)), np.zeros(0),
        )

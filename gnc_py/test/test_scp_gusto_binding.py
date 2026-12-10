"""Contract tests for the scp_gusto C++ pybind11 bindings."""
import numpy as np
import pytest

cpp = pytest.importorskip("sobits_intball2_gnc_cpp")
if not getattr(cpp, "HAS_OSQP", False):
    pytest.skip("OSQP / scp_gusto C++ bindings are not built", allow_module_level=True)


def _default_problem():
    start = np.array([0.0, 0.0, 0.0], dtype=float)
    target = np.array([1.0, 0.2, 0.0], dtype=float)
    n_knots = 24
    dt = 0.5
    v0 = np.array([0.04, 0.0, 0.0], dtype=float)
    v_cap = 0.24
    is_final = True
    a_max_axis = np.array([0.056, 0.031, 0.038], dtype=float)
    H_world = np.vstack([np.eye(3, dtype=float), -np.eye(3, dtype=float)])
    h_env = np.array([0.056, 0.031, 0.038, 0.056, 0.031, 0.038], dtype=float)
    n_constr = 4
    return {
        "start": start,
        "target": target,
        "n_knots": n_knots,
        "dt": dt,
        "v0": v0,
        "v_cap": v_cap,
        "is_final": is_final,
        "a_max_axis": a_max_axis,
        "H_world": H_world,
        "h_env": h_env,
        "n_constr": n_constr,
    }


def _make_solver(prob):
    return cpp.ScpSubproblemSolver(
        prob["start"],
        prob["target"],
        prob["n_knots"],
        prob["dt"],
        prob["v0"],
        prob["v_cap"],
        prob["is_final"],
        prob["a_max_axis"],
        prob["H_world"],
        prob["h_env"],
        n_constr=prob["n_constr"],
    )


def _assert_array_shape_and_strides(arr, expected_shape):
    np_arr = np.asarray(arr)
    assert np_arr.shape == expected_shape
    assert np_arr.dtype == np.float64
    assert 0 not in np_arr.strides
    expected_strides = (expected_shape[1] * np_arr.itemsize, np_arr.itemsize)
    assert np_arr.strides == expected_strides
    return np_arr


def test_scp_subproblem_solve_freespace_boundary_and_strides() -> None:
    prob = _default_problem()
    solver = _make_solver(prob)
    n_knots = prob["n_knots"]
    n_constr = prob["n_constr"]
    dt = prob["dt"]

    ref = np.linspace(prob["start"], prob["target"], n_knots + 1)
    G_all = np.zeros((n_constr * (n_knots + 1), 3), dtype=float)
    H_all = np.full(n_constr * (n_knots + 1), -1e6, dtype=float)

    status, X, V, A = solver.solve(np.asfortranarray(ref), 0.25, G_all, H_all)

    assert isinstance(status, str)
    assert X is not None and V is not None and A is not None

    X_arr = _assert_array_shape_and_strides(X, (n_knots + 1, 3))
    V_arr = _assert_array_shape_and_strides(V, (n_knots + 1, 3))
    A_arr = _assert_array_shape_and_strides(A, (n_knots, 3))

    np.testing.assert_allclose(X_arr[0], prob["start"], atol=1e-4)
    np.testing.assert_allclose(X_arr[-1], prob["target"], atol=1e-4)
    np.testing.assert_allclose(V_arr[0], prob["v0"], atol=1e-4)
    np.testing.assert_allclose(V_arr[-1], np.zeros(3, dtype=float), atol=1e-4)

    np.testing.assert_allclose(
        X_arr[1:], X_arr[:-1] + V_arr[:-1] * dt + 0.5 * A_arr * dt * dt, atol=1e-4
    )
    np.testing.assert_allclose(V_arr[1:], V_arr[:-1] + A_arr * dt, atol=1e-4)
    assert np.all(np.abs(A_arr) <= prob["a_max_axis"] + 1e-4)
    assert np.all(np.linalg.norm(V_arr[1:], axis=1) <= prob["v_cap"] + 1e-4)


def test_scp_solve_trajectory_freespace_boundary_and_strides() -> None:
    prob = _default_problem()
    solver = _make_solver(prob)
    n_knots = prob["n_knots"]

    ref_init = np.linspace(prob["start"], prob["target"], n_knots + 1)
    depth_pts = np.zeros((0, 3), dtype=float)
    static_pts = np.zeros((0, 3), dtype=float)

    ok, converged, iters, status, merit, violation, X, V, A = solver.solve_trajectory(
        ref_init,
        depth_pts,
        static_pts,
        0.05,
    )

    assert ok is True
    assert isinstance(converged, bool)
    assert isinstance(iters, int) and iters >= 1
    assert isinstance(status, str)
    assert np.isfinite(merit)
    assert violation == pytest.approx(0.0, abs=1e-9)
    assert X is not None and V is not None and A is not None

    X_arr = _assert_array_shape_and_strides(X, (n_knots + 1, 3))
    V_arr = _assert_array_shape_and_strides(V, (n_knots + 1, 3))
    _assert_array_shape_and_strides(A, (n_knots, 3))

    np.testing.assert_allclose(X_arr[0], prob["start"], atol=1e-4)
    np.testing.assert_allclose(X_arr[-1], prob["target"], atol=1e-4)
    np.testing.assert_allclose(V_arr[0], prob["v0"], atol=1e-4)
    np.testing.assert_allclose(V_arr[-1], np.zeros(3, dtype=float), atol=1e-4)


def test_scp_gusto_binding_rejects_invalid_shapes() -> None:
    prob = _default_problem()

    with pytest.raises(ValueError):
        cpp.ScpSubproblemSolver(
            np.zeros(2), prob["target"], prob["n_knots"], prob["dt"],
            prob["v0"], prob["v_cap"], prob["is_final"], prob["a_max_axis"],
            prob["H_world"], prob["h_env"],
        )
    with pytest.raises(ValueError):
        cpp.ScpSubproblemSolver(
            prob["start"], np.zeros((2, 2)), prob["n_knots"], prob["dt"],
            prob["v0"], prob["v_cap"], prob["is_final"], prob["a_max_axis"],
            prob["H_world"], prob["h_env"],
        )
    with pytest.raises(ValueError):
        cpp.ScpSubproblemSolver(
            prob["start"], prob["target"], prob["n_knots"], prob["dt"],
            np.zeros(4), prob["v_cap"], prob["is_final"], prob["a_max_axis"],
            prob["H_world"], prob["h_env"],
        )
    with pytest.raises(ValueError):
        cpp.ScpSubproblemSolver(
            prob["start"], prob["target"], prob["n_knots"], prob["dt"],
            prob["v0"], prob["v_cap"], prob["is_final"], np.zeros(2),
            prob["H_world"], prob["h_env"],
        )
    with pytest.raises(ValueError):
        cpp.ScpSubproblemSolver(
            prob["start"], prob["target"], prob["n_knots"], prob["dt"],
            prob["v0"], prob["v_cap"], prob["is_final"], prob["a_max_axis"],
            np.zeros((6, 2)), prob["h_env"],
        )
    with pytest.raises(ValueError):
        cpp.ScpSubproblemSolver(
            prob["start"], prob["target"], prob["n_knots"], prob["dt"],
            prob["v0"], prob["v_cap"], prob["is_final"], prob["a_max_axis"],
            prob["H_world"], np.zeros(5),
        )

    solver = _make_solver(prob)
    n_knots = prob["n_knots"]
    n_constr = prob["n_constr"]
    ref = np.linspace(prob["start"], prob["target"], n_knots + 1)
    G_all = np.zeros((n_constr * (n_knots + 1), 3), dtype=float)
    H_all = np.full(n_constr * (n_knots + 1), -1e6, dtype=float)

    with pytest.raises(ValueError):
        solver.solve(np.zeros((n_knots, 3)), 0.25, G_all, H_all)
    with pytest.raises(ValueError):
        solver.solve(np.zeros((n_knots + 1, 2)), 0.25, G_all, H_all)
    with pytest.raises(ValueError):
        solver.solve(ref, 0.25, np.zeros((n_constr * (n_knots + 1) - 1, 3)), H_all)
    with pytest.raises(ValueError):
        solver.solve(ref, 0.25, G_all, np.zeros(n_constr * (n_knots + 1) + 1))

    depth_pts = np.zeros((0, 3), dtype=float)
    static_pts = np.zeros((0, 3), dtype=float)
    with pytest.raises(ValueError):
        solver.solve_trajectory(np.zeros((n_knots, 3)), depth_pts, static_pts, 0.05)
    with pytest.raises(ValueError):
        solver.solve_trajectory(ref, np.zeros((2, 2)), static_pts, 0.05)
    with pytest.raises(ValueError):
        solver.solve_trajectory(ref, depth_pts, np.zeros(3), 0.05)
    with pytest.raises(ValueError):
        solver.solve_trajectory(ref, depth_pts, static_pts, 0.05, k_depth=1, k_static=1)

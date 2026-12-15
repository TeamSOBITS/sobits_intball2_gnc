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


def _make_solver(prob, **kwargs):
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
        **kwargs,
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


def test_gu01_omega_escalation_and_penalty_weight_update() -> None:
    """GU-01: Two-layer GuSTO omega escalation resolves obstacle violation from weak initial penalty."""
    prob = _default_problem()
    prob["start"] = np.array([0.0, 0.0, 0.0], dtype=float)
    prob["target"] = np.array([2.0, 0.0, 0.0], dtype=float)
    prob["v0"] = np.array([0.0, 0.0, 0.0], dtype=float)
    prob["n_knots"] = 30
    prob["dt"] = 0.5
    # Start with a very weak penalty weight so escalation is required to clear the obstacle.
    solver = _make_solver(prob, penalty_w=1e-4)

    ref_init = np.linspace(prob["start"], prob["target"], prob["n_knots"] + 1)
    # Place obstacle slightly offset in -Y so linearized normal pushes cleanly toward +Y.
    obs_pts = np.array([[1.0, -0.05, 0.0]], dtype=float)
    empty_pts = np.zeros((0, 3), dtype=float)

    # Without omega escalation (omega_grow=1.0), weak penalty_w=1e-4 leaves violation > 0.
    ok_no_esc, _, _, _, _, viol_no_esc, _, _, _ = solver.solve_trajectory(
        ref_init, empty_pts, obs_pts, 0.05,
        max_iter=15, omega_grow=1.0, omega_max=1e-4,
    )
    assert ok_no_esc is False
    assert viol_no_esc > 1e-3

    # With GuSTO two-layer omega escalation, penalty weight grows and clears the obstacle.
    ok_esc, _, _, _, _, viol_esc, X_esc, _, _ = solver.solve_trajectory(
        ref_init, empty_pts, obs_pts, 0.05,
        max_iter=25, omega_grow=10.0, omega_max=1e3,
    )
    assert ok_esc is True
    assert viol_esc <= 1e-9
    assert X_esc is not None
    dists = np.linalg.norm(X_esc[1:] - obs_pts[0], axis=1) - 0.025
    assert float(np.min(dists)) >= 0.15 - 1e-4


def test_gu03_rotated_wrench_envelope_not_clipped_by_body_a_max_axis() -> None:
    """GU-03: Rotated H_world allows body-X thrust along world +Y without world-axis a_max_axis clipping."""
    prob = _default_problem()
    prob["start"] = np.array([0.0, 0.0, 0.0], dtype=float)
    prob["target"] = np.array([0.0, 0.50, 0.0], dtype=float)
    prob["v0"] = np.array([0.0, 0.0, 0.0], dtype=float)
    prob["n_knots"] = 12
    prob["dt"] = 0.5
    prob["is_final"] = True
    # Body-frame axis limits: X=0.056, Y=0.031, Z=0.038.
    prob["a_max_axis"] = np.array([0.056, 0.031, 0.038], dtype=float)
    # 90 deg yaw rotation: body +X aligns with world +Y, so world Y can reach 0.056 m/s^2
    # while world X is limited to 0.031 m/s^2.
    prob["H_world"] = np.vstack([np.eye(3, dtype=float), -np.eye(3, dtype=float)])
    prob["h_env"] = np.array([0.031, 0.056, 0.038, 0.031, 0.056, 0.038], dtype=float)

    solver = _make_solver(prob)
    ref = np.linspace(prob["start"], prob["target"], prob["n_knots"] + 1)
    G_all = np.zeros((prob["n_constr"] * (prob["n_knots"] + 1), 3), dtype=float)
    H_all = np.full(prob["n_constr"] * (prob["n_knots"] + 1), -1e6, dtype=float)

    status, X, V, A = solver.solve(ref, 1.0, G_all, H_all)
    assert X is not None and A is not None, f"solve failed with status={status}"
    A_arr = np.asarray(A)
    # Must exceed body-Y limit (0.031) along world Y, proving no bogus world-axis box clipping.
    assert float(np.max(np.abs(A_arr[:, 1]))) > 0.031 + 1e-3
    # Must still satisfy the rotated H_world * a <= h_env constraint.
    assert np.all(prob["H_world"] @ A_arr.T <= prob["h_env"][:, None] + 1e-4)


def test_gum1_degenerate_zero_distance_obstacle_no_dummy_z_normal() -> None:
    """GU-M1: Coincident obstacle point (dist < 1e-9) does not inject a fabricated +Z normal."""
    prob = _default_problem()
    prob["start"] = np.array([0.0, 0.0, 0.0], dtype=float)
    prob["target"] = np.array([2.0, 0.0, 0.0], dtype=float)
    prob["v0"] = np.array([0.0, 0.0, 0.0], dtype=float)
    prob["n_knots"] = 30
    prob["dt"] = 0.5
    solver = _make_solver(prob)

    ref_init = np.linspace(prob["start"], prob["target"], prob["n_knots"] + 1)
    mid_pt = ref_init[15].copy()  # exact zero-distance point at knot k=15
    empty_pts = np.zeros((0, 3), dtype=float)

    # Case A: Isolated degenerate point on ref_init[15] must not be falsely declared collision-free.
    ok_single, _, _, _, _, viol_single, _, _, _ = solver.solve_trajectory(
        ref_init, empty_pts, mid_pt[None, :], 0.05,
    )
    assert ok_single is False
    assert viol_single > 0.10

    # Case B: Degenerate point paired with a valid nearby obstacle point at y=-0.10.
    # Valid geometric normal pushes cleanly in +Y with zero fabricated +Z deflection.
    obs_pair = np.array([mid_pt, mid_pt + np.array([0.0, -0.10, 0.0])], dtype=float)
    ok_pair, _, _, _, _, viol_pair, X_pair, _, _ = solver.solve_trajectory(
        ref_init, empty_pts, obs_pair, 0.05,
    )
    assert ok_pair is True
    assert viol_pair <= 1e-9
    assert X_pair is not None
    assert float(np.max(np.abs(X_pair[:, 2]))) < 1e-3
    assert float(np.max(X_pair[:, 1])) > 0.15


def test_gum2_high_initial_velocity_near_vcap_is_feasible() -> None:
    """GU-M2: v0 near v_cap (above 0.885 * v_cap and 1-step unreachable) does not go primal infeasible."""
    prob = _default_problem()
    prob["start"] = np.array([0.0, 0.0, 0.0], dtype=float)
    prob["target"] = np.array([0.0, 1.2, 0.0], dtype=float)
    prob["n_knots"] = 30
    prob["dt"] = 0.5
    prob["v_cap"] = 0.15
    # 0.885 * 0.15 = 0.13275; with a_y_max = 0.7 * 0.031 = 0.0217 and dt=0.5,
    # v_y(1) >= 0.148 - 0.01085 = 0.13715 > 0.13275 (previously immediate primal infeasible).
    prob["v0"] = np.array([0.0, 0.148, 0.0], dtype=float)
    prob["a_max_axis"] = np.array([0.056, 0.031, 0.038], dtype=float) * 0.7
    prob["H_world"] = np.vstack([np.eye(3, dtype=float), -np.eye(3, dtype=float)])
    prob["h_env"] = np.concatenate([prob["a_max_axis"], prob["a_max_axis"]])

    solver = _make_solver(prob)
    ref_init = np.linspace(prob["start"], prob["target"], prob["n_knots"] + 1)
    empty_pts = np.zeros((0, 3), dtype=float)

    ok, _, _, status, _, viol, X, V, A = solver.solve_trajectory(
        ref_init, empty_pts, empty_pts, 0.05,
    )
    assert ok is True, f"Expected feasible trajectory, got status={status}"
    assert viol <= 1e-9
    assert V is not None and A is not None
    assert np.all(prob["H_world"] @ A.T <= prob["h_env"][:, None] + 1e-4)
    assert np.all(np.linalg.norm(V[1:], axis=1) <= prob["v_cap"] + 1e-4)


def test_gum3_fixed_k0_slight_intrusion_allows_clean_escape() -> None:
    """GU-M3: 1 mm initial intrusion at fixed k=0 does not reject valid escape trajectories."""
    prob = _default_problem()
    prob["start"] = np.array([0.0, 0.0, 0.0], dtype=float)
    prob["target"] = np.array([1.5, 0.0, 0.0], dtype=float)
    prob["v0"] = np.array([0.0, 0.0, 0.0], dtype=float)
    prob["n_knots"] = 24
    prob["dt"] = 0.5
    solver = _make_solver(prob)

    ref_init = np.linspace(prob["start"], prob["target"], prob["n_knots"] + 1)
    # resolution=0.05 -> half_res=0.025; wall_inflation=0.15 -> required center dist=0.175.
    # Place obstacle at x=-0.174 so k=0 has 0.149 m surface clearance (1 mm intrusion).
    static_pts = np.array([[-0.174, 0.0, 0.0]], dtype=float)
    empty_pts = np.zeros((0, 3), dtype=float)

    ok, _, _, status, _, viol, X, _, _ = solver.solve_trajectory(
        ref_init, empty_pts, static_pts, 0.05,
        inflation_wall_m=0.15, buffer_wall_m=0.01,
    )
    assert ok is True, f"Escape from 1 mm k=0 intrusion failed: status={status}, viol={viol}"
    assert viol <= 1e-9
    assert X is not None
    movable_surf = np.linalg.norm(X[1:] - static_pts[0], axis=1) - 0.025
    assert float(np.min(movable_surf)) >= 0.15 - 1e-4

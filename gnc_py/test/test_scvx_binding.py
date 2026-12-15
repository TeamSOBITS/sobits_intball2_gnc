"""Contract tests for the scvx C++ pybind11 bindings."""
import numpy as np
import pytest

cpp = pytest.importorskip("sobits_intball2_gnc_cpp")
if not getattr(cpp, "HAS_OSQP", False):
    pytest.skip("OSQP / scvx C++ bindings are not built", allow_module_level=True)


def _straight_init(p0: np.ndarray, p_target: np.ndarray, T_init: float, n_intervals: int):
    s = np.linspace(0.0, 1.0, n_intervals + 1)
    ref_P = p0[None, :] + s[:, None] * (p_target - p0)[None, :]
    dt = T_init / float(n_intervals)
    ref_V = np.zeros((n_intervals + 1, 3), dtype=float)
    ref_V[1:-1] = (ref_P[2:] - ref_P[:-2]) / (2.0 * dt)
    ref_A = np.zeros((n_intervals + 1, 3), dtype=float)
    return ref_P, ref_V, ref_A


def _default_problem():
    n_intervals = 20
    mass = 3.216
    v_cap = 0.24
    p0 = np.array([0.0, 0.0, 0.0], dtype=float)
    v0 = np.array([0.04, 0.0, 0.0], dtype=float)
    p_target = np.array([2.0, 0.2, -0.1], dtype=float)
    T_init = 25.0
    ref_P, ref_V, ref_A = _straight_init(p0, p_target, T_init, n_intervals)

    wrench_H_world = np.vstack([np.eye(3, dtype=float), -np.eye(3, dtype=float)])
    f_max_axis = 0.7 * mass * np.array([0.056, 0.031, 0.038], dtype=float)
    wrench_h = np.concatenate([f_max_axis, f_max_axis])

    return {
        "p0": p0,
        "v0": v0,
        "p_target": p_target,
        "ref_P": ref_P,
        "ref_V": ref_V,
        "ref_A": ref_A,
        "T_init": T_init,
        "wrench_H_world": wrench_H_world,
        "wrench_h": wrench_h,
        "depth_pts": np.zeros((0, 3), dtype=float),
        "static_pts": np.zeros((0, 3), dtype=float),
        "resolution": 0.05,
        "n_intervals": n_intervals,
        "mass": mass,
        "v_cap": v_cap,
        "is_final": True,
        "t_min": 4.0,
        "t_max": 140.0,
    }


def _assert_array_shape_and_strides(arr, expected_shape):
    np_arr = np.asarray(arr)
    assert np_arr.shape == expected_shape
    assert np_arr.dtype == np.float64
    assert 0 not in np_arr.strides
    expected_strides = (expected_shape[1] * np_arr.itemsize, np_arr.itemsize)
    assert np_arr.strides == expected_strides
    return np_arr


def test_scvx_solve_freespace_boundary_and_strides() -> None:
    prob = _default_problem()
    n_intervals = prob["n_intervals"]

    res = cpp.solve_scvx(
        p0=prob["p0"],
        v0=prob["v0"],
        p_target=prob["p_target"],
        ref_P=np.asfortranarray(prob["ref_P"]),
        ref_V=prob["ref_V"],
        ref_A=prob["ref_A"],
        T_init=prob["T_init"],
        wrench_H_world=prob["wrench_H_world"],
        wrench_h=prob["wrench_h"],
        depth_pts=prob["depth_pts"],
        static_pts=prob["static_pts"],
        resolution=prob["resolution"],
        n_intervals=n_intervals,
        mass=prob["mass"],
        v_cap=prob["v_cap"],
        is_final=prob["is_final"],
        t_min=prob["t_min"],
        t_max=prob["t_max"],
    )

    assert isinstance(res, dict)
    expected_keys = {
        "success",
        "converged",
        "iters",
        "status",
        "P",
        "V",
        "A",
        "T_f",
        "dt",
        "dyn_defect",
        "ctcs_violation",
        "merit",
        "solve_time_ms",
    }
    assert expected_keys.issubset(res.keys())
    assert res["success"] is True
    assert isinstance(res["converged"], bool)
    assert isinstance(res["iters"], int) and res["iters"] >= 1
    assert isinstance(res["status"], str)
    assert np.isfinite(res["T_f"])
    assert prob["t_min"] - 1e-3 <= res["T_f"] <= prob["t_max"] + 1e-3
    assert res["dt"] == pytest.approx(res["T_f"] / n_intervals, rel=1e-9, abs=1e-9)
    assert res["dyn_defect"] < 1e-3
    assert res["ctcs_violation"] == pytest.approx(0.0, abs=1e-9)
    assert np.isfinite(res["merit"])
    assert np.isfinite(res["solve_time_ms"])

    P_arr = _assert_array_shape_and_strides(res["P"], (n_intervals + 1, 3))
    V_arr = _assert_array_shape_and_strides(res["V"], (n_intervals + 1, 3))
    A_arr = _assert_array_shape_and_strides(res["A"], (n_intervals + 1, 3))

    np.testing.assert_allclose(P_arr[0], prob["p0"], atol=1e-4)
    np.testing.assert_allclose(P_arr[-1], prob["p_target"], atol=1e-4)
    np.testing.assert_allclose(V_arr[0], prob["v0"], atol=1e-4)
    np.testing.assert_allclose(V_arr[-1], np.zeros(3, dtype=float), atol=1e-4)

    dt = float(res["dt"])
    p_next = P_arr[:-1] + dt * V_arr[:-1] + (dt * dt) * (A_arr[:-1] / 3.0 + A_arr[1:] / 6.0)
    v_next = V_arr[:-1] + 0.5 * dt * (A_arr[:-1] + A_arr[1:])
    np.testing.assert_allclose(P_arr[1:], p_next, atol=1e-3)
    np.testing.assert_allclose(V_arr[1:], v_next, atol=1e-3)

    F_nodes = prob["mass"] * A_arr
    assert np.all(F_nodes @ prob["wrench_H_world"].T - prob["wrench_h"][None, :] <= 1e-3)
    assert np.all(np.linalg.norm(V_arr[1:], axis=1) <= prob["v_cap"] + 1e-3)


def test_scvx_binding_rejects_invalid_shapes() -> None:
    prob = _default_problem()
    n_intervals = prob["n_intervals"]

    def _call(**overrides):
        kwargs = dict(prob)
        kwargs.update(overrides)
        return cpp.solve_scvx(**kwargs)

    with pytest.raises(ValueError):
        _call(p0=np.zeros(2))
    with pytest.raises(ValueError):
        _call(v0=np.zeros(4))
    with pytest.raises(ValueError):
        _call(p_target=np.zeros((2, 2)))
    with pytest.raises(ValueError):
        _call(ref_P=np.zeros((n_intervals, 3)))
    with pytest.raises(ValueError):
        _call(ref_P=np.zeros((n_intervals + 1, 2)))
    with pytest.raises(ValueError):
        _call(ref_V=np.zeros((n_intervals, 3)))
    with pytest.raises(ValueError):
        _call(ref_V=np.zeros((n_intervals + 1, 2)))
    with pytest.raises(ValueError):
        _call(ref_A=np.zeros((n_intervals, 3)))
    with pytest.raises(ValueError):
        _call(ref_A=np.zeros((n_intervals + 1, 2)))
    with pytest.raises(ValueError):
        _call(wrench_H_world=np.zeros((6, 2)))
    with pytest.raises(ValueError):
        _call(wrench_h=np.zeros(5))
    with pytest.raises(ValueError):
        _call(depth_pts=np.zeros((2, 2)))
    with pytest.raises(ValueError):
        _call(static_pts=np.zeros(3))
    with pytest.raises(ValueError):
        _call(v_tail=np.zeros(2))
    with pytest.raises(ValueError):
        _call(n_intervals=0)
    with pytest.raises(ValueError):
        _call(T_init=0.0)


def test_scvx_rho_test_acceptance_and_rejection() -> None:
    """CT-02: Classic 3-threshold SCvx rho-test accepts good steps and rejects poor ones."""
    prob = _default_problem()
    # Add a nearby obstacle so nonlinear time-scaling + obstacle linearization is active.
    prob["static_pts"] = np.array([[1.0, 0.05, 0.0]], dtype=float)
    prob["max_iter"] = 15
    # Avoid wall-clock OSQP truncation on busy hosts so SCvx converges deterministically.
    prob["total_time_budget_s"] = 1.0
    prob["osqp_time_limit_s"] = 0.2

    res_std = cpp.solve_scvx(**prob, scvx_rho0=0.0, scvx_rho1=0.25, scvx_rho2=0.70)
    assert res_std["success"] is True
    assert res_std["accepted_iters"] >= 1
    assert res_std["accepted_iters"] + res_std["rejected_iters"] <= res_std["iters"]
    assert res_std["dyn_defect"] < 1e-3
    assert res_std["ctcs_violation"] <= 0.015

    # With an extreme acceptance threshold (scvx_rho0=0.9999), steps with nonlinear
    # prediction error (rho < 0.9999) must be rejected rather than blindly accepted.
    res_strict = cpp.solve_scvx(
        **prob, scvx_rho0=0.9999, scvx_rho1=0.99995, scvx_rho2=0.99999
    )
    assert res_strict["success"] is True
    assert res_strict["rejected_iters"] >= 1
    assert res_strict["accepted_iters"] + res_strict["rejected_iters"] <= res_strict["iters"]
    assert res_std["accepted_iters"] > res_strict["accepted_iters"]
    assert (res_strict["rejected_iters"] / res_strict["iters"]) > (
        res_std["rejected_iters"] / res_std["iters"]
    )


def test_scvx_degenerate_zero_distance_obstacle_no_plus_z_bias() -> None:
    """CT-M2: Zero-distance obstacle point must not inject an arbitrary +Z halfspace."""
    prob = _default_problem()
    prob["p0"] = np.array([0.0, 0.0, 0.0], dtype=float)
    prob["v0"] = np.array([0.0, 0.0, 0.0], dtype=float)
    prob["p_target"] = np.array([2.0, 0.0, 0.0], dtype=float)
    ref_P, ref_V, ref_A = _straight_init(
        prob["p0"], prob["p_target"], prob["T_init"], prob["n_intervals"]
    )
    prob["ref_P"] = ref_P
    prob["ref_V"] = ref_V
    prob["ref_A"] = ref_A
    # Place a single obstacle point exactly at ref_P[10] (dist == 0 < 1e-9) on the X axis.
    prob["static_pts"] = ref_P[10:11].copy()
    prob["max_iter"] = 1

    res = cpp.solve_scvx(**prob)
    assert res["success"] is True
    P_arr = np.asarray(res["P"], dtype=float)
    assert np.all(np.isfinite(P_arr))
    # Previously, injecting n=(0, 0, 1) pushed P[10, 2] strongly into +Z (~0.18 m).
    # Without a bogus +Z normal, the symmetric XY problem stays in the z=0 plane.
    assert float(np.max(np.abs(P_arr[:, 2]))) < 1e-3


def test_scvx_k0_fixed_start_intrusion_escapes_and_recovers() -> None:
    """CT-M4: Fixed k=0 intrusion into inflation zone must not make escape unrecoverable."""
    prob = _default_problem()
    prob["p0"] = np.array([0.0, 0.0, 0.0], dtype=float)
    prob["v0"] = np.array([0.0, 0.0, 0.0], dtype=float)
    prob["p_target"] = np.array([2.0, 0.0, 0.0], dtype=float)
    ref_P, ref_V, ref_A = _straight_init(
        prob["p0"], prob["p_target"], prob["T_init"], prob["n_intervals"]
    )
    prob["ref_P"] = ref_P
    prob["ref_V"] = ref_V
    prob["ref_A"] = ref_A
    # Obstacle behind p0 at x=-0.145 m: surf(p0) = 0.145 - 0.025 = 0.120 m < 0.15 m
    # (0.030 m intrusion at fixed k=0, which previously made ctcs_violation >= 0.030 m).
    prob["static_pts"] = np.array([[-0.145, 0.0, 0.0]], dtype=float)
    prob["inflation_wall_m"] = 0.15
    prob["buffer_wall_m"] = 0.01
    prob["osqp_time_limit_s"] = 0.10
    prob["total_time_budget_s"] = 0.45

    res = cpp.solve_scvx(**prob)
    assert res["success"] is True
    assert res["ctcs_violation"] <= 0.005
    assert res["dyn_defect"] < 5e-3
    P_arr = np.asarray(res["P"], dtype=float)
    assert P_arr[1, 0] > prob["p0"][0]


def test_scvx_merit_aligns_with_qp_obstacle_buffer() -> None:
    """CT-M4: Merit function evaluates obstacle violations with the same buffer as the QP."""
    prob = _default_problem()
    prob["p0"] = np.array([0.0, 0.0, 0.0], dtype=float)
    prob["v0"] = np.array([0.0, 0.0, 0.0], dtype=float)
    prob["p_target"] = np.array([2.0, 0.0, 0.0], dtype=float)
    ref_P, ref_V, ref_A = _straight_init(
        prob["p0"], prob["p_target"], prob["T_init"], prob["n_intervals"]
    )
    prob["ref_P"] = ref_P
    prob["ref_V"] = ref_V
    prob["ref_A"] = ref_A
    # Obstacle at y=0.19 m from the X-axis: surf = 0.19 - 0.025 = 0.165 m.
    # Outside inflation_wall_m=0.15, but inside inflation_wall_m + buffer_wall_m = 0.20
    # when buffer_wall_m=0.05.
    prob["static_pts"] = np.array([[1.0, 0.19, 0.0]], dtype=float)
    prob["inflation_wall_m"] = 0.15
    prob["rho_p0"] = 0.005  # keep position near X-axis to isolate buffer merit band
    prob["osqp_time_limit_s"] = 0.10
    prob["total_time_budget_s"] = 0.45
    prob["max_iter"] = 1

    res_no_buf = cpp.solve_scvx(**prob, buffer_wall_m=0.0)
    res_with_buf = cpp.solve_scvx(**prob, buffer_wall_m=0.05)
    assert res_no_buf["success"] is True
    assert res_with_buf["success"] is True
    # Both have zero physical inflation violation, but merit must penalize the buffer band.
    assert res_no_buf["ctcs_violation"] == pytest.approx(0.0, abs=1e-9)
    assert res_with_buf["ctcs_violation"] == pytest.approx(0.0, abs=1e-9)
    assert res_with_buf["merit"] > res_no_buf["merit"] + 1.0

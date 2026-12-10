"""Contract tests for the ct_scvx C++ pybind11 bindings."""
import numpy as np
import pytest

cpp = pytest.importorskip("sobits_intball2_gnc_cpp")
if not getattr(cpp, "HAS_OSQP", False):
    pytest.skip("OSQP / ct_scvx C++ bindings are not built", allow_module_level=True)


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


def test_ct_scvx_solve_freespace_boundary_and_strides() -> None:
    prob = _default_problem()
    n_intervals = prob["n_intervals"]

    res = cpp.solve_ct_scvx(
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


def test_ct_scvx_binding_rejects_invalid_shapes() -> None:
    prob = _default_problem()
    n_intervals = prob["n_intervals"]

    def _call(**overrides):
        kwargs = dict(prob)
        kwargs.update(overrides)
        return cpp.solve_ct_scvx(**kwargs)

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

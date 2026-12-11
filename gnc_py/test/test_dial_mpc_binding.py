"""Contract tests for the dial_mpc C++ pybind11 bindings."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sobits_intball2_gnc.control.utils.thrust_allocator import ThrustAllocator
from sobits_intball2_gnc.common.dynamics.wrench_envelope import (
    wrench_envelope_halfspaces,
)

cpp = pytest.importorskip("sobits_intball2_gnc_cpp")

_MASS = 3.216
_A_MAX_AXIS = np.array([0.056, 0.031, 0.038], dtype=float)
_ALLOC = ThrustAllocator()


def _straight_ref(p0: np.ndarray, goal: np.ndarray, horizon: int, dt: float, v_max: float):
    diff = goal - p0
    dist = float(np.linalg.norm(diff))
    direction = diff / dist if dist > 1e-9 else np.zeros(3, dtype=float)
    p_ref = np.zeros((horizon + 1, 3), dtype=float)
    v_ref = np.zeros((horizon + 1, 3), dtype=float)
    s = 0.0
    for k in range(horizon + 1):
        rem = max(0.0, dist - s)
        v_mag = min(v_max, np.sqrt(2.0 * 0.015 * rem))
        p_ref[k] = p0 + direction * min(s, dist)
        v_ref[k] = direction * v_mag if rem > 1e-3 else np.zeros(3, dtype=float)
        s = min(dist, s + v_mag * dt)
    return p_ref, v_ref


def _world_envelope_24(safety: float = 0.58, quat: np.ndarray | None = None):
    H_6, h_6 = wrench_envelope_halfspaces(_ALLOC.A, _ALLOC.fj_max)
    H_force = H_6[:, :3]
    h_scaled = h_6 * safety
    if quat is not None:
        R = Rotation.from_quat(quat).as_matrix()
        H_w = H_force @ R.T
    else:
        H_w = H_force.copy()
    norms = np.linalg.norm(H_w, axis=1)
    keep = norms > 1e-12
    H_w = H_w[keep] / norms[keep, None]
    h_n = h_scaled[keep] / norms[keep]
    return H_w, h_n


def _assert_array_shape_and_strides(arr, expected_shape):
    np_arr = np.asarray(arr)
    assert np_arr.shape == expected_shape
    assert np_arr.dtype == np.float64
    assert np_arr.flags["C_CONTIGUOUS"]
    assert all(s > 0 for s in np_arr.strides)
    expected_strides = (expected_shape[1] * np_arr.itemsize, np_arr.itemsize)
    assert np_arr.strides == expected_strides
    return np_arr


def test_has_dial_mpc_feature_flag() -> None:
    assert getattr(cpp, "HAS_DIAL_MPC", False) is True
    assert hasattr(cpp, "solve_dial_mpc")


def test_input_dimension_and_nan_validation() -> None:
    H = 10
    p_ref = np.zeros((H + 1, 3), dtype=float)
    v_ref = np.zeros((H + 1, 3), dtype=float)

    # Wrong p0 size
    with pytest.raises(ValueError):
        cpp.solve_dial_mpc(np.zeros(2), np.zeros(3), np.zeros(3), p_ref, v_ref, horizon=H)
    # Wrong p_ref shape
    with pytest.raises(ValueError):
        cpp.solve_dial_mpc(np.zeros(3), np.zeros(3), np.zeros(3), np.zeros((H, 3)), v_ref, horizon=H)
    # Wrong u_init shape
    with pytest.raises(ValueError):
        cpp.solve_dial_mpc(
            np.zeros(3), np.zeros(3), np.zeros(3), p_ref, v_ref,
            u_init=np.zeros((5, 3)), horizon=H, h_node=6,
        )
    # Mismatched wrench_H_world and wrench_h
    with pytest.raises(ValueError):
        cpp.solve_dial_mpc(
            np.zeros(3), np.zeros(3), np.zeros(3), p_ref, v_ref,
            wrench_H_world=np.ones((4, 3)), wrench_h=np.ones(3), horizon=H,
        )
    # Non-3D esdf_values
    with pytest.raises(ValueError):
        cpp.solve_dial_mpc(
            np.zeros(3), np.zeros(3), np.zeros(3), p_ref, v_ref,
            esdf_values=np.ones((4, 4), dtype=np.float32), horizon=H,
        )
    # NaN in a_max_axis
    with pytest.raises(ValueError):
        cpp.solve_dial_mpc(
            np.zeros(3), np.zeros(3), np.zeros(3), p_ref, v_ref,
            a_max_axis=np.array([np.nan, 0.03, 0.03]), horizon=H,
        )
    # Inf in p0
    with pytest.raises(ValueError):
        cpp.solve_dial_mpc(
            np.array([np.inf, 0.0, 0.0]), np.zeros(3), np.zeros(3), p_ref, v_ref, horizon=H,
        )
    # NaN in p_ref
    bad_pref = p_ref.copy()
    bad_pref[2, 1] = np.nan
    with pytest.raises(ValueError):
        cpp.solve_dial_mpc(np.zeros(3), np.zeros(3), np.zeros(3), bad_pref, v_ref, horizon=H)
    # NaN in esdf_values
    bad_esdf = np.ones((3, 3, 3), dtype=np.float32)
    bad_esdf[1, 1, 1] = np.nan
    with pytest.raises(ValueError):
        cpp.solve_dial_mpc(
            np.zeros(3), np.zeros(3), np.zeros(3), p_ref, v_ref,
            esdf_values=bad_esdf, horizon=H,
        )


def test_determinism_and_output_strides() -> None:
    H = 20
    h_node = 6
    dt = 0.30
    p0 = np.zeros(3, dtype=float)
    v0 = np.zeros(3, dtype=float)
    p_ref, v_ref = _straight_ref(p0, np.array([1.2, 0.2, -0.1]), H, dt, 0.15)
    H_w, h_e = _world_envelope_24(0.58)

    kwargs = dict(
        p0=p0,
        v0=v0,
        a_prev=np.zeros(3, dtype=float),
        p_ref=np.asfortranarray(p_ref),
        v_ref=np.asfortranarray(v_ref),
        a_max_axis=_A_MAX_AXIS,
        wrench_H_world=H_w,
        wrench_h=h_e,
        horizon=H,
        h_node=h_node,
        dt=dt,
        mass=_MASS,
        v_max=0.15,
        n_sample=128,
        n_diffuse=4,
        seed=123,
        solve_idx=7,
    )
    r1 = cpp.solve_dial_mpc(**kwargs)
    r2 = cpp.solve_dial_mpc(**kwargs)

    u1 = _assert_array_shape_and_strides(r1["u_knots"], (h_node + 1, 3))
    a1 = _assert_array_shape_and_strides(r1["a_seq"], (H, 3))
    p1 = _assert_array_shape_and_strides(r1["p_seq"], (H + 1, 3))
    v1 = _assert_array_shape_and_strides(r1["v_seq"], (H + 1, 3))

    np.testing.assert_array_equal(u1, r2["u_knots"])
    np.testing.assert_array_equal(a1, r2["a_seq"])
    np.testing.assert_array_equal(p1, r2["p_seq"])
    np.testing.assert_array_equal(v1, r2["v_seq"])
    assert r1["cost"] == r2["cost"]

    kwargs_diff = dict(kwargs, solve_idx=8)
    r3 = cpp.solve_dial_mpc(**kwargs_diff)
    assert not np.array_equal(u1, r3["u_knots"])


def test_24face_wrench_envelope_strict_compliance() -> None:
    H = 25
    dt = 0.30
    p0 = np.zeros(3, dtype=float)
    v0 = np.zeros(3, dtype=float)
    p_ref, v_ref = _straight_ref(p0, np.array([5.0, 3.0, -4.0]), H, dt, 0.24)
    quat = Rotation.from_euler("xyz", [0.3, -0.4, 0.8]).as_quat()
    H_w, h_e = _world_envelope_24(0.58, quat=quat)
    assert H_w.shape == (24, 3)

    res = cpp.solve_dial_mpc(
        p0=p0,
        v0=v0,
        a_prev=np.zeros(3, dtype=float),
        p_ref=p_ref,
        v_ref=v_ref,
        a_max_axis=_A_MAX_AXIS * 2.0,
        wrench_H_world=H_w,
        wrench_h=h_e,
        horizon=H,
        h_node=6,
        dt=dt,
        mass=_MASS,
        v_max=0.24,
        n_sample=256,
        n_diffuse=4,
        seed=42,
        solve_idx=0,
    )
    a_seq = _assert_array_shape_and_strides(res["a_seq"], (H, 3))
    f_seq = _MASS * a_seq
    viol = (f_seq @ H_w.T) - h_e[None, :]
    assert float(np.max(viol)) <= 1e-9


def test_zero_division_safety_identical_costs() -> None:
    H = 15
    p_ref = np.zeros((H + 1, 3), dtype=float)
    v_ref = np.zeros((H + 1, 3), dtype=float)
    u_init = np.full((7, 3), 0.25, dtype=float)
    res = cpp.solve_dial_mpc(
        p0=np.zeros(3),
        v0=np.zeros(3),
        a_prev=np.zeros(3),
        p_ref=p_ref,
        v_ref=v_ref,
        u_init=u_init,
        horizon=H,
        h_node=6,
        dt=0.30,
        n_sample=64,
        n_diffuse=4,
        sigma_scale=0.0,
    )
    assert np.all(np.isfinite(res["u_knots"]))
    assert np.all(np.isfinite(res["a_seq"]))
    assert np.all(np.isfinite(res["p_seq"]))
    assert np.isfinite(res["cost"])
    np.testing.assert_allclose(res["u_knots"], u_init, atol=1e-12)


def test_point_cloud_obstacle_avoidance() -> None:
    H = 25
    dt = 0.30
    p0 = np.array([0.0, 0.0, 0.0], dtype=float)
    v0 = np.array([0.10, 0.0, 0.0], dtype=float)
    p_ref = np.zeros((H + 1, 3), dtype=float)
    p_ref[:, 0] = np.linspace(0.0, 1.8, H + 1)
    v_ref = np.zeros((H + 1, 3), dtype=float)
    v_ref[:, 0] = 0.15
    H_w, h_e = _world_envelope_24(0.58)
    obs = np.array(
        [
            [0.80, 0.00, 0.00],
            [0.80, 0.05, 0.00],
            [0.80, -0.05, 0.00],
        ],
        dtype=float,
    )

    res_free = cpp.solve_dial_mpc(
        p0=p0,
        v0=v0,
        a_prev=np.zeros(3),
        p_ref=p_ref,
        v_ref=v_ref,
        a_max_axis=_A_MAX_AXIS,
        wrench_H_world=H_w,
        wrench_h=h_e,
        horizon=H,
        h_node=6,
        dt=dt,
        mass=_MASS,
        v_max=0.15,
        n_sample=512,
        n_diffuse=8,
        seed=42,
        solve_idx=0,
    )
    free_min_d = float(
        np.min(np.linalg.norm(res_free["p_seq"][:, None, :] - obs[None, :, :], axis=2))
    )
    assert free_min_d < 0.15

    res = cpp.solve_dial_mpc(
        p0=p0,
        v0=v0,
        a_prev=np.zeros(3),
        p_ref=p_ref,
        v_ref=v_ref,
        a_max_axis=_A_MAX_AXIS,
        wrench_H_world=H_w,
        wrench_h=h_e,
        obs_points=obs,
        horizon=H,
        h_node=6,
        dt=dt,
        mass=_MASS,
        v_max=0.15,
        n_sample=512,
        n_diffuse=8,
        obs_safe_dist=0.38,
        obs_hard_dist=0.22,
        seed=42,
        solve_idx=0,
    )
    assert res["collided"] is False
    assert res["min_obs_dist"] >= 0.22


def test_esdf_wall_avoidance() -> None:
    H = 25
    dt = 0.30
    res_m = 0.05
    origin = np.array([-0.5, -1.0, -0.5], dtype=float)
    nx, ny, nz = 45, 41, 21
    xs = origin[0] + np.arange(nx) * res_m
    ys = origin[1] + np.arange(ny) * res_m
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    dist_xy = np.hypot(X - 0.60, Y - 0.0)
    esdf_3d = np.repeat(dist_xy[:, :, None], nz, axis=2).astype(np.float32)

    p0 = np.array([0.0, 0.0, 0.0], dtype=float)
    goal = np.array([1.2, 0.0, 0.0], dtype=float)
    p_ref, v_ref = _straight_ref(p0, goal, H, dt, 0.15)
    H_w, h_e = _world_envelope_24(0.58)

    res = cpp.solve_dial_mpc(
        p0=p0,
        v0=np.zeros(3),
        a_prev=np.zeros(3),
        p_ref=p_ref,
        v_ref=v_ref,
        a_max_axis=_A_MAX_AXIS,
        wrench_H_world=H_w,
        wrench_h=h_e,
        esdf_values=esdf_3d,
        esdf_origin=origin,
        esdf_resolution=res_m,
        horizon=H,
        h_node=6,
        dt=dt,
        mass=_MASS,
        v_max=0.15,
        n_sample=512,
        n_diffuse=8,
        esdf_safe_dist=0.35,
        esdf_hard_dist=0.20,
        seed=42,
        solve_idx=0,
    )
    assert res["collided"] is False
    assert res["min_esdf"] >= 0.20


def test_bimodal_mean_penetration_safeguard() -> None:
    H = 25
    dt = 0.30
    p0 = np.array([0.0, 0.0, 0.0], dtype=float)
    v0 = np.array([0.12, 0.0, 0.0], dtype=float)
    p_ref = np.zeros((H + 1, 3), dtype=float)
    p_ref[:, 0] = np.linspace(0.0, 1.8, H + 1)
    v_ref = np.zeros((H + 1, 3), dtype=float)
    v_ref[:, 0] = 0.15
    obs = np.array([[0.80, 0.0, 0.0]], dtype=float)

    res = cpp.solve_dial_mpc(
        p0=p0,
        v0=v0,
        a_prev=np.zeros(3),
        p_ref=p_ref,
        v_ref=v_ref,
        a_max_axis=_A_MAX_AXIS,
        obs_points=obs,
        horizon=H,
        h_node=6,
        dt=dt,
        mass=_MASS,
        v_max=0.15,
        n_sample=512,
        n_diffuse=2,
        sigma_scale=0.9,
        temp_sample=10.0,
        obs_safe_dist=0.35,
        obs_hard_dist=0.25,
        w_obs_soft=50.0,
        w_obs_hard=500.0,
        seed=7,
        solve_idx=0,
    )
    assert res["collided"] is False
    assert res["min_obs_dist"] >= 0.25
    assert res["used_best_sample"] is True


def test_boundary_validation_esdf_resolution_u_init_and_config_nan() -> None:
    H = 10
    h_node = 4
    p_ref = np.zeros((H + 1, 3), dtype=float)
    v_ref = np.zeros((H + 1, 3), dtype=float)
    valid_esdf = np.ones((3, 3, 3), dtype=np.float32)

    # Tiny esdf_resolution (1e-320) whose reciprocal overflows
    with pytest.raises(ValueError):
        cpp.solve_dial_mpc(
            np.zeros(3), np.zeros(3), np.zeros(3), p_ref, v_ref,
            esdf_values=valid_esdf, esdf_resolution=1e-320, horizon=H, h_node=h_node,
        )

    # NaN in esdf_origin
    with pytest.raises(ValueError):
        cpp.solve_dial_mpc(
            np.zeros(3), np.zeros(3), np.zeros(3), p_ref, v_ref,
            esdf_values=valid_esdf, esdf_origin=np.array([np.nan, 0.0, 0.0]),
            horizon=H, h_node=h_node,
        )

    # NaN in u_init
    bad_u_init = np.zeros((h_node + 1, 3), dtype=float)
    bad_u_init[1, 2] = np.nan
    with pytest.raises(ValueError):
        cpp.solve_dial_mpc(
            np.zeros(3), np.zeros(3), np.zeros(3), p_ref, v_ref,
            u_init=bad_u_init, horizon=H, h_node=h_node,
        )

    # NaN in config scalars
    for kw in ({"w_pos": np.nan}, {"v_max": np.nan}, {"esdf_safe_dist": np.nan}, {"obs_hard_dist": -0.1}):
        with pytest.raises(ValueError):
            cpp.solve_dial_mpc(
                np.zeros(3), np.zeros(3), np.zeros(3), p_ref, v_ref,
                horizon=H, h_node=h_node, **kw,
            )

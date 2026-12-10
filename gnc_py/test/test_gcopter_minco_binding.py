"""Contract tests for the gcopter_minco C++ pybind11 bindings."""
import numpy as np
import pytest

cpp = pytest.importorskip("sobits_intball2_gnc_cpp")


def _eval_poly(c_seg: np.ndarray, t: float, order: int) -> np.ndarray:
    """Evaluate derivative `order` (0..4) of quintic segment coeffs (3, 6) at t."""
    val = np.zeros(3, dtype=float)
    for k in range(order, 6):
        coef = 1.0
        for m in range(order):
            coef *= (k - m)
        val += coef * (t ** (k - order)) * c_seg[:, k]
    return val


def test_build_corridor_planes_return_shape() -> None:
    if not hasattr(cpp, "build_corridor_planes"):
        pytest.skip("build_corridor_planes is not built yet")

    waypoints = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.2, 0.0],
        ],
        dtype=float,
    )
    obstacles = np.array(
        [
            [0.5, 0.5, 0.0],
            [1.5, -0.5, 0.0],
        ],
        dtype=float,
    )
    ok, err, segs, n_planes, n_relaxed = cpp.build_corridor_planes(
        waypoints,
        [(obstacles, 0.15)],
    )

    assert ok is True
    assert isinstance(err, str) and err == ""
    assert len(segs) == len(waypoints) - 1
    assert isinstance(n_planes, int)
    assert isinstance(n_relaxed, int)
    assert n_relaxed == 0

    total_planes = 0
    for lo, hi, planes in segs:
        lo_arr = np.asarray(lo, dtype=float)
        hi_arr = np.asarray(hi, dtype=float)
        assert lo_arr.shape == (3,)
        assert hi_arr.shape == (3,)
        assert np.all(lo_arr < hi_arr)
        for pt, normal in planes:
            pt_arr = np.asarray(pt, dtype=float)
            normal_arr = np.asarray(normal, dtype=float)
            assert pt_arr.shape == (3,)
            assert normal_arr.shape == (3,)
            np.testing.assert_allclose(np.linalg.norm(normal_arr), 1.0, atol=1e-9)
        total_planes += len(planes)

    assert total_planes == n_planes
    assert n_planes >= 2


@pytest.mark.parametrize("use_6dof", [False, True])
def test_solve_gcopter_minco_stage_boundary_and_continuity(use_6dof: bool) -> None:
    if not hasattr(cpp, "solve_gcopter_minco_stage"):
        pytest.skip("solve_gcopter_minco_stage is not built yet")

    head = np.zeros((3, 3), dtype=float)
    head[:, 0] = np.array([0.0, 0.0, 0.0])
    head[:, 1] = np.array([0.08, 0.01, 0.0])
    tail = np.zeros((3, 3), dtype=float)
    tail[:, 0] = np.array([2.0, 0.3, 0.1])
    tail[:, 1] = np.array([0.04, 0.0, 0.0])

    inner = np.array([[1.0], [0.15], [0.05]], dtype=float)
    seg_times = np.array([5.0, 5.0], dtype=float)
    n_seg = len(seg_times)

    box = np.array(
        [
            [1.0, 0.0, 0.0, -4.0],
            [-1.0, 0.0, 0.0, -2.0],
            [0.0, 1.0, 0.0, -2.0],
            [0.0, -1.0, 0.0, -2.0],
            [0.0, 0.0, 1.0, -2.0],
            [0.0, 0.0, -1.0, -2.0],
        ],
        dtype=float,
    )
    corridors = [box.copy() for _ in range(n_seg)]

    if use_6dof:
        wH = np.vstack([np.eye(6, dtype=float), -np.eye(6, dtype=float)])
        wh = np.full(12, 2.0, dtype=float)
    else:
        wH = np.vstack([np.eye(3, dtype=float), -np.eye(3, dtype=float)])
        wh = np.full(6, 0.5, dtype=float)

    ok, status, cost, opt_in, opt_T, opt_c, opt_x = cpp.solve_gcopter_minco_stage(
        head,
        tail,
        inner,
        seg_times,
        corridors,
        wH,
        wh,
        use_6dof_wrench=use_6dof,
        unify_body_envelope=False,
    )

    assert ok is True
    assert isinstance(status, str)
    assert np.isfinite(cost)

    opt_in_arr = np.asarray(opt_in, dtype=float)
    opt_T_arr = np.asarray(opt_T, dtype=float)
    opt_c_arr = np.asarray(opt_c, dtype=float)
    opt_x_arr = np.asarray(opt_x, dtype=float)

    assert opt_in_arr.shape == (3, n_seg - 1)
    assert opt_T_arr.shape == (n_seg,)
    assert np.all(opt_T_arr > 0.0)
    assert opt_c_arr.shape == (6 * n_seg, 3)
    assert opt_x_arr.shape == (3 * (n_seg - 1) + n_seg,)

    coeffs = opt_c_arr.reshape(n_seg, 6, 3).transpose(0, 2, 1)

    for order in range(3):
        np.testing.assert_allclose(_eval_poly(coeffs[0], 0.0, order), head[:, order], atol=1e-9)
        np.testing.assert_allclose(
            _eval_poly(coeffs[-1], float(opt_T_arr[-1]), order),
            tail[:, order],
            atol=1e-9,
        )

    for s in range(n_seg - 1):
        ts = float(opt_T_arr[s])
        for order in range(5):
            left = _eval_poly(coeffs[s], ts, order)
            right = _eval_poly(coeffs[s + 1], 0.0, order)
            np.testing.assert_allclose(left, right, atol=1e-7)


def test_solve_gcopter_minco_stage_single_segment_and_warm_start() -> None:
    if not hasattr(cpp, "solve_gcopter_minco_stage"):
        pytest.skip("solve_gcopter_minco_stage is not built yet")

    head = np.zeros((3, 3), dtype=float)
    head[:, 0] = np.array([0.0, 0.0, 0.0])
    head[:, 1] = np.array([0.05, 0.01, 0.0])
    tail = np.zeros((3, 3), dtype=float)
    tail[:, 0] = np.array([1.2, 0.1, 0.0])

    box = np.array(
        [
            [1.0, 0.0, 0.0, -3.0],
            [-1.0, 0.0, 0.0, -2.0],
            [0.0, 1.0, 0.0, -2.0],
            [0.0, -1.0, 0.0, -2.0],
            [0.0, 0.0, 1.0, -2.0],
            [0.0, 0.0, -1.0, -2.0],
        ],
        dtype=float,
    )
    wH = np.vstack([np.eye(3, dtype=float), -np.eye(3, dtype=float)])
    wh = np.full(6, 0.5, dtype=float)

    ok, _st, _cost, opt_in, opt_T, opt_c, opt_x = cpp.solve_gcopter_minco_stage(
        np.asfortranarray(head),
        tail,
        np.zeros((3, 0), dtype=float),
        np.array([5.0], dtype=float),
        [box],
        wH,
        wh,
        a_max_axis=np.array([0.056, 0.031, 0.038], dtype=float),
        warm_start_x=None,
    )
    assert ok is True
    assert np.asarray(opt_in).shape == (3, 0)
    assert np.asarray(opt_T).shape == (1,)
    assert np.asarray(opt_c).shape == (6, 3)
    assert np.asarray(opt_x).shape == (1,)

    ok2, _st2, _cost2, opt_in2, opt_T2, opt_c2, opt_x2 = cpp.solve_gcopter_minco_stage(
        head,
        tail,
        np.zeros((3, 0), dtype=float),
        np.array([5.0], dtype=float),
        [box],
        wH,
        wh,
        warm_start_x=opt_x,
    )
    assert ok2 is True
    assert np.asarray(opt_in2).shape == (3, 0)
    assert np.asarray(opt_T2).shape == (1,)
    assert np.asarray(opt_c2).shape == (6, 3)
    assert np.asarray(opt_x2).shape == (1,)
    coeffs2 = np.asarray(opt_c2).reshape(1, 6, 3).transpose(0, 2, 1)
    np.testing.assert_allclose(_eval_poly(coeffs2[0], 0.0, 0), head[:, 0], atol=1e-9)
    np.testing.assert_allclose(_eval_poly(coeffs2[0], 0.0, 1), head[:, 1], atol=1e-9)


def test_gcopter_minco_binding_rejects_invalid_shapes() -> None:
    if not hasattr(cpp, "build_corridor_planes") or not hasattr(cpp, "solve_gcopter_minco_stage"):
        pytest.skip("gcopter_minco C++ bindings are not built yet")

    with pytest.raises(ValueError):
        cpp.build_corridor_planes(np.zeros(3), [])
    with pytest.raises(ValueError):
        cpp.build_corridor_planes(np.zeros((2, 2)), [])
    with pytest.raises(ValueError):
        cpp.build_corridor_planes(np.zeros((1, 3)), [])
    with pytest.raises(ValueError):
        cpp.build_corridor_planes(np.zeros((2, 3)), [(np.zeros((2, 2)), 0.1)])

    head = np.zeros((3, 3), dtype=float)
    tail = np.zeros((3, 3), dtype=float)
    inner = np.zeros((3, 0), dtype=float)
    seg_t = np.array([5.0], dtype=float)
    box = np.zeros((6, 4), dtype=float)
    wH = np.zeros((6, 3), dtype=float)
    wh = np.ones(6, dtype=float)

    with pytest.raises(ValueError):
        cpp.solve_gcopter_minco_stage(np.zeros((3, 2)), tail, inner, seg_t, [box], wH, wh)
    with pytest.raises(ValueError):
        cpp.solve_gcopter_minco_stage(head, tail, np.zeros((2, 0)), seg_t, [box], wH, wh)
    with pytest.raises(ValueError):
        cpp.solve_gcopter_minco_stage(head, tail, inner, np.zeros((2, 2)), [box], wH, wh)
    with pytest.raises(ValueError):
        cpp.solve_gcopter_minco_stage(head, tail, inner, seg_t, [np.zeros((6, 3))], wH, wh)
    with pytest.raises(ValueError):
        cpp.solve_gcopter_minco_stage(
            head, tail, inner, seg_t, [box], wH, wh, a_max_axis=np.zeros(2)
        )

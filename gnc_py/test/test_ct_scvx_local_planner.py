"""Unit tests for CtScvxLocalPlanner and Hermite trajectory sampling."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from sobits_intball2_gnc.control.utils.thrust_allocator import ThrustAllocator
from sobits_intball2_gnc.guidance.constraints.actuation_envelope import wrench_envelope_halfspaces
from sobits_intball2_gnc.guidance.planners.ct_scvx.ct_scvx_local_planner import (
    CtScvxConfig,
    CtScvxLocalPlanner,
    CtScvxPlanError,
    _sample_hermite_plan,
)
from sobits_intball2_gnc.guidance.planners.gusto.gusto_trajectory import GustoTrajectory
from sobits_intball2_gnc.guidance.search.reference_route import densify


def _reference_hermite_loop(P, V, A, T_f, plan_dt=0.05):
    n_intervals = len(P) - 1
    T_f = max(float(T_f), plan_dt)
    dt = T_f / float(n_intervals)
    n_pts = max(2, int(np.ceil(T_f / plan_dt)) + 1)
    t = np.linspace(0.0, T_f, n_pts)
    pos = np.empty((n_pts, 3), dtype=float)
    vel = np.empty((n_pts, 3), dtype=float)
    acc = np.empty((n_pts - 1, 3), dtype=float)
    for i, ti in enumerate(t):
        if i == n_pts - 1:
            pos[i] = P[-1]
            vel[i] = V[-1]
            continue
        k = min(int(ti / dt), n_intervals - 1)
        alpha = float(np.clip((ti - k * dt) / dt, 0.0, 1.0))
        a2 = alpha * alpha
        a3 = a2 * alpha
        pos[i] = (
            (2.0 * a3 - 3.0 * a2 + 1.0) * P[k]
            + ((a3 - 2.0 * a2 + alpha) * dt) * V[k]
            + (-2.0 * a3 + 3.0 * a2) * P[k + 1]
            + ((a3 - a2) * dt) * V[k + 1]
        )
        vel[i] = (
            ((6.0 * a2 - 6.0 * alpha) * P[k] + (-6.0 * a2 + 6.0 * alpha) * P[k + 1]) / dt
            + (3.0 * a2 - 4.0 * alpha + 1.0) * V[k]
            + (3.0 * a2 - 2.0 * alpha) * V[k + 1]
        )
    t_mid = 0.5 * (t[:-1] + t[1:])
    for i, tm in enumerate(t_mid):
        k = min(int(tm / dt), n_intervals - 1)
        alpha = float(np.clip((tm - k * dt) / dt, 0.0, 1.0))
        acc[i] = (1.0 - alpha) * A[k] + alpha * A[k + 1]
    return t, pos, vel, acc


def test_hermite_trajectory_matches_reference_and_slices():
    rng = np.random.default_rng(7)
    n_intervals = 5
    T_f = 3.17
    dt = T_f / n_intervals
    A = rng.normal(scale=0.02, size=(n_intervals + 1, 3))
    P = np.zeros((n_intervals + 1, 3), dtype=float)
    V = np.zeros((n_intervals + 1, 3), dtype=float)
    for k in range(n_intervals):
        P[k + 1] = P[k] + dt * V[k] + (dt * dt) * (A[k] / 3.0 + A[k + 1] / 6.0)
        V[k + 1] = V[k] + 0.5 * dt * (A[k] + A[k + 1])

    ref_t, ref_pos, ref_vel, ref_acc = _reference_hermite_loop(P, V, A, T_f, plan_dt=0.05)
    t, pos, vel, acc = _sample_hermite_plan(P, V, A, T_f, plan_dt=0.05)
    traj = GustoTrajectory(t, pos, vel, acc)

    assert traj.duration == pytest.approx(T_f)
    np.testing.assert_allclose(traj.t, ref_t, atol=1e-12)
    np.testing.assert_allclose(traj.pos, ref_pos, atol=1e-12)
    np.testing.assert_allclose(traj.vel, ref_vel, atol=1e-12)
    np.testing.assert_allclose(traj.acc, ref_acc, atol=1e-12)

    p_s, v_s, a_s = traj.sample_many(ref_t)
    np.testing.assert_allclose(p_s, ref_pos, atol=1e-12)
    np.testing.assert_allclose(v_s, ref_vel, atol=1e-12)
    np.testing.assert_allclose(a_s[:-1], ref_acc, atol=1e-12)

    for t_cut in (0.50, 0.525):
        sliced = traj.slice_from(t_cut)
        assert sliced.duration == pytest.approx(traj.duration - t_cut)
        u_grid = np.linspace(0.0, sliced.duration, 40)
        sp, sv, sa = sliced.sample_many(u_grid)
        op, ov, oa = traj.sample_many(t_cut + u_grid)
        np.testing.assert_allclose(sp, op, atol=1e-12)
        np.testing.assert_allclose(sv, ov, atol=1e-12)
        np.testing.assert_allclose(sa, oa, atol=1e-12)


def _require_ct_scvx_cpp():
    cpp = pytest.importorskip("sobits_intball2_gnc_cpp")
    if not getattr(cpp, "HAS_OSQP", False) or not hasattr(cpp, "solve_ct_scvx"):
        pytest.skip("OSQP / ct_scvx C++ bindings are not built")
    return cpp


def _make_wrench_envelope(safety_margin=0.70):
    alloc = ThrustAllocator()
    return wrench_envelope_halfspaces(alloc.A, alloc.fj_max, safety_margin=safety_margin)


def _make_planner(route_pts, bounds, grid, config=None, safety_margin=0.70):
    return CtScvxLocalPlanner(
        route=densify(route_pts, 0.25),
        grid=grid,
        bounds=bounds,
        wrench_envelope=_make_wrench_envelope(safety_margin=safety_margin),
        mass=3.216,
        inertia=0.0136,
        v_max=0.15,
        depth_inflation=0.2,
        config=config,
    )


def test_free_space_straight_route_succeeds_and_respects_boundary_and_vmax():
    cpp = _require_ct_scvx_cpp()
    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = _make_planner([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], bounds, grid)

    p0 = np.array([0.0, 0.0, 0.0])
    v0 = np.array([0.05, 0.0, 0.0])
    empty = np.zeros((0, 3), dtype=float)

    plan = planner.plan(p0, v0, empty, empty)

    assert not plan.reused
    assert not plan.replan_failure
    assert plan.reaches_goal

    p_start, v_start, _ = plan.trajectory.sample(0.0)
    np.testing.assert_allclose(p_start, p0, atol=1e-3)
    np.testing.assert_allclose(v_start, v0, atol=1e-3)

    t_grid = np.linspace(0.0, plan.trajectory.duration, 200)
    pos, vel, _ = plan.trajectory.sample_many(t_grid)
    assert float(np.linalg.norm(vel, axis=1).max()) <= 0.15 + 1e-3
    np.testing.assert_allclose(pos[-1], [2.0, 0.0, 0.0], atol=1e-3)


def test_static_box_obstacle_maintains_clearance():
    cpp = _require_ct_scvx_cpp()
    bounds = ([-0.5, -1.5, -1.0], [3.0, 1.5, 1.0])
    res = 0.05
    grid = cpp.OccupancyGrid(res, 0.2)
    box_center = np.array([1.25, 0.0, 0.0])
    box_half = np.array([0.2, 0.2, 0.5])
    grid.add_box(list(box_center), list(box_half))

    xs = np.arange(box_center[0] - box_half[0], box_center[0] + box_half[0] + 1e-9, res)
    ys = np.arange(box_center[1] - box_half[1], box_center[1] + box_half[1] + 1e-9, res)
    zs = np.arange(box_center[2] - box_half[2], box_center[2] + box_half[2] + 1e-9, res)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    static_points = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    planner = _make_planner([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]], bounds, grid)
    empty_depth = np.zeros((0, 3), dtype=float)

    plan = planner.plan(np.zeros(3), np.zeros(3), static_points, empty_depth)

    assert not plan.replan_failure
    t_grid = np.linspace(0.0, plan.trajectory.duration, 200)
    pos, _, _ = plan.trajectory.sample_many(t_grid)
    dist, _ = cKDTree(static_points).query(pos)
    clearance = float(np.min(dist)) - 0.5 * res
    assert clearance >= planner.config.wall_inflation_m - planner.config.max_accept_ctcs_viol_m - 1e-6


def test_active_plan_reuses_tail_when_valid():
    cpp = _require_ct_scvx_cpp()
    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = _make_planner([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], bounds, grid)
    empty = np.zeros((0, 3), dtype=float)

    plan1 = planner.plan(np.zeros(3), np.zeros(3), empty, empty)
    t_active = 0.5
    p1, v1, _ = plan1.trajectory.sample(t_active)

    plan2 = planner.plan(p1, v1, empty, empty, active=plan1, t_active=t_active)

    assert plan2.reused is True
    assert plan2.replan_failure is False
    assert plan2.info["mode"] == "reuse"
    assert plan2.trajectory.duration == pytest.approx(plan1.trajectory.duration - t_active)

    p2_0, v2_0, a2_0 = plan2.trajectory.sample(0.0)
    p1_t, v1_t, a1_t = plan1.trajectory.sample(t_active)
    np.testing.assert_allclose(p2_0, p1_t, atol=1e-12)
    np.testing.assert_allclose(v2_0, v1_t, atol=1e-12)
    np.testing.assert_allclose(a2_0, a1_t, atol=1e-12)


def test_envelope_safety_scaling_matches_direct_068():
    cpp = _require_ct_scvx_cpp()
    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)

    planner_scaled = _make_planner(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        bounds,
        grid,
        config=CtScvxConfig(envelope_safety=0.68, input_envelope_safety=0.70),
        safety_margin=0.70,
    )
    planner_direct = _make_planner(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        bounds,
        grid,
        config=CtScvxConfig(envelope_safety=0.68, input_envelope_safety=0.68),
        safety_margin=0.68,
    )

    H_s, h_s = planner_scaled._envelope_world(np.array([1.0, 0.0, 0.0]))
    H_d, h_d = planner_direct._envelope_world(np.array([1.0, 0.0, 0.0]))
    assert H_s.shape == (14, 3)
    np.testing.assert_allclose(H_s, H_d, atol=1e-12)
    np.testing.assert_allclose(h_s, h_d, atol=1e-12)

    # Explicit check that g scaling by 0.68 / 0.70 scales h proportionally.
    planner_unscaled = _make_planner(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        bounds,
        grid,
        config=CtScvxConfig(envelope_safety=0.70, input_envelope_safety=0.70),
        safety_margin=0.70,
    )
    _, h_u = planner_unscaled._envelope_world(np.array([1.0, 0.0, 0.0]))
    np.testing.assert_allclose(h_s, h_u * (0.68 / 0.70), atol=1e-12)


def test_missing_osqp_raises_ct_scvx_plan_error(monkeypatch):
    cpp = _require_ct_scvx_cpp()
    import sobits_intball2_gnc.guidance.planners.ct_scvx.ct_scvx_local_planner as clp

    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    monkeypatch.setattr(clp, "_cpp", None)
    with pytest.raises(CtScvxPlanError):
        _make_planner([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], bounds, grid)


def test_adopted_config_defaults():
    cfg = CtScvxConfig()
    assert cfg.n_intervals == 20
    assert cfg.envelope_safety == pytest.approx(0.68)
    assert cfg.input_envelope_safety == pytest.approx(0.70)
    assert cfg.v_tail_ratio == pytest.approx(0.55)
    assert cfg.t_max_s == pytest.approx(140.0)
    assert cfg.reuse_depth_clearance_m == pytest.approx(0.20)


def test_replan_failure_falls_back_to_active_tail_and_raises_without_active(monkeypatch):
    cpp = _require_ct_scvx_cpp()
    bounds = ([-0.5, -1.5, -1.0], [6.0, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = _make_planner([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], bounds, grid)
    empty = np.zeros((0, 3), dtype=float)

    plan1 = planner.plan(np.zeros(3), np.zeros(3), empty, empty)
    assert plan1.reaches_goal is False

    def _fail_solve(**_kwargs):
        return {
            "success": False,
            "converged": False,
            "iters": 0,
            "status": "forced_failure",
            "P": np.zeros((21, 3)),
            "V": np.zeros((21, 3)),
            "A": np.zeros((20, 3)),
            "T_f": 0.0,
            "dt": 0.0,
            "dyn_defect": float("inf"),
            "ctcs_violation": float("inf"),
            "merit": float("inf"),
            "solve_time_ms": 0.0,
        }

    monkeypatch.setattr(cpp, "solve_ct_scvx", _fail_solve)

    with pytest.raises(CtScvxPlanError):
        planner.plan(np.zeros(3), np.zeros(3), empty, empty)

    # Set regen_remaining_s high so reuse_tail returns "tail-ending" and attempts
    # a replan, which fails and falls back to the active tail via ignore_ending=True.
    plan1.info["regen_remaining_s"] = 1e6
    t_active = 0.5
    p1, v1, _ = plan1.trajectory.sample(t_active)
    fb = planner.plan(p1, v1, empty, empty, active=plan1, t_active=t_active)
    assert fb.replan_failure is True
    assert fb.reused is False
    assert fb.info["mode"] == "fallback"
    assert fb.trajectory.duration == pytest.approx(plan1.trajectory.duration - t_active)


"""Unit tests for ScvxLocalPlanner and Hermite trajectory sampling."""

from itertools import combinations

import numpy as np
import pytest
from scipy.spatial import cKDTree

from sobits_intball2_gnc.common.dynamics.wrench_envelope import wrench_envelope_halfspaces
from sobits_intball2_gnc.control.allocators.thrust_allocator import ThrustAllocator

from sobits_intball2_gnc.guidance.planners.scvx.scvx_local_planner import (
    ScvxConfig,
    ScvxLocalPlanner,
    ScvxPlanError,
    _build_isotropic_inscribed_envelope,
    _sample_hermite_plan,
)
from sobits_intball2_gnc.guidance.planners.scp_gusto.gusto_trajectory import GustoTrajectory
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


def _require_scvx_cpp():
    cpp = pytest.importorskip("sobits_intball2_gnc_cpp")
    if not getattr(cpp, "HAS_OSQP", False) or not hasattr(cpp, "solve_scvx"):
        pytest.skip("OSQP / scvx C++ bindings are not built")
    return cpp


def _make_wrench_envelope(safety_margin=0.70):
    alloc = ThrustAllocator()
    return wrench_envelope_halfspaces(alloc.A, alloc.fj_max, safety_margin=safety_margin)


def _make_planner(route_pts, bounds, grid, config=None, safety_margin=0.70):
    return ScvxLocalPlanner(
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
    cpp = _require_scvx_cpp()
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
    cpp = _require_scvx_cpp()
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
    cpp = _require_scvx_cpp()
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
    cpp = _require_scvx_cpp()
    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)

    planner_scaled = _make_planner(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        bounds,
        grid,
        config=ScvxConfig(envelope_safety=0.68, input_envelope_safety=0.70),
        safety_margin=0.70,
    )
    planner_direct = _make_planner(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        bounds,
        grid,
        config=ScvxConfig(envelope_safety=0.68, input_envelope_safety=0.68),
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
        config=ScvxConfig(envelope_safety=0.70, input_envelope_safety=0.70),
        safety_margin=0.70,
    )
    _, h_u = planner_unscaled._envelope_world(np.array([1.0, 0.0, 0.0]))
    np.testing.assert_allclose(h_s, h_u * (0.68 / 0.70), atol=1e-12)


def test_missing_osqp_raises_scvx_plan_error(monkeypatch):
    cpp = _require_scvx_cpp()
    import sobits_intball2_gnc.guidance.planners.scvx.scvx_local_planner as clp

    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    monkeypatch.setattr(clp, "_cpp", None)
    with pytest.raises(ScvxPlanError):
        _make_planner([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], bounds, grid)


def test_adopted_config_defaults():
    cfg = ScvxConfig()
    assert cfg.n_intervals == 20
    assert cfg.envelope_safety == pytest.approx(0.68)
    assert cfg.input_envelope_safety == pytest.approx(0.70)
    assert cfg.v_tail_ratio == pytest.approx(0.55)
    assert cfg.t_max_s == pytest.approx(140.0)
    assert cfg.reuse_depth_clearance_m == pytest.approx(0.20)


def test_replan_failure_falls_back_to_active_tail_and_raises_without_active(monkeypatch):
    cpp = _require_scvx_cpp()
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

    monkeypatch.setattr(cpp, "solve_scvx", _fail_solve)

    with pytest.raises(ScvxPlanError):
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


def test_inscribed_14_hedron_all_vertices_within_l2_ball_and_wrench_envelope():
    """CT-M1 / CT-03: Every vertex of the 14-hedron must satisfy ||v||_2 <= r_inscribed."""
    env_F, env_g = _make_wrench_envelope(safety_margin=0.70)
    safety_scale = 0.68 / 0.70
    H14, h14 = _build_isotropic_inscribed_envelope(env_F[:, :3], env_g, safety_scale)
    assert H14.shape == (14, 3)
    assert h14.shape == (14,)

    h_scaled = env_g * safety_scale
    norms = np.linalg.norm(env_F[:, :3], axis=1)
    r_max = float(np.min(h_scaled / np.where(norms > 1e-12, norms, 1.0)))

    # Enumerate all vertices by intersecting every non-singular triple of faces.
    vertices = []
    for i, j, k in combinations(range(len(H14)), 3):
        A_sub = H14[[i, j, k]]
        if abs(float(np.linalg.det(A_sub))) < 1e-9:
            continue
        v = np.linalg.solve(A_sub, h14[[i, j, k]])
        if np.all(H14 @ v <= h14 + 1e-9):
            vertices.append(v)

    assert len(vertices) >= 24
    v_arr = np.asarray(vertices, dtype=float)
    v_norms = np.linalg.norm(v_arr, axis=1)
    assert float(np.max(v_norms)) <= r_max
    assert float(np.max(v_norms)) >= 0.999 * r_max
    # Every vertex must also lie strictly inside the original rescaled wrench envelope.
    assert np.all(v_arr @ env_F[:, :3].T <= h_scaled[None, :] + 1e-9)


def test_sample_hermite_plan_uses_solver_foh_acceleration_without_defect_spike():
    """M-5: _sample_hermite_plan must follow solver A without 6*defect/dt^2 spikes."""
    n_intervals = 4
    dt = 0.5
    T_f = n_intervals * dt
    P = np.zeros((n_intervals + 1, 3), dtype=float)
    V = np.zeros((n_intervals + 1, 3), dtype=float)
    A = np.zeros((n_intervals + 1, 3), dtype=float)
    # Small 0.002 m defect with A=0 previously caused a 6*0.002/0.5^2 = 0.048 m/s^2 Hermite spike.
    P[1:, 0] = 0.002
    A[0, 1] = 0.01
    A[1, 1] = 0.01

    t, pos, _, acc = _sample_hermite_plan(P, V, A, T_f, plan_dt=0.05)
    assert float(np.max(np.abs(acc[:, 0]))) == pytest.approx(0.0, abs=1e-12)
    assert float(acc[0, 1]) == pytest.approx(0.01, abs=1e-12)
    np.testing.assert_allclose(pos[0], P[0], atol=1e-12)
    np.testing.assert_allclose(pos[-1], P[-1], atol=1e-12)
    assert t[-1] == pytest.approx(T_f)


def test_hermite_velocity_and_acceleration_failing_candidates_rejected(monkeypatch):
    """M-5: Candidates with large FOH velocity or A envelope violations are still rejected."""
    cpp = _require_scvx_cpp()
    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = _make_planner([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], bounds, grid)
    empty = np.zeros((0, 3), dtype=float)
    n_int = planner.config.n_intervals

    # Case 1: Large speed overshoot exceeding even relaxed limit.
    def _bad_vel_solve(**_kwargs):
        T_f = 10.0
        P = np.linspace([0.0, 0.0, 0.0], [2.0, 0.0, 0.0], n_int + 1)
        V = np.zeros((n_int + 1, 3), dtype=float)
        V[1:-1, 0] = 0.30  # exceeds v_max=0.15 + 0.030
        A = np.zeros((n_int + 1, 3), dtype=float)
        return {
            "success": True,
            "converged": False,
            "iters": 5,
            "status": "solved",
            "P": P,
            "V": V,
            "A": A,
            "T_f": T_f,
            "dt": T_f / n_int,
            "dyn_defect": 0.002,
            "ctcs_violation": 0.0,
            "merit": 1.0,
            "solve_time_ms": 1.0,
        }

    monkeypatch.setattr(cpp, "solve_scvx", _bad_vel_solve)
    with pytest.raises(ScvxPlanError, match="FOH speed"):
        planner.plan(np.zeros(3), np.zeros(3), empty, empty)

    # Case 2: Solver acceleration A itself violates envelope by a large margin (0.12 m/s^2).
    def _bad_acc_solve(**_kwargs):
        dt = 0.5
        T_f = n_int * dt
        P = np.zeros((n_int + 1, 3), dtype=float)
        V = np.zeros((n_int + 1, 3), dtype=float)
        A = np.zeros((n_int + 1, 3), dtype=float)
        A[1:-1, 0] = 0.12
        return {
            "success": True,
            "converged": False,
            "iters": 5,
            "status": "solved",
            "P": P,
            "V": V,
            "A": A,
            "T_f": T_f,
            "dt": dt,
            "dyn_defect": 0.001,
            "ctcs_violation": 0.0,
            "merit": 1.0,
            "solve_time_ms": 1.0,
        }

    monkeypatch.setattr(cpp, "solve_scvx", _bad_acc_solve)
    with pytest.raises(ScvxPlanError, match="FOH accel"):
        planner.plan(np.zeros(3), np.zeros(3), empty, empty)


def test_initial_plan_accepts_small_defect_without_false_hermite_reject_and_relaxes_mild_violation(monkeypatch):
    """M-5: Small dyn_defect is accepted via FOH A, and mild initial-plan violations do not abort."""
    cpp = _require_scvx_cpp()
    bounds = ([-0.5, -1.5, -1.0], [2.5, 1.5, 1.0])
    grid = cpp.OccupancyGrid(0.05, 0.2)
    planner = _make_planner([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], bounds, grid)
    empty = np.zeros((0, 3), dtype=float)
    n_int = planner.config.n_intervals

    # 1) Small dyn_defect (0.002) with feasible A=0 should succeed without false Hermite rejection.
    def _small_defect_solve(**_kwargs):
        dt = 0.5
        T_f = n_int * dt
        P = np.linspace([0.0, 0.0, 0.0], [2.0, 0.0, 0.0], n_int + 1)
        P[1:, 0] += 0.002
        V = np.zeros((n_int + 1, 3), dtype=float)
        A = np.zeros((n_int + 1, 3), dtype=float)
        return {
            "success": True,
            "converged": True,
            "iters": 4,
            "status": "solved",
            "P": P,
            "V": V,
            "A": A,
            "T_f": T_f,
            "dt": dt,
            "dyn_defect": 0.002,
            "ctcs_violation": 0.0,
            "merit": 1.0,
            "solve_time_ms": 1.0,
        }

    monkeypatch.setattr(cpp, "solve_scvx", _small_defect_solve)
    plan_ok = planner.plan(np.zeros(3), np.zeros(3), empty, empty)
    assert not plan_ok.replan_failure
    assert plan_ok.info["mode"] == "generate"

    # 2) Mild initial-plan violation (dyn_defect=0.008 > 0.005, ctcs=0.020 > 0.015) retries & relaxes non-fatally.
    calls = []

    def _mild_violation_solve(**_kwargs):
        calls.append(1)
        T_f = 12.0
        P = np.linspace([0.0, 0.0, 0.0], [2.0, 0.0, 0.0], n_int + 1)
        V = np.zeros((n_int + 1, 3), dtype=float)
        A = np.zeros((n_int + 1, 3), dtype=float)
        return {
            "success": True,
            "converged": False,
            "iters": 10,
            "status": "max_iter",
            "P": P,
            "V": V,
            "A": A,
            "T_f": T_f,
            "dt": T_f / n_int,
            "dyn_defect": 0.008,
            "ctcs_violation": 0.020,
            "merit": 2.0,
            "solve_time_ms": 2.0,
        }

    monkeypatch.setattr(cpp, "solve_scvx", _mild_violation_solve)
    plan_rel = planner.plan(np.zeros(3), np.zeros(3), empty, empty)
    assert len(calls) >= 2, "Initial plan should perform retry before relaxing"
    assert plan_rel.info["mode"] == "initial_relaxed"
    assert plan_rel.replan_failure is True
    assert "initial-relaxed" in plan_rel.info["status"]

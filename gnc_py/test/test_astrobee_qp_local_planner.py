"""Unit tests for AstrobeeQpTrajectory and AstrobeeQpLocalPlanner."""

import numpy as np
import pytest

import sobits_intball2_gnc_cpp as gnc_cpp
from sobits_intball2_gnc.guidance.planners.astrobee_qp import (
    AstrobeeQpConfig,
    AstrobeeQpLocalPlanner,
    AstrobeeQpTrajectory,
    has_astrobee_qp,
)


def _box_wrench_envelope(f_max=(0.181, 0.0996, 0.122), safety=0.70):
    F = np.zeros((6, 6), dtype=float)
    g = np.zeros(6, dtype=float)
    for ax in range(3):
        F[2 * ax, ax] = 1.0
        g[2 * ax] = float(f_max[ax]) * float(safety)
        F[2 * ax + 1, ax] = -1.0
        g[2 * ax + 1] = float(f_max[ax]) * float(safety)
    return F, g


def _make_grid():
    grid = gnc_cpp.OccupancyGrid(0.05, 0.20)
    return grid, (np.array([-1.0, -1.0, -1.0]), np.array([4.0, 2.0, 2.0]))


def test_has_astrobee_qp_matches_cpp_flag():
    assert has_astrobee_qp() is bool(getattr(gnc_cpp, "HAS_ASTROBEE_QP", False))


def test_astrobee_qp_trajectory_sample_and_slice_exact():
    rng = np.random.default_rng(7)
    coeffs = rng.normal(scale=0.05, size=(2, 3, 8))
    durations = np.array([3.0, 4.0])
    traj = AstrobeeQpTrajectory(coeffs, durations)
    assert traj.duration == pytest.approx(7.0)

    tail = traj.slice_from(1.25)
    assert tail.duration == pytest.approx(5.75)
    for dt in (0.0, 0.5, 1.74, 2.5, 5.75):
        p_orig, v_orig, a_orig = traj.sample(1.25 + dt)
        p_tail, v_tail, a_tail = tail.sample(dt)
        assert np.allclose(p_orig, p_tail, atol=1e-9)
        assert np.allclose(v_orig, v_tail, atol=1e-9)
        assert np.allclose(a_orig, a_tail, atol=1e-9)


@pytest.mark.skipif(not has_astrobee_qp(), reason="Built without OSQP")
def test_astrobee_qp_wrench_scaling_no_double_scaling():
    grid, bounds = _make_grid()
    route = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=float)
    mass = 3.216
    env = _box_wrench_envelope(safety=0.70)
    planner = AstrobeeQpLocalPlanner(
        route, grid, bounds, env, mass=mass, inertia=0.0136, v_max=0.15
    )
    H_world, h_env = planner._envelope_world(np.array([1.0, 0.0, 0.0]))
    expected_ax0 = (0.181 * 0.70) / mass
    assert h_env[0] == pytest.approx(expected_ax0, rel=1e-6)
    assert np.allclose(np.max(np.abs(H_world), axis=1), 1.0)


@pytest.mark.skipif(not has_astrobee_qp(), reason="Built without OSQP")
def test_astrobee_qp_plans_and_reuses_tail():
    grid, bounds = _make_grid()
    route = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=float)
    env = _box_wrench_envelope(safety=0.70)
    planner = AstrobeeQpLocalPlanner(
        route, grid, bounds, env, mass=3.216, inertia=0.0136, v_max=0.15
    )
    static_pts = np.zeros((0, 3), dtype=float)
    depth_pts = np.zeros((0, 3), dtype=float)

    plan = planner.plan(np.zeros(3), np.zeros(3), static_pts, depth_pts)
    assert not plan.reused
    assert not plan.replan_failure
    assert plan.reaches_goal
    assert isinstance(plan.trajectory, AstrobeeQpTrajectory)
    assert plan.trajectory.duration > 0.5
    p0, v0, _ = plan.trajectory.sample(0.0)
    pf, vf, _ = plan.trajectory.sample(plan.trajectory.duration)
    assert np.allclose(p0, [0.0, 0.0, 0.0], atol=1e-2)
    assert np.allclose(pf, [1.5, 0.0, 0.0], atol=1e-2)
    assert np.linalg.norm(v0) < 1e-2
    assert np.linalg.norm(vf) < 1e-2

    p1, v1, _ = plan.trajectory.sample(1.0)
    plan2 = planner.plan(p1, v1, static_pts, depth_pts, active=plan, t_active=1.0)
    assert plan2.reused
    assert not plan2.replan_failure
    assert plan2.trajectory.duration == pytest.approx(plan.trajectory.duration - 1.0, abs=1e-3)


@pytest.mark.skipif(not has_astrobee_qp(), reason="Built without OSQP")
def test_astrobee_qp_avoids_depth_obstacle():
    grid, bounds = _make_grid()
    grid.add_box([1.0, 0.0, 0.0], [0.15, 0.15, 0.15])
    route = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=float)
    env = _box_wrench_envelope(safety=0.70)
    planner = AstrobeeQpLocalPlanner(
        route, grid, bounds, env, mass=3.216, inertia=0.0136, v_max=0.15,
        config=AstrobeeQpConfig(enable_reuse=False),
    )
    depth_pts = np.array([[1.0, 0.0, 0.0]], dtype=float)
    plan = planner.plan(np.zeros(3), np.zeros(3), np.zeros((0, 3)), depth_pts)
    assert not plan.replan_failure
    ts = np.linspace(0.0, plan.trajectory.duration, 100)
    pos, _, _ = plan.trajectory.sample_many(ts)
    min_dist = float(np.min(np.linalg.norm(pos - depth_pts[0], axis=1)))
    assert min_dist >= 0.18

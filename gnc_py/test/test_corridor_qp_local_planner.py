"""Unit tests for CorridorQpLocalPlanner."""

import numpy as np
import pytest

import sobits_intball2_gnc_cpp as gnc_cpp
from sobits_intball2_gnc.guidance.planners.corridor_qp import (
    CorridorQpConfig,
    CorridorQpLocalPlanner,
    has_corridor_qp,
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


def test_has_corridor_qp_matches_cpp_flag():
    assert has_corridor_qp() is bool(getattr(gnc_cpp, "HAS_CORRIDOR_QP", False))


@pytest.mark.skipif(not has_corridor_qp(), reason="Built without OSQP")
def test_corridor_qp_wrench_scaling_no_double_scaling():
    grid, bounds = _make_grid()
    route = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=float)
    mass = 3.216
    env = _box_wrench_envelope(safety=0.70)
    planner = CorridorQpLocalPlanner(
        route, grid, bounds, env, mass=mass, inertia=0.0136, v_max=0.15
    )
    H_world, h_env = planner._envelope_world(np.array([1.0, 0.0, 0.0]))
    # For +x direction (identity rotation), H_world rows are +-e_ax after row-scaling
    # and h_env[0] == (0.181 * 0.70) / mass (NOT scaled by 0.70 twice).
    expected_ax0 = (0.181 * 0.70) / mass
    assert h_env[0] == pytest.approx(expected_ax0, rel=1e-6)
    assert np.allclose(np.max(np.abs(H_world), axis=1), 1.0)


@pytest.mark.skipif(not has_corridor_qp(), reason="Built without OSQP")
def test_corridor_qp_plans_and_reuses_tail():
    grid, bounds = _make_grid()
    route = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=float)
    env = _box_wrench_envelope(safety=0.70)
    planner = CorridorQpLocalPlanner(
        route, grid, bounds, env, mass=3.216, inertia=0.0136, v_max=0.15
    )
    static_pts = np.zeros((0, 3), dtype=float)
    depth_pts = np.zeros((0, 3), dtype=float)

    plan = planner.plan(np.zeros(3), np.zeros(3), static_pts, depth_pts)
    assert not plan.reused
    assert not plan.replan_failure
    assert plan.reaches_goal
    assert plan.trajectory.duration > 0.5
    p0, v0, _ = plan.trajectory.sample(0.0)
    pf, vf, _ = plan.trajectory.sample(plan.trajectory.duration)
    assert np.allclose(p0, [0.0, 0.0, 0.0], atol=1e-2)
    assert np.allclose(pf, [1.5, 0.0, 0.0], atol=1e-2)
    assert np.linalg.norm(v0) < 1e-2
    assert np.linalg.norm(vf) < 1e-2

    # Next cycle along the trajectory reuses the tail cleanly.
    p1, v1, _ = plan.trajectory.sample(1.0)
    plan2 = planner.plan(p1, v1, static_pts, depth_pts, active=plan, t_active=1.0)
    assert plan2.reused
    assert not plan2.replan_failure
    assert plan2.trajectory.duration == pytest.approx(plan.trajectory.duration - 1.0, abs=1e-3)


@pytest.mark.skipif(not has_corridor_qp(), reason="Built without OSQP")
def test_corridor_qp_avoids_depth_obstacle():
    grid, bounds = _make_grid()
    grid.add_box([1.0, 0.0, 0.0], [0.15, 0.15, 0.15])
    route = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=float)
    env = _box_wrench_envelope(safety=0.70)
    planner = CorridorQpLocalPlanner(
        route, grid, bounds, env, mass=3.216, inertia=0.0136, v_max=0.15,
        config=CorridorQpConfig(enable_reuse=False),
    )
    depth_pts = np.array([[1.0, 0.0, 0.0]], dtype=float)
    plan = planner.plan(np.zeros(3), np.zeros(3), np.zeros((0, 3)), depth_pts)
    assert not plan.replan_failure
    ts = np.linspace(0.0, plan.trajectory.duration, 100)
    pos, _, _ = plan.trajectory.sample_many(ts)
    min_dist = float(np.min(np.linalg.norm(pos - depth_pts[0], axis=1)))
    assert min_dist >= 0.18


@pytest.mark.skipif(not has_corridor_qp(), reason="Built without OSQP")
def test_corridor_qp_plan_cut_at_the_horizon_ends_moving():
    grid = gnc_cpp.OccupancyGrid(0.05, 0.20)
    bounds = (np.array([-1.0, -1.0, -1.0]), np.array([9.0, 2.0, 2.0]))
    route = np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]], dtype=float)
    env = _box_wrench_envelope(safety=0.70)
    cfg = CorridorQpConfig()
    planner = CorridorQpLocalPlanner(
        route, grid, bounds, env, mass=3.216, inertia=0.0136, v_max=0.15, config=cfg
    )
    empty = np.zeros((0, 3), dtype=float)

    plan = planner.plan(np.zeros(3), np.zeros(3), empty, empty)
    assert not plan.replan_failure
    assert not plan.reaches_goal  # cut at the 2 m horizon
    pf, vf, _ = plan.trajectory.sample(plan.trajectory.duration)
    expected = 0.15 * cfg.v_tail_ratio
    assert np.allclose(plan.v_tail, [expected, 0.0, 0.0], atol=1e-9)
    assert np.allclose(vf, plan.v_tail, atol=1e-2)
    assert vf[0] > 0.03  # still moving into the next plan, not stopped

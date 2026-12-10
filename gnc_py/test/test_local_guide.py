"""Unit tests for planners.common (PolylineRoute, LocalGuide, LocalPlan)."""

import numpy as np
import pytest

from sobits_intball2_gnc.guidance.planners.common import (
    LocalGuide,
    LocalGuideConfig,
    LocalPlan,
    LocalPlanError,
    PolylineRoute,
)


class _FakeGrid:
    def __init__(self, occupied_boxes=(), resolution=0.05):
        self.resolution = float(resolution)
        self._boxes = [
            (np.asarray(lo, dtype=float), np.asarray(hi, dtype=float))
            for lo, hi in occupied_boxes
        ]

    def inflated_occupied(self, pt):
        p = np.asarray(pt, dtype=float)
        return any(bool(np.all(p >= lo) and np.all(p <= hi)) for lo, hi in self._boxes)


class _ConstVelTraj:
    def __init__(self, p0, v, duration):
        self.p0 = np.asarray(p0, dtype=float)
        self.v = np.asarray(v, dtype=float)
        self.duration = float(duration)

    def sample(self, t):
        t_c = float(np.clip(t, 0.0, self.duration))
        return self.p0 + self.v * t_c, self.v.copy(), np.zeros(3, dtype=float)

    def sample_many(self, times):
        t_arr = np.asarray(times, dtype=float)
        if t_arr.size == 0:
            empty = np.zeros((0, 3), dtype=float)
            return empty, empty.copy(), empty.copy()
        t_c = np.clip(t_arr, 0.0, self.duration)
        pos = self.p0[None, :] + t_c[:, None] * self.v[None, :]
        vel = np.tile(self.v, (len(t_c), 1))
        acc = np.zeros_like(pos)
        return pos, vel, acc

    def slice_from(self, t):
        t_c = float(np.clip(t, 0.0, self.duration))
        p_t, _, _ = self.sample(t_c)
        return _ConstVelTraj(p_t, self.v, max(self.duration - t_c, 1e-9))


def _make_plan(p0, v, duration, reaches_goal=False, info=None):
    traj = _ConstVelTraj(p0, v, duration)
    end_pos, _, _ = traj.sample(duration)
    return LocalPlan(
        trajectory=traj,
        waypoints=np.vstack([p0, end_pos]),
        v_tail=np.zeros(3, dtype=float) if reaches_goal else np.asarray(v, dtype=float),
        reaches_goal=reaches_goal,
        reused=False,
        replan_failure=False,
        info={} if info is None else dict(info),
    )


def test_polyline_route_arclength_and_local_target():
    pts = np.array([
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 3.0, 0.0],
    ])
    route = PolylineRoute(pts)
    assert route.length_m == pytest.approx(5.0)

    np.testing.assert_allclose(route.point_at(-1.0), [0.0, 0.0, 0.0])
    np.testing.assert_allclose(route.point_at(1.0), [1.0, 0.0, 0.0])
    np.testing.assert_allclose(route.point_at(3.5), [2.0, 1.5, 0.0])
    np.testing.assert_allclose(route.point_at(99.0), [2.0, 3.0, 0.0])

    # Closest to (1.0, 0.5, 0.0) is (1.0, 0.0, 0.0) at s=1.0
    assert route.arclength_of_closest([1.0, 0.5, 0.0]) == pytest.approx(1.0)
    # Closest to (2.4, 2.0, 0.0) is (2.0, 2.0, 0.0) at s=4.0
    assert route.arclength_of_closest([2.4, 2.0, 0.0]) == pytest.approx(4.0)
    # Before start clamps to s=0
    assert route.arclength_of_closest([-0.5, 0.2, 0.0]) == pytest.approx(0.0)

    target, is_final = route.local_target([0.5, 0.0, 0.0], lookahead_m=2.0)
    assert not is_final
    np.testing.assert_allclose(target, [2.0, 0.5, 0.0])

    target_end, is_final_end = route.local_target([2.0, 1.5, 0.0], lookahead_m=2.0)
    assert is_final_end
    np.testing.assert_allclose(target_end, [2.0, 3.0, 0.0])


def test_polyline_route_handles_duplicate_points_and_rejects_invalid():
    route = PolylineRoute([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert route.length_m == pytest.approx(1.0)
    assert route.arclength_of_closest([0.4, 0.1, 0.0]) == pytest.approx(0.4)

    with pytest.raises(ValueError):
        PolylineRoute([[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        PolylineRoute([[0.0, 0.0], [1.0, 0.0]])
    with pytest.raises(ValueError):
        PolylineRoute([[0.0, np.nan, 0.0], [1.0, 0.0, 0.0]])


def test_reuse_tail_branches():
    route = PolylineRoute([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    bounds = (np.array([-1.0, -1.0, -1.0]), np.array([11.0, 1.0, 1.0]))
    cfg = LocalGuideConfig(
        reuse_pos_tol_m=0.15,
        reuse_vel_tol_mps=0.02,
        reuse_min_remaining_s=0.05,
        tail_probe_dt_s=0.50,
        reuse_depth_clearance_m=0.20,
        reuse_static_clearance_m=0.10,
        regen_remaining_m=1.2,
        regen_remaining_s=8.0,
    )
    guide = LocalGuide(route, _FakeGrid(), bounds, cfg)
    empty = np.zeros((0, 3), dtype=float)

    # 1. no-active-plan
    tail, reason = guide.reuse_tail(np.zeros(3), np.zeros(3), empty, empty, None, 0.0)
    assert tail is None and reason == "no-active-plan"

    # Active 15 s trajectory at 0.2 m/s (length 3.0 m)
    v = np.array([0.2, 0.0, 0.0])
    active = _make_plan(np.zeros(3), v, duration=15.0, reaches_goal=False)

    # 2. negative t_active -> position-mismatch
    tail, reason = guide.reuse_tail(np.zeros(3), v, empty, empty, active, -0.1)
    assert tail is None and reason == "position-mismatch"

    # 3. spatial drift > reuse_pos_tol_m -> position-mismatch
    tail, reason = guide.reuse_tail(np.array([0.2, 0.2, 0.0]), v, empty, empty, active, 1.0)
    assert tail is None and reason == "position-mismatch"

    # 4. velocity mismatch -> velocity-mismatch
    tail, reason = guide.reuse_tail(np.array([0.2, 0.0, 0.0]), np.array([0.25, 0.0, 0.0]), empty, empty, active, 1.0)
    assert tail is None and reason == "velocity-mismatch"

    # 5. rem_s < reuse_min_remaining_s -> tail-exhausted
    p_end, _, _ = active.trajectory.sample(14.98)
    tail, reason = guide.reuse_tail(p_end, v, empty, empty, active, 14.98)
    assert tail is None and reason == "tail-exhausted"

    # 6. tail-ending when not reaches_goal and rem_s < regen_remaining_s (or rem_m < regen_remaining_m)
    p_mid, _, _ = active.trajectory.sample(8.0)
    tail, reason = guide.reuse_tail(p_mid, v, empty, empty, active, 8.0)
    assert tail is None and reason == "tail-ending"

    # 7. ignore_ending=True bypasses tail-ending and succeeds
    tail, reason = guide.reuse_tail(p_mid, v, empty, empty, active, 8.0, ignore_ending=True)
    assert tail is not None and reason == "ok"
    assert tail.duration == pytest.approx(7.0)
    np.testing.assert_allclose(tail.sample(0.0)[0], p_mid)

    # 8. reaches_goal=True bypasses tail-ending even with ignore_ending=False
    active_goal = _make_plan(np.zeros(3), v, duration=10.0, reaches_goal=True)
    p_g, _, _ = active_goal.trajectory.sample(8.0)
    tail, reason = guide.reuse_tail(p_g, v, empty, empty, active_goal, 8.0)
    assert tail is not None and reason == "ok"
    assert tail.duration == pytest.approx(2.0)

    # 9. tail-clearance fails on nearby depth point (dist - 0.5*res = 0.125 < 0.20)
    p_early, _, _ = active.trajectory.sample(1.0)
    depth_near = np.array([[1.0, 0.15, 0.0]])
    tail, reason = guide.reuse_tail(p_early, v, empty, depth_near, active, 1.0)
    assert tail is None and reason == "tail-clearance"

    # 10. tail-clearance fails on nearby static point (dist - 0.5*res = 0.075 < 0.10)
    static_near = np.array([[1.0, 0.10, 0.0]])
    tail, reason = guide.reuse_tail(p_early, v, static_near, empty, active, 1.0)
    assert tail is None and reason == "tail-clearance"

    # 11. valid clearance -> ok
    static_far = np.array([[1.0, 0.50, 0.0]])
    tail, reason = guide.reuse_tail(p_early, v, static_far, empty, active, 1.0)
    assert tail is not None and reason == "ok"
    assert tail.duration == pytest.approx(14.0)


def test_truncate_waypoints_with_and_without_max_segments():
    wps = np.array([
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.5, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.5, 0.0, 0.0],
        [3.0, 0.0, 0.0],
    ])
    route = PolylineRoute([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    bounds = (np.array([-1.0, -1.0, -1.0]), np.array([6.0, 1.0, 1.0]))

    guide_unlimited = LocalGuide(
        route, _FakeGrid(), bounds, LocalGuideConfig(horizon_m=2.6, max_segments=None)
    )
    out_u, trunc_u = guide_unlimited.truncate_waypoints(wps)
    assert trunc_u is True
    assert len(out_u) == 6  # 5 segments = 2.5 m <= 2.6 m

    guide_capped = LocalGuide(
        route, _FakeGrid(), bounds, LocalGuideConfig(horizon_m=10.0, max_segments=3)
    )
    out_c, trunc_c = guide_capped.truncate_waypoints(wps)
    assert trunc_c is True
    assert len(out_c) == 4  # 3 segments


def test_walked_goal_walks_past_occupied_lookahead_and_raises_if_blocked():
    route = PolylineRoute([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    bounds = (np.array([-1.0, -1.0, -1.0]), np.array([11.0, 1.0, 1.0]))
    grid = _FakeGrid(occupied_boxes=[([3.8, -0.5, -0.5], [4.5, 0.5, 0.5])])
    guide = LocalGuide(route, grid, bounds, LocalGuideConfig(lookahead_m=4.0, goal_walk_max_m=3.0))

    pt, is_final = guide.walked_goal(np.zeros(3))
    assert not is_final
    assert pt[0] > 4.5

    blocked_grid = _FakeGrid(occupied_boxes=[([3.5, -1.0, -1.0], [10.5, 1.0, 1.0])])
    blocked_guide = LocalGuide(
        route, blocked_grid, bounds, LocalGuideConfig(lookahead_m=4.0, goal_walk_max_m=3.0)
    )
    with pytest.raises(LocalPlanError, match="no grid-free local goal"):
        blocked_guide.walked_goal(np.zeros(3))

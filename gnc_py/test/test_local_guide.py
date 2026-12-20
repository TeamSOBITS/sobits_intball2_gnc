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


def test_local_guide_uses_grid_snapshot_without_locking_live_grid():
    import sobits_intball2_gnc_cpp as _cpp

    live_grid = _cpp.OccupancyGrid(0.05, 0.15, 0.15)
    live_grid.add_box([0.5, 0.0, 0.0], [0.1, 0.1, 0.1])
    live_grid.enable_depth_layer([-1.0, -1.0, -1.0], [2.0, 1.0, 1.0], init_unknown=False)

    snap_calls = {"count": 0}
    real_snapshot = live_grid.snapshot

    class _SpyGrid:
        def __init__(self, inner):
            self._inner = inner

        def snapshot(self):
            snap_calls["count"] += 1
            return real_snapshot()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    spy = _SpyGrid(live_grid)
    route = PolylineRoute(np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]]))
    bounds = (np.array([-1.0, -1.0, -1.0]), np.array([2.0, 1.0, 1.0]))
    guide = LocalGuide(route, spy, bounds)
    wps = guide.guide_waypoints(np.array([0.0, 0.0, 0.0]), np.array([1.2, 0.0, 0.0]))
    assert snap_calls["count"] == 1
    assert len(wps) >= 2
    # Snapshot must preserve static inflation & depth layer
    snap = live_grid.snapshot()
    assert snap.inflated_occupied([0.5, 0.0, 0.0]) is True
    assert snap.depth_state([0.0, 0.0, 0.0]) == 0


def test_guide_waypoints_clearance_preserving_shortcut_uses_resolve_depth_tree_on_snapshot(monkeypatch):
    """Minor 6: clearance_preserving_shortcut=True resolves depth tree on snapshot once outside prune loop."""
    import sobits_intball2_gnc_cpp as _cpp
    from sobits_intball2_gnc.guidance.planners.common import local_guide as lg_mod

    live_grid = _cpp.OccupancyGrid(0.05, 0.15, 0.15)
    live_grid.add_box([0.6, 0.0, 0.0], [0.1, 0.1, 0.1])
    live_grid.enable_depth_layer([-1.0, -1.0, -1.0], [2.0, 1.0, 1.0], init_unknown=False)

    snaps = []
    real_snapshot = live_grid.snapshot

    class _SpyGrid:
        def __init__(self, inner):
            self._inner = inner

        def snapshot(self):
            s = real_snapshot()
            snaps.append(s)
            return s

        def __getattr__(self, name):
            return getattr(self._inner, name)

    spy = _SpyGrid(live_grid)
    route = PolylineRoute(np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]]))
    bounds = (np.array([-1.0, -1.0, -1.0]), np.array([2.0, 1.0, 1.0]))
    guide = LocalGuide(
        route,
        spy,
        bounds,
        LocalGuideConfig(clearance_preserving_shortcut=True, min_seg_len_m=0.25),
    )

    seen_grids = []
    real_resolve = lg_mod.resolve_depth_tree

    def _spy_resolve(grid, depth_points=None):
        seen_grids.append(grid)
        return real_resolve(grid, depth_points)

    monkeypatch.setattr(lg_mod, "resolve_depth_tree", _spy_resolve)

    depth_pts = np.array([[0.6, 0.0, 0.0], [0.6, 0.05, 0.0]], dtype=float)
    wps = guide.guide_waypoints(
        np.array([0.0, 0.0, 0.0]),
        np.array([1.2, 0.0, 0.0]),
        depth_points=depth_pts,
    )
    assert len(snaps) == 1
    assert len(wps) >= 2
    # resolve_depth_tree in local_guide.guide_waypoints is called once (outside prune loop) on the snapshot.
    assert len(seen_grids) == 1
    assert seen_grids[0] is snaps[0]


def test_p1_guide_hysteresis_suppresses_reverse_flip_and_replans_when_blocked(monkeypatch):
    """P1: keep safe previous guide against reverse/marginal flips, replan immediately if blocked."""
    import sobits_intball2_gnc_cpp as _cpp

    class _BoxGrid:
        def __init__(self, boxes=None):
            self.resolution = 0.05
            self._boxes = list(boxes or [])

        def inflated_occupied(self, pt):
            p = np.asarray(pt, dtype=float)
            for lo, hi in self._boxes:
                if np.all(p >= lo) and np.all(p <= hi):
                    return True
            return False

        def depth_occupied_cells(self):
            return []

    route = PolylineRoute([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    bounds = (np.array([-1.0, -2.0, -1.0]), np.array([4.0, 2.0, 1.0]))
    cfg = LocalGuideConfig(guide_hysteresis_enabled=True, guide_hysteresis_improve_ratio=0.18)
    grid = _BoxGrid()
    guide = LocalGuide(route, grid, bounds, cfg)

    prev_wps = np.array([[0.0, 0.0, 0.0], [1.0, 0.6, 0.0], [2.0, 0.0, 0.0]])
    p0 = np.array([0.2, 0.12, 0.0])
    goal_pt = np.array([2.0, 0.0, 0.0])
    v_fwd = np.array([0.12, 0.06, 0.0])

    # Mock GlobalAStar returning a reverse-heading path (starts backward in -x)
    class _ReverseAStar:
        Result = _cpp.GlobalAStar.Result

        def __init__(self, *args, **kwargs):
            self.bias_calls = []

        def set_start_heading_bias(self, velocity, **kwargs):
            self.bias_calls.append((velocity, kwargs))

        def search(self, start, goal):
            return self.Result.Success, [
                start,
                [start[0] - 0.5, start[1] - 0.6, 0.0],
                [1.0, -0.6, 0.0],
                goal,
            ]

    monkeypatch.setattr(_cpp, "GlobalAStar", _ReverseAStar)
    # 1. Previous path is clear -> reverse flip must be suppressed
    wps_kept = guide.guide_waypoints(p0, goal_pt, velocity=v_fwd, prev_waypoints=prev_wps)
    d_kept = wps_kept[1] - wps_kept[0]
    assert float(np.dot(d_kept / np.linalg.norm(d_kept), v_fwd / np.linalg.norm(v_fwd))) > 0.5

    # 2. Previous path is blocked by an obstacle -> must immediately adopt new path (not prev y=+0.6)
    blocked_grid = _BoxGrid(boxes=[(np.array([0.8, -0.1, -0.5]), np.array([1.2, 0.8, 0.5]))])
    guide_blocked = LocalGuide(route, blocked_grid, bounds, cfg)
    wps_new = guide_blocked.guide_waypoints(p0, goal_pt, velocity=v_fwd, prev_waypoints=prev_wps)
    assert wps_new[1][1] < 0.0  # switched to the new unblocked branch (-y)

    # 3. nearest_free soft-prefers velocity direction when start is occupied
    occ_center = _BoxGrid(boxes=[(np.array([-0.02, -0.02, -0.02]), np.array([0.02, 0.02, 0.02]))])
    guide_nf = LocalGuide(route, occ_center, bounds, cfg)
    snapped = guide_nf.nearest_free(np.array([0.0, 0.0, 0.0]), velocity=np.array([0.10, 0.0, 0.0]))
    assert snapped is not None and snapped[0] > 0.0


def test_opus_audit_m3_m6_m7_hysteresis_and_prev_remaining():
    class _BoxGrid:
        resolution = 0.05

        def __init__(self, boxes=()):
            self.boxes = list(boxes)

        def inflated_occupied(self, pt):
            p = np.asarray(pt, dtype=float)
            return any(np.all(p >= lo) and np.all(p <= hi) for lo, hi in self.boxes)

        def occupied(self, pt):
            return self.inflated_occupied(pt)

        def depth_occupied_cells(self):
            return []

    route = PolylineRoute([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    bounds = (np.array([-1.0, -2.0, -1.0]), np.array([4.0, 2.0, 1.0]))
    cfg = LocalGuideConfig(
        guide_hysteresis_enabled=True,
        guide_hysteresis_improve_ratio=0.18,
        reuse_static_clearance_m=0.10,
        shortcut_clearance_tol_m=0.03,
        guide_reverse_min_speed_mps=0.03,
        guide_reverse_cos_threshold=0.0,
    )
    grid = _BoxGrid()
    guide = LocalGuide(route, grid, bounds, cfg)

    # m7: reject previous candidate whose tail-to-goal segment is blocked
    wall_to_goal = _BoxGrid(boxes=[(np.array([1.4, -0.2, -0.5]), np.array([1.6, 0.2, 0.5]))])
    guide_m7 = LocalGuide(route, wall_to_goal, bounds, cfg)
    prev_short = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert guide_m7._extract_prev_remaining(
        np.array([0.0, 0.0, 0.0]), np.array([2.0, 0.0, 0.0]), prev_short, wall_to_goal
    ) is None

    # M3: adopt new path when static clearance improves significantly even if longer
    p0 = np.array([0.0, 0.0, 0.0])
    goal = np.array([2.0, 0.0, 0.0])
    prev_wps = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    new_wps = np.array([[0.0, 0.0, 0.0], [1.0, 0.8, 0.0], [2.0, 0.0, 0.0]])
    # Static point near y=0 (distance ~0.12m from prev, far from new y=0.8)
    static_pts = np.array([[1.0, -0.12, 0.0]])
    res_m3 = guide._apply_guide_hysteresis(
        p0, goal, new_wps, prev_wps, velocity=np.array([0.1, 0.0, 0.0]),
        depth_tree=None, static_points=static_pts, static_esdf=None, grid=grid,
    )
    assert np.allclose(res_m3, new_wps)

    # m6: adopt new path when drastically shorter (<= 0.5x) even if velocity aligns with prev
    prev_detour = np.array([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [2.0, 2.0, 0.0], [2.0, 0.0, 0.0]])
    new_direct = np.array([[0.0, 0.0, 0.0], [1.0, -0.1, 0.0], [2.0, 0.0, 0.0]])
    v_along_prev = np.array([0.0, 0.15, 0.0])  # dot(v, u_prev)=1, dot(v, u_new)<0
    res_m6 = guide._apply_guide_hysteresis(
        p0, goal, new_direct, prev_detour, velocity=v_along_prev,
        depth_tree=None, static_points=None, static_esdf=None, grid=grid,
    )
    assert np.allclose(res_m6, new_direct)


def test_local_guide_allows_unknown_cells_when_init_unknown_true():
    """Pillar 4a: LocalGuide must not block on unobserved UNKNOWN cells."""
    import sobits_intball2_gnc_cpp as _cpp

    grid = _cpp.OccupancyGrid(0.05, 0.15, 0.25)
    grid.enable_depth_layer([-1.0, -1.0, -1.0], [2.0, 1.0, 1.0], init_unknown=True)
    assert grid.depth_state([0.5, 0.0, 0.0]) == 1

    route = PolylineRoute(np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]]))
    bounds = (np.array([-1.0, -1.0, -1.0]), np.array([2.0, 1.0, 1.0]))
    guide = LocalGuide(route, grid, bounds)
    wps = guide.guide_waypoints(np.array([0.0, 0.0, 0.0]), np.array([1.2, 0.0, 0.0]))
    assert len(wps) >= 2
    assert np.allclose(wps[0], [0.0, 0.0, 0.0])
    assert np.allclose(wps[-1], [1.2, 0.0, 0.0])

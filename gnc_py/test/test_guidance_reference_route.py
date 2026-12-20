"""The pre-departure reference route step inside GuidanceExecutor
(docs/minco_astar_reference_global.md 3.1)."""
import contextlib

import numpy as np
import pytest

from sobits_intball2_gnc.guidance.executor.guidance_executor import (
    REFERENCE_DEPTH_FRAMES,
    REFERENCE_ROUTE_MAX_ATTEMPTS,
    REFERENCE_ROUTE_TIME_BUDGET_S,
    STATUS_ABORTED,
    STATUS_CANCELED,
    STATUS_SUCCESS,
    AlignmentAborted,
    ReferenceRouteError,
)
from sobits_intball2_gnc.guidance.guidance_params import resolve_depth_source_defaults

core = pytest.importorskip("sobits_intball2_gnc_cpp")

from test_guidance_executor import (  # noqa: E402
    FakeCheckpointPublisher,
    FakeLogger,
    FakeSetpointPublisher,
    FakeTf,
    _make_clock,
    _make_executor,
)
from sobits_intball2_gnc.guidance.params import ExecutionRequest

RESOLUTION = 0.05
INFLATION = 0.2
BOUNDS = (np.array([-2.0, -2.0, -2.0]), np.array([6.0, 6.0, 6.0]))
P0 = np.array([0.0, 0.0, 0.0])
P_TARGET = np.array([3.0, 0.0, 0.0])
Q0 = np.array([0.0, 0.0, 0.0, 1.0])
FORWARD = (1.0, 0.0, 0.0)


def _box(center, half, step=RESOLUTION / 2.0):
    center = np.asarray(center, dtype=float)
    half = np.asarray(half, dtype=float)
    axes = [np.arange(c - h, c + h + step, step) for c, h in zip(center, half)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


class FakeObstacleMap:
    """Enough of ObstacleMap for the route step: a grid, depth bounds, and a
    depth stamp that advances once per spin."""

    def __init__(self, points=(), uses_depth=True, frames_per_spin=1):
        self.grid = core.OccupancyGrid(RESOLUTION, INFLATION)
        self.add(points)
        self.depth_bounds = BOUNDS
        self.uses_depth = uses_depth
        self.last_depth_stamp = None
        self._frames_per_spin = frames_per_spin
        self.spins = 0

    def add_listener(self, _fn):
        pass

    def add(self, points):
        points = np.asarray(points, dtype=float)
        if points.size:
            self.grid.add_points(points.ravel().tolist())

    def on_spin(self):
        self.spins += 1
        if self._frames_per_spin:
            self.last_depth_stamp = (self.last_depth_stamp or 0.0) + 1.0


def _executor(obstacle_map, **kwargs):
    clock_seconds_fn, spin_fn = _make_clock(dt_per_spin=0.05)

    def spin(seconds):
        spin_fn(seconds)
        obstacle_map.on_spin()

    return _make_executor(
        FakeTf(P0, Q0), FakeSetpointPublisher(), FakeCheckpointPublisher(),
        clock_seconds_fn, spin, FakeLogger(), target_speed=1.0,
        obstacle_map=obstacle_map, **kwargs)


def _record_alignments(executor, rotated, status=STATUS_SUCCESS):
    """Replace the real turn with one that reports whether it rotated."""
    calls = []

    def fake(point, p0, q0, _forward_axis, _is_cancel_requested):
        calls.append(np.asarray(point, dtype=float))
        return status, p0, q0, rotated

    executor._pre_align_toward = fake
    return calls


def _plan(executor, can_align=True):
    return executor._plan_reference_route(
        P0, Q0, P_TARGET, FORWARD, can_align=can_align,
        is_cancel_requested=lambda: False)


# --- the 3.1 order ------------------------------------------------------------

def test_depth_is_integrated_before_the_route_is_planned():
    obstacle_map = FakeObstacleMap()
    executor = _executor(obstacle_map)
    _record_alignments(executor, rotated=False)
    route, _p0, _q0 = _plan(executor)
    assert obstacle_map.spins >= REFERENCE_DEPTH_FRAMES
    assert len(route) == 2


def test_a_second_turn_to_the_first_leg_integrates_depth_again():
    obstacle_map = FakeObstacleMap(_box([1.5, 0.0, 0.0], [0.3, 0.3, 0.3]))
    executor = _executor(obstacle_map)
    calls = _record_alignments(executor, rotated=True)
    route, _p0, _q0 = _plan(executor)
    assert len(calls) == 1, "only the first leg; the goal turn is execute()'s own"
    np.testing.assert_allclose(calls[0], route[1])
    assert obstacle_map.spins >= (
        REFERENCE_DEPTH_FRAMES + resolve_depth_source_defaults("gt")["post_align_depth_frames"]
    ), "two waits"


def test_no_second_wait_when_the_vehicle_did_not_have_to_turn():
    obstacle_map = FakeObstacleMap(_box([1.5, 0.0, 0.0], [0.3, 0.3, 0.3]))
    executor = _executor(obstacle_map)
    _record_alignments(executor, rotated=False)
    _plan(executor)
    assert obstacle_map.spins < 2 * REFERENCE_DEPTH_FRAMES


def test_the_route_turn_is_skipped_without_pre_align():
    obstacle_map = FakeObstacleMap()
    executor = _executor(obstacle_map)
    calls = _record_alignments(executor, rotated=True)
    _plan(executor, can_align=False)
    assert calls == []


def test_an_aborted_turn_propagates_its_status():
    obstacle_map = FakeObstacleMap(_box([1.5, 0.0, 0.0], [0.3, 0.3, 0.3]))
    executor = _executor(obstacle_map)
    _record_alignments(executor, rotated=True, status=STATUS_ABORTED)
    with pytest.raises(AlignmentAborted) as excinfo:
        _plan(executor)
    assert excinfo.value.status == STATUS_ABORTED


# --- the route itself ---------------------------------------------------------

def test_a_box_on_the_chord_is_detoured():
    executor = _executor(FakeObstacleMap(_box([1.5, 0.0, 0.0], [0.3, 0.3, 0.3])))
    _record_alignments(executor, rotated=False)
    route, _p0, _q0 = _plan(executor)
    assert len(route) > 2
    assert max(abs(float(point[1])) for point in route) > 0.3, "it goes around"


def test_the_route_is_published_through_the_callback():
    executor = _executor(FakeObstacleMap())
    published = []
    executor._reference_route_callback = published.append
    _record_alignments(executor, rotated=False)
    route, _p0, _q0 = _plan(executor)
    assert len(published) == 1 and published[0] is route


def test_a_route_blocked_by_newer_depth_is_replanned_once():
    """A box that only shows up while A* is running must not be driven into."""
    obstacle_map = FakeObstacleMap()
    executor = _executor(obstacle_map)
    _record_alignments(executor, rotated=False)
    real = executor._solve_route
    seen = []

    def solve_then_reveal(p0, p_target, **_kwargs):
        route = real(p0, p_target)
        seen.append(route)
        if len(seen) == 1:  # the box appears after the first solve
            obstacle_map.add(_box([1.5, 0.0, 0.0], [0.3, 0.3, 0.3]))
        return route

    executor._solve_route = solve_then_reveal
    route, _p0, _q0 = _plan(executor)
    assert len(seen) == 2, "replanned exactly once"
    assert len(route) > 2 and route is seen[1]


def test_a_route_still_blocked_after_the_retry_fails():
    obstacle_map = FakeObstacleMap()
    executor = _executor(obstacle_map)
    _record_alignments(executor, rotated=False)
    executor._solve_route = lambda p0, p_target, **_kwargs: [
        np.asarray(p0, dtype=float),
        np.asarray(p_target, dtype=float),
    ]
    obstacle_map.add(_box([1.5, 0.0, 0.0], [0.3, 0.3, 0.3]))
    with pytest.raises(ReferenceRouteError):
        _plan(executor)


def test_an_unreachable_goal_fails():
    """A goal sealed inside a box has no A* route at all."""
    obstacle_map = FakeObstacleMap(_box([3.0, 0.0, 0.0], [0.4, 0.4, 0.4]))
    executor = _executor(obstacle_map)
    _record_alignments(executor, rotated=False)
    with pytest.raises(ReferenceRouteError):
        _plan(executor)


def test_without_an_obstacle_map_the_route_cannot_be_planned():
    clock_seconds_fn, spin_fn = _make_clock()
    executor = _make_executor(
        FakeTf(P0, Q0), FakeSetpointPublisher(), FakeCheckpointPublisher(),
        clock_seconds_fn, spin_fn, FakeLogger(), target_speed=1.0)
    with pytest.raises(ReferenceRouteError):
        _plan(executor)


def test_a_depth_timeout_is_a_warning_not_a_failure():
    """The route is judged on the grid as it stands, so missing frames alone
    must not end the goal."""
    obstacle_map = FakeObstacleMap(frames_per_spin=0)
    executor = _executor(obstacle_map)
    _record_alignments(executor, rotated=False)
    route, _p0, _q0 = _plan(executor)
    assert len(route) == 2
    assert any("depth frames arrived" in w for w in executor._log.warnings)


def test_a_map_without_depth_does_not_wait():
    obstacle_map = FakeObstacleMap(uses_depth=False)
    executor = _executor(obstacle_map)
    _record_alignments(executor, rotated=False)
    _plan(executor)
    assert obstacle_map.spins == 0


# --- TTL hold & invariant loop ------------------------------------------------

class _TtlTrackingObstacleMap(FakeObstacleMap):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ttl_events = []
        self.ttl_held = False

    @contextlib.contextmanager
    def hold_depth_ttl(self):
        self.ttl_events.append("enter")
        self.ttl_held = True
        try:
            yield
        finally:
            self.ttl_held = False
            self.ttl_events.append("exit")


def test_free_route_after_first_turn_skips_second_astar():
    """When the route stays free after the first pre-align turn, no second A* runs."""
    obstacle_map = _TtlTrackingObstacleMap(_box([1.5, 0.0, 0.0], [0.3, 0.3, 0.3]))
    executor = _executor(obstacle_map)
    calls = _record_alignments(executor, rotated=True)
    real_solve = executor._solve_route
    solve_count = 0

    def counting_solve(p0, p_target, **_kwargs):
        nonlocal solve_count
        solve_count += 1
        assert obstacle_map.ttl_held, "TTL must be held during route planning"
        return real_solve(p0, p_target)

    executor._solve_route = counting_solve
    route, _p0, _q0 = _plan(executor)
    assert solve_count == 1
    assert len(calls) == 1
    np.testing.assert_allclose(calls[0], route[1])
    assert obstacle_map.ttl_events == ["enter", "exit"]
    assert not obstacle_map.ttl_held


def test_replan_after_blocked_route_realigns_to_new_first_leg():
    """When newer depth blocks the first route, replanning must re-align to the new leg."""
    obstacle_map = _TtlTrackingObstacleMap()
    executor = _executor(obstacle_map)
    align_targets = []

    def fake_align(point, p0, q0, _forward_axis, _is_cancel_requested):
        align_targets.append(np.asarray(point, dtype=float))
        if len(align_targets) == 1:
            obstacle_map.add(_box([1.5, 0.0, 0.0], [0.3, 0.3, 0.3]))
        return STATUS_SUCCESS, p0, q0, True

    executor._pre_align_toward = fake_align
    real_solve = executor._solve_route
    routes = []

    def tracking_solve(p0, p_target, **_kwargs):
        r = real_solve(p0, p_target)
        routes.append(r)
        return r

    executor._solve_route = tracking_solve
    route, _p0, _q0 = _plan(executor)

    assert len(routes) == 2
    assert len(align_targets) == 2
    np.testing.assert_allclose(align_targets[0], routes[0][1])
    np.testing.assert_allclose(align_targets[1], routes[1][1])
    assert route is routes[1]
    # Pillar 5: hold_ctx is scoped per attempt so stale ghosts are released before retry.
    assert obstacle_map.ttl_events == ["enter", "exit", "enter", "exit"]
    assert not obstacle_map.ttl_held


def test_exceeding_max_attempts_raises_reference_route_error_and_releases_ttl():
    obstacle_map = _TtlTrackingObstacleMap()
    executor = _executor(obstacle_map)
    align_calls = _record_alignments(executor, rotated=False)
    solve_count = 0

    def always_blocked_solve(p0, p_target, **_kwargs):
        nonlocal solve_count
        solve_count += 1
        return [np.asarray(p0, dtype=float), np.asarray(p_target, dtype=float)]

    executor._solve_route = always_blocked_solve
    obstacle_map.add(_box([1.5, 0.0, 0.0], [0.3, 0.3, 0.3]))

    with pytest.raises(ReferenceRouteError):
        _plan(executor)

    assert len(align_calls) == REFERENCE_ROUTE_MAX_ATTEMPTS
    assert solve_count == REFERENCE_ROUTE_MAX_ATTEMPTS
    # Pillar 5: hold_ctx is scoped per attempt across all retries.
    assert obstacle_map.ttl_events == ["enter", "exit"] * REFERENCE_ROUTE_MAX_ATTEMPTS
    assert not obstacle_map.ttl_held


def test_time_budget_exceeded_stops_replanning_and_releases_ttl():
    obstacle_map = _TtlTrackingObstacleMap()
    now = [0.0]

    def clock():
        return now[0]

    def spin(seconds):
        now[0] += float(seconds)
        obstacle_map.on_spin()

    executor = _make_executor(
        FakeTf(P0, Q0), FakeSetpointPublisher(), FakeCheckpointPublisher(),
        clock, spin, FakeLogger(), target_speed=1.0,
        obstacle_map=obstacle_map)
    obstacle_map.add(_box([1.5, 0.0, 0.0], [0.3, 0.3, 0.3]))
    solve_count = 0

    def blocked_solve(p0, p_target, **_kwargs):
        nonlocal solve_count
        solve_count += 1
        return [np.asarray(p0, dtype=float), np.asarray(p_target, dtype=float)]

    def slow_align(point, p0, q0, _forward_axis, _is_cancel_requested):
        now[0] += REFERENCE_ROUTE_TIME_BUDGET_S + 1.0
        return STATUS_SUCCESS, p0, q0, False

    executor._solve_route = blocked_solve
    executor._pre_align_toward = slow_align

    with pytest.raises(ReferenceRouteError):
        _plan(executor)

    assert solve_count == 1
    assert obstacle_map.ttl_events == ["enter", "exit"]
    assert not obstacle_map.ttl_held


def test_ttl_hold_is_released_on_cancel_and_unexpected_exception():
    obstacle_map = _TtlTrackingObstacleMap(_box([1.5, 0.0, 0.0], [0.3, 0.3, 0.3]))
    executor = _executor(obstacle_map)
    _record_alignments(executor, rotated=True, status=STATUS_CANCELED)
    with pytest.raises(AlignmentAborted) as excinfo:
        _plan(executor)
    assert excinfo.value.status == STATUS_CANCELED
    assert obstacle_map.ttl_events == ["enter", "exit"]
    assert not obstacle_map.ttl_held

    obstacle_map2 = _TtlTrackingObstacleMap()
    executor2 = _executor(obstacle_map2)

    def boom(_p0, _p_target, **_kwargs):
        assert obstacle_map2.ttl_held
        raise RuntimeError("solver crash")

    executor2._solve_route = boom
    with pytest.raises(RuntimeError, match="solver crash"):
        _plan(executor2)
    assert obstacle_map2.ttl_events == ["enter", "exit"]
    assert not obstacle_map2.ttl_held


def test_cpp_grid_and_obstacle_map_hold_depth_ttl_end_to_end():
    from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleMap

    grid = core.OccupancyGrid(0.05, 0.10)
    grid.enable_depth_layer(
        [0.0, 0.0, 0.0], [3.0, 1.5, 1.0],
        init_unknown=True, depth_ttl_s=1.0,
    )
    rot = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=float)
    origin = [0.525, 0.425, 0.525]
    origin_away = [0.525, 1.225, 0.525]
    p_obs = [2.025, 0.425, 0.525]
    depth_hit = np.array([[1.5]], dtype=np.float32)
    depth_inf = np.array([[np.inf]], dtype=np.float32)

    for i in range(6):
        grid.integrate_depth(depth_hit, 1.0, 1.0, 0.0, 0.0, rot, origin, stamp_s=1.0 + 0.1 * i)
    assert grid.depth_occupied(p_obs)
    assert not grid.depth_ttl_held

    omap = ObstacleMap.__new__(ObstacleMap)
    omap.grid = grid
    omap._depth_params = {"depth_ttl_s": 1.0}
    omap.last_depth_stamp = 1.5

    with pytest.raises(RuntimeError, match="abort inside hold"):
        with omap.hold_depth_ttl():
            assert grid.depth_ttl_held
            grid.integrate_depth(depth_inf, 1.0, 1.0, 0.0, 0.0, rot, origin_away, stamp_s=10.0)
            omap.last_depth_stamp = 10.0
            assert grid.depth_occupied(p_obs)
            raise RuntimeError("abort inside hold")

    assert not grid.depth_ttl_held
    grid.integrate_depth(depth_inf, 1.0, 1.0, 0.0, 0.0, rot, origin_away, stamp_s=10.8)
    assert grid.depth_occupied(p_obs)
    grid.integrate_depth(depth_inf, 1.0, 1.0, 0.0, 0.0, rot, origin_away, stamp_s=11.2)
    assert not grid.depth_occupied(p_obs)


# --- Phase 2B clearance forwarding in GuidanceExecutor ------------------------

def test_resolve_reference_route_clearance_options_per_mode():
    from sobits_intball2_gnc.guidance.executor.guidance_executor import (
        _resolve_reference_route_clearance_options,
    )

    # replan_space_gcopter defaults to ON when unspecified, but respects explicit False override
    assert _resolve_reference_route_clearance_options("replan_space_gcopter") == (True, True)
    assert _resolve_reference_route_clearance_options(
        "replan_space_gcopter", gcopter_clearance_aware_astar=True, gcopter_clearance_preserving_shortcut=True
    ) == (True, True)
    assert _resolve_reference_route_clearance_options(
        "replan_space_gcopter", gcopter_clearance_aware_astar=False, gcopter_clearance_preserving_shortcut=False
    ) == (False, False)

    # replan_gcopter defaults to OFF for v1.0 parity, respects explicit True
    assert _resolve_reference_route_clearance_options("replan_gcopter") == (False, False)
    assert _resolve_reference_route_clearance_options(
        "replan_gcopter", gcopter_clearance_aware_astar=True, gcopter_clearance_preserving_shortcut=True
    ) == (True, True)

    # Other planners honor their own toggles
    assert _resolve_reference_route_clearance_options(
        "replan_gusto", gusto_clearance_aware_astar=True, gusto_clearance_preserving_shortcut=False
    ) == (True, False)
    assert _resolve_reference_route_clearance_options(
        "replan_scvx", scvx_clearance_aware_astar=False, scvx_clearance_preserving_shortcut=True
    ) == (False, True)
    assert _resolve_reference_route_clearance_options(
        "direct_ipc", ipc_clearance_aware_astar=True, ipc_clearance_preserving_shortcut=True
    ) == (True, True)
    assert _resolve_reference_route_clearance_options("replan_minco") == (False, False)


def test_plan_reference_route_replan_space_gcopter_forwards_clearance_and_esdf(monkeypatch):
    import sobits_intball2_gnc.guidance.executor.guidance_executor as ge_mod

    sentinel_esdf = object()
    obstacle_map = FakeObstacleMap()
    obstacle_map.static_esdf = sentinel_esdf
    executor = _executor(obstacle_map)
    _record_alignments(executor, rotated=False)

    recorded = []

    def fake_plan_route(start, goal, grid, bounds, **kwargs):
        recorded.append(kwargs)
        return [np.asarray(start, dtype=float), np.asarray(goal, dtype=float)]

    from sobits_intball2_gnc.guidance.executor import reference_route_runner as _ref_runner
    monkeypatch.setattr(_ref_runner, "plan_reference_route", fake_plan_route)

    # 1. Direct _plan_reference_route with clearance enabled
    executor._plan_reference_route(
        P0, Q0, P_TARGET, FORWARD, can_align=False, is_cancel_requested=lambda: False,
        clearance_aware_astar=True, clearance_preserving_shortcut=True,
    )
    assert len(recorded) == 1
    assert recorded[0]["clearance_aware_astar"] is True
    assert recorded[0]["clearance_preserving_shortcut"] is True
    assert recorded[0]["static_esdf"] is sentinel_esdf

    # 2. Direct _plan_reference_route with default OFF (no clearance kwargs)
    recorded.clear()
    executor._plan_reference_route(
        P0, Q0, P_TARGET, FORWARD, can_align=False, is_cancel_requested=lambda: False,
    )
    assert len(recorded) == 1
    assert "clearance_aware_astar" not in recorded[0]
    assert "clearance_preserving_shortcut" not in recorded[0]
    assert "static_esdf" not in recorded[0]

    # 3. execute() with trajectory_tracking_mode="replan_space_gcopter" passes clearance flags to _plan_reference_route
    exec_calls = []

    def spy_plan_ref(p0, q0, p_target, forward_axis, can_align, is_cancel_requested,
                     clearance_aware_astar=False, clearance_preserving_shortcut=False,
                     **_kwargs):
        exec_calls.append((clearance_aware_astar, clearance_preserving_shortcut))
        raise ReferenceRouteError("stop after spy")

    executor._plan_reference_route = spy_plan_ref
    executor.execute(
        P_TARGET,
        Q0,
        lambda *_a, **_k: None,
        lambda: False,
        request=ExecutionRequest.from_kwargs(
            global_planner="astar",
            trajectory_tracking_mode="replan_space_gcopter",
            pre_align=False,
        ),
    )
    executor.execute(
        P_TARGET,
        Q0,
        lambda *_a, **_k: None,
        lambda: False,
        request=ExecutionRequest.from_kwargs(
            global_planner="astar",
            trajectory_tracking_mode="replan_gcopter",
            gcopter_clearance_aware_astar=False,
            gcopter_clearance_preserving_shortcut=False,
            pre_align=False,
        ),
    )
    assert exec_calls == [(True, True), (False, False)]


# --- Pillar 5: departure verification convergence -----------------------------

def test_pillar5_far_obstacle_beyond_visible_prefix_allows_departure():
    """Obstacles beyond visible_free_prefix_m do not block pre-departure validation."""
    obstacle_map = FakeObstacleMap()
    executor = _executor(obstacle_map)
    _record_alignments(executor, rotated=False)
    real = executor._solve_route
    solve_count = 0

    def solve_then_add_far_box(p0, p_target, **_kwargs):
        nonlocal solve_count
        solve_count += 1
        route = real(p0, p_target)
        if solve_count == 1:
            obstacle_map.add(_box([2.5, 0.0, 0.0], [0.1, 0.1, 0.1]))
        return route

    executor._solve_route = solve_then_add_far_box
    route, _p0, _q0 = executor._plan_reference_route(
        P0, Q0, P_TARGET, FORWARD, can_align=True, is_cancel_requested=lambda: False,
        visible_free_prefix_m=1.5,
    )
    assert solve_count == 1
    assert len(route) == 2


def test_pillar5_per_attempt_hold_ctx_and_expire_depth_between_retries():
    """hold_depth_ttl is released and expire_depth runs between retry attempts."""
    class _ExpiringObstacleMap(_TtlTrackingObstacleMap):
        def __init__(self):
            super().__init__()
            self.events = []

        @contextlib.contextmanager
        def hold_depth_ttl(self):
            self.events.append("hold_enter")
            with super().hold_depth_ttl() as ctl:
                yield ctl
            self.events.append("hold_exit")

        def expire_depth(self, now_s):
            self.events.append(("expire", float(now_s)))
            return 0

    obstacle_map = _ExpiringObstacleMap()
    executor = _executor(obstacle_map)

    def fake_align(point, p0, q0, _forward_axis, _is_cancel_requested):
        if len([e for e in obstacle_map.events if e == "hold_enter"]) == 1:
            obstacle_map.add(_box([1.0, 0.0, 0.0], [0.1, 0.1, 0.1]))
        return STATUS_SUCCESS, p0, q0, True

    executor._pre_align_toward = fake_align
    route, _p0, _q0 = _plan(executor)
    assert len(route) > 2
    assert obstacle_map.events[0] == "hold_enter"
    assert obstacle_map.events[1] == "hold_exit"
    assert isinstance(obstacle_map.events[2], tuple) and obstacle_map.events[2][0] == "expire"
    assert obstacle_map.events[3] == "hold_enter"
    assert obstacle_map.events[4] == "hold_exit"


def test_pillar5_post_align_wait_for_depth_required_source_and_profiles():
    """Post-align _wait_for_depth waits for N confirmed frames of required source (GT 5@0.8s / Stereo 4@1.6s)."""
    class _MultiSourceMap(FakeObstacleMap):
        def __init__(self, depth_source, aux_only=False):
            super().__init__(uses_depth=True)
            self._depth_source = depth_source
            self._aux_only = aux_only
            self._counts = {"primary": 0, "stereo_aux": 0}

        @property
        def depth_source(self):
            return self._depth_source

        def depth_source_frame_count(self, source_id="primary"):
            return self._counts.get(source_id, 0)

        def on_spin(self):
            self.spins += 1
            self.last_depth_stamp = (self.last_depth_stamp or 0.0) + 0.05
            self._counts["stereo_aux"] += 1
            if not self._aux_only:
                self._counts["primary"] += 1

    # 1. GT post-align: waits until 5 primary frames arrive (5 * 0.05s = 0.25s < 0.8s).
    gt_map = _MultiSourceMap("gt", aux_only=False)
    gt_exec = _executor(gt_map)
    gt_exec._wait_for_depth(post_align=True)
    assert gt_map.depth_source_frame_count("primary") == 5
    assert gt_exec._log.warnings == []

    # 2. Auxiliary-only frames do NOT satisfy required primary source; GT times out at ~0.8s.
    aux_gt_map = _MultiSourceMap("gt", aux_only=True)
    aux_gt_exec = _executor(aux_gt_map)
    aux_gt_exec._wait_for_depth(post_align=True)
    assert aux_gt_map.spins == 16  # 0.8 s / 0.05 s per spin
    assert any("0.80s" in w and "depth frames arrived" in w for w in aux_gt_exec._log.warnings)

    # 3. Stereo profile times out at ~1.6s (32 spins at 0.05s = 1.60s).
    aux_stereo_map = _MultiSourceMap("stereo", aux_only=True)
    aux_stereo_exec = _executor(aux_stereo_map)
    aux_stereo_exec._wait_for_depth(post_align=True)
    assert aux_stereo_map.spins == 32
    assert any("1.60s" in w and "depth frames arrived" in w for w in aux_stereo_exec._log.warnings)


def test_pillar5_post_align_wait_real_rates_and_cancel():
    """M-5 & m-7: real-rate GT (10 Hz) & Stereo (3.75 Hz) post-align wait + immediate cancel."""
    class _RateMap(FakeObstacleMap):
        def __init__(self, depth_source, period_s, max_frames=None):
            super().__init__(uses_depth=True)
            self._depth_source = depth_source
            self._period_s = float(period_s)
            self._max_frames = max_frames
            self._elapsed = 0.0
            self._frames = 0

        @property
        def depth_source(self):
            return self._depth_source

        def depth_source_frame_count(self, source_id="primary"):
            return self._frames if source_id == "primary" else 0

        def on_spin(self):
            self.spins += 1
            self._elapsed += 0.05
            new_frames = int(self._elapsed / self._period_s + 1e-9)
            if self._max_frames is not None:
                new_frames = min(new_frames, self._max_frames)
            self._frames = new_frames

    # 10 Hz GT: 5 frames arrive in 0.50 s (< 0.80 s) -> pass without warning.
    gt_ok = _RateMap("gt", 0.10, max_frames=5)
    gt_ok_exec = _executor(gt_ok)
    gt_ok_exec._wait_for_depth(post_align=True)
    assert gt_ok.depth_source_frame_count("primary") == 5
    assert gt_ok_exec._log.warnings == []

    # 10 Hz GT: only 4 frames arrive -> timeout warning at 0.80 s.
    gt_to = _RateMap("gt", 0.10, max_frames=4)
    gt_to_exec = _executor(gt_to)
    gt_to_exec._wait_for_depth(post_align=True)
    assert gt_to.depth_source_frame_count("primary") == 4
    assert any("only 4 of 5" in w for w in gt_to_exec._log.warnings)

    # 3.75 Hz Stereo (0.267 s/frame): 4 frames arrive in 1.07 s (< 1.60 s) -> pass.
    st_ok = _RateMap("stereo", 1.0 / 3.75, max_frames=4)
    st_ok_exec = _executor(st_ok)
    st_ok_exec._wait_for_depth(post_align=True)
    assert st_ok.depth_source_frame_count("primary") == 4
    assert st_ok_exec._log.warnings == []

    # 3.75 Hz Stereo: only 3 frames arrive -> timeout warning at 1.60 s.
    st_to = _RateMap("stereo", 1.0 / 3.75, max_frames=3)
    st_to_exec = _executor(st_to)
    st_to_exec._wait_for_depth(post_align=True)
    assert st_to.depth_source_frame_count("primary") == 3
    assert any("only 3 of 4" in w for w in st_to_exec._log.warnings)

    # m-7: cancel during _wait_for_depth raises AlignmentAborted(STATUS_CANCELED) immediately.
    cancel_map = _RateMap("gt", 0.10, max_frames=0)
    cancel_exec = _executor(cancel_map)
    cancel_flag = [False]

    def _cancel_after_two():
        return cancel_flag[0]

    orig_spin = cancel_map.on_spin

    def _spin_and_cancel():
        orig_spin()
        if cancel_map.spins >= 2:
            cancel_flag[0] = True

    cancel_map.on_spin = _spin_and_cancel
    with pytest.raises(AlignmentAborted) as exc_info:
        cancel_exec._wait_for_depth(post_align=True, is_cancel_requested=_cancel_after_two)
    assert exc_info.value.status == STATUS_CANCELED
    assert cancel_map.spins == 2


def test_pillar5_real_obstacle_map_retry_expires_ghost_cells_m1():
    """M-1: Real ObstacleMap + real C++ OccupancyGrid expires pre-hold ghost cells on retry."""
    from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleMap

    def _make_real_depth_map():
        depth_params = dict(
            p_hit=0.85,
            p_miss=0.35,
            p_min=0.12,
            p_max=0.90,
            p_occ=0.80,
            min_range=0.25,
            max_range=3.0,
            skip_pixel=1,
            init_unknown=True,
            depth_ttl_s=1.0,
        )
        m = ObstacleMap(resolution=0.05, inflation=0.10)
        m._depth_params = dict(depth_params)
        m.depth_bounds = (np.array([0.0, 0.0, 0.0]), np.array([3.0, 1.5, 1.0]))
        m.grid.enable_depth_layer(
            list(m.depth_bounds[0]),
            list(m.depth_bounds[1]),
            **depth_params,
        )
        return m

    obs_map = _make_real_depth_map()
    grid = obs_map.grid

    rot = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=float)
    origin = [0.20, 0.75, 0.50]

    def _depth_img(dist_m):
        img = np.full((16, 16), dist_m, dtype=np.float32)
        return img

    def _inject(m, dist_m, r, orig, stamp):
        m.integrate_depth(_depth_img(dist_m), 40.0, 40.0, 8.0, 8.0, r, orig, stamp=stamp - 0.05)
        m.integrate_depth(_depth_img(dist_m), 40.0, 40.0, 8.0, 8.0, r, orig, stamp=stamp)

    # Pre-hold ghost obstacle at x=1.20 (t=1.0 s).
    _inject(obs_map, 1.0, rot, origin, 1.0)
    ghost_pt = [1.20, 0.75, 0.50]
    assert grid.depth_occupied(ghost_pt)

    # Normal hold_depth_ttl preserves pre-hold cells across exit, but does NOT extend during-hold cells.
    rot_y = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=float)
    with obs_map.hold_depth_ttl(now_s=1.5):
        _inject(obs_map, 0.5, rot_y, [0.20, 0.75, 0.50], 1.8)
        during_pt = [0.20, 1.25, 0.50]
        assert grid.depth_occupied(during_pt)
    # Exit at last_depth_stamp=1.8 -> pre-hold ghost_pt was extended (+0.3s to 1.3s), during_pt stayed at 1.8.
    obs_map.expire_depth(2.2)
    assert grid.depth_occupied(ghost_pt)
    # At t=2.9 (> 1.8 + 1.0), during_pt expires.
    obs_map.expire_depth(2.9)
    assert not grid.depth_occupied(during_pt)

    # Now test retry suppression via GuidanceExecutor._plan_reference_route:
    now = [2.5]  # TTL (1.0 s) has elapsed since t=1.0 s
    rot_away = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=float)
    obs_map3 = _make_real_depth_map()
    _inject(obs_map3, 1.0, rot, origin, 1.0)
    assert obs_map3.grid.depth_occupied(ghost_pt)

    executor3 = _make_executor(
        FakeTf([0.3, 0.75, 0.5], Q0),
        FakeSetpointPublisher(),
        FakeCheckpointPublisher(),
        lambda: now[0],
        lambda dt=0.05: now.__setitem__(0, now[0] + float(dt)),
        FakeLogger(),
        target_speed=1.0,
        obstacle_map=obs_map3,
    )
    _record_alignments(executor3, rotated=False)
    calls3 = []
    real_solve3 = executor3._solve_route

    def _solve3(p0, p_target, **kwargs):
        calls3.append(len(calls3))
        if len(calls3) == 1:
            # Advance stamp to 2.5 while held; ghost_pt stays occupied during hold,
            # then suppress_refresh + expire_depth(2.5) must free it before attempt 2!
            obs_map3.integrate_depth(_depth_img(2.0), 40.0, 40.0, 8.0, 8.0, rot_away, [0.20, 0.75, 0.50], stamp=2.5)
            assert obs_map3.grid.depth_occupied(ghost_pt)
            return [np.asarray(p0, dtype=float), np.asarray(p_target, dtype=float)]
        assert not obs_map3.grid.depth_occupied(ghost_pt), "ghost cell must be expired before retry"
        return real_solve3(p0, p_target, **kwargs)

    executor3._solve_route = _solve3
    route, _p0, _q0 = executor3._plan_reference_route(
        np.array([0.3, 0.75, 0.5]),
        Q0,
        np.array([2.5, 0.75, 0.5]),
        FORWARD,
        can_align=True,
        is_cancel_requested=lambda: False,
        visible_free_prefix_m=1.5,
    )
    assert len(calls3) == 2
    assert len(route) >= 2


def test_pillar5_static_minco_forces_full_route_check_vs_replan_m3():
    """M-3: static_minco passes visible_free_prefix_m=0.0, replan_* passes configured prefix."""
    obstacle_map = FakeObstacleMap()
    executor = _executor(obstacle_map)
    recorded = []

    def _spy(p0, q0, p_target, forward_axis, **kwargs):
        recorded.append(kwargs.get("visible_free_prefix_m"))
        raise ReferenceRouteError("stop")

    executor._plan_reference_route = _spy
    for mode in ("static_minco", "replan_minco", "replan_space_gcopter"):
        executor.execute(
            P_TARGET,
            Q0,
            lambda *_a, **_k: None,
            lambda: False,
            request=ExecutionRequest.from_kwargs(
                global_planner="astar",
                trajectory_tracking_mode=mode,
                reference_route_visible_free_prefix_m=1.5,
            ),
        )
    assert recorded == [0.0, 1.5, 1.5]


def test_pillar5_start_escape_pre_align_targets_route_2_m1(monkeypatch):
    """m-1: when route[0] is inflated-occupied (start escape), pre-align targets route[2]."""
    import sobits_intball2_gnc.guidance.executor.guidance_executor as ge_mod

    obstacle_map = FakeObstacleMap(_box([0.0, 0.0, 0.0], [0.15, 0.15, 0.15]))
    assert obstacle_map.grid.inflated_occupied([0.0, 0.0, 0.0])
    executor = _executor(obstacle_map)
    align_targets = _record_alignments(executor, rotated=False)

    route_with_escape = [
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.20, 0.0]),
        np.array([2.5, 0.0, 0.0]),
    ]
    executor._solve_route = lambda _p0, _pt, **_kw: route_with_escape
    # Make route_prefix_is_free return True so we only test pre-align target.
    from sobits_intball2_gnc.guidance.executor import reference_route_runner as _ref_runner
    monkeypatch.setattr(_ref_runner, "route_prefix_is_free", lambda *_a, **_kw: True)
    route, _p0, _q0 = executor._plan_reference_route(
        np.array([0.0, 0.0, 0.0]),
        Q0,
        np.array([2.5, 0.0, 0.0]),
        FORWARD,
        can_align=True,
        is_cancel_requested=lambda: False,
        visible_free_prefix_m=1.5,
        allow_start_escape=True,
    )
    assert len(align_targets) == 1
    np.testing.assert_allclose(align_targets[0], route[2])

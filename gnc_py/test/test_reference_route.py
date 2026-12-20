"""The shared pre-departure route and its position-only min-jerk reference."""
import numpy as np
import pytest

from sobits_intball2_gnc.guidance.search.reference_route import (
    AStarPlanningError,
    StartOccupiedError,
    densify,
    plan_reference_route,
    route_is_free,
    route_prefix_is_free,
)
from sobits_intball2_gnc.guidance.planners.minco.reference_polynomial import MinJerkReference

core = pytest.importorskip("sobits_intball2_gnc_cpp")

RESOLUTION = 0.05
INFLATION = 0.2
BOUNDS = (np.array([-2.0, -2.0, -2.0]), np.array([6.0, 6.0, 6.0]))
SPEED = 0.15
Q0 = np.array([0.0, 0.0, 0.0, 1.0])


def _grid(points=()):
    grid = core.OccupancyGrid(RESOLUTION, INFLATION)
    points = np.asarray(points, dtype=float)
    if points.size:
        grid.add_points(points.ravel().tolist())
    return grid.snapshot()


def _box(center, half, step=RESOLUTION / 2.0):
    center = np.asarray(center, dtype=float)
    half = np.asarray(half, dtype=float)
    axes = [np.arange(c - h, c + h + step, step) for c, h in zip(center, half)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


# --- plan_reference_route / route_is_free / densify ---------------------------

def test_empty_space_gives_the_straight_two_point_route():
    route = plan_reference_route([0.0, 0.0, 0.0], [3.0, 0.0, 0.0], _grid(), BOUNDS)
    assert len(route) == 2
    np.testing.assert_allclose(route[0], [0.0, 0.0, 0.0], atol=RESOLUTION)
    np.testing.assert_allclose(route[-1], [3.0, 0.0, 0.0], atol=RESOLUTION)


def test_a_box_on_the_chord_is_detoured_and_the_route_stays_free():
    grid = _grid(_box([1.5, 0.0, 0.0], [0.3, 0.3, 0.3]))
    route = plan_reference_route([0.0, 0.0, 0.0], [3.0, 0.0, 0.0], grid, BOUNDS)
    assert len(route) > 2, "the straight chord would cross the box"
    assert route_is_free(route, grid, BOUNDS)
    assert not route_is_free([route[0], route[-1]], grid, BOUNDS)


def test_a_route_planned_before_the_box_appeared_is_reported_blocked():
    route = plan_reference_route([0.0, 0.0, 0.0], [3.0, 0.0, 0.0], _grid(), BOUNDS)
    assert not route_is_free(route, _grid(_box([1.5, 0.0, 0.0], [0.3, 0.3, 0.3])), BOUNDS)


@pytest.mark.slow
def test_a_wall_across_the_search_box_leaves_no_path():
    wall = _box([1.5, 0.0, 0.0], [0.1, 7.0, 7.0], step=RESOLUTION / 2.0)
    with pytest.raises(AStarPlanningError):
        plan_reference_route([0.0, 0.0, 0.0], [3.0, 0.0, 0.0], _grid(wall), BOUNDS)


def test_the_route_is_deterministic():
    grid = _grid(_box([1.5, 0.0, 0.0], [0.3, 0.3, 0.3]))
    a = plan_reference_route([0.0, 0.0, 0.0], [3.0, 0.0, 0.0], grid, BOUNDS)
    b = plan_reference_route([0.0, 0.0, 0.0], [3.0, 0.0, 0.0], grid, BOUNDS)
    np.testing.assert_allclose(a, b)


@pytest.mark.parametrize("start, goal", [
    ([1.5, 0.0, 0.0], [3.0, 0.0, 0.0]),  # start inside the box
    ([0.0, 0.0, 0.0], [1.5, 0.0, 0.0]),  # goal inside the box
])
def test_an_occupied_end_raises(start, goal):
    grid = _grid(_box([1.5, 0.0, 0.0], [0.3, 0.3, 0.3]))
    with pytest.raises(AStarPlanningError):
        plan_reference_route(start, goal, grid, BOUNDS)


def test_a_goal_outside_the_search_bounds_raises():
    with pytest.raises(AStarPlanningError):
        plan_reference_route([0.0, 0.0, 0.0], [99.0, 0.0, 0.0], _grid(), BOUNDS)


def test_densify_keeps_the_vertices_and_bounds_the_spacing():
    route = [np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.6, 0.0])]
    points = np.asarray(densify(route, 0.25))
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    assert steps.max() <= 0.25 + 1e-9
    for vertex in route:
        assert np.min(np.linalg.norm(points - vertex, axis=1)) < 1e-9


def test_densify_leaves_a_short_segment_whole():
    assert len(densify([np.zeros(3), np.array([0.1, 0.0, 0.0])], 0.25)) == 2


def test_densify_rejects_a_non_positive_spacing():
    with pytest.raises(ValueError):
        densify([np.zeros(3), np.ones(3)], 0.0)


# --- MinJerkReference ---------------------------------------------------------

def _square_route():
    return densify([np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]),
                    np.array([1.0, 1.0, 0.0])], 0.25)


def test_the_reference_passes_through_every_point():
    points = _square_route()
    ref = MinJerkReference(points, SPEED, Q0)
    starts = np.concatenate([[0.0], np.cumsum(ref._times)])
    for t, expected in zip(starts, points):
        np.testing.assert_allclose(ref.sample(t)[0], expected, atol=1e-7)


def test_the_reference_starts_and_ends_at_rest():
    ref = MinJerkReference(_square_route(), SPEED, Q0)
    for t in (0.0, ref.global_total_duration):
        _p, v, a, _q = ref.sample(t)
        np.testing.assert_allclose(v, np.zeros(3), atol=1e-7)
        np.testing.assert_allclose(a, np.zeros(3), atol=1e-7)


def test_velocity_and_acceleration_are_continuous_across_a_point():
    ref = MinJerkReference(_square_route(), SPEED, Q0)
    t = float(np.cumsum(ref._times)[2])
    for before, after in zip(ref.sample(t - 1e-6)[1:3], ref.sample(t + 1e-6)[1:3]):
        np.testing.assert_allclose(before, after, atol=1e-4)


def test_the_sampled_speed_is_capped():
    ref = MinJerkReference(_square_route(), SPEED, Q0)
    ts = np.linspace(0.0, ref.global_total_duration, 400)
    assert max(np.linalg.norm(ref.sample(t)[1]) for t in ts) <= SPEED + 1e-9


def test_segment_times_are_distance_over_speed_with_doubled_ends():
    points = [np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]),
              np.array([2.0, 0.0, 0.0]), np.array([3.0, 0.0, 0.0])]
    ref = MinJerkReference(points, SPEED, Q0)
    np.testing.assert_allclose(ref._times, np.array([2.0, 1.0, 2.0]) / SPEED)
    assert ref.num_waypoints == 4


def test_a_single_segment_is_doubled_only_once():
    """move_goal_out_of_obstacle rebuilds the global from two points; doubling
    the first and the last separately would stretch it fourfold."""
    ref = MinJerkReference([np.zeros(3), np.array([1.0, 0.0, 0.0])], SPEED, Q0)
    np.testing.assert_allclose(ref.global_total_duration, 2.0 / SPEED)


def test_sampling_outside_the_duration_is_clamped():
    ref = MinJerkReference(_square_route(), SPEED, Q0)
    np.testing.assert_allclose(ref.sample(-1.0)[0], ref.sample(0.0)[0])
    end = ref.global_total_duration
    np.testing.assert_allclose(ref.sample(end + 10.0)[0], ref.sample(end)[0])


def test_the_attitude_is_the_given_one():
    ref = MinJerkReference(_square_route(), SPEED, Q0)
    np.testing.assert_allclose(ref.sample(1.0)[3], Q0)


def test_repeated_points_do_not_make_the_solve_singular():
    ref = MinJerkReference([np.zeros(3), np.zeros(3), np.array([1.0, 0.0, 0.0])], SPEED, Q0)
    assert ref.num_waypoints == 2


@pytest.mark.parametrize("points", [
    [np.zeros(3)],
    [np.zeros(3), np.zeros(3)],
])
def test_too_few_distinct_points_raises(points):
    with pytest.raises(ValueError):
        MinJerkReference(points, SPEED, Q0)


def test_a_non_positive_speed_raises():
    with pytest.raises(ValueError):
        MinJerkReference(_square_route(), 0.0, Q0)


# --- Phase 2B clearance-aware A* & clearance-preserving shortcut --------------

def _sample_polyline(route, step=0.025):
    pts = [np.asarray(route[0], dtype=float)]
    for a, b in zip(route[:-1], route[1:]):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        pts.extend(a + (b - a) * k / n for k in range(1, n + 1))
    return np.asarray(pts, dtype=float)


def _corridor_with_static_wall_and_dynamic_human():
    """Corridor with a static wall on y=-0.95 and a dynamic human cluster near y=+0.05..+0.40."""
    from sobits_intball2_gnc.guidance.search.static_esdf_map import StaticEsdfMap

    bounds = (np.array([-0.5, -1.2, -0.5]), np.array([3.5, 1.2, 0.5]))
    grid = core.OccupancyGrid(RESOLUTION, INFLATION)
    wall = _box([1.5, -0.95, 0.0], [1.6, 0.05, 0.45], step=RESOLUTION)
    grid.add_points(wall.ravel().tolist())
    grid.enable_depth_layer(
        bounds[0].tolist(), bounds[1].tolist(), init_unknown=False
    )

    # Populate a dynamic human obstacle in the depth layer at x=1.5, y in [0.05, 0.40], z in [-0.25, 0.25].
    rot = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=float)
    depth_hit = np.array([[1.0]], dtype=np.float32)
    for y in np.arange(0.05, 0.41, RESOLUTION):
        for z in np.arange(-0.25, 0.26, RESOLUTION):
            origin = [0.5, float(y), float(z)]
            for _ in range(8):
                grid.integrate_depth(depth_hit, 100.0, 100.0, 0.0, 0.0, rot, origin, stamp_s=1.0)

    snap = grid.snapshot()
    esdf = StaticEsdfMap.from_points(wall, resolution=RESOLUTION, padding_voxels=4)
    return snap, bounds, esdf


def test_default_off_matches_explicit_false_bit_for_bit():
    grid, bounds, _esdf = _corridor_with_static_wall_and_dynamic_human()
    start, goal = [0.0, 0.0, 0.0], [3.0, 0.0, 0.0]
    default_route = plan_reference_route(start, goal, grid, bounds)
    explicit_off = plan_reference_route(
        start,
        goal,
        grid,
        bounds,
        clearance_aware_astar=False,
        clearance_preserving_shortcut=False,
    )
    assert len(default_route) == len(explicit_off)
    for a, b in zip(default_route, explicit_off):
        np.testing.assert_array_equal(a, b)


def test_clearance_aware_reference_route_steers_away_from_dynamic_human():
    from scipy.spatial import cKDTree

    grid, bounds, esdf = _corridor_with_static_wall_and_dynamic_human()
    start, goal = [0.0, 0.0, 0.0], [3.0, 0.0, 0.0]

    depth_cells = np.asarray(grid.depth_occupied_cells(), dtype=float).reshape(-1, 3)
    assert len(depth_cells) > 0, "dynamic human depth cells must be populated"
    depth_tree = cKDTree(depth_cells)

    route_off = plan_reference_route(start, goal, grid, bounds)
    route_on = plan_reference_route(
        start,
        goal,
        grid,
        bounds,
        clearance_aware_astar=True,
        clearance_preserving_shortcut=True,
        static_esdf=esdf,
    )

    assert route_is_free(route_on, grid, bounds)

    pts_off = _sample_polyline(route_off)
    pts_on = _sample_polyline(route_on)
    min_dyn_off = float(np.min(depth_tree.query(pts_off)[0])) - 0.5 * RESOLUTION
    min_dyn_on = float(np.min(depth_tree.query(pts_on)[0])) - 0.5 * RESOLUTION

    # Clearance-aware A* + clearance-preserving shortcut must steer toward the static wall (-y)
    # and preserve strictly larger dynamic (human) surface clearance after shortcutting.
    assert min_dyn_on > min_dyn_off + 0.08, (
        f"expected clearance-aware route to keep wider human margin "
        f"(on={min_dyn_on:.3f}m vs off={min_dyn_off:.3f}m)"
    )
    assert min_dyn_on >= 0.35, f"human surface clearance collapsed after shortcut: {min_dyn_on:.3f}m"
    assert float(np.min(pts_on[:, 1])) < float(np.min(pts_off[:, 1])) - 0.05


def test_clearance_aware_reference_route_graceful_fallback_without_esdf_or_mock_methods(monkeypatch):
    import sobits_intball2_gnc_cpp as cpp

    calls = {}

    class MinimalMockAStar:
        Result = cpp.GlobalAStar.Result

        def __init__(self, grid, lower, upper, connectivity, max_exp, narrow):
            calls["connectivity"] = connectivity

        def search(self, start, goal):
            return self.Result.Success, [list(start), [1.5, -0.4, 0.0], list(goal)]

    monkeypatch.setattr(cpp, "GlobalAStar", MinimalMockAStar)

    class MinimalMockGrid:
        resolution = 0.05

        def inflated_occupied(self, _pt):
            return False

    route = plan_reference_route(
        [0.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        MinimalMockGrid(),
        BOUNDS,
        clearance_aware_astar=True,
        clearance_preserving_shortcut=True,
        static_esdf=None,
    )
    assert calls["connectivity"] == 26
    assert len(route) >= 2
    np.testing.assert_allclose(route[0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(route[-1], [3.0, 0.0, 0.0])


def test_astar_and_route_is_free_allow_unknown_cells():
    """Pillar 4a: A* and route_is_free treat UNKNOWN cells (init_unknown=True) as traversable."""
    grid = core.OccupancyGrid(RESOLUTION, INFLATION)
    grid.enable_depth_layer(BOUNDS[0].tolist(), BOUNDS[1].tolist(), init_unknown=True)
    assert grid.depth_state([1.5, 0.0, 0.0]) == 1

    route = plan_reference_route([0.0, 0.0, 0.0], [3.0, 0.0, 0.0], grid, BOUNDS)
    assert len(route) >= 2
    np.testing.assert_allclose(route[0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(route[-1], [3.0, 0.0, 0.0])
    assert route_is_free(route, grid, BOUNDS) is True


# --- Pillar 5: route_prefix_is_free & uninflated start escape -----------------

def test_route_prefix_is_free_accepts_far_obstacle_and_rejects_near_obstacle():
    route = [np.array([0.0, 0.0, 0.0]), np.array([3.0, 0.0, 0.0])]
    # Obstacle at x=2.5 (inflated x >= 2.25): beyond 1.5 m prefix -> accepted.
    far_grid = _grid(_box([2.5, 0.0, 0.0], [0.05, 0.05, 0.05]))
    assert not route_is_free(route, far_grid, BOUNDS)
    assert not route_prefix_is_free(route, far_grid, BOUNDS, max_distance_m=0.0)
    assert route_prefix_is_free(route, far_grid, BOUNDS, max_distance_m=1.5)

    # Exact prefix boundary interpolation: obstacle at x=1.8 (inflated >= 1.6).
    edge_grid = _grid(_box([1.8, 0.0, 0.0], [0.02, 0.05, 0.05]))
    assert route_prefix_is_free(route, edge_grid, BOUNDS, max_distance_m=1.5)
    assert not route_prefix_is_free(route, edge_grid, BOUNDS, max_distance_m=1.65)

    # Near obstacle at x=1.0 (inside 1.5 m prefix) -> rejected.
    near_grid = _grid(_box([1.0, 0.0, 0.0], [0.05, 0.05, 0.05]))
    assert not route_prefix_is_free(route, near_grid, BOUNDS, max_distance_m=1.5)


def test_route_prefix_is_free_uninflated_start_escape():
    # Obstacle at y=0.15 inflates over [0, 0, 0] (inflation=0.2), but [0, 0, 0] is uninflated-free.
    grid = _grid([[0.0, 0.15, 0.0]])
    assert grid.inflated_occupied([0.0, 0.0, 0.0])
    assert not grid.static_raw_occupied([0.0, 0.0, 0.0])

    escape_route = [
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, -0.15, 0.0]),
        np.array([2.0, -0.15, 0.0]),
    ]
    assert not route_prefix_is_free(
        escape_route, grid, BOUNDS, max_distance_m=1.5, allow_uninflated_start_escape=False
    )
    assert route_prefix_is_free(
        escape_route, grid, BOUNDS, max_distance_m=1.5,
        allow_uninflated_start_escape=True, start_escape_max_m=0.25,
    )
    # Staying inflated-occupied past start_escape_max_m fails.
    assert not route_prefix_is_free(
        escape_route, grid, BOUNDS, max_distance_m=1.5,
        allow_uninflated_start_escape=True, start_escape_max_m=0.05,
    )

    # Raw-occupied start is never allowed to escape.
    raw_grid = _grid([[0.0, 0.0, 0.0]])
    assert not route_prefix_is_free(
        escape_route, raw_grid, BOUNDS, max_distance_m=1.5,
        allow_uninflated_start_escape=True, start_escape_max_m=0.25,
    )


def test_plan_reference_route_start_micro_shift_uninflated_escape():
    # [0, 0, 0] is inflated-occupied by point at y=0.15, yet uninflated-free.
    grid = _grid([[0.0, 0.15, 0.0]])
    with pytest.raises(StartOccupiedError):
        plan_reference_route(
            [0.0, 0.0, 0.0], [3.0, 0.0, 0.0], grid, BOUNDS, allow_start_escape=False
        )

    route = plan_reference_route(
        [0.0, 0.0, 0.0], [3.0, 0.0, 0.0], grid, BOUNDS,
        allow_start_escape=True, start_escape_max_m=0.25,
    )
    assert len(route) >= 3
    np.testing.assert_allclose(route[0], [0.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(route[-1], [3.0, 0.0, 0.0], atol=1e-9)
    assert not grid.inflated_occupied(route[1].tolist())
    assert float(np.linalg.norm(route[1] - route[0])) <= 0.25 + 1e-9
    assert route_prefix_is_free(
        route, grid, BOUNDS, max_distance_m=1.5,
        allow_uninflated_start_escape=True, start_escape_max_m=0.25,
    )

    # Raw-occupied start still raises StartOccupiedError even when allow_start_escape=True.
    raw_grid = _grid([[0.0, 0.0, 0.0]])
    with pytest.raises(StartOccupiedError):
        plan_reference_route(
            [0.0, 0.0, 0.0], [3.0, 0.0, 0.0], raw_grid, BOUNDS,
            allow_start_escape=True, start_escape_max_m=0.25,
        )


def test_uninflated_start_escape_enforces_esdf_and_depth_clearance_and_shell_order():
    """M-2, m-5, m-6: ESDF >= 0.10m, depth >= 0.10m, shell-by-shell ESDF tiebreak, one-time warning."""
    import logging
    from sobits_intball2_gnc.guidance.search import reference_route as rr

    bounds = ([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])

    class _EsdfStub:
        def __init__(self, fn):
            self._fn = fn

        def query_trilinear(self, pt):
            return float(self._fn(np.asarray(pt, dtype=float)))

    class _GridStub:
        resolution = 0.05

        def __init__(self, depth_fn=None, has_static_raw=True):
            self._depth_fn = depth_fn or (lambda _p: False)
            if has_static_raw:
                self.static_raw_occupied = lambda _p: False

        def inflated_occupied(self, pt):
            # Only origin is inflated-occupied; neighbors at >=0.05m are free.
            return float(np.linalg.norm(np.asarray(pt, dtype=float))) < 0.02

        def static_occupied(self, _pt):
            return False

        def depth_occupied(self, pt):
            return bool(self._depth_fn(np.asarray(pt, dtype=float)))

    # 1. ESDF < 0.10 m at start rejects start escape.
    low_esdf = _EsdfStub(lambda _p: 0.08)
    assert rr._point_is_uninflated_free([0.0, 0.0, 0.0], _GridStub(), bounds, static_esdf=low_esdf) is False

    # 2. Depth point < 0.10 m rejects start escape; >= 0.10 m passes.
    ok_esdf = _EsdfStub(lambda _p: 0.25)
    assert rr._point_is_uninflated_free(
        [0.0, 0.0, 0.0], _GridStub(), bounds, static_esdf=ok_esdf, depth_points=[[0.08, 0.0, 0.0]]
    ) is False
    assert rr._point_is_uninflated_free(
        [0.0, 0.0, 0.0], _GridStub(), bounds, static_esdf=ok_esdf, depth_points=[[0.12, 0.0, 0.0]]
    ) is True

    # 3. Without depth_points, depth_occupied neighborhood within 0.10m rejects escape.
    near_depth_grid = _GridStub(depth_fn=lambda p: float(np.linalg.norm(p - np.array([0.05, 0.0, 0.0]))) < 0.03)
    assert rr._point_is_uninflated_free(
        [0.0, 0.0, 0.0], near_depth_grid, bounds, static_esdf=ok_esdf, depth_points=None
    ) is False

    # 4. m-6: Within shell 1 at equal distance (0.05 m), higher ESDF clearance wins.
    prefer_y_esdf = _EsdfStub(lambda p: 0.50 if p[1] > 0.02 else 0.15)
    escaped = rr._find_uninflated_start_escape(
        [0.0, 0.0, 0.0], _GridStub(), bounds, max_distance_m=0.15, static_esdf=prefer_y_esdf
    )
    assert escaped is not None
    np.testing.assert_allclose(escaped, [0.0, 0.05, 0.0], atol=1e-9)

    # 5. m-5: Missing static_raw_occupied with static_esdf=None emits warning ONCE.
    rr._warned_missing_static_raw_occupied = False
    no_raw_grid = _GridStub(has_static_raw=False)
    records = []

    class _CapHandler(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = _CapHandler()
    rr.logger.addHandler(handler)
    try:
        rr._point_is_uninflated_free([0.0, 0.0, 0.0], no_raw_grid, bounds, static_esdf=None)
        rr._point_is_uninflated_free([0.0, 0.0, 0.0], no_raw_grid, bounds, static_esdf=None)
    finally:
        rr.logger.removeHandler(handler)
    assert len(records) == 1
    assert "static_raw_occupied" in records[0]


def test_route_prefix_is_free_does_not_reject_unknown_cells():
    """M-3: route_prefix_is_free only rejects known-occupied cells, not UNKNOWN cells."""
    import sobits_intball2_gnc_cpp as core

    grid = core.OccupancyGrid(0.05, 0.10)
    bounds = ([0.0, 0.0, 0.0], [3.0, 1.0, 1.0])
    grid.enable_depth_layer(bounds[0], bounds[1], init_unknown=True, depth_ttl_s=4.5)
    route = [np.array([0.2, 0.5, 0.5]), np.array([2.5, 0.5, 0.5])]
    assert route_prefix_is_free(route, grid, bounds, max_distance_m=1.5) is True

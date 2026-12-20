"""PR-7a unit tests: ObstacleMap.reset_depth_layer, monotonic epoch/obs_seq, re-obs hook, and ROS Trigger service."""
import os
import threading
from types import SimpleNamespace

import numpy as np
import pytest

sobits_intball2_gnc_cpp = pytest.importorskip("sobits_intball2_gnc_cpp")

from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleMap
from sobits_intball2_gnc.guidance.search.obstacle_types import (
    DepthLayerResetResult,
    ReobservationWaitConfig,
)

MAP = os.path.join(os.path.dirname(__file__), "..", "maps", "jem_octomap.bt")
DEPTH_PARAMS = dict(
    p_hit=0.65,
    p_miss=0.35,
    p_min=0.12,
    p_max=0.90,
    p_occ=0.80,
    min_range=0.25,
    max_range=3.0,
    skip_pixel=1,
)
R_OPT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
ORIGIN = np.array([10.95, -8.0, 4.9])
W = H = 41
F, C = 20.0, 20.0
BOX = ([10.95, -6.87, 4.95], [0.2, 0.1, 0.2])


@pytest.fixture(scope="module")
def renderer():
    r = sobits_intball2_gnc_cpp.DepthRenderer()
    r.set_static(sobits_intball2_gnc_cpp.load_octomap_points(MAP)[1], 0.05)
    return r


def _frame(renderer, boxes):
    depth = renderer.render(
        list(ORIGIN),
        R_OPT.ravel().tolist(),
        F,
        F,
        C,
        C,
        W,
        H,
        boxes=[(c, h, [1, 0, 0, 0, 1, 0, 0, 0, 1]) for c, h in boxes],
        max_range=3.0,
    )
    return np.where(np.isnan(depth), np.inf, depth).astype(np.float32)


def _empty_frame():
    return np.full((H, W), np.inf, np.float32)


def test_reobservation_wait_config_validation():
    cfg = ReobservationWaitConfig()
    assert cfg.enabled is False
    assert cfg.min_obs_delta == 1
    assert cfg.require_valid_depth is False

    with pytest.raises(ValueError, match="min_obs_delta"):
        ReobservationWaitConfig(min_obs_delta=0)


def test_reset_depth_layer_clears_ghosts_preserves_static_and_bumps_monotonic_counters(renderer):
    m = ObstacleMap(0.1, 0.2, MAP, DEPTH_PARAMS)
    static_count_before = m.static_point_count
    static_pts_before = m.static_points.copy()
    bounds_before = (m.depth_bounds[0].copy(), m.depth_bounds[1].copy())
    grid_before = m.grid

    assert m.clear_epoch == 0
    assert m.depth_obs_seq == 0
    assert m.reobservation_wait_enabled is False

    front = [BOX[0][0], BOX[0][1] - BOX[1][1] + 0.01, BOX[0][2]]
    frame = _frame(renderer, [BOX])
    for k in range(8):
        m.integrate_depth(frame, F, F, C, C, R_OPT, ORIGIN, stamp=float(k))
    assert grid_before.depth_occupied(front)
    assert m.depth_obs_seq == 8
    assert m.depth_source_frame_count("primary") == 8

    # Record an invalidated auxiliary source marker before reset.
    m.register_depth_source("aux_cam", role="auxiliary", timeout=1.0)
    assert m.depth_fresh(10.0, 1.0) is True

    result = m.reset_depth_layer(reason="manual_test")
    assert isinstance(result, DepthLayerResetResult)
    assert result.clear_epoch == 1
    assert result.obs_seq == 8
    assert result.cleared_cells > 0
    assert result.cleared_sources >= 1
    assert result.reason == "manual_test"
    assert result.uses_depth is True
    assert result.to_dict()["clear_epoch"] == 1
    assert m.last_reset_reason == "manual_test"

    # Depth ghosts and metadata are cleared.
    assert not grid_before.depth_occupied(front)
    assert len(m.depth_occupied_cells()) == 0
    assert m.last_depth_stamp is None
    assert m.last_valid_depth_stamp is None
    assert m.depth_source_frame_count("primary") == 0

    # depth_obs_seq stays strictly monotonic across reset.
    assert m.depth_obs_seq == 8
    assert m.clear_epoch == 1

    # Static map and A* search bounds are untouched and grid was not rebuilt.
    assert m.grid is grid_before
    assert m.static_point_count == static_count_before
    assert np.array_equal(m.static_points, static_pts_before)
    assert np.array_equal(m.depth_bounds[0], bounds_before[0])
    assert np.array_equal(m.depth_bounds[1], bounds_before[1])

    # Subsequent integration keeps incrementing depth_obs_seq monotonically.
    m.integrate_depth(_empty_frame(), F, F, C, C, R_OPT, ORIGIN, stamp=20.0)
    assert m.depth_obs_seq == 9

    # clear_depth_layer() delegates to reset_depth_layer and bumps epoch again.
    m.clear_depth_layer()
    assert m.clear_epoch == 2
    assert m.depth_obs_seq == 9
    assert m.last_reset_reason == "clear_depth_layer"


def test_reobservation_wait_default_off_and_enabled_behavior(renderer):
    m = ObstacleMap(0.1, 0.2, MAP, DEPTH_PARAMS)
    assert m.reobservation_wait_enabled is False
    assert m.is_waiting_for_reobservation() is False

    # Default OFF: even after reset, is_waiting_for_reobservation stays False.
    res = m.reset_depth_layer(reason="default_off")
    assert m.is_waiting_for_reobservation() is False
    assert not m.has_fresh_observations_since(res.clear_epoch, min_obs_delta=1)

    # Enable re-observation wait requiring 2 frames.
    m.configure_reobservation_wait(enabled=True, min_obs_delta=2, require_valid_depth=False)
    assert m.reobservation_wait_enabled is True
    res2 = m.reset_depth_layer(reason="wait_2")
    assert m.is_waiting_for_reobservation() is True
    assert not m.has_fresh_observations_since(res2.clear_epoch, min_obs_delta=2)
    # Old epoch never matches after a newer reset.
    assert not m.has_fresh_observations_since(res.clear_epoch, min_obs_delta=1)

    m.integrate_depth(_empty_frame(), F, F, C, C, R_OPT, ORIGIN, stamp=10.0)
    assert m.is_waiting_for_reobservation() is True
    assert m.has_fresh_observations_since(res2.clear_epoch, min_obs_delta=1)
    assert not m.has_fresh_observations_since(res2.clear_epoch, min_obs_delta=2)

    m.integrate_depth(_empty_frame(), F, F, C, C, R_OPT, ORIGIN, stamp=10.5)
    assert m.is_waiting_for_reobservation() is False
    assert m.has_fresh_observations_since(res2.clear_epoch, min_obs_delta=2)
    # Optional freshness gating check.
    assert m.has_fresh_observations_since(
        res2.clear_epoch, min_obs_delta=2, now_stamp=11.0, timeout=1.0
    )
    assert not m.has_fresh_observations_since(
        res2.clear_epoch, min_obs_delta=2, now_stamp=20.0, timeout=1.0
    )

    # Turning off clears waiting immediately.
    m.reset_depth_layer(reason="wait_then_disable")
    assert m.is_waiting_for_reobservation() is True
    m.configure_reobservation_wait(enabled=False)
    assert m.is_waiting_for_reobservation() is False

    # require_valid_depth=True ignores invalid frames without points/updated cells.
    m.configure_reobservation_wait(enabled=True, min_obs_delta=1, require_valid_depth=True)
    m.reset_depth_layer(reason="valid_only")
    assert m.is_waiting_for_reobservation() is True
    invalid_frame = np.full((H, W), np.nan, np.float32)
    m.integrate_depth(invalid_frame, F, F, C, C, R_OPT, ORIGIN, stamp=30.0)
    assert m.is_waiting_for_reobservation() is True
    m.integrate_depth(_frame(renderer, [BOX]), F, F, C, C, R_OPT, ORIGIN, stamp=30.5)
    assert m.is_waiting_for_reobservation() is False


def test_concurrent_clear_does_not_bump_depth_obs_seq(renderer):
    m = ObstacleMap(0.1, 0.2, MAP, DEPTH_PARAMS)
    frame = _frame(renderer, [BOX])
    real_grid = m.grid
    orig_integrate = real_grid.integrate_depth

    class _RacingGrid:
        def __getattr__(self, name):
            return getattr(real_grid, name)

        def integrate_depth(self, *args, **kwargs):
            stats = orig_integrate(*args, **kwargs)
            m.reset_depth_layer(reason="race")
            return stats

    m.grid = _RacingGrid()
    try:
        stats = m.integrate_depth(frame, F, F, C, C, R_OPT, ORIGIN, stamp=5.0)
    finally:
        m.grid = real_grid

    assert stats == (0, 0, 0)
    assert m.clear_epoch == 1
    assert m.depth_obs_seq == 0
    assert m.last_depth_stamp is None


def test_thread_safety_monotonic_epoch_and_obs_seq():
    m = ObstacleMap(0.1, 0.2, MAP, DEPTH_PARAMS)
    empty = _empty_frame()
    errors = []
    stop_event = threading.Event()

    def writer_depth():
        stamp = 1.0
        try:
            for _ in range(40):
                m.integrate_depth(empty, F, F, C, C, R_OPT, ORIGIN, stamp=stamp)
                stamp += 0.1
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def writer_reset():
        try:
            for i in range(15):
                m.reset_depth_layer(reason=f"stress_{i}")
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def reader():
        last_epoch = 0
        last_seq = 0
        try:
            while not stop_event.is_set():
                ep = m.clear_epoch
                seq = m.depth_obs_seq
                assert ep >= last_epoch
                assert seq >= last_seq
                last_epoch = ep
                last_seq = seq
                _ = m.has_fresh_observations_since(ep, min_obs_delta=1)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    t_r = threading.Thread(target=reader)
    t_d = threading.Thread(target=writer_depth)
    t_c = threading.Thread(target=writer_reset)
    t_r.start()
    t_d.start()
    t_c.start()
    t_d.join(timeout=10.0)
    t_c.join(timeout=10.0)
    stop_event.set()
    t_r.join(timeout=10.0)

    assert not errors
    assert m.clear_epoch == 15
    assert 0 <= m.depth_obs_seq <= 40


def test_guidance_node_reset_depth_layer_service_callback():
    from sobits_intball2_gnc.guidance.guidance import (
        RESET_DEPTH_LAYER_SERVICE,
        GuidanceNode,
    )

    assert RESET_DEPTH_LAYER_SERVICE == "/gnc/reset_depth_layer"

    class _DummyLogger:
        def __init__(self):
            self.infos = []
            self.errors = []

        def info(self, msg):
            self.infos.append(msg)

        def error(self, msg):
            self.errors.append(msg)

    def _make_node(obs_map):
        node = object.__new__(GuidanceNode)
        node._obstacle_map = obs_map
        logger = _DummyLogger()
        node.get_logger = lambda: logger
        return node, logger

    # 1. Missing obstacle map
    node, _ = _make_node(None)
    resp = SimpleNamespace(success=True, message="")
    node._on_reset_depth_layer(None, resp)
    assert resp.success is False
    assert "unavailable" in resp.message

    # 2. Boxes mode (uses_depth=False)
    boxes_map = ObstacleMap(0.1, 0.2, MAP)
    node, _ = _make_node(boxes_map)
    resp = SimpleNamespace(success=True, message="")
    node._on_reset_depth_layer(None, resp)
    assert resp.success is False
    assert "not enabled" in resp.message

    # 3. Depth mode success
    depth_map = ObstacleMap(0.1, 0.2, MAP, DEPTH_PARAMS)
    depth_map.integrate_depth(_empty_frame(), F, F, C, C, R_OPT, ORIGIN, stamp=1.0)
    node, logger = _make_node(depth_map)
    resp = SimpleNamespace(success=False, message="")
    node._on_reset_depth_layer(None, resp)
    assert resp.success is True
    assert "clear_epoch=1" in resp.message
    assert "obs_seq=1" in resp.message
    assert "reason=ros_service" in resp.message
    assert len(logger.infos) == 1

    # 4. Exception handling
    class _FailingMap:
        uses_depth = True

        def reset_depth_layer(self, reason=""):
            raise RuntimeError("boom")

    node, logger = _make_node(_FailingMap())
    resp = SimpleNamespace(success=True, message="")
    node._on_reset_depth_layer(None, resp)
    assert resp.success is False
    assert "boom" in resp.message
    assert len(logger.errors) == 1

"""Unit tests for Commit B multi-depth GNC support."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from sobits_intball2_gnc.guidance.guidance_params import (
    GUIDANCE_PARAM_DEFAULTS,
    STATIC_PARAMS,
    DepthSourceConfig,
    parse_extra_depth_sources,
)


def _look_x_rotation() -> np.ndarray:
    return np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=float,
    )


def test_parse_extra_depth_sources_defaults_and_valid_json():
    assert GUIDANCE_PARAM_DEFAULTS["guidance.depth.extra_sources"] == ""
    assert "guidance.depth.extra_sources" in STATIC_PARAMS

    yaml_path = Path(__file__).resolve().parent.parent / "config" / "gnc_params.yaml"
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert data["/**"]["ros__parameters"]["guidance"]["depth"]["extra_sources"] == ""

    assert parse_extra_depth_sources("") == []
    assert parse_extra_depth_sources("   ") == []
    assert parse_extra_depth_sources("[]") == []

    raw = json.dumps(
        [
            {"topic": "/virtual_camera/stereo/depth"},
            {
                "name": "rear",
                "topic": "/virtual_camera/rear/depth",
                "camera_info_topic": "/custom/rear/camera_info",
                "allow_free_clear": True,
                "min_range": 0.3,
                "max_range": 2.5,
                "skip_pixel": 2,
            },
        ]
    )
    parsed = parse_extra_depth_sources(raw)
    assert parsed == [
        DepthSourceConfig(
            name="extra_0",
            topic="/virtual_camera/stereo/depth",
            camera_info_topic=None,
            profile="gt",
            role="auxiliary",
            allow_free_clear=True,
            min_range=None,
            max_range=None,
            skip_pixel=None,
            timeout=1.0,
            pose_wait_s=0.5,
            max_pending=2,
        ),
        DepthSourceConfig(
            name="rear",
            topic="/virtual_camera/rear/depth",
            camera_info_topic="/custom/rear/camera_info",
            profile="gt",
            role="auxiliary",
            allow_free_clear=True,
            min_range=0.3,
            max_range=2.5,
            skip_pixel=2,
            timeout=1.0,
            pose_wait_s=0.5,
            max_pending=2,
        ),
    ]


@pytest.mark.parametrize(
    "bad_raw",
    [
        "{not json",
        "{}",
        json.dumps(["not_a_dict"]),
        json.dumps([{}]),
        json.dumps([{"topic": ""}]),
        json.dumps([{"topic": 123}]),
        json.dumps([{"topic": "/a/depth", "name": "primary"}]),
        json.dumps([{"topic": "/a/depth", "name": ""}]),
        json.dumps([{"topic": "/a/depth", "name": "dup"}, {"topic": "/b/depth", "name": "dup"}]),
        json.dumps([{"topic": "/a/depth", "camera_info_topic": ""}]),
        json.dumps([{"topic": "/a/depth", "allow_free_clear": 1}]),
        json.dumps([{"topic": "/a/depth", "allow_free_clear": "false"}]),
        json.dumps([{"topic": "/a/depth", "min_range": -0.1}]),
        json.dumps([{"topic": "/a/depth", "min_range": True}]),
        json.dumps([{"topic": "/a/depth", "max_range": 0.0}]),
        json.dumps([{"topic": "/a/depth", "min_range": 2.0, "max_range": 2.0}]),
        json.dumps([{"topic": "/a/depth", "min_range": 2.5, "max_range": 2.0}]),
        json.dumps([{"topic": "/a/depth", "skip_pixel": 0}]),
        json.dumps([{"topic": "/a/depth", "skip_pixel": True}]),
        json.dumps([{"topic": "/a/depth", "skip_pixel": 1.5}]),
    ],
)
def test_parse_extra_depth_sources_rejects_invalid_inputs(bad_raw):
    with pytest.raises(ValueError):
        parse_extra_depth_sources(bad_raw)


@pytest.mark.parametrize(
    "bad_raw,expected_key",
    [
        (json.dumps([{"topic": "/a/depth", "allow_free_clearing": True}]), "allow_free_clearing"),
        (json.dumps([{"topic": "/a/depth", "max_range_m": 2.5}]), "max_range_m"),
        (json.dumps([{"topic": "/a/depth", "min_range_m": 0.3, "extra_foo": 1}]), "extra_foo"),
    ],
)
def test_parse_extra_depth_sources_rejects_unrecognized_keys(bad_raw, expected_key):
    with pytest.raises(ValueError, match=expected_key):
        parse_extra_depth_sources(bad_raw)


def test_parse_extra_depth_sources_validates_effective_range_against_primary_defaults():
    # Valid single-bound overrides against primary defaults (0.25, 3.0) succeed.
    parsed = parse_extra_depth_sources(
        json.dumps([
            {"name": "min_only", "topic": "/a/depth", "min_range": 0.5},
            {"name": "max_only", "topic": "/b/depth", "max_range": 2.0},
        ]),
        default_min_range=0.25,
        default_max_range=3.0,
    )
    assert len(parsed) == 2

    # Overriding only min_range >= default_max_range must fail fast.
    for bad_min in (3.0, 3.5):
        with pytest.raises(ValueError, match="effective min_range"):
            parse_extra_depth_sources(
                json.dumps([{"topic": "/a/depth", "min_range": bad_min}]),
                default_min_range=0.25,
                default_max_range=3.0,
            )

    # Overriding only max_range <= default_min_range must fail fast.
    for bad_max in (0.25, 0.1):
        with pytest.raises(ValueError, match="effective min_range"):
            parse_extra_depth_sources(
                json.dumps([{"topic": "/a/depth", "max_range": bad_max}]),
                default_min_range=0.25,
                default_max_range=3.0,
            )


def test_obstacle_map_or_freshness_monotonic_stamp_and_partial_degradation():
    from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleMap

    class _MockGrid:
        def __init__(self):
            self.calls = []

        def integrate_depth(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            return (1, 1, 0)

    omap = ObstacleMap(0.1, 0.2, map_file=None, depth_params=None)
    mock_grid = _MockGrid()
    omap.grid = mock_grid

    depth = np.ones((2, 2), dtype=np.float32)
    rot = np.eye(3)
    origin = np.zeros(3)

    # Primary default call must NOT pass extra kwargs (preserves legacy mock compatibility).
    omap.integrate_depth(depth, 1.0, 1.0, 0.0, 0.0, rot, origin, stamp=10.0)
    assert mock_grid.calls[-1][1] == {"stamp_s": 10.0}
    assert omap.last_depth_stamp == pytest.approx(10.0)

    # Out-of-order older stamp from extra source must NOT rewind last_depth_stamp.
    omap.integrate_depth(
        depth,
        1.0,
        1.0,
        0.0,
        0.0,
        rot,
        origin,
        stamp=8.5,
        source_id="stereo",
        allow_free_clear=False,
        min_range=0.3,
        max_range=2.5,
        skip_pixel=2,
    )
    assert mock_grid.calls[-1][1] == {
        "stamp_s": 8.5,
        "source_id": "stereo",
        "allow_free_clear": False,
        "min_range": 0.3,
        "max_range": 2.5,
        "skip_pixel": 2,
    }
    assert omap.last_depth_stamp == pytest.approx(10.0)

    # OR freshness at now=10.5 with timeout=1.0: primary fresh (age 0.5), stereo stale (age 2.0).
    assert omap.depth_fresh(10.5, 1.0) is True
    status = omap.depth_source_status(10.5, 1.0, expected_sources=("primary", "stereo", "rear"))
    assert status["primary"]["fresh"] is True
    assert status["primary"]["age"] == pytest.approx(0.5)
    assert status["primary"]["frames"] == 1
    assert status["stereo"]["fresh"] is False
    assert status["stereo"]["age"] == pytest.approx(2.0)
    assert status["stereo"]["frames"] == 1
    assert status["rear"]["fresh"] is False
    assert status["rear"]["stamp"] is None
    assert status["rear"]["age"] is None
    assert status["rear"]["frames"] == 0

    # Extra source advances to 11.2 -> OR freshness stays True at 11.8 even though primary is stale.
    omap.integrate_depth(
        depth, 1.0, 1.0, 0.0, 0.0, rot, origin, stamp=11.2, source_id="stereo", allow_free_clear=False
    )
    assert omap.last_depth_stamp == pytest.approx(11.2)
    assert omap.depth_fresh(11.8, 1.0) is True
    status2 = omap.depth_source_status(11.8, 1.0, expected_sources=("primary", "stereo"))
    assert status2["primary"]["fresh"] is False
    assert status2["stereo"]["fresh"] is True
    assert status2["stereo"]["frames"] == 2

    # All stale at 13.0 -> depth_fresh is False.
    assert omap.depth_fresh(13.0, 1.0) is False


def test_real_cpp_occupancy_grid_allow_free_clear_false_preserves_occupied_cells():
    import sobits_intball2_gnc_cpp as gnc_cpp

    grid = gnc_cpp.OccupancyGrid(0.05, 0.0)
    grid.enable_depth_layer([0.0, 0.0, 0.0], [4.0, 1.0, 1.0])

    rot = _look_x_rotation()
    origin = [0.525, 0.525, 0.525]
    p_near = [1.525, 0.525, 0.525]
    p_far = [2.525, 0.525, 0.525]

    z_near = np.array([[1.0]], dtype=np.float32)
    for i in range(8):
        grid.integrate_depth(z_near, 1.0, 1.0, 0.0, 0.0, rot, origin, stamp_s=1.0 + 0.05 * i)
    assert grid.depth_occupied(p_near) is True
    log_before = grid.depth_log_odds(p_near)

    # Extra camera sees behind p_near with allow_free_clear=False: p_near preserved, p_far occupied.
    z_far = np.array([[2.0]], dtype=np.float32)
    for i in range(8):
        grid.integrate_depth(
            z_far,
            1.0,
            1.0,
            0.0,
            0.0,
            rot,
            origin,
            stamp_s=2.0 + 0.05 * i,
            allow_free_clear=False,
        )
    assert grid.depth_occupied(p_near) is True
    assert grid.depth_log_odds(p_near) == pytest.approx(log_before)
    assert grid.depth_occupied(p_far) is True

    # +inf with allow_free_clear=False also leaves both cells untouched.
    z_inf = np.array([[np.inf]], dtype=np.float32)
    pts, updated, flipped = grid.integrate_depth(
        z_inf, 1.0, 1.0, 0.0, 0.0, rot, origin, stamp_s=3.0, allow_free_clear=False
    )
    assert pts == 1
    assert updated == 0
    assert flipped == 0
    assert grid.depth_occupied(p_near) is True
    assert grid.depth_occupied(p_far) is True


def test_depth_image_subscriber_custom_camera_info_and_log_tag_parity():
    pytest.importorskip("rclpy")
    from sobits_intball2_gnc.guidance.ros.depth_image_subscriber import DepthImageSubscriber

    class _FakeLogger:
        def __init__(self):
            self.infos = []
            self.warns = []

        def info(self, msg, **_kwargs):
            self.infos.append(msg)

        def warn(self, msg, **_kwargs):
            self.warns.append(msg)

    class _FakeNode:
        def __init__(self):
            self.logger = _FakeLogger()
            self.subs = []
            self.timers = []

        def get_logger(self):
            return self.logger

        def create_subscription(self, msg_type, topic, cb, qos, callback_group=None):
            self.subs.append(topic)
            return SimpleNamespace(topic=topic)

        def create_timer(self, period, cb, callback_group=None):
            self.timers.append(period)
            return SimpleNamespace(period=period)

    tf = SimpleNamespace(reference_frame="iss_body", target_frame="body")

    # Default (source_name=None): exact "[DepthImageSubscriber]" prefix and sibling camera_info.
    node_default = _FakeNode()
    sub_default = DepthImageSubscriber(
        node_default, tf, lambda *args: None, depth_topic="/virtual_camera/main/depth"
    )
    assert "/virtual_camera/main/camera_info" in node_default.subs
    sub_default._log_stats()
    assert node_default.logger.infos[0].startswith("[DepthImageSubscriber] ")

    # Custom camera_info_topic + source_name: prefixed "[DepthImageSubscriber:stereo]".
    node_extra = _FakeNode()
    sub_extra = DepthImageSubscriber(
        node_extra,
        tf,
        lambda *args: None,
        depth_topic="/virtual_camera/stereo/depth",
        camera_info_topic="/override/stereo/info",
        source_name="stereo",
    )
    assert "/override/stereo/info" in node_extra.subs
    assert "/virtual_camera/stereo/camera_info" not in node_extra.subs
    sub_extra._log_stats()
    assert node_extra.logger.infos[0].startswith("[DepthImageSubscriber:stereo] ")


def test_guidance_extra_sources_default_off_and_callback_groups_and_partial_degradation():
    from gnc_py.test.test_depth_image_subscriber import (
        test_guidance_callback_groups_are_separated,
    )
    from sobits_intball2_gnc.guidance.guidance import GuidanceNode
    from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleMap

    # AST callback-group separation check still passes with exact self._depth_sub assignment.
    test_guidance_callback_groups_are_separated()

    # Verify default extra_sources="" produces zero extra subscribers.
    assert parse_extra_depth_sources(GUIDANCE_PARAM_DEFAULTS["guidance.depth.extra_sources"]) == []

    # Verify GuidanceNode._depth_fresh() and _log_depth_timing() single-source parity vs multi-source degradation.
    class _FakeLogger:
        def __init__(self):
            self.infos = []
            self.warns = []

        def info(self, msg, **_kwargs):
            self.infos.append(msg)

        def warn(self, msg, **_kwargs):
            self.warns.append(msg)

    class _MockGrid:
        def integrate_depth(self, *args, **kwargs):
            return (1, 1, 0)

    omap = ObstacleMap(0.1, 0.2, map_file=None, depth_params=None)
    omap.grid = _MockGrid()
    omap.integrate_depth(np.ones((1, 1), np.float32), 1.0, 1.0, 0.0, 0.0, np.eye(3), np.zeros(3), 10.0)

    # Single-source mode: no extra subs -> exact legacy timing log without "| sources:"
    node_single = object.__new__(GuidanceNode)
    logger_single = _FakeLogger()
    node_single.get_logger = lambda: logger_single
    node_single._tf = SimpleNamespace(get_pose=lambda: (np.zeros(3), np.array([0, 0, 0, 1.0]), 10.2))
    node_single._obstacle_map = omap
    node_single._depth_timeout = 1.0
    node_single._depth_timing_max = (0.001, 0.002)
    node_single._depth_timing_lock = threading.Lock()
    node_single._extra_depth_subs = []
    node_single._depth_source_names = ("primary",)

    assert node_single._depth_fresh() is True
    assert logger_single.warns == []
    node_single._log_depth_timing()
    assert len(logger_single.infos) == 1
    assert "| sources:" not in logger_single.infos[0]

    # Multi-source mode with stereo never received (stale) while primary is fresh:
    # _depth_fresh() stays True (OR semantics) and emits a degradation warning.
    node_multi = object.__new__(GuidanceNode)
    logger_multi = _FakeLogger()
    node_multi.get_logger = lambda: logger_multi
    node_multi._tf = SimpleNamespace(get_pose=lambda: (np.zeros(3), np.array([0, 0, 0, 1.0]), 10.2))
    node_multi._obstacle_map = omap
    node_multi._depth_timeout = 1.0
    node_multi._depth_timing_max = (0.001, 0.002)
    node_multi._depth_timing_lock = threading.Lock()
    node_multi._extra_depth_subs = [object()]
    node_multi._depth_source_names = ("primary", "stereo")

    assert node_multi._depth_fresh() is True
    assert len(logger_multi.warns) == 1
    assert "stereo" in logger_multi.warns[0]
    node_multi._log_depth_timing()
    assert "| sources:" in logger_multi.infos[0]
    assert "primary=fresh" in logger_multi.infos[0]
    assert "stereo=stale" in logger_multi.infos[0]

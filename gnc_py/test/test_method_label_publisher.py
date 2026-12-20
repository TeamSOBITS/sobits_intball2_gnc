"""Tests for the RViz overlay label text."""
import threading
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np

from sobits_intball2_gnc.guidance.guidance_params import GUIDANCE_PARAM_DEFAULTS
from sobits_intball2_gnc.guidance.ros import method_label_publisher as mlp_mod
from sobits_intball2_gnc.guidance.ros.method_label_publisher import (
    LEFT_COLUMN_CHARS,
    NBSP,
    VALUE_COLOR,
    MethodLabelPublisher,
    format_rows,
)


def test_format_rows_colors_values_and_aligns_columns():
    rows = (
        (("control", "HOLD"), ("direct_ipc", "(custom)")),
        (("attitude", "face_travel"), ("cap", "0.15 m/s")),
    )
    text = format_rows(rows)
    lines = text.split("<br>")
    assert len(lines) == 2
    assert '<span style="color: %s">HOLD</span>' % VALUE_COLOR in lines[0]
    # The right column starts after the same number of visible characters on each row.
    left_visible = [
        len("control HOLD") + lines[0].split("</span>", 1)[1].count(NBSP),
        len("attitude face_travel") + lines[1].split("</span>", 1)[1].count(NBSP),
    ]
    assert left_visible == [LEFT_COLUMN_CHARS, LEFT_COLUMN_CHARS]


def test_format_rows_keeps_one_space_when_the_left_cell_is_too_long():
    rows = ((("attitude", "x" * 40), ("cap", "0.15 m/s")),)
    assert NBSP in format_rows(rows)


class _FakeLabelNode:
    """Minimal stand-in for Guidance to test _publish_method_label & _on_set_parameters."""

    def __init__(self, profile: str, overrides=(), obstacle_map=None, extra_params=None, **param_overrides):
        values = dict(GUIDANCE_PARAM_DEFAULTS)
        values["guidance.motion_profile"] = profile
        values.update({"guidance." + k: v for k, v in param_overrides.items()})
        if extra_params:
            values.update(extra_params)
        self._values = values
        self._obstacle_map = obstacle_map
        self._param_lock = threading.Lock()
        self._motion_profile_overrides = frozenset(overrides)
        self._method_label_monitor = SimpleNamespace(track=lambda: nullcontext())
        self._vel_estimator = SimpleNamespace(
            get=lambda: SimpleNamespace(vel=np.array([0.123, 0.0, 0.0]))
        )
        self._executor_logic = SimpleNamespace(last_replan_lag_s=0.042)
        self._control_mode_text = "TRAJECTORY"
        self._control_mode_rx = 9.5
        self._now_ns = int(10.0 * 1e9)
        self.published = []
        self._method_label_pub = SimpleNamespace(publish=self.published.append)

    def has_parameter(self, name: str) -> bool:
        return name in self._values

    def get_parameter(self, name: str):
        return SimpleNamespace(value=self._values[name])

    def get_clock(self):
        return SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=self._now_ns))


def test_publish_method_label_fast_profile_uses_effective_values():
    from sobits_intball2_gnc.guidance.guidance import GuidanceNode

    node = _FakeLabelNode(
        "fast",
        trajectory_tracking_mode="replan_scvx",
        attitude_reference_mode="face_travel",
        target_speed=0.40,
    )
    GuidanceNode._publish_method_label(node)
    assert len(node.published) == 1
    assert node.published[0] == (
        (("control", "TRAJECTORY"), ("static_minco", "(fast)")),
        (("attitude", "fixed"), ("replan lag", "0.042 s")),
        (("est speed", "12.3 cm/s"), ("speed cap", "40.0 cm/s")),
        (("depth", "gt 2.5m"), ("facing", "main")),
    )


def test_publish_method_label_avoidance_profile_uses_effective_minco_cap():
    from sobits_intball2_gnc.guidance.guidance import GuidanceNode

    node = _FakeLabelNode(
        "avoidance",
        trajectory_tracking_mode="direct_ipc",
        attitude_reference_mode="fixed",
        minco_local_max_vel=0.30,
    )
    GuidanceNode._publish_method_label(node)
    assert node.published[0] == (
        (("control", "TRAJECTORY"), ("replan_minco", "(avoidance)")),
        (("attitude", "face_travel"), ("replan lag", "0.042 s")),
        (("est speed", "12.3 cm/s"), ("speed cap", "15.0 cm/s")),
        (("depth", "gt 2.5m"), ("facing", "main")),
    )


def test_publish_method_label_respects_individual_override_after_fast_profile():
    from sobits_intball2_gnc.guidance.guidance import GuidanceNode

    node = _FakeLabelNode(
        "fast",
        trajectory_tracking_mode="replan_scvx",
        attitude_reference_mode="face_travel",
        target_speed=0.35,
    )
    res = GuidanceNode._on_set_parameters(
        node, [SimpleNamespace(name="guidance.attitude_reference_mode", value="face_travel")]
    )
    assert res.successful is True
    assert isinstance(node._motion_profile_overrides, frozenset)
    assert node._motion_profile_overrides == frozenset({"attitude_reference_mode"})

    GuidanceNode._publish_method_label(node)
    assert node.published[0] == (
        (("control", "TRAJECTORY"), ("static_minco", "(fast)")),
        (("attitude", "face_travel"), ("replan lag", "0.042 s")),
        (("est speed", "12.3 cm/s"), ("speed cap", "35.0 cm/s")),
        (("depth", "gt 2.5m"), ("facing", "main")),
    )

    # Re-setting guidance.motion_profile resets overrides to frozenset() and restores defaults.
    res_reset = GuidanceNode._on_set_parameters(
        node, [SimpleNamespace(name="guidance.motion_profile", value="fast")]
    )
    assert res_reset.successful is True
    assert node._motion_profile_overrides == frozenset()
    GuidanceNode._publish_method_label(node)
    assert node.published[1] == (
        (("control", "TRAJECTORY"), ("static_minco", "(fast)")),
        (("attitude", "fixed"), ("replan lag", "0.042 s")),
        (("est speed", "12.3 cm/s"), ("speed cap", "35.0 cm/s")),
        (("depth", "gt 2.5m"), ("facing", "main")),
    )


def test_publish_method_label_avoidance_minco_local_max_vel_override_and_reset():
    from sobits_intball2_gnc.guidance.guidance import GuidanceNode

    node = _FakeLabelNode("avoidance", minco_local_max_vel=0.25)
    res = GuidanceNode._on_set_parameters(
        node, [SimpleNamespace(name="guidance.minco_local_max_vel", value=0.25)]
    )
    assert res.successful is True
    assert node._motion_profile_overrides == frozenset({"minco_local_max_vel"})

    GuidanceNode._publish_method_label(node)
    assert node.published[0] == (
        (("control", "TRAJECTORY"), ("replan_minco", "(avoidance)")),
        (("attitude", "face_travel"), ("replan lag", "0.042 s")),
        (("est speed", "12.3 cm/s"), ("speed cap", "25.0 cm/s")),
        (("depth", "gt 2.5m"), ("facing", "main")),
    )

    res_reset = GuidanceNode._on_set_parameters(
        node, [SimpleNamespace(name="guidance.motion_profile", value="avoidance")]
    )
    assert res_reset.successful is True
    assert node._motion_profile_overrides == frozenset()
    GuidanceNode._publish_method_label(node)
    assert node.published[1] == (
        (("control", "TRAJECTORY"), ("replan_minco", "(avoidance)")),
        (("attitude", "face_travel"), ("replan lag", "0.042 s")),
        (("est speed", "12.3 cm/s"), ("speed cap", "15.0 cm/s")),
        (("depth", "gt 2.5m"), ("facing", "main")),
    )


def test_publish_method_label_custom_profile_uses_raw_parameters():
    from sobits_intball2_gnc.guidance.guidance import GuidanceNode

    node = _FakeLabelNode(
        "custom",
        trajectory_tracking_mode="direct_ipc",
        attitude_reference_mode="face_travel",
        ipc_local_max_vel=0.18,
    )
    GuidanceNode._publish_method_label(node)
    assert node.published[0] == (
        (("control", "TRAJECTORY"), ("direct_ipc", "(custom)")),
        (("attitude", "face_travel"), ("replan lag", "0.042 s")),
        (("est speed", "12.3 cm/s"), ("speed cap", "18.0 cm/s")),
        (("depth", "gt 2.5m"), ("facing", "main")),
    )


def test_publish_method_label_invalid_profile_falls_back_without_raising():
    from sobits_intball2_gnc.guidance.guidance import GuidanceNode

    node = _FakeLabelNode(
        "nonexistent_profile",
        trajectory_tracking_mode="replan_gcopter",
        attitude_reference_mode="face_travel",
        gcopter_local_max_vel=0.22,
    )
    GuidanceNode._publish_method_label(node)
    assert node.published[0] == (
        (("control", "TRAJECTORY"), ("replan_gcopter", "(nonexistent_profile)")),
        (("attitude", "face_travel"), ("replan lag", "0.042 s")),
        (("est speed", "12.3 cm/s"), ("speed cap", "22.0 cm/s")),
        (("depth", "gt 2.5m"), ("facing", "main")),
    )


def test_publish_method_label_before_first_control_status_marker_uses_question_mark():
    from sobits_intball2_gnc.guidance.guidance import GuidanceNode

    node = _FakeLabelNode("fast")
    node._control_mode_text = None
    node._control_mode_rx = 0.0
    node._now_ns = int(0.1 * 1e9)
    GuidanceNode._publish_method_label(node)
    assert len(node.published) == 1
    assert node.published[0][0][0] == ("control", "?")
    formatted = format_rows(node.published[0])
    assert "control" in formatted and "?" in formatted


def test_method_label_publisher_sets_height_130_and_formats_four_rows(monkeypatch):
    published = []

    class _FakeNode:
        def create_publisher(self, msg_type, topic, qos):
            return SimpleNamespace(publish=published.append)

        def get_logger(self):
            return SimpleNamespace(info=lambda *args, **kwargs: None)

    if mlp_mod.OverlayText is None:
        class _FakeOverlayText:
            ADD = 0
            LEFT = 0
            TOP = 3

            def __init__(self):
                self.bg_color = SimpleNamespace(r=0.0, g=0.0, b=0.0, a=0.0)
                self.fg_color = SimpleNamespace(r=0.0, g=0.0, b=0.0, a=0.0)

        monkeypatch.setattr(mlp_mod, "OverlayText", _FakeOverlayText)

    pub = MethodLabelPublisher(_FakeNode(), "/gnc/method_label")
    rows = (
        (("control", "TRAJECTORY"), ("replan_minco", "(avoidance)")),
        (("attitude", "face_travel"), ("replan lag", "0.042 s")),
        (("est speed", "12.3 cm/s"), ("speed cap", "15.0 cm/s")),
        (("depth", "stereo+da3 2.0m"), ("facing", "stereo")),
    )
    pub.publish(rows)
    assert len(published) == 1
    msg = published[0]
    assert msg.height == 130
    assert msg.width == 760
    assert msg.font == "DejaVu Sans Mono"
    assert msg.text_size == 14.0
    lines = msg.text.split("<br>")
    assert len(lines) == 4
    assert "stereo+da3 2.0m" in lines[3]
    assert "stereo" in lines[3]


def test_publish_method_label_single_depth_source_and_facing_main():
    from sobits_intball2_gnc.guidance.guidance import GuidanceNode

    obs_map = SimpleNamespace(
        depth_source_profiles=lambda: {"primary": "gt"},
        depth_source="gt",
    )
    node = _FakeLabelNode(
        "avoidance",
        obstacle_map=obs_map,
        obstacle_source="depth",
        look_at_camera="main",
        extra_params={"guidance.depth.max_range": 2.5},
    )
    GuidanceNode._publish_method_label(node)
    assert node.published[0][3] == (("depth", "gt 2.5m"), ("facing", "main"))


def test_publish_method_label_dual_depth_sources_and_facing_stereo():
    from sobits_intball2_gnc.guidance.guidance import GuidanceNode

    obs_map = SimpleNamespace(
        depth_source_profiles=lambda: {"primary": "stereo", "da3": "da3"},
        depth_source="stereo",
    )
    node = _FakeLabelNode(
        "avoidance",
        obstacle_map=obs_map,
        obstacle_source="depth",
        look_at_camera="stereo",
        extra_params={"guidance.depth.max_range": 2.0},
    )
    GuidanceNode._publish_method_label(node)
    assert node.published[0][3] == (("depth", "stereo+da3 2.0m"), ("facing", "stereo"))
    lines = format_rows(node.published[0]).split("<br>")
    assert len(lines) == 4
    left_visible = len("depth stereo+da3 2.0m") + lines[3].split("</span>", 1)[1].count(NBSP)
    assert left_visible == LEFT_COLUMN_CHARS


def test_publish_method_label_dual_depth_sources_da3_primary():
    from sobits_intball2_gnc.guidance.guidance import GuidanceNode

    obs_map = SimpleNamespace(
        depth_source_profiles=lambda: {"stereo": "stereo", "primary": "da3"},
        depth_source="da3",
    )
    node = _FakeLabelNode(
        "avoidance",
        obstacle_map=obs_map,
        obstacle_source="depth",
        look_at_camera="stereo",
        extra_params={"guidance.depth.max_range": 2.5},
    )
    GuidanceNode._publish_method_label(node)
    assert node.published[0][3] == (("depth", "da3+stereo 2.5m"), ("facing", "stereo"))


def test_publish_method_label_depth_and_facing_fallbacks():
    from sobits_intball2_gnc.guidance.guidance import GuidanceNode

    node = _FakeLabelNode(
        "fast",
        obstacle_map=None,
        obstacle_source="depth",
        look_at_camera="",
        extra_params={
            "guidance.depth.source": "da3",
            "guidance.depth.max_range": 2.5,
        },
    )
    GuidanceNode._publish_method_label(node)
    assert node.published[0][3] == (("depth", "da3 2.5m"), ("facing", "-"))

    node_none = _FakeLabelNode(
        "nonexistent_profile",
        obstacle_map=None,
        obstacle_source=None,
    )
    del node_none._values["guidance.look_at_camera"]
    GuidanceNode._publish_method_label(node_none)
    assert node_none.published[0][3] == (("depth", "-"), ("facing", "-"))

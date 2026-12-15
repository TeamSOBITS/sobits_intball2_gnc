"""Tests for the RViz overlay label text."""
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np

from sobits_intball2_gnc.guidance.guidance_params import GUIDANCE_PARAM_DEFAULTS
from sobits_intball2_gnc.guidance.ros.method_label_publisher import (
    LEFT_COLUMN_CHARS,
    NBSP,
    VALUE_COLOR,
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

    def __init__(self, profile: str, overrides=(), **param_overrides):
        values = dict(GUIDANCE_PARAM_DEFAULTS)
        values["guidance.motion_profile"] = profile
        values.update({"guidance." + k: v for k, v in param_overrides.items()})
        self._values = values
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

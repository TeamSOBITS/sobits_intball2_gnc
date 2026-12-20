"""Unit tests for the Gazebo preflight camera lighting check."""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


def _import_preflight():
    """Import ``eval.gazebo.ros.preflight``, stubbing ROS modules only if unavailable."""
    stubbed: dict[str, types.ModuleType] = {}

    def _ensure_stub(name: str, attrs: dict | None = None) -> None:
        if name in sys.modules:
            return
        try:
            __import__(name)
            return
        except ImportError:
            pass
        mod = types.ModuleType(name)
        for k, v in (attrs or {}).items():
            setattr(mod, k, v)
        sys.modules[name] = mod
        stubbed[name] = mod

    _ensure_stub("rclpy", {"spin_once": lambda *_a, **_k: None})
    _ensure_stub("rclpy.action", {"ActionClient": object})
    _ensure_stub("rclpy.qos", {"qos_profile_sensor_data": object()})
    _ensure_stub("gazebo_msgs")
    _ensure_stub("gazebo_msgs.msg", {"ModelStates": object})
    _ensure_stub("sensor_msgs")
    _ensure_stub("sensor_msgs.msg", {"Image": object})
    _ensure_stub("ib2_msgs")
    _ensure_stub("ib2_msgs.action", {"CtlCommand": object})
    _ensure_stub("rcl_interfaces")
    _ensure_stub("rcl_interfaces.srv", {"GetParameters": object, "SetParameters": object})

    import eval.gazebo.ros.preflight as preflight_mod

    return preflight_mod


preflight = _import_preflight()

from eval.gazebo.core.scenario import Scenario  # noqa: E402


def _make_image_msg(
    array: np.ndarray,
    encoding: str,
    *,
    pad_bytes: int = 0,
) -> types.SimpleNamespace:
    arr = np.asarray(array, dtype=np.uint8)
    height, width = arr.shape[:2]
    if arr.ndim == 2:
        row_bytes = width
        rows = arr
    else:
        channels = arr.shape[2]
        row_bytes = width * channels
        rows = arr.reshape(height, row_bytes)
    step = row_bytes + pad_bytes
    if pad_bytes > 0:
        padded = np.full((height, step), 255, dtype=np.uint8)
        padded[:, :row_bytes] = rows
        raw = padded.tobytes()
    else:
        raw = rows.tobytes()
    return types.SimpleNamespace(
        encoding=encoding,
        height=height,
        width=width,
        step=step,
        data=raw,
    )


class _FakeNode:
    def __init__(self, frames=None):
        self._frames = list(frames or [])
        self.subscribed_topics: list[str] = []
        self.destroyed_subs: list[object] = []

    def create_subscription(self, _msg_type, topic, callback, _qos):
        self.subscribed_topics.append(topic)
        sub = object()
        for frame in self._frames:
            callback(frame)
        return sub

    def destroy_subscription(self, sub):
        self.destroyed_subs.append(sub)


class TestImageMeanLuminance:
    def test_rgb8_rec601_weights(self) -> None:
        red = _make_image_msg(np.full((2, 3, 3), [255, 0, 0], dtype=np.uint8), "rgb8")
        green = _make_image_msg(np.full((2, 3, 3), [0, 255, 0], dtype=np.uint8), "rgb8")
        blue = _make_image_msg(np.full((2, 3, 3), [0, 0, 255], dtype=np.uint8), "rgb8")
        assert preflight.image_mean_luminance(red) == pytest.approx(0.299 * 255.0)
        assert preflight.image_mean_luminance(green) == pytest.approx(0.587 * 255.0)
        assert preflight.image_mean_luminance(blue) == pytest.approx(0.114 * 255.0)

    def test_bgr8_rec601_weights(self) -> None:
        red_bgr = _make_image_msg(np.full((2, 3, 3), [0, 0, 255], dtype=np.uint8), "bgr8")
        green_bgr = _make_image_msg(np.full((2, 3, 3), [0, 255, 0], dtype=np.uint8), "bgr8")
        blue_bgr = _make_image_msg(np.full((2, 3, 3), [255, 0, 0], dtype=np.uint8), "bgr8")
        assert preflight.image_mean_luminance(red_bgr) == pytest.approx(0.299 * 255.0)
        assert preflight.image_mean_luminance(green_bgr) == pytest.approx(0.587 * 255.0)
        assert preflight.image_mean_luminance(blue_bgr) == pytest.approx(0.114 * 255.0)

    def test_mono8_direct_mean(self) -> None:
        mono = _make_image_msg(np.array([[20, 60], [80, 40]], dtype=np.uint8), "mono8")
        assert preflight.image_mean_luminance(mono) == pytest.approx(50.0)

    def test_ignores_row_padding_bytes(self) -> None:
        dark = _make_image_msg(np.full((4, 4, 3), 10, dtype=np.uint8), "rgb8", pad_bytes=8)
        assert preflight.image_mean_luminance(dark) == pytest.approx(10.0)

    def test_rejects_unsupported_encoding_and_bad_geometry(self) -> None:
        bad_enc = _make_image_msg(np.zeros((2, 2), dtype=np.uint8), "16uc1")
        with pytest.raises(ValueError, match="unsupported image encoding"):
            preflight.image_mean_luminance(bad_enc)

        bad_dim = types.SimpleNamespace(encoding="mono8", height=0, width=2, step=2, data=b"")
        with pytest.raises(ValueError, match="invalid image dimensions"):
            preflight.image_mean_luminance(bad_dim)

        bad_step = types.SimpleNamespace(encoding="rgb8", height=2, width=4, step=6, data=b"\x00" * 12)
        with pytest.raises(ValueError, match="invalid image step"):
            preflight.image_mean_luminance(bad_step)

        truncated = types.SimpleNamespace(encoding="mono8", height=2, width=4, step=4, data=b"\x00" * 4)
        with pytest.raises(ValueError, match="truncated image buffer"):
            preflight.image_mean_luminance(truncated)


class TestCheckCameraLighting:
    def test_virtual_depth_skips_without_subscribing(self) -> None:
        node = _FakeNode()
        ok, detail = preflight.check_camera_lighting(node, "virtual")
        assert ok is True
        assert "skipped" in detail
        assert node.subscribed_topics == []
        assert node.destroyed_subs == []

    @pytest.mark.parametrize("depth_source", ["stereo", "da3", "stereo_da3", "da3_stereo"])
    @pytest.mark.parametrize("encoding", ["rgb8", "bgr8", "mono8"])
    def test_non_virtual_passes_when_bright(self, depth_source: str, encoding: str) -> None:
        # 79 matches empirical ON baseline (~78.84) for /camera_main/image_raw
        shape = (4, 4) if encoding == "mono8" else (4, 4, 3)
        frame = _make_image_msg(np.full(shape, 79, dtype=np.uint8), encoding)
        node = _FakeNode(frames=[frame])
        with patch.object(preflight, "spin_until", side_effect=lambda _n, _t, pred: pred()):
            ok, detail = preflight.check_camera_lighting(node, depth_source)
        assert ok is True
        assert "79.00" in detail
        assert "40.00" in detail
        assert node.subscribed_topics == [preflight.LIGHTING_CAMERA_TOPIC]
        assert len(node.destroyed_subs) == 1

    @pytest.mark.parametrize("depth_source", ["stereo", "da3", "stereo_da3", "da3_stereo"])
    def test_non_virtual_fails_when_dark(self, depth_source: str) -> None:
        # 26 matches empirical OFF baseline (~25.70) for /camera_main/image_raw
        frame = _make_image_msg(np.full((4, 4, 3), 26, dtype=np.uint8), "rgb8")
        node = _FakeNode(frames=[frame])
        with patch.object(preflight, "spin_until", side_effect=lambda _n, _t, pred: pred()):
            ok, detail = preflight.check_camera_lighting(node, depth_source)
        assert ok is False
        assert "26.00" in detail
        assert "40.00" in detail
        assert "spawn_lights" in detail
        assert len(node.destroyed_subs) == 1

    def test_non_virtual_fails_on_timeout(self) -> None:
        node = _FakeNode(frames=[])
        with patch.object(preflight, "spin_until", return_value=False):
            ok, detail = preflight.check_camera_lighting(node, "da3", timeout_sec=1.5)
        assert ok is False
        assert "no image received" in detail
        assert preflight.LIGHTING_CAMERA_TOPIC in detail
        assert "spawn_lights" in detail
        assert len(node.destroyed_subs) == 1


class TestRunChecksLightingWiring:
    def _run_with_depth_source(self, depth_source: str, lighting_result: tuple[bool, str]):
        scenario = Scenario(
            pattern="h2",
            method="replan_space_gcopter",
            speed_mps=0.15,
            max_depth_m=2.5,
            depth_source=depth_source,
        )
        node = MagicMock()
        node.get_node_names.return_value = [
            preflight.GUIDANCE_NODE_NAME,
            *preflight.required_depth_nodes(depth_source),
            preflight.GNC_CONTROL_NODE,
        ]
        spawner = MagicMock()
        spawner._spawn.wait_for_service.return_value = True
        spawner._delete.wait_for_service.return_value = True
        fake_action_client = MagicMock()
        fake_action_client.wait_for_server.return_value = True
        fake_states = types.SimpleNamespace(name=["iss", "ib2"])

        def _fake_create_sub(_msg_type, topic, cb, _qos):
            if topic == "/gazebo/model_states":
                cb(fake_states)
            return object()

        node.create_subscription.side_effect = _fake_create_sub

        with (
            patch.object(preflight, "_check_clock", return_value=(True, "sim clock advancing")),
            patch.object(preflight, "_wait_for_graph", return_value=None),
            patch.object(preflight, "_check_control_authority", return_value=(True, "gnc")),
            patch.object(preflight, "ActionClient", return_value=fake_action_client),
            patch.object(preflight, "spin_until", return_value=True),
            patch.object(preflight, "current_pose", return_value=object()),
            patch.object(preflight.trial_setup, "check_guidance_depth_topic", return_value="/d"),
            patch.object(preflight.trial_setup, "check_depth", return_value={"guidance": 2.5}),
            patch.object(preflight.trial_setup, "check_da3_pointcloud_disabled", return_value=True),
            patch.object(preflight, "check_camera_lighting", return_value=lighting_result) as mock_light,
        ):
            rows = preflight._run_checks(node, scenario, spawner)
        return rows, mock_light

    def test_run_checks_skips_lighting_for_virtual(self) -> None:
        rows, mock_light = self._run_with_depth_source("virtual", (True, "ok"))
        assert mock_light.call_count == 0
        assert all(name != "camera lighting" for name, _, _ in rows)

    def test_run_checks_reports_lighting_failure_for_da3(self) -> None:
        rows, mock_light = self._run_with_depth_source("da3", (False, "too dark"))
        mock_light.assert_called_once()
        lighting_rows = [(name, ok, detail) for name, ok, detail in rows if name == "camera lighting"]
        assert lighting_rows == [("camera lighting", False, "too dark")]

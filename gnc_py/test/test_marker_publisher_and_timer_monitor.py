"""Unit tests for A1 MarkerPublisher fast-path/stride cap and Pillar 3 TimerJitterMonitor."""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

from sobits_intball2_gnc.guidance.ros import marker_publisher as mp
from sobits_intball2_gnc.guidance.utils.timer_monitor import (
    CALLBACK_WARN_THRESHOLD_S,
    TimerJitterMonitor,
)


class _FakePoint:
    __slots__ = ("x", "y", "z")

    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x = x
        self.y = y
        self.z = z


class _FakeColorRGBA:
    def __init__(self, r=0.0, g=0.0, b=0.0, a=1.0):
        self.r, self.g, self.b, self.a = r, g, b, a


class _FakeMarker:
    CUBE_LIST = 6
    ADD = 0

    def __init__(self):
        self.header = SimpleNamespace(frame_id="", stamp=None)
        self.ns = ""
        self.type = 0
        self.action = 0
        self.pose = SimpleNamespace(orientation=SimpleNamespace(w=0.0))
        self.scale = SimpleNamespace(x=0.0, y=0.0, z=0.0)
        self.color = None
        self.points = []


class _FakePub:
    def __init__(self, sub_count: int = 0):
        self.sub_count = sub_count
        self.published = []

    def get_subscription_count(self) -> int:
        return self.sub_count

    def publish(self, msg) -> None:
        self.published.append(msg)


class _FakeNode:
    def __init__(self, sub_count: int = 0):
        self.pub = _FakePub(sub_count=sub_count)

    def create_publisher(self, _msg_type, _topic, _qos):
        return self.pub

    def get_clock(self):
        return SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: "stamp0"))


def _patch_ros_msgs(monkeypatch):
    monkeypatch.setattr(mp, "Point", _FakePoint)
    monkeypatch.setattr(mp, "ColorRGBA", _FakeColorRGBA)
    monkeypatch.setattr(mp, "Marker", _FakeMarker)


def test_marker_publisher_skips_when_zero_subscribers(monkeypatch):
    _patch_ros_msgs(monkeypatch)
    node = _FakeNode(sub_count=0)
    pub = mp.MarkerPublisher(node, cell_size=0.05)
    assert not pub.has_subscribers()

    centers = np.random.default_rng(0).uniform(-2.0, 2.0, size=(50_000, 3))
    t0 = time.perf_counter()
    did_publish = pub.publish(centers)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert did_publish is False
    assert node.pub.published == []
    assert elapsed_ms < 20.0


def test_marker_publisher_50k_cells_bounded_and_fast(monkeypatch):
    _patch_ros_msgs(monkeypatch)
    node = _FakeNode(sub_count=1)
    pub = mp.MarkerPublisher(node, cell_size=0.05, max_points=2000)
    assert pub.has_subscribers()

    centers = np.random.default_rng(1).uniform(-2.0, 2.0, size=(50_000, 3))
    # Warm up once, then use several samples so a scheduler pause does not
    # make this wall-clock performance check flaky on shared CI runners.
    pub.publish(centers)
    node.pub.published.clear()

    elapsed_samples_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        did_publish = pub.publish(centers)
        elapsed_samples_ms.append((time.perf_counter() - t0) * 1000.0)
        assert did_publish is True
    elapsed_ms = float(np.median(elapsed_samples_ms))

    assert len(node.pub.published) == 5
    marker = node.pub.published[-1]
    assert marker.type == _FakeMarker.CUBE_LIST
    assert 0 < len(marker.points) <= 2000
    assert elapsed_ms < 200.0, f"MarkerPublisher.publish(50k) took {elapsed_ms:.2f} ms (>= 200 ms)"


def test_downsample_centers_handles_empty_small_and_invalid():
    assert mp.downsample_centers([], max_points=100).shape == (0, 3)
    small = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    out = mp.downsample_centers(small, max_points=100)
    np.testing.assert_allclose(out, small)

    large = np.zeros((50_000, 3))
    ds = mp.downsample_centers(large, max_points=2000)
    assert ds.shape == (2000, 3)


def test_timer_jitter_monitor_warns_on_wall_time_and_period_jitter():
    warnings = []
    # Fake wall clock and period clock for deterministic assertions.
    wall_times = iter([
        10.000, 10.005,  # Call 1: 5ms wall, first tick (no jitter yet) -> OK
        11.000, 11.004,  # Call 2: 4ms wall, dt=1.000s (jitter=0) -> OK
        12.000, 12.090,  # Call 3: 90ms wall (>75ms), dt=1.000s -> WARN (wall)
        13.120, 13.122,  # Call 4: 2ms wall, dt=1.120s (jitter=+120ms > 75ms) -> WARN (jitter)
        12.500, 12.503,  # Call 5: sim clock rewind (actual_dt < 0) -> ignored, no WARN
    ])
    period_times = iter([10.000, 11.000, 12.000, 13.120, 12.500])

    mon = TimerJitterMonitor(
        "depth_marker_timer",
        nominal_period_s=1.0,
        warn_threshold_s=CALLBACK_WARN_THRESHOLD_S,
        wall_clock_fn=lambda: next(wall_times),
        period_clock_fn=lambda: next(period_times),
        logger=warnings.append,
        warn_throttle_s=0.0,
    )

    for _ in range(5):
        with mon.track():
            pass

    assert mon.call_count == 5
    assert mon.warn_count == 2
    assert len(warnings) == 2
    assert "wall=90.0ms" in warnings[0]
    assert "jitter=+120.0ms" in warnings[1]
    assert mon.max_wall_s == pytest.approx(0.090, abs=1e-6)
    assert mon.max_abs_jitter_s == pytest.approx(0.120, abs=1e-6)


def test_timer_jitter_monitor_non_periodic_callback_warns_only_on_wall_time():
    warnings = []
    mon = TimerJitterMonitor("depth_callback", nominal_period_s=None, logger=warnings.append)
    assert mon.record(0.0, 0.050) is False
    assert mon.record(1.0, 1.080) is True
    assert len(warnings) == 1
    assert "wall=80.0ms" in warnings[0]
    assert "jitter" not in warnings[0]


def test_downsample_centers_rejects_non_positive_max_points():
    pts = np.zeros((10, 3))
    with pytest.raises(ValueError, match="positive"):
        mp.downsample_centers(pts, max_points=0)
    with pytest.raises(ValueError, match="positive"):
        mp.downsample_centers(pts, max_points=-5)
    with pytest.raises(ValueError, match="positive"):
        mp.downsample_centers([], max_points=0)


def test_timer_jitter_monitor_ignores_zero_actual_dt_under_paused_clock():
    warnings = []
    mon = TimerJitterMonitor(
        "control_timer",
        nominal_period_s=0.02,
        warn_threshold_s=0.01,
        logger=warnings.append,
    )
    assert mon.record(1.000, 1.001, period_start_s=5.000) is False
    # Paused /clock: period_start_s did not advance (actual_dt == 0.0)
    assert mon.record(1.020, 1.021, period_start_s=5.000) is False
    assert mon.last_jitter_s is None
    assert mon.max_abs_jitter_s == 0.0
    assert mon.warn_count == 0
    assert warnings == []


def test_timer_jitter_monitor_warn_throttle_rate_limits_logs_but_tracks_all_exceedances():
    warnings = []
    mon = TimerJitterMonitor(
        "control_timer",
        nominal_period_s=0.02,
        warn_threshold_s=0.075,
        logger=warnings.append,
    )
    assert mon.warn_throttle_s == pytest.approx(5.0)

    # Tick 0: baseline
    assert mon.record(0.000, 0.001, period_start_s=0.000) is False
    # Tick 1 at t=1.0s: jitter=+0.100s -> first WARN emitted
    assert mon.record(1.000, 1.002, period_start_s=0.120) is True
    assert len(warnings) == 1
    assert mon.warn_count == 1
    assert mon.emitted_warn_count == 1

    # Rapid exceedances within 5.0 s window: suppressed from logs, but counters & max jitter update
    assert mon.record(2.000, 2.095, period_start_s=0.340) is False  # jitter=+0.200s, wall=95ms
    assert mon.record(3.000, 3.005, period_start_s=0.660) is False  # jitter=+0.300s
    assert len(warnings) == 1
    assert mon.warn_count == 3
    assert mon.emitted_warn_count == 1
    assert mon.max_wall_s == pytest.approx(0.095, abs=1e-6)
    assert mon.max_abs_jitter_s == pytest.approx(0.300, abs=1e-6)

    # After >= 5.0 s since last emitted WARN (1.002 + 5.0 = 6.002): emits again
    assert mon.record(6.050, 6.055, period_start_s=0.800) is True
    assert len(warnings) == 2
    assert mon.warn_count == 4
    assert mon.emitted_warn_count == 2


def test_guidance_node_initializes_depth_cb_monitor_before_depth_subscriber():
    from pathlib import Path

    guidance_src = (
        Path(__file__).resolve().parent.parent
        / "sobits_intball2_gnc"
        / "guidance"
        / "guidance.py"
    ).read_text(encoding="utf-8")
    idx_mon = guidance_src.index("self._depth_cb_monitor = TimerJitterMonitor(")
    idx_sub = guidance_src.index("self._depth_sub = DepthImageSubscriber(")
    assert idx_mon < idx_sub

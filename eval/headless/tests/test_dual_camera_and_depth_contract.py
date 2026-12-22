"""Unit tests for PR-H3a Worker A: Virtual 2-Camera Geometry & Multi-Source Depth Contract."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np

from eval.headless.core.defaults import CameraSpec, GncDefaults, load_defaults
from eval.headless.core.occupancy import MeshPerceptionState, _quat_to_rot
from sobits_intball2_gnc.guidance.executor import reference_route_runner as ref_runner
from sobits_intball2_gnc.guidance.executor.guidance_executor import GuidanceExecutor
from sobits_intball2_gnc.guidance.params.execution_request import (
    ExecutionRequest,
    PerceptionConfig,
)
from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleMap


def _yaw_quat(yaw_rad: float) -> np.ndarray:
    half = 0.5 * yaw_rad
    return np.array([0.0, 0.0, np.sin(half), np.cos(half)], dtype=np.float64)


class _FakeRenderer:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def render(
        self,
        cam_pos,
        r_wc_flat,
        fx,
        fy,
        cx,
        cy,
        width,
        height,
        instances,
        ignored,
        max_range,
        threads,
    ):
        self.calls.append(
            {
                "cam_pos": np.asarray(cam_pos, dtype=np.float64),
                "r_wc": np.asarray(r_wc_flat, dtype=np.float64).reshape(3, 3),
                "width": width,
                "height": height,
                "max_range": max_range,
                "threads": threads,
            }
        )
        return np.full((height, width), np.inf, dtype=np.float32)


class _FakeGrid:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def integrate_depth(
        self, depth, fx, fy, cx, cy, r_wc, cam_pos, stamp_s=None, source_id="primary"
    ):
        self.calls.append(
            {
                "r_wc": np.asarray(r_wc, dtype=np.float64).reshape(3, 3),
                "cam_pos": np.asarray(cam_pos, dtype=np.float64),
                "stamp_s": stamp_s,
                "source_id": source_id,
            }
        )

    def depth_occupied_cells(self):
        return []


def test_defaults_loads_dual_cameras_and_backward_compat_property() -> None:
    ssot = load_defaults()
    assert isinstance(GncDefaults.main_camera, property)
    assert "main" in ssot.cameras
    assert "stereo" in ssot.cameras
    assert ssot.main_camera is ssot.cameras["main"]
    assert ssot.enabled_cameras == ("main",)

    main_cam = ssot.cameras["main"]
    stereo_cam = ssot.cameras["stereo"]

    assert main_cam.link_frame == "cameraF_link"
    assert main_cam.source_id == "primary"
    np.testing.assert_allclose(main_cam.mount_translation_body_m, [0.14, 0.0, 0.0])
    np.testing.assert_allclose(main_cam.R_body_link, np.eye(3))
    np.testing.assert_allclose(main_cam.forward_axis, [1.0, 0.0, 0.0])

    assert stereo_cam.link_frame == "cameraL_link"
    assert stereo_cam.source_id == "stereo"
    np.testing.assert_allclose(stereo_cam.mount_translation_body_m, [0.025, 0.14, 0.0])
    np.testing.assert_allclose(
        stereo_cam.R_body_link,
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        atol=1e-12,
    )
    np.testing.assert_allclose(stereo_cam.forward_axis, [0.0, 1.0, 0.0])


def test_camera_spec_defaults() -> None:
    cam = CameraSpec(
        name="custom",
        link_frame="cameraF_link",
        width=800,
        height=800,
        horizontal_fov_rad=1.4,
        downsample=4,
        rate_hz=10.0,
        min_range_m=0.25,
        max_range_m=2.5,
        forward_axis=np.array([1.0, 0.0, 0.0]),
        half_fov_deg=40.0,
    )
    assert cam.source_id == "primary"
    np.testing.assert_allclose(cam.mount_translation_body_m, [0.14, 0.0, 0.0])
    np.testing.assert_allclose(cam.R_body_link, np.eye(3))


def test_integrate_camera_dual_optical_axes_and_world_transforms() -> None:
    ssot = load_defaults()
    state = object.__new__(MeshPerceptionState)
    state.ssot = ssot
    state.enabled_cameras = ("main", "stereo")
    state.render_threads = 3
    state.max_range_m = 2.5
    state.depth_noise_std_m = 0.0
    state._shape_ids = []
    state.obstacles = []
    state._renderer = _FakeRenderer()
    state.grid = _FakeGrid()

    # Identity pose: body frame == world frame
    pos = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    state._integrate_camera(pos, quat, t=1.5)

    assert len(state._renderer.calls) == 2
    assert len(state.grid.calls) == 2

    main_r, stereo_r = state._renderer.calls
    main_g, stereo_g = state.grid.calls

    assert main_r["threads"] == 3
    assert stereo_r["threads"] == 3
    assert main_g["source_id"] == "primary"
    assert stereo_g["source_id"] == "stereo"
    assert main_g["stamp_s"] == 1.5
    assert stereo_g["stamp_s"] == 1.5

    # main: optical Z = +X_body, t = [0.14, 0, 0]
    np.testing.assert_allclose(main_r["cam_pos"], pos + [0.14, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(main_g["r_wc"][:, 2], [1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(main_g["r_wc"][:, 0], [0.0, -1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(main_g["r_wc"][:, 1], [0.0, 0.0, -1.0], atol=1e-12)

    # stereo: optical Z = +Y_body, t = [0.025, 0.14, 0]
    np.testing.assert_allclose(stereo_r["cam_pos"], pos + [0.025, 0.14, 0.0], atol=1e-12)
    np.testing.assert_allclose(stereo_g["r_wc"][:, 2], [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(stereo_g["r_wc"][:, 0], [1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(stereo_g["r_wc"][:, 1], [0.0, 0.0, -1.0], atol=1e-12)

    # Rotated pose: +90 deg yaw -> +X_body maps to +Y_world, +Y_body maps to -X_world
    q_yaw = _yaw_quat(0.5 * np.pi)
    r_wb = _quat_to_rot(q_yaw)
    state._renderer.calls.clear()
    state.grid.calls.clear()
    state._integrate_camera(pos, q_yaw, t=2.0)

    main_g, stereo_g = state.grid.calls
    np.testing.assert_allclose(main_g["cam_pos"], pos + r_wb @ np.array([0.14, 0.0, 0.0]), atol=1e-12)
    np.testing.assert_allclose(main_g["r_wc"][:, 2], r_wb[:, 0], atol=1e-12)
    np.testing.assert_allclose(stereo_g["cam_pos"], pos + r_wb @ np.array([0.025, 0.14, 0.0]), atol=1e-12)
    np.testing.assert_allclose(stereo_g["r_wc"][:, 2], r_wb[:, 1], atol=1e-12)


def test_obstacle_map_required_source_ids() -> None:
    omap = ObstacleMap(resolution=0.1, inflation=0.2)
    assert omap.required_source_ids() == ()
    omap.register_depth_source("primary", role="required", timeout=1.0)
    omap.register_depth_source("stereo", role="required", timeout=1.0)
    omap.register_depth_source("aux", role="auxiliary", timeout=1.0)
    assert omap.required_source_ids() == ("primary", "stereo")


def test_perception_config_required_sources() -> None:
    assert PerceptionConfig().required_sources is None
    req = ExecutionRequest.from_kwargs(required_sources=("primary", "stereo"))
    assert req.perception.required_sources == ("primary", "stereo")


def test_wait_for_depth_multi_source_and_after_stamp_s() -> None:
    t_now = [0.0]
    counts = {"primary": 0, "stereo": 0}
    stamps = {"primary": None, "stereo": None}

    class _FakeObsMap:
        uses_depth = True
        depth_source = "gt"

        @property
        def last_depth_stamp(self):
            vals = [v for v in stamps.values() if v is not None]
            return max(vals) if vals else None

        def required_source_ids(self):
            return ("primary", "stereo")

        def depth_source_frame_count(self, src="primary"):
            return counts[src]

        def depth_source_status(self, now_stamp, timeout, expected_sources=()):
            out = {}
            for s in expected_sources:
                st = stamps.get(s)
                age = (now_stamp - st) if st is not None else None
                out[s] = {
                    "stamp": st,
                    "age": age,
                    "fresh": age is not None and age <= timeout,
                    "frames": counts.get(s, 0),
                }
            return out

    def _spin(dt):
        t_now[0] += dt
        # primary advances every tick from t=0.1
        counts["primary"] += 1
        stamps["primary"] = t_now[0]
        # stereo lags until t >= 0.4
        if t_now[0] >= 0.39:
            counts["stereo"] += 1
            stamps["stereo"] = t_now[0]

    executor = SimpleNamespace(
        _obstacle_map=_FakeObsMap(),
        _clock_seconds=lambda: t_now[0],
        _spin=_spin,
        _dt=0.1,
        _log=logging.getLogger("test_dual_camera"),
    )

    ref_runner.wait_for_depth(
        executor,
        required_frames=2,
        timeout_s=2.0,
        after_stamp_s=0.45,
    )
    assert counts["primary"] >= 2
    assert counts["stereo"] >= 2
    assert stamps["primary"] > 0.45
    assert stamps["stereo"] > 0.45


def test_departure_callback_invoked_and_required_sources_forwarded() -> None:
    wait_calls: list[dict[str, object]] = []
    departure_times: list[float] = []
    route_cb_calls: list[list[np.ndarray]] = []
    route = [np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])]

    class _FakeExecutor:
        def __init__(self):
            self._obstacle_map = SimpleNamespace(
                uses_depth=True,
                grid=None,
                hold_depth_ttl=None,
                expire_depth=None,
                last_depth_stamp=5.0,
            )
            self._log = logging.getLogger("test_departure")
            self._event_logger = SimpleNamespace(enabled=False)
            self._active_goal_id = "goal-1"
            self._reference_route_callback = lambda r: route_cb_calls.append(r)

        def _clock_seconds(self):
            return 12.5

        def _wait_for_depth(self, **kwargs):
            wait_calls.append(kwargs)

        def _solve_route(self, *args, **kwargs):
            return route

        def _obstacle_snapshot(self):
            return (
                SimpleNamespace(inflated_occupied=lambda p: False),
                (np.array([-5.0, -5.0, -5.0]), np.array([5.0, 5.0, 5.0])),
            )

        def _fetch_static_esdf_and_depth_points(self):
            return None, np.zeros((0, 3))

    orig_check = ref_runner.route_prefix_is_free
    ref_runner.route_prefix_is_free = lambda *a, **kw: True
    try:
        out_route, _, _ = ref_runner.plan_reference_route_with_retry(
            _FakeExecutor(),
            route[0],
            np.array([0.0, 0.0, 0.0, 1.0]),
            route[1],
            np.array([1.0, 0.0, 0.0]),
            can_align=False,
            is_cancel_requested=lambda: False,
            required_sources=("primary", "stereo"),
            departure_callback=lambda t: departure_times.append(t),
        )
    finally:
        ref_runner.route_prefix_is_free = orig_check

    assert out_route == route
    assert len(route_cb_calls) == 1
    assert departure_times == [12.5]
    assert wait_calls[0]["required_sources"] == ("primary", "stereo")

    # Verify GuidanceExecutor stores departure_callback and forwards it in _plan_reference_route.
    captured: dict[str, object] = {}
    orig_runner = ref_runner.plan_reference_route_with_retry

    def _spy(*args, **kwargs):
        captured.update(kwargs)
        return route, route[0], np.array([0.0, 0.0, 0.0, 1.0])

    ref_runner.plan_reference_route_with_retry = _spy
    try:
        cb = lambda t: None
        ge = GuidanceExecutor(
            tf_client=SimpleNamespace(),
            setpoint_publisher=SimpleNamespace(),
            checkpoint_publisher=SimpleNamespace(),
            clock_seconds_fn=lambda: 0.0,
            spin_fn=lambda dt: None,
            logger=logging.getLogger("test_ge"),
            departure_callback=cb,
        )
        ge._plan_reference_route(
            route[0],
            np.array([0.0, 0.0, 0.0, 1.0]),
            route[1],
            np.array([1.0, 0.0, 0.0]),
            False,
            lambda: False,
            required_sources=("primary", "stereo"),
        )
    finally:
        ref_runner.plan_reference_route_with_retry = orig_runner

    assert captured["departure_callback"] is cb
    assert captured["required_sources"] == ("primary", "stereo")

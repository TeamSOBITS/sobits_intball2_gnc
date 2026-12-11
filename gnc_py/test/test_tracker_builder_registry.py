"""Unit tests for PlanningContext and registry-based TrackerBuilder (Step 2a)."""
import numpy as np
import pytest

from sobits_intball2_gnc.guidance.executor.guidance_executor import (
    DEFAULT_CAMERA_FORWARD_AXIS,
)
from sobits_intball2_gnc.guidance.executor.planning_context import PlanningContext
from sobits_intball2_gnc.guidance.executor.tracker_builder import (
    DEFAULT_TRACKER_BUILDERS,
    TRAJECTORY_TRACKING_MODES,
    TrackerBuilder,
    TrajectoryBuildError,
)


class _DummyLogger:
    def __init__(self):
        self.infos = []
        self.warnings = []
        self.errors = []

    def info(self, msg):
        self.infos.append(msg)

    def warn(self, msg):
        self.warnings.append(msg)

    def error(self, msg):
        self.errors.append(msg)


class _DummyTf:
    def get_pose(self):
        return (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), 1.0)


def test_planning_context_waypoints_and_defaults():
    p0 = [0.0, 0.0, 0.0]
    q0 = [0.0, 0.0, 0.0, 1.0]
    via = [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]
    p_target = [2.0, 1.0, 0.0]
    ctx = PlanningContext(p0=p0, q0=q0, p_target=p_target, via_waypoints=via)
    assert ctx.waypoints == [p0, *via, p_target]
    assert ctx.attitude_mode == "face_travel"
    assert ctx.look_at_target_fn is None


def test_default_registry_matches_trajectory_tracking_modes():
    assert set(DEFAULT_TRACKER_BUILDERS.keys()) == {
        "static_toppra",
        "static_minco",
        "static_min_snap",
        "replan_minco",
        "replan_rrt_star",
        "replan_gcopter",
        "replan_gusto",
        "replan_ct_scvx",
        "replan_corridor_qp",
        "replan_astrobee_qp",
        "replan_dynus",
        "direct_dial_mpc",
        "direct_mppi",
        "direct_ipc",
    }
    assert TRAJECTORY_TRACKING_MODES == frozenset(DEFAULT_TRACKER_BUILDERS.keys())


def test_tracker_builder_register_and_build_from_context():
    logger = _DummyLogger()
    builder = TrackerBuilder(
        _DummyTf(),
        lambda _s: True,
        logger,
        target_speed=0.4,
        max_accel=0.03,
        max_angular_rate=0.5,
        wrench_envelope=None,
        mass=3.2,
        inertia=None,
    )
    captured = {}

    def custom_builder(ctx, options):
        captured["ctx"] = ctx
        captured["options"] = options
        return "custom_tracker", "custom_traj"

    builder.register("custom_mode", custom_builder)
    assert "custom_mode" in builder.registered_modes
    # Instance registration must not mutate the global default registry.
    assert "custom_mode" not in DEFAULT_TRACKER_BUILDERS

    ctx = builder.make_context(
        p0=[0.0, 0.0, 0.0],
        q0=[0.0, 0.0, 0.0, 1.0],
        p_target=[1.0, 0.0, 0.0],
        via_waypoints=[[0.5, 0.0, 0.0]],
        forward_axis=(1.0, 0.0, 0.0),
        face_travel=False,
    )
    tracker, traj = builder.build_from_context("custom_mode", ctx, {"alpha": 42})
    assert (tracker, traj) == ("custom_tracker", "custom_traj")
    assert captured["ctx"] is ctx
    assert captured["ctx"].target_speed == 0.4
    assert captured["ctx"].max_accel == 0.03
    assert captured["options"] == {"alpha": 42}


def test_tracker_builder_unknown_mode_raises():
    builder = TrackerBuilder(
        _DummyTf(), lambda _s: True, _DummyLogger(), 0.5, 0.05, 1.0, None, 3.2, None
    )
    ctx = builder.make_context([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0])
    with pytest.raises(TrajectoryBuildError, match="unknown trajectory_tracking_mode"):
        builder.build_from_context("nonexistent_mode", ctx)


def test_replan_minco_fallback_uses_registered_static_minco():
    logger = _DummyLogger()
    fallback_called = {}

    def spy_static_minco(ctx, options):
        fallback_called["waypoints"] = ctx.waypoints
        return "fallback_tracker", "fallback_traj"

    builder = TrackerBuilder(
        _DummyTf(),
        lambda _s: True,
        logger,
        target_speed=0.5,
        max_accel=None,
        max_angular_rate=1.0,
        wrench_envelope=None,
        mass=3.2,
        inertia=None,
    )
    builder.register("static_minco", spy_static_minco)

    tracker, traj = builder.build(
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [],
        "replan_minco",
        (1.0, 0.0, 0.0),
        False,
    )
    assert (tracker, traj) == ("fallback_tracker", "fallback_traj")
    assert len(fallback_called["waypoints"]) == 2
    assert any("falling back to 'static_minco'" in w for w in logger.warnings)


def test_default_camera_forward_axis_remains_importable_for_virtual_obstacle():
    assert "main" in DEFAULT_CAMERA_FORWARD_AXIS
    assert "stereo" in DEFAULT_CAMERA_FORWARD_AXIS


def test_planning_context_normalizes_attitude_mode_and_look_at_target_fn():
    fn = lambda: np.array([1.0, 2.0, 3.0])
    ctx = PlanningContext(
        p0=[0.0, 0.0, 0.0],
        q0=[0.0, 0.0, 0.0, 1.0],
        p_target=[1.0, 0.0, 0.0],
        attitude_mode="look_at",
        look_at_target_fn=fn,
    )
    assert ctx.attitude_mode == "look_at"
    assert ctx.face_travel is False
    assert ctx.look_at_target_fn is fn

    ctx_fixed = PlanningContext(
        p0=[0.0, 0.0, 0.0],
        q0=[0.0, 0.0, 0.0, 1.0],
        p_target=[1.0, 0.0, 0.0],
        face_travel=False,
    )
    assert ctx_fixed.attitude_mode == "fixed"
    assert ctx_fixed.face_travel is False

    with pytest.raises(ValueError, match="attitude_mode"):
        PlanningContext(
            p0=[0.0, 0.0, 0.0],
            q0=[0.0, 0.0, 0.0, 1.0],
            p_target=[1.0, 0.0, 0.0],
            attitude_mode="bogus",
        )


def test_tracker_builder_build_forwards_attitude_mode_and_look_at_target_fn():
    builder = TrackerBuilder(
        _DummyTf(), lambda _s: True, _DummyLogger(), 0.5, 0.05, 1.0, None, 3.2, None
    )
    captured = {}

    def spy_builder(ctx, options):
        captured["attitude_mode"] = ctx.attitude_mode
        captured["face_travel"] = ctx.face_travel
        captured["look_at_target_fn"] = ctx.look_at_target_fn
        return "tracker", "traj"

    builder.register("spy", spy_builder)
    target_fn = lambda: np.array([2.0, 0.0, 0.0])
    builder.build(
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [],
        "spy",
        (1.0, 0.0, 0.0),
        False,
        attitude_mode="look_at",
        look_at_target_fn=target_fn,
    )
    assert captured == {
        "attitude_mode": "look_at",
        "face_travel": False,
        "look_at_target_fn": target_fn,
    }


def test_direct_ipc_builder_rejects_via_waypoints():
    builder = TrackerBuilder(
        _DummyTf(), lambda _s: True, _DummyLogger(), 0.5, 0.05, 1.0, None, 3.2, None
    )
    ctx = builder.make_context(
        p0=[0.0, 0.0, 0.0],
        q0=[0.0, 0.0, 0.0, 1.0],
        p_target=[1.0, 0.0, 0.0],
        via_waypoints=[[0.5, 0.0, 0.0]],
        attitude_mode="face_travel",
    )
    with pytest.raises(TrajectoryBuildError, match="via_waypoints"):
        builder.build_from_context("direct_ipc", ctx, {"async_solve": False})

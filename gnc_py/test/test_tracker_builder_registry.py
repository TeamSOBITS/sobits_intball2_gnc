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
        "static_minco",
        "static_min_snap",
        "replan_minco",
        "replan_rrt_star",
        "replan_gcopter",
        "replan_space_gcopter",
        "replan_gusto",
        "replan_scvx",
        "direct_dial_mpc",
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


def test_sfc_backend_defaults_match_between_guidance_params_and_yaml():
    import os
    import yaml
    from sobits_intball2_gnc.guidance.guidance_params import (
        GUIDANCE_PARAM_DEFAULTS,
        SFC_BACKEND_PARAMS,
        STATIC_PARAMS,
    )

    expected = {
        "gcopter_sfc_backend": "box",
        "ipc_mpc_sfc_backend": "firi",
    }
    yaml_path = os.path.join(
        os.path.dirname(__file__), "..", "config", "gnc_params.yaml"
    )
    with open(yaml_path, "r", encoding="utf-8") as fh:
        yaml_data = yaml.safe_load(fh)
    guidance_cfg = yaml_data["/**"]["ros__parameters"]["guidance"]

    for short_name, default_val in expected.items():
        full_name = "guidance." + short_name
        assert GUIDANCE_PARAM_DEFAULTS[full_name] == default_val
        assert guidance_cfg[short_name] == default_val
        assert full_name in SFC_BACKEND_PARAMS
        assert full_name not in STATIC_PARAMS


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("box", "box"),
        ("emvp", "emvp"),
        ("firi", "firi"),
        ("BOX", "box"),
        (" Emvp ", "emvp"),
        ("FIRI", "firi"),
    ],
)
def test_validate_sfc_backend_accepts_valid_values(raw, expected):
    from sobits_intball2_gnc.guidance.guidance_params import validate_sfc_backend

    assert validate_sfc_backend("guidance.gcopter_sfc_backend", raw) == expected


@pytest.mark.parametrize("invalid", ["", " ", "bogus", "poly", "iris", 123, None])
def test_validate_sfc_backend_rejects_invalid_values(invalid):
    from sobits_intball2_gnc.guidance.guidance_params import validate_sfc_backend

    with pytest.raises(ValueError, match="guidance.gcopter_sfc_backend"):
        validate_sfc_backend("guidance.gcopter_sfc_backend", invalid)


def test_goal_sfc_backends_reads_and_validates_node_parameters():
    from types import SimpleNamespace
    from sobits_intball2_gnc.guidance.guidance_params import goal_sfc_backends

    class _FakeNode:
        def __init__(self, values):
            self._values = values

        def get_parameter(self, name):
            return SimpleNamespace(value=self._values[name])

    node = _FakeNode({
        "guidance.gcopter_sfc_backend": "BOX",
        "guidance.ipc_mpc_sfc_backend": "firi",
    })
    assert goal_sfc_backends(node) == {
        "gcopter": "box",
        "ipc_mpc": "firi",
    }

    bad_node = _FakeNode({
        "guidance.gcopter_sfc_backend": "firi",
        "guidance.ipc_mpc_sfc_backend": "invalid",
    })
    with pytest.raises(ValueError, match="guidance.ipc_mpc_sfc_backend"):
        goal_sfc_backends(bad_node)


def test_tracker_builder_set_sfc_backends_latches_and_forwards_to_builders():
    builder = TrackerBuilder(
        _DummyTf(), lambda _s: True, _DummyLogger(), 0.5, 0.05, 1.0, None, 3.2, None
    )
    captured = {}

    for mode in ("replan_gcopter", "direct_ipc"):
        def _make_spy(m):
            def _spy(ctx, options):
                captured[m] = dict(options)
                return f"{m}_tracker", None
            return _spy
        builder.register(mode, _make_spy(mode))

    ctx = builder.make_context([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0])

    # Default latched values
    builder.build_from_context("replan_gcopter", ctx)
    builder.build_from_context("direct_ipc", ctx)
    assert captured["replan_gcopter"]["sfc_backend"] == "box"
    assert captured["direct_ipc"]["sfc_backend"] == "firi"

    # Live update via set_sfc_backends
    builder.set_sfc_backends(gcopter="firi", ipc_mpc="emvp")
    builder.build_from_context("replan_gcopter", ctx)
    builder.build_from_context("direct_ipc", ctx)
    assert captured["replan_gcopter"]["sfc_backend"] == "firi"
    assert captured["direct_ipc"]["sfc_backend"] == "emvp"

    # Explicit option overrides latched default
    builder.build_from_context("replan_gcopter", ctx, {"sfc_backend": "emvp"})
    assert captured["replan_gcopter"]["sfc_backend"] == "emvp"

    # Invalid backend rejected
    with pytest.raises(ValueError, match="guidance.gcopter_sfc_backend"):
        builder.set_sfc_backends(gcopter="invalid_backend")


def test_tracker_builder_passes_sfc_backend_to_planner_configs(monkeypatch):
    import sys
    from types import SimpleNamespace
    import sobits_intball2_gnc.guidance.executor.tracker_builder as tb
    import sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker as rtt
    import sobits_intball2_gnc.guidance.trajectory_tracking.direct_force_tracker as dft
    import sobits_intball2_gnc.guidance.planners.ipc_mpc.ipc_mpc_local_planner as ipc_mod

    if "sobits_intball2_gnc_cpp" not in sys.modules:
        monkeypatch.setitem(
            sys.modules,
            "sobits_intball2_gnc_cpp",
            SimpleNamespace(HAS_OSQP=True, HAS_IPC_MPC=True),
        )

    fake_obs = SimpleNamespace(
        uses_depth=True,
        grid=object(),
        depth_bounds=(np.zeros(3), np.ones(3)),
        inflation=0.2,
    )
    fake_env = (np.zeros((1, 6)), np.ones(1))
    ctx = PlanningContext(
        p0=[0.0, 0.0, 0.0],
        q0=[0.0, 0.0, 0.0, 1.0],
        p_target=[1.0, 0.0, 0.0],
        attitude_mode="face_travel",
        reference_route=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        obstacle_map=fake_obs,
        wrench_envelope=fake_env,
        mass=3.216,
        inertia=0.0136,
        pose_fn=lambda: (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), 1.0),
        tf_fresh_fn=lambda _s: True,
        logger=_DummyLogger(),
    )

    class _FakeTracker:
        last_replan_solve_seconds = 0.01

        def __init__(self, *args, **kwargs):
            self.planner = kwargs.get("planner")

    monkeypatch.setattr(rtt, "ReplanTrajectoryTracker", _FakeTracker)
    monkeypatch.setattr(dft, "DirectForceTracker", _FakeTracker)

    # 1. replan_gcopter -> GcopterConfig(sfc_backend="box")
    gcopter_captured = {}

    class _FakeGcopterPlanner:
        def __init__(self, *args, **kwargs):
            gcopter_captured["config"] = kwargs.get("config")

    from sobits_intball2_gnc.guidance.executor import direct_mpc_builders as dmb
    from sobits_intball2_gnc.guidance.executor import replan_local_builders as rlb

    monkeypatch.setattr(rlb, "_load_gcopter_planner", lambda: _FakeGcopterPlanner)
    rlb._build_replan_gcopter(ctx, {"sfc_backend": "box"})
    assert gcopter_captured["config"] is not None
    assert gcopter_captured["config"].sfc_backend == "box"

    # 2. direct_ipc -> IpcMpcConfig(sfc_backend="box")
    ipc_captured = {}

    class _FakeIpcPlanner:
        def __init__(self, *args, **kwargs):
            ipc_captured["config"] = kwargs.get("config")

    monkeypatch.setattr(ipc_mod, "has_ipc_mpc", lambda: True)
    monkeypatch.setattr(ipc_mod, "IpcMpcLocalPlanner", _FakeIpcPlanner)
    dmb._build_direct_ipc(ctx, {"sfc_backend": "box"})
    assert ipc_captured["config"] is not None
    assert ipc_captured["config"].sfc_backend == "box"

    # 3. Invalid sfc_backend raises TrajectoryBuildError in each builder
    with pytest.raises(TrajectoryBuildError, match="guidance.gcopter_sfc_backend"):
        rlb._build_replan_gcopter(ctx, {"sfc_backend": "bogus"})
    with pytest.raises(TrajectoryBuildError, match="guidance.ipc_mpc_sfc_backend"):
        dmb._build_direct_ipc(ctx, {"sfc_backend": "bogus"})


def _min_snap_look_at_ctx(builder, target_fn):
    return builder.make_context(
        p0=[0.0, 0.0, 0.0],
        q0=[0.0, 0.0, 0.0, 1.0],
        p_target=[1.0, 0.0, 0.0],
        attitude_mode="look_at",
        look_at_target_fn=target_fn,
    )


def test_static_min_snap_builder_aims_the_camera_at_the_look_at_target():
    logger = _DummyLogger()
    builder = TrackerBuilder(_DummyTf(), lambda _s: True, logger, 0.5, 0.05, 1.0, None, 3.2, None)
    target = np.array([0.5, 1.0, 0.0])
    ctx = _min_snap_look_at_ctx(builder, lambda: target)
    _tracker, traj = builder.build_from_context("static_min_snap", ctx, {})
    p, _v, _a, q = traj.sample(0.5 * traj.global_total_duration)
    from sobits_intball2_gnc.control.utils.quat_math import quat_rotate
    cam = quat_rotate(q, np.asarray(ctx.forward_axis, dtype=float))
    assert np.allclose(cam, (target - p) / np.linalg.norm(target - p), atol=1e-6)
    assert any("look_at" in m for m in logger.infos)
    # q0 = identity does not look at the target: warned as "not pre-aligned"
    assert any("pre_align" in m for m in logger.warnings)


def test_static_min_snap_builder_fails_without_a_look_at_target():
    builder = TrackerBuilder(
        _DummyTf(), lambda _s: True, _DummyLogger(), 0.5, 0.05, 1.0, None, 3.2, None)
    ctx = _min_snap_look_at_ctx(builder, lambda: None)
    with pytest.raises(TrajectoryBuildError, match="look-at target"):
        builder.build_from_context("static_min_snap", ctx, {})

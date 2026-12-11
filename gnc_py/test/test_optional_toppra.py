"""Unit tests verifying optional/lazy TOPP-RA isolation (Step 4)."""
import importlib
import inspect
import sys

import numpy as np
import pytest

from sobits_intball2_gnc.control.utils.thrust_allocator import ThrustAllocator
from sobits_intball2_gnc.common.dynamics.wrench_envelope import (
    wrench_envelope_halfspaces,
)
from sobits_intball2_gnc.guidance.executor.guidance_executor import (
    GuidanceExecutor,
    STATUS_PLANNING_FAILED,
    STATUS_SUCCESS,
)
from sobits_intball2_gnc.guidance.executor.tracker_builder import (
    TrackerBuilder,
    TrajectoryBuildError,
)
from sobits_intball2_gnc.guidance.guidance_params import (
    GUIDANCE_PARAM_DEFAULTS,
    MOTION_PROFILES,
    RELATIVE_GOAL_OVERRIDES,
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
    def __init__(self, pos=(0.0, 0.0, 0.0), quat=(0.0, 0.0, 0.0, 1.0)):
        self._pos = list(pos)
        self._quat = list(quat)
        self._stamp = 0.0

    def get_pose(self):
        self._stamp += 1.0
        return list(self._pos), list(self._quat), self._stamp


class _SetpointFollowingTf:
    def __init__(self, pos, quat, setpoint_pub):
        self._initial = list(pos)
        self._quat = list(quat)
        self._pub = setpoint_pub
        self._stamp = 0.0

    def get_pose(self):
        self._stamp += 1.0
        pos = self._pub.calls[-1][0] if self._pub.calls else self._initial
        return list(pos), list(self._quat), self._stamp


class _DummySetpointPublisher:
    def __init__(self):
        self.calls = []

    def publish(self, p, v, a, q, omega_des=(0.0, 0.0, 0.0), alpha_des=(0.0, 0.0, 0.0)):
        self.calls.append((list(p), list(v), list(a), list(q)))


class _DummyCheckpointPublisher:
    def __init__(self):
        self.published = []

    def publish(self, pos, quat):
        self.published.append((list(pos), list(quat)))

    def wait_for_subscriber(self, timeout_sec=5.0, spin_fn=None):
        return True


def _make_clock(dt=0.05):
    t = [0.0]

    def clock_fn():
        return t[0]

    def spin_fn(_timeout=0.0):
        t[0] += dt

    return clock_fn, spin_fn


def _block_toppra(monkeypatch):
    """Simulate an environment where the optional ``toppra`` package is absent."""
    for name in list(sys.modules):
        if name == "toppra" or name.startswith("toppra."):
            monkeypatch.setitem(sys.modules, name, None)
        elif name in (
            "sobits_intball2_gnc.guidance.planners.toppra.toppra_trajectory",
            "sobits_intball2_gnc.guidance.planners.toppra.wrench_envelope_constraint",
        ):
            monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setitem(sys.modules, "toppra", None)


def _envelope_kwargs():
    alloc = ThrustAllocator()
    return {
        "wrench_envelope": wrench_envelope_halfspaces(alloc.A, alloc.fj_max, safety_margin=0.7),
        "mass": 3.216,
        "inertia": 0.0136,
        "max_angular_rate": np.radians(90.0),
    }


def test_defaults_and_relative_move_use_static_minco():
    assert GUIDANCE_PARAM_DEFAULTS["guidance.trajectory_tracking_mode"] == "static_minco"
    assert MOTION_PROFILES["fast"]["trajectory_tracking_mode"] == "static_minco"
    assert RELATIVE_GOAL_OVERRIDES["trajectory_tracking_mode"] == "static_minco"
    sig = inspect.signature(GuidanceExecutor.execute)
    assert sig.parameters["trajectory_tracking_mode"].default == "static_minco"


def test_evaluation_and_envelope_have_no_toppra_dependency(monkeypatch):
    _block_toppra(monkeypatch)
    env_mod = importlib.import_module("sobits_intball2_gnc.common.dynamics.wrench_envelope")
    eval_mod = importlib.import_module("sobits_intball2_gnc.guidance.evaluation")
    assert hasattr(env_mod, "wrench_envelope_halfspaces")
    assert hasattr(eval_mod, "evaluate_trajectory_6dof_wrench_usage")
    with pytest.raises(ImportError):
        importlib.import_module("sobits_intball2_gnc.guidance.planners.toppra.wrench_envelope_constraint")


def test_static_toppra_raises_install_hint_when_toppra_missing(monkeypatch):
    _block_toppra(monkeypatch)
    env = _envelope_kwargs()
    logger = _DummyLogger()
    builder = TrackerBuilder(
        _DummyTf(),
        lambda _s: True,
        logger,
        target_speed=0.5,
        max_accel=0.03,
        **env,
    )
    with pytest.raises(TrajectoryBuildError, match=r"install_scripts/toppra\.sh"):
        builder.build(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [],
            "static_toppra",
            (1.0, 0.0, 0.0),
            False,
        )

    executor = GuidanceExecutor(
        _DummyTf(),
        _DummySetpointPublisher(),
        _DummyCheckpointPublisher(),
        *_make_clock(),
        logger,
        target_speed=0.5,
        max_accel=0.03,
        **env,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        face_travel=False,
        align_at_arrival=False,
        trajectory_tracking_mode="static_toppra",
    )
    assert status == STATUS_PLANNING_FAILED
    assert any("install_scripts/toppra.sh" in err for err in logger.errors)


def test_fast_relative_move_min_snap_and_replan_fallback_work_without_toppra(monkeypatch):
    pytest.importorskip("sobits_intball2_gnc_cpp")
    _block_toppra(monkeypatch)
    env = _envelope_kwargs()

    # 1. fast profile (default static_minco) and relative_move (static_minco)
    for mode in (
        MOTION_PROFILES["fast"]["trajectory_tracking_mode"],
        RELATIVE_GOAL_OVERRIDES["trajectory_tracking_mode"],
        "static_min_snap",
    ):
        pub = _DummySetpointPublisher()
        tf = _SetpointFollowingTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], pub)
        logger = _DummyLogger()
        executor = GuidanceExecutor(
            tf,
            pub,
            _DummyCheckpointPublisher(),
            *_make_clock(dt=0.05),
            logger,
            target_speed=0.5,
            max_accel=0.03,
            align_pos_tolerance_m=0.05,
            align_pos_settle_time=0.2,
            align_pos_timeout=5.0,
            **env,
        )
        status = executor.execute(
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            feedback_cb=lambda *a: None,
            is_cancel_requested=lambda: False,
            face_travel=False,
            align_at_arrival=False,
            trajectory_tracking_mode=mode,
        )
        assert status == STATUS_SUCCESS, f"mode={mode} failed without toppra"
        assert pub.calls

    # 2. replan_minco normal execution without toppra
    pub = _DummySetpointPublisher()
    tf = _SetpointFollowingTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], pub)
    logger = _DummyLogger()
    executor = GuidanceExecutor(
        tf,
        pub,
        _DummyCheckpointPublisher(),
        *_make_clock(dt=0.05),
        logger,
        target_speed=0.5,
        max_accel=0.03,
        align_pos_tolerance_m=0.05,
        align_pos_settle_time=0.2,
        align_pos_timeout=5.0,
        **env,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        face_travel=False,
        align_at_arrival=False,
        trajectory_tracking_mode="replan_minco",
    )
    assert status == STATUS_SUCCESS
    assert not any("falling back to 'static_minco'" in w for w in logger.warnings)

    # 3. replan_minco fallback to static_minco without toppra
    pub_fb = _DummySetpointPublisher()
    tf_fb = _SetpointFollowingTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], pub_fb)
    logger_fb = _DummyLogger()
    executor_fb = GuidanceExecutor(
        tf_fb,
        pub_fb,
        _DummyCheckpointPublisher(),
        *_make_clock(dt=0.05),
        logger_fb,
        target_speed=0.5,
        max_accel=0.03,
        align_pos_tolerance_m=0.05,
        align_pos_settle_time=0.2,
        align_pos_timeout=5.0,
        **env,
    )
    status_fb = executor_fb.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        face_travel=False,
        align_at_arrival=False,
        trajectory_tracking_mode="replan_minco",
        minco_planning_horizon_m=0.0,
    )
    assert status_fb == STATUS_SUCCESS
    assert any("falling back to 'static_minco'" in w for w in logger_fb.warnings)
    assert pub_fb.calls

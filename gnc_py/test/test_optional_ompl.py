"""Unit tests verifying optional OMPL RRT* isolation (Step 5)."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from sobits_intball2_gnc.control.allocators.thrust_allocator import ThrustAllocator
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
    goal_motion_profile,
)
from sobits_intball2_gnc.guidance.params import ExecutionRequest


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


class _DummyObstacleMap:
    def __init__(self):
        self.grid = object()
        self.sensor_fresh_fn = None

    def add_listener(self, _fn):
        pass


def _make_clock(dt=0.05):
    t = [0.0]

    def clock_fn():
        return t[0]

    def spin_fn(_timeout=0.0):
        t[0] += dt

    return clock_fn, spin_fn


def _envelope_kwargs():
    alloc = ThrustAllocator()
    return {
        "wrench_envelope": wrench_envelope_halfspaces(alloc.A, alloc.fj_max, safety_margin=0.7),
        "mass": 3.216,
        "inertia": 0.0136,
        "max_angular_rate": np.radians(90.0),
    }


def _block_ompl(monkeypatch):
    """Simulate a build of sobits_intball2_gnc_cpp without OMPL bindings."""
    import sobits_intball2_gnc_cpp as core

    monkeypatch.setattr(core, "HAS_OMPL", False, raising=False)
    pkg_prefix = "sobits_intball2_gnc.guidance.planners.rrt_star"
    for name in list(sys.modules):
        if name == pkg_prefix or name.startswith(pkg_prefix + "."):
            monkeypatch.delitem(sys.modules, name, raising=False)
    planners_pkg = sys.modules.get("sobits_intball2_gnc.guidance.planners")
    if planners_pkg is not None:
        monkeypatch.delattr(planners_pkg, "rrt_star", raising=False)


def _rrt_star_options():
    return {
        "lookahead_m": 0.11,
        "ompl_solve_time_s": 0.1,
        "max_attempts": 50,
        "collision_check_period": 0.05,
        "goal_facing_hold_m": 0.3,
        "bounds": [0.0, -1.0, -1.0, 4.0, 1.0, 1.0],
    }


def test_replan_rrt_star_raises_install_hint_when_ompl_missing(monkeypatch):
    pytest.importorskip("sobits_intball2_gnc_cpp")
    _block_ompl(monkeypatch)
    env = _envelope_kwargs()
    logger = _DummyLogger()
    builder = TrackerBuilder(
        _DummyTf(),
        lambda _s: True,
        logger,
        target_speed=0.5,
        max_accel=0.03,
        obstacle_map=_DummyObstacleMap(),
        **env,
    )
    with pytest.raises(TrajectoryBuildError, match=r"install_scripts/ompl_rrt\.sh"):
        builder.build(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [],
            "replan_rrt_star",
            (1.0, 0.0, 0.0),
            True,
            rrt_star_options=_rrt_star_options(),
        )

    executor = GuidanceExecutor(
        _DummyTf(),
        _DummySetpointPublisher(),
        _DummyCheckpointPublisher(),
        *_make_clock(),
        logger,
        target_speed=0.5,
        max_accel=0.03,
        obstacle_map=_DummyObstacleMap(),
        **env,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=ExecutionRequest.from_kwargs(
            face_travel=True,
            pre_align=False,
            align_at_arrival=False,
            global_planner="straight",
            trajectory_tracking_mode="replan_rrt_star",
        ),
    )
    assert status == STATUS_PLANNING_FAILED
    assert any("install_scripts/ompl_rrt.sh" in err for err in logger.errors)


def test_fast_avoidance_and_custom_profiles_work_without_ompl(monkeypatch):
    pytest.importorskip("sobits_intball2_gnc_cpp")
    _block_ompl(monkeypatch)
    env = _envelope_kwargs()

    class _FakeNode:
        def __init__(self, values):
            self._values = values

        def get_parameter(self, name):
            return SimpleNamespace(value=self._values[name])

    cases = [
        ("fast", {}),
        ("avoidance", {"global_planner": "straight", "minco_obstacle_avoidance": False}),
        ("custom", {
            "attitude_reference_mode": "fixed",
            "global_planner": "straight",
            "trajectory_tracking_mode": "static_min_snap",
            "pre_align": False,
            "align_at_arrival": False,
        }),
        ("custom", {
            "attitude_reference_mode": "fixed",
            "global_planner": "straight",
            "trajectory_tracking_mode": "static_minco",
            "pre_align": False,
            "align_at_arrival": False,
        }),
    ]
    for profile_name, extra in cases:
        values = dict(GUIDANCE_PARAM_DEFAULTS)
        values["guidance.motion_profile"] = profile_name
        values.update({"guidance." + k: v for k, v in extra.items()})
        overrides = tuple(extra.keys()) if profile_name != "custom" else ()
        profile, attitude_mode, kwargs = goal_motion_profile(_FakeNode(values), overrides=overrides)
        assert profile in MOTION_PROFILES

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
        # Disable align loops in this pure unit test (tf holds fixed orientation).
        kwargs["pre_align"] = False
        kwargs["align_at_arrival"] = False
        status = executor.execute(
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            feedback_cb=lambda *a: None,
            is_cancel_requested=lambda: False,
            request=ExecutionRequest.from_kwargs(
                face_travel=attitude_mode == "face_travel",
                attitude_mode=attitude_mode,
                **kwargs,
            ),
        )
        assert status == STATUS_SUCCESS, (
            f"profile={profile_name} mode={kwargs['trajectory_tracking_mode']} failed without OMPL"
        )
        assert pub.calls

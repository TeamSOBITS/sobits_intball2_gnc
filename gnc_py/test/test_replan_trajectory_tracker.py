"""Unit tests for ReplanTrajectoryTracker with a fake planner (no C++ solve)."""
from types import SimpleNamespace

import numpy as np
import pytest

from sobits_intball2_gnc.guidance.executor.planning_context import PlanningContext
from sobits_intball2_gnc.guidance.executor.tracker_builder import (
    TrackerBuilder,
    TrajectoryBuildError,
)
from sobits_intball2_gnc.guidance.trajectory_tracking import replan_trajectory_tracker as rt
from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlanError

GOAL = np.array([2.0, 0.0, 0.0])


class LineTraj:
    """Constant-velocity segment from ``p0`` for ``duration`` seconds."""

    def __init__(self, p0, v, duration):
        self.p0, self.v, self.duration = np.asarray(p0, float), np.asarray(v, float), float(duration)

    def sample(self, t):
        t = float(np.clip(t, 0.0, self.duration))
        return self.p0 + self.v * t, self.v.copy(), np.zeros(3)

    def sample_many(self, times):
        rows = [self.sample(t) for t in times]
        return tuple(np.array([r[k] for r in rows]) for k in range(3))


def make_plan(p0, v, duration, reaches_goal=False, reused=False, replan_failure=False):
    return SimpleNamespace(trajectory=LineTraj(p0, v, duration), reaches_goal=reaches_goal,
                           reused=reused, replan_failure=replan_failure, info={"solve_s": 0.01})


class FakePlanner:
    """Plans a 0.1 m/s line toward GOAL from the given start; records the calls."""

    def __init__(self, errors=()):
        self.calls = []
        self.errors = list(errors)
        self.grid = "grid0"

    def plan(self, p0, v0, static_points, depth_points, active=None, t_active=0.0):
        self.calls.append((np.asarray(p0, float).copy(), np.asarray(v0, float).copy(),
                           active, t_active))
        if self.errors:
            err = self.errors.pop(0)
            if err == "raise":
                raise LocalPlanError("no feasible plan")
            if err == "fallback":
                # Like GcopterLocalPlanner: the active trajectory's tail from t_active on.
                old = active.trajectory
                tail = LineTraj(old.sample(t_active)[0], old.v, old.duration - t_active)
                return SimpleNamespace(trajectory=tail, reaches_goal=active.reaches_goal,
                                       reused=False, replan_failure=True, info={})
        p0 = np.asarray(p0, float)
        dist = float(np.linalg.norm(GOAL - p0))
        return make_plan(p0, (GOAL - p0) / max(dist, 1e-9) * 0.1, dist / 0.1, reaches_goal=True)


class FakeMap:
    def __init__(self):
        self.static_points = np.zeros((0, 3))
        self.sensor_fresh_fn = None

    def depth_occupied_cells(self):
        return []


class Pose:
    def __init__(self, p):
        self.p, self.fresh = np.asarray(p, float), True

    def __call__(self):
        return self.p, np.array([0.0, 0.0, 0.0, 1.0]), 0.0


def make_tracker(planner, pose, async_replan=False, obstacle_map=None):
    return rt.ReplanTrajectoryTracker(
        pose.p, GOAL, pose_fn=pose, tf_fresh_fn=lambda stamp: pose.fresh,
        q0=np.array([0.0, 0.0, 0.0, 1.0]), planner=planner,
        obstacle_map=obstacle_map or FakeMap(), replan_period=1.0,
        goal_facing_hold_m=0.3, path_facing_max_rate_deg=20.0, async_replan=async_replan)


def test_initial_plan_is_followed_and_duration_is_open_until_goal():
    planner, pose = FakePlanner(), Pose([0.0, 0.0, 0.0])
    tracker = make_tracker(planner, pose)
    p, v, a, q = tracker.sample(0.0)
    assert np.allclose(p, [0.0, 0.0, 0.0])
    assert np.allclose(v, [0.1, 0.0, 0.0])
    p, v, _, _ = tracker.sample(0.5)
    assert np.allclose(p, [0.05, 0.0, 0.0])
    assert tracker.total_duration == np.inf
    assert len(tracker.path) >= 2


def test_replans_each_period_from_measured_pose_and_reference_velocity():
    planner, pose = FakePlanner(), Pose([0.0, 0.0, 0.0])
    tracker = make_tracker(planner, pose)
    tracker.sample(0.0)
    pose.p = np.array([0.08, 0.02, 0.0])
    tracker.sample(0.5)
    assert len(planner.calls) == 1
    tracker.sample(1.0)
    assert len(planner.calls) == 2
    p_start, v_start, active, t_active = planner.calls[1]
    assert np.allclose(p_start, [0.08, 0.02, 0.0])
    assert np.allclose(planner.calls[0][1], 0.0)  # the initial plan starts at rest
    assert np.allclose(v_start, [0.1, 0.0, 0.0])  # the reference velocity, not a TF estimate
    assert active is not None and t_active == pytest.approx(1.0)
    assert tracker.last_replan_occurred
    # The adopted plan starts at the replan time from the measured position.
    p, _, _, _ = tracker.sample(1.0)
    assert np.allclose(p, [0.08, 0.02, 0.0])


def test_async_replan_is_timed_from_its_start_state():
    created = []

    class ManualThread:
        def __init__(self, target, args=(), daemon=None):
            self.target, self.args, self.done = target, args, False
            created.append(self)

        def start(self):
            pass

        def is_alive(self):
            return not self.done

        def finish(self):
            self.target(*self.args)
            self.done = True

    planner, pose = FakePlanner(), Pose([0.0, 0.0, 0.0])
    tracker = make_tracker(planner, pose, async_replan=True)
    original = rt.threading.Thread
    rt.threading.Thread = ManualThread
    try:
        tracker.sample(0.0)
        pose.p = np.array([0.1, 0.05, 0.0])
        tracker.sample(1.0)
        assert len(created) == 1
        created[0].finish()
        p, _, _, _ = tracker.sample(1.2)
    finally:
        rt.threading.Thread = original
    assert tracker.last_replan_lag_seconds == pytest.approx(0.2)
    # 0.2 s into the new plan, not at its start.
    assert np.linalg.norm(p - np.array([0.1, 0.05, 0.0])) == pytest.approx(0.02, abs=1e-6)


def test_stale_tf_holds_last_setpoint_with_zero_velocity():
    planner, pose = FakePlanner(), Pose([0.0, 0.0, 0.0])
    tracker = make_tracker(planner, pose)
    p_before, _, _, _ = tracker.sample(0.5)
    pose.fresh = False
    p, v, a, _ = tracker.sample(0.6)
    assert np.allclose(p, p_before)
    assert np.allclose(v, 0.0) and np.allclose(a, 0.0)


def test_stale_depth_sensor_holds():
    planner, pose = FakePlanner(), Pose([0.0, 0.0, 0.0])
    obstacle_map = FakeMap()
    tracker = make_tracker(planner, pose, obstacle_map=obstacle_map)
    p_before, _, _, _ = tracker.sample(0.5)
    obstacle_map.sensor_fresh_fn = lambda: False
    p, v, _, _ = tracker.sample(0.6)
    assert np.allclose(p, p_before) and np.allclose(v, 0.0)


def test_replan_fallback_keeps_trajectory_and_is_reported():
    planner, pose = FakePlanner(), Pose([0.0, 0.0, 0.0])
    tracker = make_tracker(planner, pose)
    planner.errors = ["fallback"]
    tracker.sample(0.0)
    tracker.sample(1.0)
    assert tracker.fallback_events == ["replan_failure"]
    assert tracker.failed is None
    p, _, _, _ = tracker.sample(1.5)
    assert np.allclose(p, [0.15, 0.0, 0.0])


def test_replan_error_fails_and_holds_measured_position():
    planner, pose = FakePlanner(), Pose([0.0, 0.0, 0.0])
    tracker = make_tracker(planner, pose)
    tracker.sample(0.0)
    planner.errors = ["raise"]
    pose.p = np.array([0.09, 0.0, 0.0])
    p, v, _, _ = tracker.sample(1.0)
    assert tracker.failed is not None and tracker.replanning_stopped
    assert np.allclose(p, [0.09, 0.0, 0.0]) and np.allclose(v, 0.0)


def test_initial_plan_error_raises():
    with pytest.raises(LocalPlanError):
        make_tracker(FakePlanner(errors=["raise"]), Pose([0.0, 0.0, 0.0]))


def test_goal_reached_sets_total_duration_and_stops_replanning():
    planner, pose = FakePlanner(), Pose([1.95, 0.0, 0.0])
    tracker = make_tracker(planner, pose)
    tracker.sample(0.0)
    p, v, _, _ = tracker.sample(0.6)  # the 0.05 m plan lasts 0.5 s
    assert np.allclose(p, GOAL) and np.allclose(v, 0.0)
    assert tracker.total_duration == pytest.approx(0.6)
    calls = len(planner.calls)
    tracker.sample(3.0)
    assert len(planner.calls) == calls


def _ctx(**kw):
    base = dict(p0=np.zeros(3), q0=np.array([0.0, 0.0, 0.0, 1.0]), p_target=GOAL,
                reference_route=[np.zeros(3), GOAL],
                obstacle_map=SimpleNamespace(uses_depth=True),
                wrench_envelope=(np.eye(6), np.ones(6)), mass=3.2, inertia=0.0136,
                attitude_mode="face_travel")
    base.update(kw)
    return PlanningContext(**base)


@pytest.mark.parametrize("mode", ["replan_gcopter", "replan_gusto", "replan_ct_scvx", "replan_corridor_qp", "replan_astrobee_qp"])
@pytest.mark.parametrize("kw, msg", [
    ({"attitude_mode": "fixed"}, "face_travel"),
    ({"attitude_mode": "look_at"}, "face_travel"),
    ({"reference_route": None}, "global_planner=astar"),
    ({"obstacle_map": SimpleNamespace(uses_depth=False)}, "obstacle_source=depth"),
    ({"obstacle_map": None}, "obstacle_source=depth"),
])
def test_builder_rejects_unsupported_conditions(mode, kw, msg):
    builder = TrackerBuilder(None, None, None, 0.15, 0.05, 0.3, None, 3.2, 0.0136)
    with pytest.raises(TrajectoryBuildError, match=msg):
        builder.build_from_context(mode, _ctx(**kw), {})


def test_sample_quat_and_t_now_hooks_when_supported():
    q_custom = np.array([0.0, 0.0, np.sin(np.pi / 4.0), np.cos(np.pi / 4.0)])
    t_now_calls = []

    class QuatPlanner(FakePlanner):
        def plan(self, p0, v0, static_points, depth_points, active=None, t_active=0.0, t_now=None):
            t_now_calls.append(t_now)
            plan = super().plan(p0, v0, static_points, depth_points, active=active, t_active=t_active)
            plan.sample_quat = lambda _tau: q_custom.copy()
            return plan

    planner, pose = QuatPlanner(), Pose([0.0, 0.0, 0.0])
    tracker = make_tracker(planner, pose)
    _, _, _, q0 = tracker.sample(0.0)
    assert np.allclose(q0, q_custom)
    _, _, _, q1 = tracker.sample(1.0)
    assert np.allclose(q1, q_custom)
    assert t_now_calls == [0.0, 1.0]


@pytest.mark.parametrize("kw, msg", [
    ({"attitude_mode": "fixed"}, "face_travel"),
    ({"reference_route": None}, "global_planner=astar"),
    ({"obstacle_map": SimpleNamespace(uses_depth=False)}, "obstacle_source=depth"),
    ({"obstacle_map": None}, "obstacle_source=depth"),
])
def test_builder_rejects_unsupported_conditions_dynus(kw, msg):
    builder = TrackerBuilder(None, None, None, 0.15, 0.05, 0.3, None, 3.2, 0.0136)
    with pytest.raises(TrajectoryBuildError, match=msg):
        builder.build_from_context("replan_dynus", _ctx(**kw), {})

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


@pytest.mark.parametrize("mode", ["replan_gcopter", "replan_gusto", "replan_scvx"])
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


@pytest.mark.parametrize("exc_cls, exc_msg", [
    (ValueError, "non-finite corridor plane"),
    (RuntimeError, "OSQP C++ workspace failure"),
])
def test_async_background_non_local_plan_error_does_not_crash_sample(exc_cls, exc_msg):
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

    class CrashingPlanner(FakePlanner):
        def plan(self, p0, v0, static_points, depth_points, active=None, t_active=0.0):
            if active is not None:
                raise exc_cls(exc_msg)
            return super().plan(p0, v0, static_points, depth_points, active=active, t_active=t_active)

    planner, pose = CrashingPlanner(), Pose([0.0, 0.0, 0.0])
    tracker = make_tracker(planner, pose, async_replan=True)
    original = rt.threading.Thread
    rt.threading.Thread = ManualThread
    try:
        tracker.sample(0.0)
        tracker.sample(1.0)
        assert len(created) == 1
        created[0].finish()
        # Must NOT raise AttributeError in _adopt(); must transition cleanly to failed+hold.
        p, v, a, _ = tracker.sample(1.1)
    finally:
        rt.threading.Thread = original

    assert tracker.failed is not None
    assert exc_cls.__name__ in tracker.failed
    assert exc_msg in tracker.failed
    assert tracker.replanning_stopped
    assert tracker.fallback_events == [("plan_error", f"{exc_cls.__name__}: {exc_msg}")]
    assert np.allclose(v, 0.0) and np.allclose(a, 0.0)


def test_primary_failure_propagates_e2e_to_guidance_executor_log():
    import re
    from sobits_intball2_gnc.guidance.executor.guidance_executor import (
        GuidanceExecutor,
        STATUS_SUCCESS,
    )

    detail_msg = "qp status=primal_infeasible factor=1.25 budget_left=0.010s final=False"

    class DetailFallbackPlanner(FakePlanner):
        def plan(self, p0, v0, static_points, depth_points, active=None, t_active=0.0):
            if active is not None and self.errors:
                self.errors.pop(0)
                old = active.trajectory
                tail = LineTraj(old.sample(t_active)[0], old.v, max(0.05, old.duration - t_active))
                return SimpleNamespace(
                    trajectory=tail,
                    reaches_goal=True,
                    reused=False,
                    replan_failure=True,
                    info={"primary_failure": detail_msg},
                )
            return super().plan(p0, v0, static_points, depth_points, active=active, t_active=t_active)

    pose = Pose([1.85, 0.0, 0.0])
    planner = DetailFallbackPlanner()
    tracker = make_tracker(planner, pose, async_replan=False)
    planner.errors = ["fallback"]

    now = [0.0]
    infos = []

    class _Log:
        def info(self, msg):
            infos.append(msg)

        def warn(self, msg):
            infos.append(msg)

        def error(self, msg):
            infos.append(msg)

    class _Tf:
        def get_pose(self):
            return (GOAL.copy(), np.array([0.0, 0.0, 0.0, 1.0]), now[0])

    class _Pub:
        def publish(self, *args, **kwargs):
            pass

    def _spin(dt):
        now[0] += dt

    executor = GuidanceExecutor(
        _Tf(), _Pub(), _Pub(),
        clock_seconds_fn=lambda: now[0],
        spin_fn=_spin,
        logger=_Log(),
        rate=10.0,
        align_pos_tolerance_m=0.05,
        align_pos_settle_time=0.1,
        align_pos_timeout=2.0,
    )
    status = executor._run_trajectory(
        tracker, GOAL, feedback_cb=lambda *a: None, is_cancel_requested=lambda: False
    )
    assert status == STATUS_SUCCESS
    assert tracker.fallback_events == [("replan_failure", detail_msg)]

    # Verify exact shared log contract with eval/gazebo/recording/log_scan.py
    fallback_re = re.compile(
        r"replanning: (?:fallback|stopped re-planning for the rest of this goal) "
        r"\(reason=(\w+)\)(?: \[([^\]]*)\])?"
    )
    matches = [fallback_re.search(line) for line in infos]
    matches = [m for m in matches if m is not None]
    assert len(matches) == 1
    assert matches[0].group(1) == "replan_failure"
    assert matches[0].group(2) == detail_msg


def test_fallback_events_bounded_with_monotonic_counter():
    planner, pose = FakePlanner(), Pose([0.0, 0.0, 0.0])
    tracker = rt.ReplanTrajectoryTracker(
        pose.p, GOAL, pose_fn=pose, tf_fresh_fn=lambda _s: True,
        q0=np.array([0.0, 0.0, 0.0, 1.0]), planner=planner,
        obstacle_map=FakeMap(), replan_period=1.0,
        async_replan=False, max_fallback_events=3,
    )
    for i in range(5):
        tracker._record_fallback("replan_failure", f"err_{i}")
    assert tracker.fallback_event_count == 5
    assert len(tracker.fallback_events) == 3
    assert tracker.fallback_events == [
        ("replan_failure", "err_2"),
        ("replan_failure", "err_3"),
        ("replan_failure", "err_4"),
    ]


def _yaw_quat(psi):
    return np.array([0.0, 0.0, np.sin(0.5 * psi), np.cos(0.5 * psi)], dtype=float)


class _RotatingQuatPlan:
    def __init__(self, duration=5.0, omega_z=0.15, sign_flip_after=None, yaw_offset=0.0, reaches_goal=True):
        self.duration = duration
        self.omega_z = omega_z
        self.sign_flip_after = sign_flip_after
        self.yaw_offset = yaw_offset
        self.reaches_goal = reaches_goal
        self.reused = False
        self.replan_failure = False
        self.info = {"mode": "test"}
        self.trajectory = self

    def sample(self, tau):
        tau_c = float(np.clip(tau, 0.0, self.duration))
        return np.array([0.1 * tau_c, 0.0, 0.0]), np.array([0.1, 0.0, 0.0]), np.zeros(3)

    def sample_quat(self, tau):
        tau_c = float(np.clip(tau, 0.0, self.duration))
        q = _yaw_quat(self.yaw_offset + self.omega_z * tau_c)
        if self.sign_flip_after is not None and tau_c >= self.sign_flip_after:
            q = -q
        return q


class _SeqPlanner:
    def __init__(self, plans):
        self._plans = list(plans)
        self._idx = 0
        self.grid = None

    def plan(self, p, v, static, depth, active=None, t_active=0.0):
        item = self._plans[min(self._idx, len(self._plans) - 1)]
        self._idx += 1
        if isinstance(item, Exception):
            raise item
        return item


def test_replan_tracker_omega_des_accuracy_and_antipodal_sign_flip():
    omega_z = 0.15
    plan = _RotatingQuatPlan(duration=5.0, omega_z=omega_z, sign_flip_after=0.15)
    pose = Pose([0.0, 0.0, 0.0])
    tracker = rt.ReplanTrajectoryTracker(
        pose.p, GOAL, pose_fn=pose, tf_fresh_fn=lambda _s: True,
        q0=_yaw_quat(0.0), planner=_SeqPlanner([plan]),
        obstacle_map=FakeMap(), replan_period=10.0,
        path_facing_max_rate_deg=20.0, async_replan=False,
    )
    # First sample: dt == 0 -> zero-division guard returns zero omega_des
    tracker.sample(0.0)
    assert np.allclose(tracker.last_body_angular[0], np.zeros(3), atol=1e-12)

    # Repeated timestamp (dt == 0) -> zero-division guard
    tracker.sample(0.0)
    assert np.allclose(tracker.last_body_angular[0], np.zeros(3), atol=1e-12)

    # Smooth rotation step
    tracker.sample(0.1)
    assert np.allclose(tracker.last_body_angular[0], [0.0, 0.0, omega_z], atol=1e-4)

    # Across antipodal quaternion sign flip (q -> -q at tau >= 0.15): still smooth omega_z, no pi/dt spike
    tracker.sample(0.2)
    assert np.allclose(tracker.last_body_angular[0], [0.0, 0.0, omega_z], atol=1e-4)


def test_replan_tracker_omega_des_plan_switch_clamp():
    plan1 = _RotatingQuatPlan(duration=5.0, omega_z=0.10, yaw_offset=0.0)
    # Replan jumps yaw by 90 deg instantly
    plan2 = _RotatingQuatPlan(duration=5.0, omega_z=0.10, yaw_offset=np.pi / 2.0)
    pose = Pose([0.0, 0.0, 0.0])
    max_rate_deg = 20.0
    tracker = rt.ReplanTrajectoryTracker(
        pose.p, GOAL, pose_fn=pose, tf_fresh_fn=lambda _s: True,
        q0=_yaw_quat(0.0), planner=_SeqPlanner([plan1, plan2]),
        obstacle_map=FakeMap(), replan_period=0.5,
        path_facing_max_rate_deg=max_rate_deg, async_replan=False,
    )
    tracker.sample(0.0)
    tracker.sample(0.48)
    # Plan switch occurs at t=0.50 (dt=0.02s, jump ~90 deg -> raw ~78 rad/s)
    tracker.sample(0.50)
    omega = tracker.last_body_angular[0]
    assert np.all(np.isfinite(omega))
    assert np.linalg.norm(omega) <= np.radians(max_rate_deg) + 1e-9
    assert np.linalg.norm(omega) == pytest.approx(np.radians(max_rate_deg), rel=1e-4)


def test_replan_tracker_omega_des_zero_clear_on_played_out_stale_and_failed():
    plan = _RotatingQuatPlan(duration=0.5, omega_z=0.15, reaches_goal=True)
    pose = Pose([0.0, 0.0, 0.0])
    fresh = [True]
    tracker = rt.ReplanTrajectoryTracker(
        pose.p, GOAL, pose_fn=pose, tf_fresh_fn=lambda _s: fresh[0],
        q0=_yaw_quat(0.0), planner=_SeqPlanner([plan, rt.LocalPlanError("boom")]),
        obstacle_map=FakeMap(), replan_period=0.3,
        path_facing_max_rate_deg=20.0, async_replan=False,
    )
    tracker.sample(0.0)
    tracker.sample(0.1)
    assert np.linalg.norm(tracker.last_body_angular[0]) > 0.1

    # Stale TF -> zero-clear
    fresh[0] = False
    tracker.sample(0.2)
    assert np.allclose(tracker.last_body_angular[0], np.zeros(3), atol=1e-12)

    # Fresh again -> non-zero
    fresh[0] = True
    tracker.sample(0.25)
    assert np.linalg.norm(tracker.last_body_angular[0]) > 0.05

    # Replan failure at t=0.35 -> failed -> zero-clear
    tracker.sample(0.35)
    assert tracker.failed is not None
    assert np.allclose(tracker.last_body_angular[0], np.zeros(3), atol=1e-12)

    # Played-out trajectory -> zero-clear
    plan_short = _RotatingQuatPlan(duration=0.2, omega_z=0.15, reaches_goal=True)
    tracker2 = rt.ReplanTrajectoryTracker(
        pose.p, GOAL, pose_fn=pose, tf_fresh_fn=lambda _s: True,
        q0=_yaw_quat(0.0), planner=_SeqPlanner([plan_short]),
        obstacle_map=FakeMap(), replan_period=10.0,
        path_facing_max_rate_deg=20.0, async_replan=False,
    )
    tracker2.sample(0.0)
    tracker2.sample(0.1)
    assert np.linalg.norm(tracker2.last_body_angular[0]) > 0.1
    tracker2.sample(0.25)  # played_out (tau >= 0.2)
    assert np.allclose(tracker2.last_body_angular[0], np.zeros(3), atol=1e-12)


def test_single_replan_failure_continues_replanning_and_recovers():
    """H-4: A single replan_failure=True continues replanning and resets on recovery."""
    planner, pose = FakePlanner(), Pose([0.0, 0.0, 0.0])
    tracker = rt.ReplanTrajectoryTracker(
        pose.p, GOAL, pose_fn=pose, tf_fresh_fn=lambda _s: True,
        q0=np.array([0.0, 0.0, 0.0, 1.0]), planner=planner,
        obstacle_map=FakeMap(), replan_period=1.0, async_replan=False,
        max_consecutive_failures=3,
    )
    tracker.sample(0.0)
    planner.errors = ["fallback"]
    tracker.sample(1.0)
    assert tracker.failed is None
    assert tracker._consecutive_replan_failures == 1

    # Next replan succeeds -> consecutive failure counter resets
    tracker.sample(2.0)
    assert tracker.failed is None
    assert tracker._consecutive_replan_failures == 0


def test_consecutive_replan_failures_abort_at_limit_and_timeout():
    """H-4: Abort only when consecutive failures reach limit or timeout."""
    planner, pose = FakePlanner(), Pose([0.0, 0.0, 0.0])
    tracker = rt.ReplanTrajectoryTracker(
        pose.p, GOAL, pose_fn=pose, tf_fresh_fn=lambda _s: True,
        q0=np.array([0.0, 0.0, 0.0, 1.0]), planner=planner,
        obstacle_map=FakeMap(), replan_period=1.0, async_replan=False,
        max_consecutive_failures=3, replan_failure_timeout_s=None,
    )
    tracker.sample(0.0)
    planner.errors = ["fallback", "fallback", "fallback"]
    tracker.sample(1.0)
    assert tracker.failed is None
    tracker.sample(2.0)
    assert tracker.failed is None
    tracker.sample(3.0)
    assert tracker.failed is not None and tracker.replanning_stopped

    # Timeout-based abort
    planner2, pose2 = FakePlanner(), Pose([0.0, 0.0, 0.0])
    tracker2 = rt.ReplanTrajectoryTracker(
        pose2.p, GOAL, pose_fn=pose2, tf_fresh_fn=lambda _s: True,
        q0=np.array([0.0, 0.0, 0.0, 1.0]), planner=planner2,
        obstacle_map=FakeMap(), replan_period=1.0, async_replan=False,
        max_consecutive_failures=None, replan_failure_timeout_s=1.5,
    )
    tracker2.sample(0.0)
    planner2.errors = ["fallback", "fallback", "fallback"]
    tracker2.sample(1.0)
    assert tracker2.failed is None  # elapsed=0.0
    tracker2.sample(2.0)
    assert tracker2.failed is None  # elapsed=1.0 < 1.5
    tracker2.sample(3.0)
    assert tracker2.failed is not None  # elapsed=2.0 >= 1.5


def test_default_replan_tracker_never_aborts_on_nonfatal_replan_failures():
    """High-3: Default tracker has consecutive-failure limits disabled (None)."""
    planner, pose = FakePlanner(), Pose([0.0, 0.0, 0.0])
    tracker = rt.ReplanTrajectoryTracker(
        pose.p, GOAL, pose_fn=pose, tf_fresh_fn=lambda _s: True,
        q0=np.array([0.0, 0.0, 0.0, 1.0]), planner=planner,
        obstacle_map=FakeMap(), replan_period=1.0, async_replan=False,
    )
    assert tracker._max_consecutive_failures is None
    assert tracker._replan_failure_timeout_s is None
    tracker.sample(0.0)
    planner.errors = ["fallback"] * 25
    for k in range(1, 26):
        tracker.sample(float(k))
    assert tracker.failed is None
    assert not tracker.replanning_stopped


def test_replan_tracker_skips_abort_counter_when_has_valid_tail():
    """High-3: replan_failure with has_valid_tail=True does not count toward hold-stop abort."""
    init_plan = make_plan([0.0, 0.0, 0.0], [0.1, 0.0, 0.0], 10.0)
    tail_plan = make_plan([0.0, 0.0, 0.0], [0.1, 0.0, 0.0], 10.0, replan_failure=True)
    tail_plan.info["has_valid_tail"] = True
    hold_plan = make_plan([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.5, replan_failure=True)
    hold_plan.info["has_valid_tail"] = False
    pose = Pose([0.0, 0.0, 0.0])
    planner = _SeqPlanner([init_plan, tail_plan, tail_plan, tail_plan, hold_plan, hold_plan])
    tracker = rt.ReplanTrajectoryTracker(
        pose.p, GOAL, pose_fn=pose, tf_fresh_fn=lambda _s: True,
        q0=np.array([0.0, 0.0, 0.0, 1.0]), planner=planner,
        obstacle_map=FakeMap(), replan_period=1.0, async_replan=False,
        max_consecutive_failures=2, replan_failure_timeout_s=10.0,
    )
    tracker.sample(0.0)
    # 3 valid-tail fallbacks must not abort
    for t in (1.0, 2.0, 3.0):
        tracker.sample(t)
        assert tracker.failed is None
        assert tracker._consecutive_replan_failures == 0
    # 2 hold-stop fallbacks (has_valid_tail=False) abort at limit=2
    tracker.sample(4.0)
    assert tracker.failed is None
    tracker.sample(5.0)
    assert tracker.failed is not None


def test_tracker_builder_sets_consecutive_failure_limit_only_for_gcopter(monkeypatch):
    """High-3: TrackerBuilder enables 5/10s abort only for replan_gcopter, not gusto/scvx."""
    pytest.importorskip("sobits_intball2_gnc_cpp")
    import sobits_intball2_gnc.guidance.executor.tracker_builder as tb

    captured = {}

    class _FakePlanner:
        def __init__(self, *args, **kwargs):
            self.grid = None

        def plan(self, *args, **kwargs):
            return make_plan([0.0, 0.0, 0.0], [0.1, 0.0, 0.0], 5.0)

    class _SpyTracker:
        def __init__(self, *args, **kwargs):
            captured[captured["current_mode"]] = (
                kwargs.get("max_consecutive_failures"),
                kwargs.get("replan_failure_timeout_s"),
            )
            self.last_replan_solve_seconds = 0.01

    monkeypatch.setattr(tb, "_load_gcopter_planner", lambda: _FakePlanner)
    monkeypatch.setattr(tb, "_load_gusto_planner", lambda: _FakePlanner)
    monkeypatch.setattr(tb, "_load_scvx_planner", lambda: _FakePlanner)
    monkeypatch.setattr(rt, "ReplanTrajectoryTracker", _SpyTracker)

    class _DummyObsMap:
        uses_depth = True
        grid = object()
        depth_bounds = ([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
        inflation = 0.2

        def add_listener(self, _fn):
            pass

    class _DummyLogger:
        def info(self, _msg):
            pass

    builder = tb.TrackerBuilder(
        tf_client=type("TF", (), {"get_pose": lambda self: (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), 1.0)})(),
        tf_fresh_fn=lambda _s: True,
        logger=_DummyLogger(),
        target_speed=0.15,
        max_accel=0.03,
        max_angular_rate=0.5,
        wrench_envelope=(np.vstack([np.eye(3), -np.eye(3)]), np.ones(6) * 0.2),
        mass=3.216,
        inertia=0.0136,
        obstacle_map=_DummyObsMap(),
    )
    ctx = builder.make_context(
        p0=[0.0, 0.0, 0.0],
        q0=[0.0, 0.0, 0.0, 1.0],
        p_target=[2.0, 0.0, 0.0],
        reference_route=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        attitude_mode="face_travel",
    )
    for mode in ("replan_gcopter", "replan_gusto", "replan_scvx"):
        captured["current_mode"] = mode
        builder.build_from_context(mode, ctx, {})

    assert captured["replan_gcopter"] == (5, 10.0)
    assert captured["replan_gusto"] == (None, None)
    assert captured["replan_scvx"] == (None, None)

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

    from sobits_intball2_gnc.guidance.executor import replan_local_builders as rlb
    monkeypatch.setattr(rlb, "_load_gcopter_planner", lambda: _FakePlanner)
    monkeypatch.setattr(rlb, "_load_gusto_planner", lambda: _FakePlanner)
    monkeypatch.setattr(rlb, "_load_scvx_planner", lambda: _FakePlanner)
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


def test_gatekeeper_depth_ttl_hold_refcount_symmetry():
    from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import ReplanTrajectoryTracker
    import contextlib
    from sobits_intball2_gnc.guidance.safety import (
        GatekeeperState,
        SafetyGatekeeper,
        SafetyGatekeeperConfig,
    )
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_trajectory import (
        GcopterTrajectory,
    )

    class _CountingMap:
        def __init__(self):
            self.static_points = np.zeros((0, 3), dtype=float)
            self.static_esdf = None
            self.grid = None
            self.depth_pts = np.zeros((0, 3), dtype=float)
            self.hold_count = 0
            self.hold_calls = 0
            self.resume_calls = 0

        def depth_occupied_cells(self):
            return self.depth_pts

        @contextlib.contextmanager
        def hold_depth_ttl(self, now_s=None):
            self.hold_count += 1
            self.hold_calls += 1
            try:
                yield
            finally:
                self.hold_count -= 1
                self.resume_calls += 1

    class _SimplePlan:
        def __init__(self, p0):
            coeffs = np.zeros((1, 3, 6), dtype=float)
            coeffs[0, :, 0] = np.asarray(p0, dtype=float)
            coeffs[0, 0, 1] = 0.05
            self.trajectory = GcopterTrajectory(coeffs, np.array([10.0], dtype=float))
            self.reaches_goal = False
            self.replan_failure = False
            self.reused = False
            self.info = {"solve_s": 0.01}

    class _SimplePlanner:
        grid = None

        def plan(self, p, v, static, depth, active=None, t_active=0.0):
            return _SimplePlan(p)

    omap = _CountingMap()
    cfg = SafetyGatekeeperConfig(
        enabled=True,
        robot_radius_m=0.10,
        human_hard_floor_m=0.12,
        safe_hold_resume_m=0.33,
        backup_stop_resume_s=0.2,
    )
    gk = SafetyGatekeeper(cfg)
    pos = np.array([0.0, 0.0, 0.0])
    tracker = ReplanTrajectoryTracker(
        pos,
        np.array([5.0, 0.0, 0.0]),
        lambda: (pos.copy(), np.array([0.0, 0.0, 0.0, 1.0]), 1.0),
        lambda _s: True,
        np.array([0.0, 0.0, 0.0, 1.0]),
        _SimplePlanner(),
        omap,
        replan_period=5.0,
        async_replan=False,
        safety_gatekeeper=gk,
    )
    tracker.sample(0.0)
    assert gk.state == GatekeeperState.NOMINAL
    assert omap.hold_count == 0

    omap.depth_pts = np.array([[0.25, 0.0, 0.0]], dtype=float)
    tracker.sample(0.1)
    assert gk.state in (GatekeeperState.BACKUP_STOP, GatekeeperState.EMERGENCY_BRAKE)
    assert omap.hold_count == 1

    tracker.sample(0.2)
    tracker.sample(0.3)
    assert omap.hold_count == 1
    assert omap.hold_calls == 1

    omap.depth_pts = np.zeros((0, 3), dtype=float)
    resume_k = None
    for k in range(4, 25):
        tracker.sample(0.1 * k)
        if gk.state == GatekeeperState.NOMINAL:
            resume_k = k
            break
    assert gk.state == GatekeeperState.NOMINAL
    assert resume_k is not None
    # P1-a: TTL hold remains active while awaiting post-recovery replan
    assert omap.hold_count == 1
    # Next tick runs the synchronous post-recovery replan and releases TTL hold
    tracker.sample(0.1 * (resume_k + 1))
    assert omap.hold_count == 0
    assert omap.hold_calls == omap.resume_calls == 1

    omap.depth_pts = np.array([[0.05, 0.0, 0.0]], dtype=float)
    tracker.sample(3.0)
    assert gk.state == GatekeeperState.EMERGENCY_BRAKE
    assert omap.hold_count == 1

    gk.reset()
    assert gk.state == GatekeeperState.NOMINAL
    assert omap.hold_count == 0
    assert omap.hold_calls == omap.resume_calls == 2

    tracker.close()
    assert omap.hold_count == 0
    assert omap.hold_calls == omap.resume_calls == 2


def test_nominal_recovery_holds_position_without_jump_until_new_replan():
    from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import ReplanTrajectoryTracker
    import threading
    from sobits_intball2_gnc.guidance.safety import (
        GatekeeperState,
        SafetyGatekeeper,
        SafetyGatekeeperConfig,
    )
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_trajectory import (
        GcopterTrajectory,
    )

    replan_gate = threading.Event()
    replan_started = threading.Event()

    class _Plan:
        def __init__(self, p0, vx):
            coeffs = np.zeros((1, 3, 6), dtype=float)
            coeffs[0, :, 0] = np.asarray(p0, dtype=float)
            coeffs[0, 0, 1] = float(vx)
            self.trajectory = GcopterTrajectory(coeffs, np.array([10.0], dtype=float))
            self.reaches_goal = False
            self.replan_failure = False
            self.reused = False
            self.info = {"solve_s": 0.02}

    class _GatedPlanner:
        grid = None

        def __init__(self):
            self.calls = 0

        def plan(self, p, v, static, depth, active=None, t_active=0.0):
            self.calls += 1
            if self.calls == 1:
                return _Plan(np.array([0.0, 0.0, 0.0]), 0.10)
            replan_started.set()
            replan_gate.wait(timeout=2.0)
            return _Plan(p, 0.08)

    class _Map:
        static_points = np.zeros((0, 3), dtype=float)
        static_esdf = None
        grid = None

        def __init__(self):
            self.depth_pts = np.zeros((0, 3), dtype=float)

        def depth_occupied_cells(self):
            return self.depth_pts

    omap = _Map()
    cfg = SafetyGatekeeperConfig(
        enabled=True,
        robot_radius_m=0.10,
        human_hard_floor_m=0.12,
        safe_hold_resume_m=0.33,
        backup_stop_resume_s=0.1,
    )
    gk = SafetyGatekeeper(cfg)
    cur_pos = np.array([0.0, 0.0, 0.0])
    planner = _GatedPlanner()
    tracker = ReplanTrajectoryTracker(
        cur_pos,
        np.array([5.0, 0.0, 0.0]),
        lambda: (cur_pos.copy(), np.array([0.0, 0.0, 0.0, 1.0]), 1.0),
        lambda _s: True,
        np.array([0.0, 0.0, 0.0, 1.0]),
        planner,
        omap,
        replan_period=5.0,
        async_replan=True,
        safety_gatekeeper=gk,
    )

    tracker.sample(0.0)
    cur_pos[:] = np.array([0.0, 0.60, 0.0])
    omap.depth_pts = np.array([[0.05, 0.60, 0.0]], dtype=float)
    p_eb, v_eb, a_eb, _ = tracker.sample(0.1)
    assert gk.state == GatekeeperState.EMERGENCY_BRAKE
    np.testing.assert_allclose(p_eb, np.array([0.0, 0.60, 0.0]), atol=1e-6)

    omap.depth_pts = np.zeros((0, 3), dtype=float)
    t_now = 0.2
    recovered = False
    for _ in range(15):
        p_rec, v_rec, a_rec, _ = tracker.sample(t_now)
        assert float(np.linalg.norm(p_rec - p_eb)) < 1e-6
        np.testing.assert_allclose(v_rec, np.zeros(3), atol=1e-9)
        np.testing.assert_allclose(a_rec, np.zeros(3), atol=1e-9)
        if gk.state == GatekeeperState.NOMINAL:
            recovered = True
            break
        t_now += 0.1
    assert recovered

    t_now += 0.02
    p_wait, v_wait, a_wait, _ = tracker.sample(t_now)
    assert replan_started.wait(timeout=1.0)
    assert float(np.linalg.norm(p_wait - p_eb)) < 1e-6
    np.testing.assert_allclose(v_wait, np.zeros(3), atol=1e-9)

    replan_gate.set()
    tracker._pending_thread.join(timeout=2.0)
    t_now += 0.02
    p_new, v_new, _, _ = tracker.sample(t_now)
    assert tracker.last_replan_occurred is True
    assert float(np.linalg.norm(p_new - p_eb)) < 0.05
    assert v_new[0] > 0.05
    tracker.close()


def test_post_recovery_hold_aborts_on_repeated_replan_failure_with_valid_tail():
    """Major 1: post-recovery hold exits cleanly even with has_valid_tail=True and max_consecutive_failures=None."""
    from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import ReplanTrajectoryTracker
    from sobits_intball2_gnc.guidance.safety import (
        GatekeeperState,
        SafetyGatekeeper,
        SafetyGatekeeperConfig,
    )
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_trajectory import GcopterTrajectory

    class _Plan:
        def __init__(self, p0, vx, replan_failure=False, has_valid_tail=False):
            coeffs = np.zeros((1, 3, 6), dtype=float)
            coeffs[0, :, 0] = np.asarray(p0, dtype=float)
            coeffs[0, 0, 1] = float(vx)
            self.trajectory = GcopterTrajectory(coeffs, np.array([10.0], dtype=float))
            self.reaches_goal = False
            self.replan_failure = replan_failure
            self.reused = False
            self.info = {
                "solve_s": 0.01,
                "has_valid_tail": has_valid_tail,
                "error": "simulated_replan_failure" if replan_failure else None,
            }

    class _FailingAfterInitPlanner:
        grid = None
        def __init__(self):
            self.calls = 0
        def plan(self, p, v, static, depth, active=None, t_active=0.0):
            self.calls += 1
            if self.calls == 1:
                return _Plan(np.array([0.0, 0.0, 0.0]), 0.10)
            return _Plan(p, 0.0, replan_failure=True, has_valid_tail=True)

    class _Map:
        static_points = np.zeros((0, 3), dtype=float)
        static_esdf = None
        grid = None
        def __init__(self):
            self.depth_pts = np.zeros((0, 3), dtype=float)
        def depth_occupied_cells(self):
            return self.depth_pts

    omap = _Map()
    gk = SafetyGatekeeper(
        SafetyGatekeeperConfig(
            enabled=True, robot_radius_m=0.10, human_hard_floor_m=0.12,
            safe_hold_resume_m=0.33, backup_stop_resume_s=0.1,
        )
    )
    cur_pos = np.array([0.0, 0.0, 0.0])
    tracker = ReplanTrajectoryTracker(
        cur_pos, np.array([5.0, 0.0, 0.0]),
        lambda: (cur_pos.copy(), np.array([0.0, 0.0, 0.0, 1.0]), 1.0),
        lambda _s: True, np.array([0.0, 0.0, 0.0, 1.0]),
        _FailingAfterInitPlanner(), omap,
        replan_period=0.5, async_replan=False,
        max_consecutive_failures=None, replan_failure_timeout_s=None,
        safety_gatekeeper=gk, post_recovery_timeout_s=2.0, post_recovery_max_failures=2,
    )
    tracker.sample(0.0)
    cur_pos[:] = np.array([0.0, 0.60, 0.0])
    omap.depth_pts = np.array([[0.05, 0.60, 0.0]], dtype=float)
    tracker.sample(0.1)
    assert gk.state == GatekeeperState.EMERGENCY_BRAKE

    omap.depth_pts = np.zeros((0, 3), dtype=float)
    t_now = 0.2
    for _ in range(15):
        tracker.sample(t_now)
        if gk.state == GatekeeperState.NOMINAL:
            break
        t_now += 0.1
    assert gk.state == GatekeeperState.NOMINAL
    assert tracker._awaiting_post_recovery_replan is True

    tracker.sample(t_now + 0.05)
    assert tracker.failed is None
    assert tracker._awaiting_post_recovery_replan is True
    tracker.sample(t_now + 0.60)
    assert tracker.failed is not None
    assert tracker._awaiting_post_recovery_replan is False
    tracker.close()


def test_post_recovery_hold_passes_none_active_and_ignores_reused_until_timeout():
    """Major 2 + Major 1: post-recovery replan passes active=None, t_active=0.0, p=_p_hold, keeps hold on reused, then times out."""
    from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import ReplanTrajectoryTracker
    from sobits_intball2_gnc.guidance.safety import (
        GatekeeperState, SafetyGatekeeper, SafetyGatekeeperConfig,
    )
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_trajectory import GcopterTrajectory

    class _Plan:
        def __init__(self, p0, vx, reused=False):
            coeffs = np.zeros((1, 3, 6), dtype=float)
            coeffs[0, :, 0] = np.asarray(p0, dtype=float)
            coeffs[0, 0, 1] = float(vx)
            self.trajectory = GcopterTrajectory(coeffs, np.array([10.0], dtype=float))
            self.reaches_goal = False
            self.replan_failure = False
            self.reused = reused
            self.info = {"solve_s": 0.01}

    seen_calls = []

    class _ReusingPlanner:
        grid = None
        def plan(self, p, v, static, depth, active=None, t_active=0.0):
            seen_calls.append((np.asarray(p, dtype=float).copy(), active, float(t_active)))
            if len(seen_calls) == 1:
                return _Plan(np.array([0.0, 0.0, 0.0]), 0.10, reused=False)
            return _Plan(np.array([0.0, 0.0, 0.0]), 0.10, reused=True)

    class _Map:
        static_points = np.zeros((0, 3), dtype=float)
        static_esdf = None
        grid = None
        def __init__(self):
            self.depth_pts = np.zeros((0, 3), dtype=float)
        def depth_occupied_cells(self):
            return self.depth_pts

    omap = _Map()
    gk = SafetyGatekeeper(
        SafetyGatekeeperConfig(
            enabled=True, robot_radius_m=0.10, human_hard_floor_m=0.12,
            safe_hold_resume_m=0.33, backup_stop_resume_s=0.1,
        )
    )
    cur_pos = np.array([0.0, 0.0, 0.0])
    tracker = ReplanTrajectoryTracker(
        cur_pos, np.array([5.0, 0.0, 0.0]),
        lambda: (cur_pos.copy(), np.array([0.0, 0.0, 0.0, 1.0]), 1.0),
        lambda _s: True, np.array([0.0, 0.0, 0.0, 1.0]),
        _ReusingPlanner(), omap,
        replan_period=0.5, async_replan=False,
        safety_gatekeeper=gk, post_recovery_timeout_s=1.0,
    )
    tracker.sample(0.0)
    cur_pos[:] = np.array([0.0, 0.60, 0.0])
    omap.depth_pts = np.array([[0.05, 0.60, 0.0]], dtype=float)
    p_eb, _, _, _ = tracker.sample(0.1)
    assert gk.state == GatekeeperState.EMERGENCY_BRAKE

    omap.depth_pts = np.zeros((0, 3), dtype=float)
    t_now = 0.2
    for _ in range(15):
        tracker.sample(t_now)
        if gk.state == GatekeeperState.NOMINAL:
            break
        t_now += 0.1
    assert gk.state == GatekeeperState.NOMINAL
    assert tracker._awaiting_post_recovery_replan is True

    cur_pos[:] = np.array([0.02, 0.62, 0.0])
    p_after_reused, v_after_reused, _, _ = tracker.sample(t_now + 0.1)
    assert len(seen_calls) >= 2
    p_arg, active_arg, t_act_arg = seen_calls[-1]
    np.testing.assert_allclose(p_arg, p_eb, atol=1e-6)
    assert active_arg is None
    assert t_act_arg == pytest.approx(0.0)
    assert tracker._awaiting_post_recovery_replan is True
    np.testing.assert_allclose(p_after_reused, p_eb, atol=1e-6)
    np.testing.assert_allclose(v_after_reused, np.zeros(3), atol=1e-9)

    tracker.sample(t_now + 1.1)
    assert tracker.failed is not None
    assert "timed out" in tracker.failed
    assert tracker._awaiting_post_recovery_replan is False
    tracker.close()


def test_tracker_close_unregisters_gatekeeper_reset_callback():
    """Minor 4: closing trackers unregisters their reset callbacks so callbacks do not accumulate."""
    from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import ReplanTrajectoryTracker
    from sobits_intball2_gnc.guidance.safety import (
        SafetyGatekeeper, SafetyGatekeeperConfig,
    )
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_trajectory import GcopterTrajectory

    class _Plan:
        def __init__(self):
            coeffs = np.zeros((1, 3, 6), dtype=float)
            self.trajectory = GcopterTrajectory(coeffs, np.array([5.0], dtype=float))
            self.reaches_goal = False
            self.replan_failure = False
            self.reused = False
            self.info = {"solve_s": 0.01}

    class _Planner:
        grid = None
        def plan(self, p, v, static, depth, active=None, t_active=0.0):
            return _Plan()

    class _Map:
        static_points = np.zeros((0, 3), dtype=float)
        static_esdf = None
        grid = None
        def depth_occupied_cells(self):
            return np.zeros((0, 3), dtype=float)

    gk = SafetyGatekeeper(SafetyGatekeeperConfig(enabled=True))
    assert len(gk._reset_callbacks) == 0
    for _ in range(3):
        tr = ReplanTrajectoryTracker(
            np.zeros(3), np.array([1.0, 0.0, 0.0]),
            lambda: (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), 1.0),
            lambda _s: True, np.array([0.0, 0.0, 0.0, 1.0]),
            _Planner(), _Map(), replan_period=1.0, async_replan=False, safety_gatekeeper=gk,
        )
        assert len(gk._reset_callbacks) == 1
        tr.close()
        assert len(gk._reset_callbacks) == 0
    gk.close()
    gk.close()


def test_goal_reached_backup_stop_recovery_continues_goal_tracking_without_failure():
    """Post-goal BACKUP_STOP->NOMINAL recovery skips post-recovery hold and does not time out after 3s."""
    from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import ReplanTrajectoryTracker
    from sobits_intball2_gnc.guidance.safety import (
        GatekeeperState, SafetyGatekeeper, SafetyGatekeeperConfig,
    )
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_trajectory import GcopterTrajectory

    goal = np.array([1.0, 0.0, 0.0], dtype=float)

    class _GoalPlan:
        def __init__(self):
            coeffs = np.zeros((1, 3, 6), dtype=float)
            coeffs[0, :, 0] = goal
            self.trajectory = GcopterTrajectory(coeffs, np.array([0.2], dtype=float))
            self.reaches_goal = True
            self.replan_failure = False
            self.reused = False
            self.info = {"solve_s": 0.01}

    class _Planner:
        grid = None
        def plan(self, p, v, static, depth, active=None, t_active=0.0):
            return _GoalPlan()

    class _Map:
        static_points = np.zeros((0, 3), dtype=float)
        static_esdf = None
        grid = None
        def __init__(self):
            self.depth_pts = np.zeros((0, 3), dtype=float)
        def depth_occupied_cells(self):
            return self.depth_pts

    omap = _Map()
    gk = SafetyGatekeeper(
        SafetyGatekeeperConfig(
            enabled=True, robot_radius_m=0.10, human_hard_floor_m=0.12,
            safe_hold_resume_m=0.33, backup_stop_resume_s=0.1,
        )
    )
    cur_pos = goal.copy()
    tracker = ReplanTrajectoryTracker(
        cur_pos, goal,
        lambda: (cur_pos.copy(), np.array([0.0, 0.0, 0.0, 1.0]), 1.0),
        lambda _s: True, np.array([0.0, 0.0, 0.0, 1.0]),
        _Planner(), omap, replan_period=0.5, async_replan=False,
        safety_gatekeeper=gk, post_recovery_timeout_s=3.0,
    )
    tracker.sample(0.0)
    tracker.sample(0.3)
    assert tracker._goal_reached_t is not None

    omap.depth_pts = np.array([[1.20, 0.0, 0.0]], dtype=float)
    tracker.sample(0.4)
    assert gk.state in (GatekeeperState.BACKUP_STOP, GatekeeperState.EMERGENCY_BRAKE)

    omap.depth_pts = np.zeros((0, 3), dtype=float)
    t_now = 0.5
    for _ in range(20):
        tracker.sample(t_now)
        if gk.state == GatekeeperState.NOMINAL:
            break
        t_now += 0.1
    assert gk.state == GatekeeperState.NOMINAL
    assert tracker._awaiting_post_recovery_replan is False

    p_after, v_after, a_after, _ = tracker.sample(t_now + 3.5)
    assert tracker.failed is None
    assert tracker._awaiting_post_recovery_replan is False
    np.testing.assert_allclose(p_after, goal, atol=1e-6)
    np.testing.assert_allclose(v_after, np.zeros(3), atol=1e-9)
    np.testing.assert_allclose(a_after, np.zeros(3), atol=1e-9)
    tracker.close()


def test_post_recovery_ignores_pre_recovery_async_failure():
    """Failures from async replan jobs started before recovery do not count toward the new hold."""
    from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import (
        LocalPlanError, ReplanTrajectoryTracker,
    )
    from sobits_intball2_gnc.guidance.safety import (
        GatekeeperState, SafetyGatekeeper, SafetyGatekeeperConfig,
    )
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_trajectory import GcopterTrajectory

    class _Plan:
        def __init__(self, replan_failure=False):
            coeffs = np.zeros((1, 3, 6), dtype=float)
            self.trajectory = GcopterTrajectory(coeffs, np.array([5.0], dtype=float))
            self.reaches_goal = False
            self.replan_failure = replan_failure
            self.reused = False
            self.info = {"solve_s": 0.01, "error": "stale_fail"}

    class _Planner:
        grid = None
        def plan(self, p, v, static, depth, active=None, t_active=0.0):
            return _Plan(replan_failure=False)

    class _Map:
        static_points = np.zeros((0, 3), dtype=float)
        static_esdf = None
        grid = None
        def __init__(self):
            self.depth_pts = np.zeros((0, 3), dtype=float)
        def depth_occupied_cells(self):
            return self.depth_pts

    omap = _Map()
    gk = SafetyGatekeeper(
        SafetyGatekeeperConfig(
            enabled=True, robot_radius_m=0.10, human_hard_floor_m=0.12,
            safe_hold_resume_m=0.33, backup_stop_resume_s=0.1,
        )
    )
    cur_pos = np.array([0.0, 0.0, 0.0])
    tracker = ReplanTrajectoryTracker(
        cur_pos, np.array([5.0, 0.0, 0.0]),
        lambda: (cur_pos.copy(), np.array([0.0, 0.0, 0.0, 1.0]), 1.0),
        lambda _s: True, np.array([0.0, 0.0, 0.0, 1.0]),
        _Planner(), omap, replan_period=10.0, async_replan=False,
        safety_gatekeeper=gk, post_recovery_max_failures=1, post_recovery_timeout_s=3.0,
    )
    tracker.sample(0.0)
    omap.depth_pts = np.array([[0.05, 0.0, 0.0]], dtype=float)
    tracker.sample(0.5)
    assert gk.state == GatekeeperState.EMERGENCY_BRAKE

    omap.depth_pts = np.zeros((0, 3), dtype=float)
    t_now = 0.6
    for _ in range(15):
        tracker.sample(t_now)
        if gk.state == GatekeeperState.NOMINAL:
            break
        t_now += 0.1
    assert gk.state == GatekeeperState.NOMINAL
    assert tracker._awaiting_post_recovery_replan is True
    t_rec = tracker._post_recovery_t
    assert t_rec is not None

    tracker._adopt(LocalPlanError("pre-recovery plan error"), t_rec - 0.4, 0.5, "async")
    assert tracker._post_recovery_failures == 0
    assert tracker.failed is None
    assert tracker._awaiting_post_recovery_replan is True

    tracker._adopt(_Plan(replan_failure=True), t_rec - 0.1, 0.2, "async")
    assert tracker._post_recovery_failures == 0
    assert tracker.failed is None
    assert tracker._awaiting_post_recovery_replan is True

    tracker._adopt(LocalPlanError("post-recovery plan error"), t_rec + 0.05, 0.05, "async")
    assert tracker.failed is not None
    assert "post-recovery plan error" in tracker.failed
    assert tracker._awaiting_post_recovery_replan is False
    tracker.close()


def test_vision_backup_preserves_yaw_in_replan_tracker():
    """When Gatekeeper triggers vision_backup, ReplanTrajectoryTracker holds yaw and zero angular rate."""
    from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import ReplanTrajectoryTracker
    from sobits_intball2_gnc.guidance.safety import (
        GatekeeperState,
        SafetyGatekeeper,
        SafetyGatekeeperConfig,
    )
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_trajectory import GcopterTrajectory

    class _Plan:
        def __init__(self, p0, vx, replan_failure=False):
            coeffs = np.zeros((1, 3, 6), dtype=float)
            coeffs[0, :, 0] = np.asarray(p0, dtype=float)
            coeffs[0, 0, 1] = float(vx)
            self.trajectory = GcopterTrajectory(coeffs, np.array([10.0], dtype=float))
            self.reaches_goal = False
            self.replan_failure = replan_failure
            self.reused = False
            self.info = {"solve_s": 0.01, "has_valid_tail": False}

    class _FailOnSecondPlanner:
        grid = None
        def __init__(self):
            self.calls = 0
        def plan(self, p, v, static, depth, active=None, t_active=0.0):
            self.calls += 1
            if self.calls == 1:
                return _Plan(np.array([0.0, 0.0, 0.0]), 0.10, replan_failure=False)
            return _Plan(p, 0.0, replan_failure=True)

    class _Map:
        static_points = np.zeros((0, 3), dtype=float)
        static_esdf = None
        grid = None
        def depth_occupied_cells(self):
            return np.zeros((0, 3), dtype=float)

    gk = SafetyGatekeeper(SafetyGatekeeperConfig(enabled=True, monitor_rate_hz=10.0))
    cur_pos = np.array([0.0, 0.0, 0.0])
    q_init = np.array([0.0, 0.0, 0.0, 1.0])
    tracker = ReplanTrajectoryTracker(
        cur_pos, np.array([5.0, 0.0, 0.0]),
        lambda: (cur_pos.copy(), q_init.copy(), 1.0),
        lambda _s: True, q_init.copy(),
        _FailOnSecondPlanner(), _Map(),
        replan_period=1.0, async_replan=False,
        safety_gatekeeper=gk,
    )
    # Build forward history over [0.0, 0.8]
    for i in range(5):
        cur_pos[:] = np.array([i * 0.02, 0.0, 0.0])
        tracker.sample(i * 0.2)
    # Trigger replan failure at t=1.0 -> vision_backup
    cur_pos[:] = np.array([0.10, 0.0, 0.0])
    p_ref, v_ref, a_ref, q_ref = tracker.sample(1.0)
    assert gk.state == GatekeeperState.BACKUP_STOP
    assert gk._vision_backup_active is True
    # Sample mid-backup where velocity is negative (-x): yaw must stay equal to q_init!
    p_mid, v_mid, _, q_mid = tracker.sample(1.5)
    assert v_mid[0] < 0.0
    assert np.allclose(q_mid, q_init, atol=1e-6)
    assert np.allclose(tracker.last_body_angular[0], np.zeros(3), atol=1e-9)
    tracker.close()


def test_replan_failure_fallback_does_not_set_last_replan_occurred():
    """Fallback trajectory with replan_failure=True must keep last_replan_occurred=False."""
    planner, pose = FakePlanner(), Pose([0.0, 0.0, 0.0])
    tracker = make_tracker(planner, pose)
    tracker.sample(0.0)

    # First, a successful new plan sets last_replan_occurred=True.
    tracker.sample(1.0)
    assert tracker.last_replan_occurred is True

    # Next, a new fallback plan with replan_failure=True (reused=False) must NOT set it.
    planner.errors = ["fallback"]
    tracker.sample(2.0)
    assert tracker.last_replan_occurred is False
    assert tracker.fallback_events == ["replan_failure"]


def test_force_no_reuse_local_plan_error_preserves_active_and_marks_replan_failed():
    """Forced no-reuse replan raising LocalPlanError must fall back without aborting."""
    planner, pose = FakePlanner(), Pose([0.0, 0.0, 0.0])
    tracker = make_tracker(planner, pose)
    tracker.sample(0.0)
    initial_active = tracker._active

    tracker._braking_limiter.force_replan_no_reuse = True
    planner.errors = ["raise"]
    p, _, _, _ = tracker.sample(1.0)
    assert tracker.failed is None
    assert not tracker.replanning_stopped
    assert tracker._active is initial_active
    assert tracker._last_replan_failed is True
    assert tracker.fallback_events == [("plan_error", "no feasible plan")]
    assert np.allclose(p, [0.1, 0.0, 0.0])


def test_pillar5_low_speed_startup_lookahead_yaw():
    """Pillar 5: when ||v_ref|| < 0.05 m/s, use 0.5s lookahead dp if ||dp|| > 0.1m, else hold attitude."""
    from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import (
        LOW_SPEED_YAW_LOOKAHEAD_S,
        LOW_SPEED_YAW_MIN_DISP_M,
        LOW_SPEED_YAW_SPEED_THRESH_MPS,
        ReplanTrajectoryTracker,
    )

    assert LOW_SPEED_YAW_LOOKAHEAD_S == pytest.approx(0.5)
    assert LOW_SPEED_YAW_MIN_DISP_M == pytest.approx(0.1)
    assert LOW_SPEED_YAW_SPEED_THRESH_MPS == pytest.approx(0.05)

    class _AcceleratingTraj:
        def __init__(self, direction, accel_scale):
            self.duration = 5.0
            self._dir = np.asarray(direction, dtype=float)
            self._dir /= np.linalg.norm(self._dir)
            self._accel = float(accel_scale)

        def sample(self, t):
            t_c = float(np.clip(t, 0.0, self.duration))
            p = self._dir * (0.5 * self._accel * t_c * t_c)
            v = self._dir * (self._accel * t_c)
            a = self._dir * self._accel
            return p, v, a

    class _StaticPlanner:
        def __init__(self, traj):
            self._traj = traj

        def plan(self, _p, _v, _static, _depth, active=None, t_active=0.0):
            return SimpleNamespace(
                trajectory=self._traj, reaches_goal=True, replan_failure=False, reused=False, info={},
            )

    class _EmptyMap:
        static_points = np.zeros((0, 3), dtype=float)
        static_esdf = None
        def latest_depth_points(self):
            return np.zeros((0, 3), dtype=float)
        def depth_occupied_cells(self):
            return np.zeros((0, 3), dtype=float)

    q0 = np.array([0.0, 0.0, 0.0, 1.0])  # facing +X

    # 1. ||v_ref|| < 0.05 and ||p(0.5) - p(0)|| = 0.5 * 1.2 * 0.25 = 0.15 m > 0.1 m -> turns toward +Y.
    traj_fast_startup = _AcceleratingTraj([0.0, 1.0, 0.0], accel_scale=1.2)
    tracker_turn = ReplanTrajectoryTracker(
        np.zeros(3), np.array([0.0, 3.0, 0.0]),
        lambda: (np.zeros(3), q0.copy(), 1.0), lambda _s: True, q0.copy(),
        _StaticPlanner(traj_fast_startup), _EmptyMap(),
        replan_period=10.0, async_replan=False, path_facing_max_rate_deg=90.0,
    )
    heading = tracker_turn._heading_aligner.intended_travel_direction(traj_fast_startup, 0.0, np.zeros(3), np.array([0.01, 0.0, 0.0]))
    np.testing.assert_allclose(heading, [0.0, 1.0, 0.0], atol=1e-6)
    tracker_turn.sample(0.0)
    _p, _v, _a, q_cmd = tracker_turn.sample(0.02)
    assert abs(q_cmd[2]) > 1e-4  # yawed toward +Y

    # 2. ||v_ref|| < 0.05 and ||p(0.5) - p(0)|| = 0.5 * 0.1 * 0.25 = 0.0125 m <= 0.1 m -> holds q0.
    traj_tiny_noise = _AcceleratingTraj([0.0, 1.0, 0.0], accel_scale=0.1)
    tracker_hold = ReplanTrajectoryTracker(
        np.zeros(3), np.array([0.0, 3.0, 0.0]),
        lambda: (np.zeros(3), q0.copy(), 1.0), lambda _s: True, q0.copy(),
        _StaticPlanner(traj_tiny_noise), _EmptyMap(),
        replan_period=10.0, async_replan=False, path_facing_max_rate_deg=90.0,
    )
    assert tracker_hold._heading_aligner.low_speed_lookahead_dir(traj_tiny_noise, 0.0, np.zeros(3)) is None
    # Pillar 2 multi-horizon/goal fallback stays active in intended_travel_direction:
    np.testing.assert_allclose(
        tracker_hold._heading_aligner.intended_travel_direction(traj_tiny_noise, 0.0, np.zeros(3), np.array([0.0, 0.02, 0.0])),
        [0.0, 1.0, 0.0],
        atol=1e-6,
    )
    tracker_hold.sample(0.0)
    _p, _v, _a, q_hold = tracker_hold.sample(0.02)
    np.testing.assert_allclose(q_hold, q0, atol=1e-9)


def test_pillar5_low_speed_yaw_boundaries_fov_scaling_and_nan_safety():
    """M-4: boundaries, Pillar 2 FOV at 0.03 m/s, smooth_low_speed_heading scaling, NaN safety."""
    from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import (
        LOW_SPEED_YAW_LOOKAHEAD_S,
        ReplanTrajectoryTracker,
    )

    class _EmptyMap:
        def depth_occupied(self, _pt):
            return False
        def latest_depth_points(self):
            return np.zeros((0, 3), dtype=float)
        def depth_occupied_cells(self):
            return np.zeros((0, 3), dtype=float)
        @property
        def static_points(self):
            return np.zeros((0, 3), dtype=float)

    class _StaticPlanner:
        def __init__(self, traj):
            self._traj = traj
        def plan(self, *_args, **_kwargs):
            return SimpleNamespace(
                trajectory=self._traj, reaches_goal=True, reused=False, replan_failure=False, info={"solve_s": 0.01}
            )

    q0 = np.array([0.0, 0.0, 0.0, 1.0])

    # 1. Steady 0.03 m/s along +Y: lookahead disp over 0.5 s is 0.015 m <= 0.1 m,
    #    yet Pillar 2 intended_travel_direction preserves multi-horizon/goal fallback -> FOV alignment active!
    traj_003 = LineTraj([0.0, 0.0, 0.0], [0.0, 0.03, 0.0], 20.0)
    tracker_fov = ReplanTrajectoryTracker(
        np.zeros(3), np.array([0.0, 3.0, 0.0]),
        lambda: (np.zeros(3), q0.copy(), 1.0), lambda _s: True, q0.copy(),
        _StaticPlanner(traj_003), _EmptyMap(),
        replan_period=10.0, async_replan=False, path_facing_max_rate_deg=90.0,
        fov_alignment_enabled=True, fov_alignment_max_angle_deg=30.0, fov_alignment_min_speed_mps=0.01,
    )
    intended = tracker_fov._heading_aligner.intended_travel_direction(traj_003, 0.0, np.zeros(3), np.array([0.0, 0.03, 0.0]))
    np.testing.assert_allclose(intended, [0.0, 1.0, 0.0], atol=1e-6)
    tracker_fov.sample(0.0)
    _p, _v, _a, q_fov = tracker_fov.sample(0.05)
    assert abs(q_fov[2]) > 1e-4  # FOV alignment turned toward +Y

    # 2. Boundary checks: v_norm=0.05 uses v_ref; v_norm=0.049 uses lookahead if ||dp|| > 0.10.
    traj_disp_11 = LineTraj([0.0, 0.0, 0.0], [0.0, 0.22, 0.0], 10.0)  # 0.5s disp = 0.11m > 0.10m
    np.testing.assert_allclose(
        tracker_fov._heading_aligner.intended_travel_direction(traj_disp_11, 0.0, np.zeros(3), np.array([0.05, 0.0, 0.0])),
        [1.0, 0.0, 0.0],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        tracker_fov._heading_aligner.intended_travel_direction(traj_disp_11, 0.0, np.zeros(3), np.array([0.049, 0.0, 0.0])),
        [0.0, 1.0, 0.0],
        atol=1e-6,
    )

    # 3. smooth_low_speed_heading effective-speed scaling: dp / LOW_SPEED_YAW_LOOKAHEAD_S vs unit vector.
    #    At ||dp|| = 0.15 m -> v_eff = 0.30 m/s; compare against a unit-speed tracker (1.0 m/s).
    class _DispTraj:
        duration = 10.0
        def __init__(self, disp):
            self._disp = np.asarray(disp, dtype=float)
        def sample(self, t):
            if t <= 0.0:
                return np.zeros(3), np.zeros(3), np.zeros(3)
            return self._disp.copy(), np.zeros(3), np.zeros(3)

    tracker_smooth_slow = ReplanTrajectoryTracker(
        np.zeros(3), np.array([0.0, 3.0, 0.0]),
        lambda: (np.zeros(3), q0.copy(), 1.0), lambda _s: True, q0.copy(),
        _StaticPlanner(_DispTraj([0.0, 0.12, 0.0])), _EmptyMap(),
        replan_period=10.0, async_replan=False, path_facing_max_rate_deg=90.0,
        smooth_low_speed_heading=True,
    )
    dp = tracker_smooth_slow._heading_aligner.low_speed_lookahead_disp(_DispTraj([0.0, 0.12, 0.0]), 0.0, np.zeros(3))
    assert dp is not None
    v_eff = dp / LOW_SPEED_YAW_LOOKAHEAD_S
    np.testing.assert_allclose(v_eff, [0.0, 0.24, 0.0], atol=1e-9)

    # 4. NaN/Inf safety on v_ref, p_curr, p_probe.
    assert tracker_fov._heading_aligner.intended_travel_direction(traj_003, 0.0, np.zeros(3), np.array([np.nan, 0.0, 0.0])) is None
    assert tracker_fov._heading_aligner.low_speed_lookahead_disp(traj_003, 0.0, np.array([np.inf, 0.0, 0.0])) is None
    nan_traj = _DispTraj([np.nan, 0.0, 0.0])
    assert tracker_fov._heading_aligner.low_speed_lookahead_disp(nan_traj, 0.0, np.zeros(3)) is None


def test_p1a_departure_look_before_moving_and_ttl_hold_delay():
    import contextlib
    from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import ReplanTrajectoryTracker
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_trajectory import GcopterTrajectory

    class _MockGrid:
        def __init__(self):
            self.known_free = False
        def visible_free_distance(self, origin, direction, max_range, stop_at_unknown=True, *args):
            return float(max_range) if self.known_free else 0.0

    class _MockMap:
        def __init__(self):
            self.static_points = np.zeros((0, 3), dtype=float)
            self.static_esdf = None
            self.grid = _MockGrid()
            self.last_depth_stamp = 1.0
            self.hold_count = 0
        def depth_occupied_cells(self):
            return np.zeros((0, 3), dtype=float)
        @contextlib.contextmanager
        def hold_depth_ttl(self, now_s=None):
            self.hold_count += 1
            try:
                yield
            finally:
                self.hold_count -= 1

    class _Plan:
        def __init__(self, p0):
            coeffs = np.zeros((1, 3, 6), dtype=float)
            coeffs[0, :, 0] = np.asarray(p0, dtype=float)
            coeffs[0, 0, 1] = 0.2
            self.trajectory = GcopterTrajectory(coeffs, np.array([10.0], dtype=float))
            self.reaches_goal = False
            self.replan_failure = False
            self.reused = False
            self.info = {"solve_s": 0.01}

    class _Planner:
        grid = None
        def plan(self, p, v, static, depth, active=None, t_active=0.0):
            return _Plan(p)

    omap = _MockMap()
    pos = np.array([0.0, 0.0, 0.0])
    q_back = np.array([0.0, 0.0, 1.0, 0.0], dtype=float)
    tracker = ReplanTrajectoryTracker(
        pos, np.array([5.0, 0.0, 0.0]),
        lambda: (pos.copy(), q_back.copy(), 1.0), lambda _s: True,
        q_back, _Planner(), omap, replan_period=5.0,
        path_facing_max_rate_deg=90.0, async_replan=False,
    )
    _, v1, _, _ = tracker.sample(0.1)
    assert tracker.last_departure_look_active is True
    assert np.allclose(v1, 0.0)
    assert omap.hold_count == 1
    t_now = 0.2
    for _ in range(25):
        tracker.sample(t_now)
        t_now += 0.1
        if tracker._fov_aligner.departure_look_aligned_t is not None:
            break
    assert tracker._fov_aligner.departure_look_aligned_t is not None
    assert omap.hold_count == 1
    _, v_wait, _, _ = tracker.sample(t_now)
    t_now += 0.1
    assert tracker.last_departure_look_active is True
    assert np.allclose(v_wait, 0.0)
    omap.last_depth_stamp = 2.0
    omap.grid.known_free = True
    _, v_go, _, _ = tracker.sample(t_now)
    t_now += 0.1
    assert tracker.last_departure_look_active is False
    assert omap.hold_count == 0
    assert float(np.linalg.norm(v_go)) > 0.1
    omap.grid.known_free = False
    _, v_cruise, _, _ = tracker.sample(t_now)
    assert tracker.last_departure_look_active is False
    assert float(np.linalg.norm(v_cruise)) > 0.1


def test_item3_post_recovery_hard_floor_wait_recovers_without_abort():
    from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import ReplanTrajectoryTracker
    from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlanError
    from sobits_intball2_gnc.guidance.safety import (
        GatekeeperState, SafetyGatekeeper, SafetyGatekeeperConfig,
    )
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_trajectory import GcopterTrajectory

    class _Map:
        def __init__(self):
            self.static_points = np.zeros((0, 3), dtype=float)
            self.static_esdf = None
            self.grid = None
            self.depth_pts = np.zeros((0, 3), dtype=float)
        def depth_occupied_cells(self):
            return self.depth_pts

    class _Plan:
        def __init__(self, p0):
            coeffs = np.zeros((1, 3, 6), dtype=float)
            coeffs[0, :, 0] = np.asarray(p0, dtype=float)
            coeffs[0, 0, 1] = 0.05
            self.trajectory = GcopterTrajectory(coeffs, np.array([10.0], dtype=float))
            self.reaches_goal = False
            self.replan_failure = False
            self.reused = False
            self.info = {"solve_s": 0.01}

    class _GhostPlanner:
        grid = None
        def __init__(self):
            self.ghost_active = False
        def plan(self, p, v, static, depth, active=None, t_active=0.0):
            if self.ghost_active:
                raise LocalPlanError("relaxation breached layer hard_floor_m")
            return _Plan(p)

    omap = _Map()
    planner = _GhostPlanner()
    gk = SafetyGatekeeper(SafetyGatekeeperConfig(
        enabled=True, robot_radius_m=0.10, human_hard_floor_m=0.09,
        safe_hold_resume_m=0.145, backup_stop_resume_s=0.2,
        vision_backup_max_count=0, max_retreat_attempts=0,
    ))
    pos = np.array([0.0, 0.0, 0.0])
    tracker = ReplanTrajectoryTracker(
        pos, np.array([5.0, 0.0, 0.0]),
        lambda: (pos.copy(), np.array([0.0, 0.0, 0.0, 1.0]), 1.0), lambda _s: True,
        np.array([0.0, 0.0, 0.0, 1.0]), planner, omap, replan_period=0.5,
        async_replan=False, safety_gatekeeper=gk,
        post_recovery_timeout_s=2.0, post_recovery_max_failures=3,
        post_recovery_hard_floor_wait_s=5.0,
    )
    tracker.sample(0.0)
    omap.depth_pts = np.array([[0.05, 0.0, 0.0]], dtype=float)
    tracker.sample(0.1)
    assert gk.state == GatekeeperState.EMERGENCY_BRAKE
    omap.depth_pts = np.zeros((0, 3), dtype=float)
    planner.ghost_active = True
    t_now = 0.2
    for _ in range(15):
        tracker.sample(t_now)
        t_now += 0.1
        if gk.state == GatekeeperState.NOMINAL:
            break
    assert gk.state == GatekeeperState.NOMINAL
    assert tracker._awaiting_post_recovery_replan is True
    for _ in range(25):
        tracker.sample(t_now)
        t_now += 0.1
    assert tracker._post_recovery_failures >= 4
    assert tracker.failed is None
    assert tracker._awaiting_post_recovery_replan is True
    planner.ghost_active = False
    for _ in range(10):
        tracker.sample(t_now)
        t_now += 0.1
        if not tracker._awaiting_post_recovery_replan:
            break
    assert tracker.failed is None
    assert tracker._awaiting_post_recovery_replan is False


def _make_safe_hold_tracker(
    planner,
    *,
    safe_hold_max_duration_s=2.0,
    max_consecutive_failures=2,
    replan_failure_timeout_s=0.5,
    replan_period=0.2,
):
    from sobits_intball2_gnc.guidance.safety import (
        SafetyGatekeeper, SafetyGatekeeperConfig,
    )
    from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import (
        ReplanTrajectoryTracker,
    )

    class _Map:
        def __init__(self):
            self.static_points = np.zeros((0, 3), dtype=float)
            self.static_esdf = None
            self.grid = None
            self.depth_pts = np.zeros((0, 3), dtype=float)

        def depth_occupied_cells(self):
            return self.depth_pts

    omap = _Map()
    gk = SafetyGatekeeper(SafetyGatekeeperConfig(
        enabled=True, robot_radius_m=0.10, human_hard_floor_m=0.09,
        safe_hold_resume_m=0.145, backup_stop_resume_s=0.2,
        vision_backup_max_count=0, max_retreat_attempts=0,
        safe_hold_max_duration_s=safe_hold_max_duration_s,
    ))
    pos = np.array([0.0, 0.0, 0.0], dtype=float)
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    tracker = ReplanTrajectoryTracker(
        pos, np.array([5.0, 0.0, 0.0], dtype=float),
        lambda: (pos.copy(), q0.copy(), 1.0), lambda _s: True,
        q0, planner, omap, replan_period=replan_period, async_replan=False,
        safety_gatekeeper=gk, max_consecutive_failures=max_consecutive_failures,
        replan_failure_timeout_s=replan_failure_timeout_s,
    )
    return tracker, gk, omap


def test_safe_hold_replan_failure_limit_defers_to_gatekeeper_timeout_abort():
    from sobits_intball2_gnc.guidance.safety import GatekeeperState

    class _FailingTailPlanner:
        grid = None

        def __init__(self):
            self.fail_mode = False
            self.fail_calls = 0

        def plan(self, p, v, static, depth, active=None, t_active=0.0):
            if self.fail_mode:
                self.fail_calls += 1
                return SimpleNamespace(
                    trajectory=LineTraj(p, np.array([0.05, 0.0, 0.0]), 5.0),
                    reaches_goal=False, reused=False, replan_failure=True,
                    info={"solve_s": 0.01, "has_valid_tail": False,
                          "primary_failure": "dead_end_no_corridor"},
                )
            return make_plan(p, np.array([0.05, 0.0, 0.0]), 10.0)

    planner = _FailingTailPlanner()
    tracker, gk, omap = _make_safe_hold_tracker(
        planner, safe_hold_max_duration_s=2.0,
        max_consecutive_failures=2, replan_failure_timeout_s=0.4, replan_period=0.2,
    )
    tracker.sample(0.0)
    assert tracker.gatekeeper_state == GatekeeperState.NOMINAL

    omap.depth_pts = np.array([[0.15, 0.0, 0.0]], dtype=float)
    gk._enter_safe_hold(0.1, "dead_end_blocked")
    assert tracker.gatekeeper_state == GatekeeperState.SAFE_HOLD

    planner.fail_mode = True
    for i in range(1, 9):
        t_now = 0.1 + 0.2 * i  # 0.3 .. 1.7 (< 2.1)
        tracker.sample(t_now)
        fail_res = planner.plan(np.zeros(3), np.zeros(3), np.zeros((0, 3)), omap.depth_pts)
        tracker._adopt(fail_res, t_now, 0.02, "async")
        assert tracker.gatekeeper_state == GatekeeperState.SAFE_HOLD
        assert tracker.failed is None
        assert not tracker.replanning_stopped
        assert tracker._consecutive_replan_failures == 0
        assert tracker._last_replan_failed is True

    assert planner.fail_calls >= 4
    tracker.sample(2.15)
    assert tracker.gatekeeper_state == GatekeeperState.ABORT
    assert tracker.failed == "gatekeeper_abort: safe_hold_timeout_abort"


def test_safe_hold_local_plan_error_defers_to_gatekeeper_timeout_abort():
    from sobits_intball2_gnc.guidance.safety import GatekeeperState
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
        GcopterPlanError,
    )

    class _OkPlanner:
        grid = None

        def plan(self, p, v, static, depth, active=None, t_active=0.0):
            return make_plan(p, np.array([0.05, 0.0, 0.0]), 10.0)

    tracker, gk, omap = _make_safe_hold_tracker(_OkPlanner(), safe_hold_max_duration_s=2.0)
    tracker.sample(0.0)
    omap.depth_pts = np.array([[0.15, 0.0, 0.0]], dtype=float)
    gk._enter_safe_hold(0.1, "dead_end_blocked")
    assert tracker.gatekeeper_state == GatekeeperState.SAFE_HOLD

    tracker._adopt(LocalPlanError("local plan infeasible"), 0.5, 0.02, "async")
    assert tracker.failed is None
    assert not tracker.replanning_stopped
    assert tracker._last_replan_failed is True

    tracker._adopt(GcopterPlanError("gcopter minco failed"), 1.0, 0.02, "async")
    assert tracker.failed is None
    assert not tracker.replanning_stopped
    assert tracker._last_replan_failed is True

    tracker.sample(1.5)
    assert tracker.gatekeeper_state == GatekeeperState.SAFE_HOLD
    assert tracker.failed is None

    tracker.sample(2.15)
    assert tracker.gatekeeper_state == GatekeeperState.ABORT
    assert tracker.failed == "gatekeeper_abort: safe_hold_timeout_abort"

    # Control: NOMINAL state still fails immediately on LocalPlanError / GcopterPlanError.
    nominal_tracker, _, _ = _make_safe_hold_tracker(_OkPlanner(), safe_hold_max_duration_s=2.0)
    nominal_tracker.sample(0.0)
    assert nominal_tracker.gatekeeper_state == GatekeeperState.NOMINAL
    nominal_tracker._adopt(GcopterPlanError("nominal gcopter error"), 0.5, 0.02, "async")
    assert nominal_tracker.failed == "nominal gcopter error"
    assert nominal_tracker.replanning_stopped is True


def test_safe_hold_does_not_suppress_non_replan_fatal_errors():
    from sobits_intball2_gnc.guidance.safety import GatekeeperState

    class _OkPlanner:
        grid = None

        def plan(self, p, v, static, depth, active=None, t_active=0.0):
            return make_plan(p, np.array([0.05, 0.0, 0.0]), 10.0)

    tracker, gk, omap = _make_safe_hold_tracker(_OkPlanner(), safe_hold_max_duration_s=2.0)
    tracker.sample(0.0)
    omap.depth_pts = np.array([[0.15, 0.0, 0.0]], dtype=float)
    gk._enter_safe_hold(0.1, "dead_end_blocked")
    assert tracker.gatekeeper_state == GatekeeperState.SAFE_HOLD

    tracker._adopt(ValueError("unexpected internal error"), 0.5, 0.02, "async")
    assert tracker.failed == "ValueError: unexpected internal error"
    assert tracker.replanning_stopped is True


def test_bug1_post_recovery_hold_cleared_on_sensor_stale_and_stage8_gated():
    """Bug-1a & 1b: sensor-stale clears post-recovery hold; Stage 8 never fires while gk_non_nominal."""
    from sobits_intball2_gnc.guidance.safety import GatekeeperState

    class _OkPlanner:
        grid = None

        def plan(self, p, v, static, depth, active=None, t_active=0.0):
            return make_plan(p, np.array([0.05, 0.0, 0.0]), 10.0)

    tracker, gk, _omap = _make_safe_hold_tracker(_OkPlanner(), safe_hold_max_duration_s=5.0)
    tracker.sample(0.0)
    tracker._awaiting_post_recovery_replan = True
    tracker._post_recovery_t = 1.0
    tracker._post_recovery_timeout_s = 0.5

    # Bug-1b: while GK is non-NOMINAL, Stage 8 must NOT time out even when elapsed >> timeout.
    gk._enter_safe_hold(1.1, "test_hold")
    assert tracker.gatekeeper_state == GatekeeperState.SAFE_HOLD
    tracker.sample(3.0)
    assert tracker.failed is None
    assert tracker._awaiting_post_recovery_replan is False

    # Bug-1a: handle_sensor_stale clears any prior post-recovery hold.
    tracker._awaiting_post_recovery_replan = True
    tracker._post_recovery_t = 3.0
    tracker._handle_sensor_stale(4.0, 0.05, (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), 4.0))
    assert tracker._awaiting_post_recovery_replan is False
    assert tracker._post_recovery_t is None
    assert tracker.failed is None
    tracker.close()


def test_bug1c_same_gen_pre_resume_replan_clears_post_recovery_hold():
    """Bug-1c: valid same-generation replan started before _post_recovery_t clears hold; older gen stays rejected."""
    class _OkPlanner:
        grid = None

        def plan(self, p, v, static, depth, active=None, t_active=0.0):
            return make_plan(p, np.array([0.05, 0.0, 0.0]), 10.0)

    tracker, _gk, _omap = _make_safe_hold_tracker(_OkPlanner(), safe_hold_max_duration_s=5.0)
    tracker.sample(0.0)

    tracker._recovery_gen = 2
    tracker._awaiting_post_recovery_replan = True
    tracker._post_recovery_t = 5.0

    # Stale recovery_gen (1 < 2) must still be discarded and keep hold active.
    stale_plan = make_plan(np.zeros(3), np.array([0.05, 0.0, 0.0]), 10.0)
    tracker._adopt(stale_plan, start_t=4.8, lag=0.1, source="async", recovery_gen=1)
    assert tracker._awaiting_post_recovery_replan is True

    # Untagged (recovery_gen=None) plan with start_t < _post_recovery_t keeps the start_t guard.
    untagged_plan = make_plan(np.zeros(3), np.array([0.05, 0.0, 0.0]), 10.0)
    tracker._adopt(untagged_plan, start_t=4.8, lag=0.1, source="async", recovery_gen=None)
    assert tracker._awaiting_post_recovery_replan is True

    # Same-generation valid plan started 0.16s before backup_stop_resume must clear the hold.
    same_gen_plan = make_plan(np.zeros(3), np.array([0.05, 0.0, 0.0]), 10.0)
    tracker._adopt(same_gen_plan, start_t=4.84, lag=0.2, source="async", recovery_gen=2)
    assert tracker._awaiting_post_recovery_replan is False
    assert tracker._post_recovery_t is None
    assert tracker._active is same_gen_plan
    tracker.close()


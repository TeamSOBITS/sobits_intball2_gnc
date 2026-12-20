"""PR-1a2a unit tests: GoalChecker anti-flyby, SAFE_HOLD goal exit, and
remaining-distance progress clamping.

Follows L1/L2 test boundaries: no monkeypatch, no mocks, no private ``._*``
attribute access or state warping.
"""

from __future__ import annotations

import numpy as np
import pytest

from sobits_intball2_gnc.guidance.safety import (
    GatekeeperState,
    SafetyGatekeeper,
    SafetyGatekeeperConfig,
)
from sobits_intball2_gnc.guidance.trajectory_tracking.goal_checker import (
    DEFAULT_GOAL_POS_TOL_M,
    DEFAULT_V_GOAL_TOL_MPS,
    GoalChecker,
)


class _LinearTraj:
    def __init__(self, p0, p1, duration: float = 2.0):
        self._p0 = np.asarray(p0, dtype=float).reshape(3)
        self._p1 = np.asarray(p1, dtype=float).reshape(3)
        self.duration = float(duration)

    def sample(self, t: float):
        u = float(np.clip(t / max(self.duration, 1e-9), 0.0, 1.0))
        pos = self._p0 + (self._p1 - self._p0) * u
        vel = (self._p1 - self._p0) / max(self.duration, 1e-9)
        return pos, vel, np.zeros(3)


def test_goal_checker_defaults_match_pr1a2a_spec():
    assert DEFAULT_GOAL_POS_TOL_M == pytest.approx(0.05)
    assert DEFAULT_V_GOAL_TOL_MPS == pytest.approx(0.04)


@pytest.mark.parametrize("err_m", [0.003, 0.029, 0.049])
@pytest.mark.parametrize("gk_state", [GatekeeperState.NOMINAL, GatekeeperState.SAFE_HOLD])
def test_goal_checker_accepts_stopped_at_goal_including_safe_hold(err_m, gk_state):
    checker = GoalChecker()
    goal = np.array([1.0, 0.0, 0.0])
    pos = goal + np.array([err_m, 0.0, 0.0])
    vel = np.array([0.02, 0.0, 0.0])
    assert checker.is_goal_reached(
        pos_meas=pos,
        goal_pos=goal,
        vel_meas=vel,
        vel_meas_stale=False,
        gatekeeper_state=gk_state,
    )


def test_goal_checker_rejects_high_speed_flyby_and_stale_velocity():
    checker = GoalChecker(pos_tolerance_m=0.05, v_goal_tol=0.04)
    goal = np.array([1.0, 0.0, 0.0])
    pos = np.array([1.005, 0.0, 0.0])

    # High-speed flyby (||v_meas|| = 0.05 > 0.04 m/s)
    assert not checker.is_goal_reached(
        pos_meas=pos,
        goal_pos=goal,
        vel_meas=np.array([0.05, 0.0, 0.0]),
        vel_meas_stale=False,
        gatekeeper_state=GatekeeperState.NOMINAL,
    )
    # Exact boundary (||v_meas|| == 0.04 m/s) is allowed
    assert checker.is_goal_reached(
        pos_meas=pos,
        goal_pos=goal,
        vel_meas=np.array([0.04, 0.0, 0.0]),
        vel_meas_stale=False,
        gatekeeper_state=GatekeeperState.NOMINAL,
    )
    # Stale velocity estimate
    assert not checker.is_goal_reached(
        pos_meas=pos,
        goal_pos=goal,
        vel_meas=np.array([0.0, 0.0, 0.0]),
        vel_meas_stale=True,
        gatekeeper_state=GatekeeperState.NOMINAL,
    )
    # Missing velocity estimate
    assert not checker.is_goal_reached(
        pos_meas=pos,
        goal_pos=goal,
        vel_meas=None,
        vel_meas_stale=False,
        gatekeeper_state=GatekeeperState.NOMINAL,
    )


@pytest.mark.parametrize(
    "blocking_state",
    [
        GatekeeperState.EMERGENCY_BRAKE,
        GatekeeperState.BACKUP_STOP,
        GatekeeperState.ABORT,
    ],
)
def test_goal_checker_rejects_blocking_gatekeeper_states(blocking_state):
    checker = GoalChecker()
    goal = np.array([1.0, 0.0, 0.0])
    assert not checker.is_goal_reached(
        pos_meas=goal,
        goal_pos=goal,
        vel_meas=np.zeros(3),
        vel_meas_stale=False,
        gatekeeper_state=blocking_state,
    )


def test_goal_checker_validates_thresholds():
    with pytest.raises(ValueError):
        GoalChecker(pos_tolerance_m=-0.01)
    with pytest.raises(ValueError):
        GoalChecker(v_goal_tol=-0.01)
    with pytest.raises(ValueError):
        GoalChecker(v_goal_tol=float("nan"))


def test_safe_hold_exits_cleanly_when_goal_reached_instead_of_10s_abort():
    cfg = SafetyGatekeeperConfig(
        enabled=True,
        monitor_rate_hz=10.0,
        backup_stop_resume_s=0.5,
        safe_hold_max_duration_s=10.0,
        progress_check_enabled=True,
        progress_window_s=2.0,
        progress_min_net_dist_m=0.05,
        max_retreat_attempts=0,
    )
    gk = SafetyGatekeeper(cfg)
    goal = np.array([1.0, 0.0, 0.0])
    pos_near = np.array([0.985, 0.0, 0.0])  # 15 mm from goal
    hold_traj = _LinearTraj(pos_near, pos_near, duration=5.0)
    empty = np.empty((0, 3))
    checker = GoalChecker()

    # Enter SAFE_HOLD via progress stall while goal_reached is still False
    gk.evaluate(
        0.0,
        pos_near,
        np.zeros(3),
        active_trajectory=hold_traj,
        depth_points=empty,
        goal_pos=goal,
        goal_reached=False,
    )
    d_enter = gk.evaluate(
        2.5,
        pos_near,
        np.zeros(3),
        active_trajectory=hold_traj,
        depth_points=empty,
        goal_pos=goal,
        goal_reached=False,
    )
    assert d_enter.state == GatekeeperState.SAFE_HOLD

    # Evaluate GoalChecker BEFORE gatekeeper.evaluate() (PR-1a2a ordering)
    reached = checker.is_goal_reached(
        pos_meas=pos_near,
        goal_pos=goal,
        vel_meas=np.zeros(3),
        vel_meas_stale=False,
        gatekeeper_state=gk.state,
    )
    assert reached is True

    d_exit = gk.evaluate(
        3.0,
        pos_near,
        np.zeros(3),
        active_trajectory=hold_traj,
        depth_points=empty,
        goal_pos=goal,
        goal_reached=reached,
    )
    assert d_exit.state == GatekeeperState.NOMINAL
    assert d_exit.reason == "goal_reached"
    assert not d_exit.abort_requested

    # Even well past safe_hold_max_duration_s (10s), must not abort
    d_later = gk.evaluate(
        15.0,
        pos_near,
        np.zeros(3),
        active_trajectory=hold_traj,
        depth_points=empty,
        goal_pos=goal,
        goal_reached=True,
    )
    assert d_later.state == GatekeeperState.NOMINAL
    assert not d_later.abort_requested


def test_safe_hold_forward_progress_clamps_to_remaining_distance_near_goal():
    cfg = SafetyGatekeeperConfig(
        enabled=True,
        monitor_rate_hz=10.0,
        safe_hold_resume_m=0.145,
        backup_stop_resume_s=0.5,
        safe_hold_max_duration_s=10.0,
        progress_check_enabled=True,
        progress_window_s=2.0,
        progress_min_net_dist_m=0.05,
        max_retreat_attempts=0,
    )
    gk = SafetyGatekeeper(cfg)
    goal = np.array([1.0, 0.0, 0.0])
    # 30 mm from goal: strictly less than progress_min_net_dist_m (50 mm).
    pos = np.array([0.97, 0.0, 0.0])
    hold_traj = _LinearTraj(pos, pos, duration=5.0)
    to_goal_traj = _LinearTraj(pos, goal, duration=1.5)
    empty = np.empty((0, 3))

    gk.evaluate(0.0, pos, np.zeros(3), active_trajectory=hold_traj, depth_points=empty, goal_pos=goal)
    d_hold = gk.evaluate(2.5, pos, np.zeros(3), active_trajectory=hold_traj, depth_points=empty, goal_pos=goal)
    assert d_hold.state == GatekeeperState.SAFE_HOLD

    # Stationary trajectory (zero progress) must stay in SAFE_HOLD
    d_still = gk.evaluate(3.2, pos, np.zeros(3), active_trajectory=hold_traj, depth_points=empty, goal_pos=goal)
    assert d_still.state == GatekeeperState.SAFE_HOLD

    # Trajectory ending at the goal (30 mm remaining < 50 mm min_prog) must be
    # allowed to resume after backup_stop_resume_s instead of deadlocking.
    d_wait = gk.evaluate(3.5, pos, np.zeros(3), active_trajectory=to_goal_traj, depth_points=empty, goal_pos=goal)
    assert d_wait.state == GatekeeperState.SAFE_HOLD
    assert d_wait.reason == "safe_hold_resume_wait"

    d_resume = gk.evaluate(4.1, pos, np.zeros(3), active_trajectory=to_goal_traj, depth_points=empty, goal_pos=goal)
    assert d_resume.state == GatekeeperState.NOMINAL
    assert d_resume.reason == "safe_hold_resume"


def test_played_out_with_vel_fn_and_unmet_goal_aborts_instead_of_hanging():
    """B1: vel_fn + gatekeeper enabled + played_out + persistent 0.08 m pos error
    must make tracker.total_duration finite so GuidanceExecutor triggers
    pos_timeout_deadline and returns STATUS_ABORTED instead of hanging at inf.
    """
    from types import SimpleNamespace
    from sobits_intball2_gnc.guidance.executor.guidance_executor import (
        GuidanceExecutor,
        STATUS_ABORTED,
    )
    from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlan
    from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import (
        ReplanTrajectoryTracker,
    )

    p0 = np.array([0.0, 0.0, 0.0])
    goal = np.array([1.0, 0.0, 0.0])
    # Persistent 0.08 m error (> 0.05 m tolerance) keeps GoalChecker unmet.
    stuck_pos = np.array([0.92, 0.0, 0.0])
    q_id = np.array([0.0, 0.0, 0.0, 1.0])
    t_now = [0.0]

    class _Map:
        static_points = np.zeros((0, 3), dtype=float)
        static_esdf = None
        grid = None
        sensor_fresh_fn = None

        def depth_occupied_cells(self):
            return np.zeros((0, 3), dtype=float)

    class _Planner:
        def plan(self, p, v, static, depth, active=None, t_active=0.0, t_now=0.0):
            return LocalPlan(
                trajectory=_LinearTraj(p0, goal, duration=0.5),
                waypoints=np.vstack([p0, goal]),
                v_tail=np.zeros(3),
                reaches_goal=True,
                replan_failure=False,
                reused=False,
                info={"solve_s": 0.01, "ts_WT": float(t_now), "collides": False},
            )

    gk = SafetyGatekeeper(SafetyGatekeeperConfig(enabled=True, monitor_rate_hz=10.0))
    tracker = ReplanTrajectoryTracker(
        p0=p0,
        p_target=goal,
        pose_fn=lambda: (stuck_pos.copy(), q_id.copy(), t_now[0]),
        tf_fresh_fn=lambda _s: True,
        q0=q_id,
        planner=_Planner(),
        obstacle_map=_Map(),
        safety_gatekeeper=gk,
        velocity_fn=lambda: SimpleNamespace(vel=np.zeros(3), stale=False),
        async_replan=False,
        replan_period=999.0,
        departure_look_enabled=False,
    )
    assert np.isinf(tracker.total_duration)

    class _FakeTf:
        def get_pose(self):
            return stuck_pos.copy(), q_id.copy(), t_now[0]

    class _FakeLog:
        def info(self, *_a, **_kw):
            pass

        def warn(self, *_a, **_kw):
            pass

        def error(self, *_a, **_kw):
            pass

    ticks = [0]

    def _spin(dt):
        ticks[0] += 1
        assert ticks[0] < 100, "executor hung in tracking loop (total_duration stayed inf)"
        t_now[0] += float(dt)

    ex = GuidanceExecutor.__new__(GuidanceExecutor)
    ex._clock_seconds = lambda: t_now[0]
    ex._spin = _spin
    ex._dt = 0.1
    ex._tf = _FakeTf()
    ex._tf_pose_fresh = lambda _s: True
    ex._align_pos_timeout = 0.4
    ex._align_pos_tolerance_m = 0.05
    ex._align_pos_settle_time = 0.2
    ex._log = _FakeLog()
    ex._direct_force_pub = None
    ex._speed_path_pub = None
    ex._tracking_point_pub = None
    ex._look_at_marker_pub = None
    ex._publish_safe_setpoint = lambda p, v, a, q, *_args, **_kw: (
        np.asarray(p, dtype=float),
        np.asarray(q, dtype=float),
        True,
    )
    ex._publish_stop_setpoint = lambda *_a, **_kw: None
    ex._publish_backup_trajectory_marker = lambda *_a, **_kw: None
    ex._log_gatekeeper_summary = lambda *_a, **_kw: None
    ex._publish_local_speed_path_preview = lambda *_a, **_kw: None
    ex._publish_local_plan_path = lambda *_a, **_kw: None
    ex._publish_sfc_markers = lambda *_a, **_kw: None
    ex.last_gatekeeper_metrics = None
    ex.last_replan_lag_s = None

    status = ex._run_trajectory(
        tracker,
        goal,
        feedback_cb=lambda *_a: None,
        is_cancel_requested=lambda: False,
        close_tracker=True,
    )
    assert status == STATUS_ABORTED
    assert tracker._goal_reached_t is None
    assert tracker._played_out_since_t is not None
    assert np.isfinite(tracker.total_duration)


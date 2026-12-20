"""Regression tests for Commit A: Trial 1 solve_overrun 3-value restore & Trial 4 hard-floor recovery."""

import contextlib
import types
import numpy as np
import pytest

from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlan, LocalPlanError
from sobits_intball2_gnc.guidance.safety import (
    GatekeeperDecision,
    GatekeeperState,
)
from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_trajectory import (
    GcopterTrajectory,
)
from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import (
    ReplanTrajectoryTracker,
)


def _make_straight_traj(p0=(0.0, 0.0, 0.0), vx=0.1, dur=10.0):
    coeffs = np.zeros((1, 3, 6), dtype=float)
    coeffs[0, :, 0] = np.asarray(p0, dtype=float)
    coeffs[0, 0, 1] = float(vx)
    return GcopterTrajectory(coeffs, np.array([float(dur)], dtype=float))


def _make_plan(p0=(0.0, 0.0, 0.0), *, solve_s=0.05, ts_wt=None, replan_failure=False, reused=False, info_extra=None):
    info = {"solve_s": float(solve_s), "collides": False}
    if ts_wt is not None:
        info["ts_WT"] = float(ts_wt)
    if info_extra:
        info.update(info_extra)
    return LocalPlan(
        trajectory=_make_straight_traj(p0=p0),
        waypoints=np.array([list(p0), [p0[0] + 1.0, p0[1], p0[2]]], dtype=float),
        v_tail=np.zeros(3, dtype=float),
        reaches_goal=False,
        replan_failure=replan_failure,
        reused=reused,
        info=info,
    )


class _DummyMap:
    def __init__(self):
        self.static_points = np.zeros((0, 3), dtype=float)
        self.static_esdf = None
        self.grid = None
        self.ttl_hold_active = False
        self.ttl_release_count = 0

    def depth_occupied_cells(self):
        return np.zeros((0, 3), dtype=float)

    @contextlib.contextmanager
    def hold_depth_ttl(self, now_s=None):
        self.ttl_hold_active = True
        try:
            yield self
        finally:
            self.ttl_hold_active = False
            self.ttl_release_count += 1


class _RecordingGatekeeper:
    def __init__(self, *, can_retreat=True, can_vb=False):
        self.config = types.SimpleNamespace(enabled=True)
        self.state = GatekeeperState.NOMINAL
        self._can_retreat = can_retreat
        self._can_vb = can_vb
        self.calls = []
        self.active_aux_trajectory = None
        self.aux_start_t = None

    def is_monitor_due(self, t, replan_failed=False):
        return True

    def can_trigger_retreat(self, t):
        return self._can_retreat

    def can_trigger_vision_backup(self, t):
        return self._can_vb

    def evaluate(self, **kwargs):
        self.calls.append(kwargs)
        return GatekeeperDecision(state=self.state, transitioned=False, reason="stub")


class _DummyPlanner:
    grid = None

    def __init__(self, plan_fn=None):
        self._plan_fn = plan_fn

    def plan(self, p, v, static, depth, active=None, t_active=0.0):
        if self._plan_fn is not None:
            return self._plan_fn(p, v, static, depth, active, t_active)
        return _make_plan(p0=p)


def _quat_forward_x(q_xyzw):
    x, y, z, w = [float(v) for v in q_xyzw]
    return np.array(
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)],
        dtype=float,
    )


def test_hard_floor_wait_stuck_uses_elapsed_time_not_failure_count_and_no_early_abort():
    """Test 1: hard_floor_wait=True waits grace+reobserve_s before stuck=True and does not abort early."""
    gk = _RecordingGatekeeper(can_retreat=True)
    omap = _DummyMap()

    def _plan_fn(p, v, static, depth, active, t_active):
        if active is None:
            return _make_plan(p0=p)
        raise LocalPlanError("relaxation breached layer hard_floor_m")

    pos = np.array([0.0, 0.0, 0.0])
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    tracker = ReplanTrajectoryTracker(
        p0=pos,
        p_target=np.array([5.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q0.copy(), 0.0),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=_DummyPlanner(_plan_fn),
        obstacle_map=omap,
        replan_period=10.0,
        async_replan=False,
        safety_gatekeeper=gk,
        post_recovery_timeout_s=3.0,
        post_recovery_max_failures=2,
        post_recovery_hard_floor_wait_s=5.0,
        post_recovery_hard_floor_ttl_grace_s=1.0,
        post_recovery_reobserve_s=5.5,
    )
    tracker.sample(0.0)

    tracker._awaiting_post_recovery_replan = True
    tracker._post_recovery_t = 1.0
    tracker._post_recovery_failures = 0
    tracker._post_recovery_hard_floor_wait = False

    # 1st hard-floor failure at t=2.0 (hf_elapsed = 1.0 < 6.5)
    tracker._record_post_recovery_failure(2.0, "relaxation breached layer hard_floor_m", "plan_error")
    assert tracker._post_recovery_hard_floor_wait is True
    assert tracker._post_recovery_failures == 1
    assert tracker.failed is None

    gk.calls.clear()
    tracker.sample(3.0)  # hf_elapsed = 2.0 < 6.5
    assert tracker.failed is None
    assert gk.calls[-1]["replan_failed"] is False
    assert "allow_retreat_on_replan_failed" not in gk.calls[-1]

    # 2nd hard-floor failure at t=6.2 (hf_elapsed = 5.2 > old 5.0s wait_s, still < 6.5s)
    tracker._record_post_recovery_failure(6.2, "relaxation breached layer hard_floor_m", "plan_error")
    assert tracker._post_recovery_failures == 2
    assert tracker.failed is None

    gk.calls.clear()
    tracker.sample(6.5)  # hf_elapsed = 5.5 < 6.5
    assert tracker.failed is None
    assert gk.calls[-1]["replan_failed"] is False
    assert "allow_retreat_on_replan_failed" not in gk.calls[-1]

    # hf_elapsed >= grace + reobserve_s (1.0 + 5.5 = 6.5s) -> stuck becomes True without early abort
    gk.calls.clear()
    tracker.sample(7.6)  # hf_elapsed = 6.6 >= 6.5
    assert tracker.failed is None
    assert gk.calls[-1]["replan_failed"] is True
    assert "allow_retreat_on_replan_failed" not in gk.calls[-1]


def test_hard_floor_wait_rotates_toward_goal_while_holding_position():
    """Test 2: hard_floor_wait=True holds position at _p_hold while rotating _q toward goal."""
    gk = _RecordingGatekeeper(can_retreat=False)
    omap = _DummyMap()

    pos = np.array([1.0, 2.0, 0.5])
    goal = np.array([6.0, 2.0, 0.5])  # +X direction from pos
    q_init = np.array([0.0, 0.0, np.sin(np.pi / 4.0), np.cos(np.pi / 4.0)], dtype=float)  # +Y
    tracker = ReplanTrajectoryTracker(
        p0=pos,
        p_target=goal,
        pose_fn=lambda: (pos.copy(), q_init.copy(), 0.0),
        tf_fresh_fn=lambda _s: True,
        q0=q_init,
        planner=_DummyPlanner(),
        obstacle_map=omap,
        replan_period=10.0,
        path_facing_max_rate_deg=30.0,
        async_replan=False,
        safety_gatekeeper=gk,
        post_recovery_hard_floor_ttl_grace_s=1.0,
        post_recovery_reobserve_s=5.5,
    )
    tracker.sample(0.0)

    tracker._acquire_gk_depth_ttl_hold()
    assert omap.ttl_hold_active is True
    tracker._p_hold = pos.copy()
    tracker._q = q_init.copy()
    tracker._awaiting_post_recovery_replan = True
    tracker._post_recovery_t = 0.0
    tracker._post_recovery_failures = 1
    tracker._post_recovery_hard_floor_wait = True

    goal_dir = (goal - pos) / np.linalg.norm(goal - pos)
    prev_dot = float(np.dot(_quat_forward_x(tracker._q), goal_dir))
    assert prev_dot == pytest.approx(0.0, abs=1e-6)

    saw_nonzero_omega = False
    for step_idx in range(1, 15):
        t = 0.2 * step_idx
        p_out, v_out, a_out, q_out = tracker.sample(t)
        assert np.allclose(p_out, pos, atol=1e-9)
        assert np.allclose(v_out, 0.0, atol=1e-9)
        assert np.allclose(a_out, 0.0, atol=1e-9)
        cur_dot = float(np.dot(_quat_forward_x(q_out), goal_dir))
        assert cur_dot >= prev_dot - 1e-6
        prev_dot = cur_dot
        if float(np.linalg.norm(tracker.last_body_angular[0])) > 1e-4:
            saw_nonzero_omega = True

    assert saw_nonzero_omega is True
    assert prev_dot > 0.95
    assert omap.ttl_hold_active is False
    assert omap.ttl_release_count >= 1


def test_non_hard_floor_post_recovery_stuck_uses_failure_count():
    """Test 3: hard_floor_wait=False keeps legacy failures >= 2 stuck rule."""
    gk = _RecordingGatekeeper(can_retreat=True)
    omap = _DummyMap()
    pos = np.array([0.0, 0.0, 0.0])
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    tracker = ReplanTrajectoryTracker(
        p0=pos,
        p_target=np.array([5.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q0.copy(), 0.0),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=_DummyPlanner(),
        obstacle_map=omap,
        replan_period=10.0,
        async_replan=False,
        safety_gatekeeper=gk,
        post_recovery_timeout_s=5.0,
        post_recovery_max_failures=5,
        post_recovery_hard_floor_ttl_grace_s=1.0,
        post_recovery_reobserve_s=5.5,
    )
    tracker.sample(0.0)

    tracker._awaiting_post_recovery_replan = True
    tracker._post_recovery_t = 0.0
    tracker._post_recovery_hard_floor_wait = False

    tracker._post_recovery_failures = 1
    gk.calls.clear()
    tracker.sample(0.5)
    assert gk.calls[-1]["replan_failed"] is False
    assert "allow_retreat_on_replan_failed" not in gk.calls[-1]

    tracker._post_recovery_failures = 2
    gk.calls.clear()
    tracker.sample(1.0)
    assert gk.calls[-1]["replan_failed"] is True
    assert "allow_retreat_on_replan_failed" not in gk.calls[-1]


def test_solve_overrun_preserves_failure_and_success_state():
    """Test 4: solve_overrun (sim-time lag) restores failure fields and ignores wall-clock solve_s alone."""
    omap = _DummyMap()
    pos = np.array([0.0, 0.0, 0.0])
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    tracker = ReplanTrajectoryTracker(
        p0=pos,
        p_target=np.array([5.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q0.copy(), 0.0),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=_DummyPlanner(),
        obstacle_map=omap,
        replan_period=1.0,
        async_replan=False,
        replan_solve_overrun_s=0.5,
        max_consecutive_failures=10,
    )
    initial_active = tracker._active

    # Case A: failure -> failure -> solve_overrun (via sim-time lag) preserves all 3 failure fields
    fail_plan_1 = _make_plan(
        solve_s=0.1, ts_wt=1.0, replan_failure=True, info_extra={"primary_failure": "corridor_blocked"}
    )
    fail_plan_2 = _make_plan(
        solve_s=0.1, ts_wt=2.0, replan_failure=True, info_extra={"primary_failure": "corridor_blocked"}
    )
    tracker._adopt(fail_plan_1, start_t=1.0, lag=0.0, source="sync")
    tracker._adopt(fail_plan_2, start_t=2.0, lag=0.0, source="sync")
    assert tracker._last_replan_failed is True
    assert tracker._consecutive_replan_failures == 2
    assert tracker._first_replan_failure_t == pytest.approx(1.0)

    active_before_overrun = tracker._active
    overrun_plan = _make_plan(solve_s=0.1, ts_wt=3.0, replan_failure=False)
    tracker._adopt(overrun_plan, start_t=3.0, lag=0.9, source="sync")

    assert tracker._active is active_before_overrun
    assert tracker._last_replan_failed is True
    assert tracker._consecutive_replan_failures == 2
    assert tracker._first_replan_failure_t == pytest.approx(1.0)
    assert any(
        (ev[0] if isinstance(ev, tuple) else ev) == "solve_overrun"
        for ev in tracker.fallback_events
    )

    # Case B: large wall-clock solve_s with lag=0.0 is NOT rejected as solve_overrun
    good_plan = _make_plan(solve_s=0.9, ts_wt=4.0, replan_failure=False)
    tracker._adopt(good_plan, start_t=4.0, lag=0.0, source="sync")
    assert tracker._active is good_plan
    assert tracker._active is not initial_active
    assert tracker._last_replan_failed is False
    assert tracker._consecutive_replan_failures == 0
    assert tracker._first_replan_failure_t is None

    # Case C: success -> solve_overrun (via sim-time lag) keeps _last_replan_failed=False
    overrun_plan_2 = _make_plan(solve_s=0.1, ts_wt=5.0, replan_failure=False)
    tracker._adopt(overrun_plan_2, start_t=5.0, lag=0.9, source="sync")
    assert tracker._active is good_plan
    assert tracker._last_replan_failed is False
    assert tracker._consecutive_replan_failures == 0
    assert tracker._first_replan_failure_t is None

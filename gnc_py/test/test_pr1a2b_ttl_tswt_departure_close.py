"""Unit tests for PR-1a2b:
1. Minimal owner-based depth TTL leases (ObstacleMap + ReplanTrajectoryTracker)
2. ts_wt_regression fix (no aux_start_t pollution) + recovery_gen rejection
3. departure_look_timeout bounded wait (default 10.0 s) without blind Fail-Open
4. Async background replan generation token discard + idempotent bounded close()
"""

import contextlib
import threading
import time

import numpy as np
import pytest

from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlan
from sobits_intball2_gnc.guidance.safety import (
    GatekeeperState,
    SafetyGatekeeperConfig,
    GatekeeperDecision,
)
from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleMap
from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import (
    ReplanTrajectoryTracker,
)


class _StraightTraj:
    def __init__(self, p0=None, p1=None, dur=5.0):
        self.p0 = np.zeros(3) if p0 is None else np.asarray(p0, dtype=float)
        self.p1 = np.array([2.0, 0.0, 0.0]) if p1 is None else np.asarray(p1, dtype=float)
        self.duration = float(dur)

    def sample(self, tau):
        s = float(np.clip(tau / self.duration, 0.0, 1.0)) if self.duration > 0.0 else 1.0
        p = (1.0 - s) * self.p0 + s * self.p1
        v = (self.p1 - self.p0) / self.duration if (self.duration > 0.0 and tau < self.duration) else np.zeros(3)
        return p, v, np.zeros(3)


def _make_plan(ts_wt=0.0, p0=None, p1=None, dur=5.0, solve_s=0.05):
    p0_a = np.zeros(3) if p0 is None else np.asarray(p0, dtype=float)
    p1_a = np.array([2.0, 0.0, 0.0]) if p1 is None else np.asarray(p1, dtype=float)
    return LocalPlan(
        trajectory=_StraightTraj(p0_a, p1_a, dur=dur),
        waypoints=np.vstack([p0_a, p1_a]),
        v_tail=np.zeros(3),
        reaches_goal=True,
        replan_failure=False,
        reused=False,
        info={"solve_s": float(solve_s), "ts_WT": float(ts_wt), "collides": False},
    )


class _DummyPlanner:
    def __init__(self, plan_fn=None):
        self._plan_fn = plan_fn
        self.calls = 0

    def plan(self, p, v, static, depth, active=None, t_active=0.0, t_now=0.0):
        self.calls += 1
        if self._plan_fn is not None:
            return self._plan_fn(self.calls, t_now)
        return _make_plan(ts_wt=t_now)


class _LeaseTestGrid:
    def __init__(self, known_free_fn=None):
        self.depth_ttl_held = False
        self.hold_calls = 0
        self.resume_calls = 0
        self._known_free_fn = known_free_fn

    def hold_depth_ttl(self, now_s=None):
        self.depth_ttl_held = True
        self.hold_calls += 1

    def resume_depth_ttl(self, now_s=None, refresh_timestamps=True):
        self.depth_ttl_held = False
        self.resume_calls += 1

    def visible_free_distance(self, origin, direction, max_dist, *args, **kwargs):
        if self._known_free_fn is not None:
            return float(max_dist) if self._known_free_fn() else 0.0
        return float(max_dist)


class _MinimalLeaseMap:
    """Minimal map supporting owner-based TTL leases without needing a .bt file."""

    def __init__(self, known_free_fn=None):
        self.grid = _LeaseTestGrid(known_free_fn=known_free_fn)
        self.static_points = np.zeros((0, 3), dtype=float)
        self.static_esdf = None
        self.last_depth_stamp = 0.0
        self.sensor_fresh_fn = None
        self._leases = set()

    def depth_occupied_cells(self):
        return np.zeros((0, 3), dtype=float)

    def depth_source_frame_count(self, source_id="primary"):
        return 1

    def acquire_depth_ttl_lease(self, owner: str, now_s=None) -> bool:
        is_new = owner not in self._leases
        self._leases.add(owner)
        if not self.grid.depth_ttl_held:
            self.grid.hold_depth_ttl(now_s=now_s)
        return is_new

    def release_depth_ttl_lease(self, owner: str, *, refresh_timestamps: bool = True) -> bool:
        if owner not in self._leases:
            return False
        self._leases.remove(owner)
        if not self._leases and self.grid.depth_ttl_held:
            self.grid.resume_depth_ttl(refresh_timestamps=refresh_timestamps)
        return True

    def active_depth_ttl_leases(self):
        return frozenset(self._leases)

    def has_depth_ttl_lease(self, owner: str) -> bool:
        return str(owner) in self._leases


class _StubGatekeeper:
    def __init__(self):
        self.config = SafetyGatekeeperConfig(enabled=True)
        self.state = GatekeeperState.NOMINAL
        self.active_aux_trajectory = None
        self.aux_start_t = None
        self._next_decision = None
        self._reset_cbs = []

    def register_reset_callback(self, cb):
        self._reset_cbs.append(cb)

    def unregister_reset_callback(self, cb):
        if cb in self._reset_cbs:
            self._reset_cbs.remove(cb)

    def reset(self):
        self.state = GatekeeperState.NOMINAL
        self.active_aux_trajectory = None
        self.aux_start_t = None
        for cb in list(self._reset_cbs):
            cb()

    def is_monitor_due(self, t, replan_failed=False):
        return True

    def evaluate(self, **kwargs):
        if self._next_decision is not None:
            dec = self._next_decision
            self._next_decision = None
            self.state = dec.state
            return dec
        return GatekeeperDecision(
            state=self.state,
            reason="ok",
            transitioned=False,
        )

    def trigger_sensor_stale_stop(self, *args, **kwargs):
        self.state = GatekeeperState.BACKUP_STOP
        self.aux_start_t = float(args[0]) if args else 0.0
        self.active_aux_trajectory = _StraightTraj(dur=1.0)


def _make_obstacle_map_with_depth_mock():
    """Construct a real ObstacleMap configured in depth mode without a .bt file."""
    om = ObstacleMap.__new__(ObstacleMap)
    om._lock = threading.RLock()
    om._depth_params = {"ttl_s": 2.0}
    om._depth_ttl_leases = set()
    om._depth_ttl_owner_tokens = {}
    om._depth_ttl_hold_cm = None
    om._depth_ttl_hold_ctl = None
    om.last_depth_stamp = 1.0
    om.grid = _LeaseTestGrid()
    return om


def test_obstacle_map_owner_based_ttl_lease_keeps_sensor_stale_held():
    om = _make_obstacle_map_with_depth_mock()

    assert om.acquire_depth_ttl_lease("sensor_stale") is True
    assert om.acquire_depth_ttl_lease("sensor_stale") is False
    assert om.grid.depth_ttl_held is True
    assert om.grid.hold_calls == 1

    # Second owner joins; releasing it must NOT drop sensor_stale hold.
    assert om.acquire_depth_ttl_lease("gk_non_nominal") is True
    assert om.acquire_depth_ttl_lease("departure_look") is True
    assert om.grid.hold_calls == 1
    assert om.active_depth_ttl_leases() == frozenset(
        {"sensor_stale", "gk_non_nominal", "departure_look"}
    )

    assert om.release_depth_ttl_lease("gk_non_nominal") is True
    assert om.release_depth_ttl_lease("departure_look") is True
    assert om.release_depth_ttl_lease("nonexistent") is False
    assert om.grid.depth_ttl_held is True
    assert om.has_depth_ttl_lease("sensor_stale") is True

    # Only releasing sensor_stale exits the underlying TTL hold.
    assert om.release_depth_ttl_lease("sensor_stale") is True
    assert om.grid.depth_ttl_held is False
    assert om.grid.resume_calls == 1
    assert om.active_depth_ttl_leases() == frozenset()


def test_tracker_sensor_stale_lease_survives_other_owner_releases():
    om = _MinimalLeaseMap()
    fresh = [True]
    om.sensor_fresh_fn = lambda: fresh[0]
    gk = _StubGatekeeper()
    tracker = ReplanTrajectoryTracker(
        p0=np.zeros(3),
        p_target=np.array([2.0, 0.0, 0.0]),
        pose_fn=lambda: (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), 0.0),
        tf_fresh_fn=lambda _s: True,
        q0=np.array([0.0, 0.0, 0.0, 1.0]),
        planner=_DummyPlanner(),
        obstacle_map=om,
        safety_gatekeeper=gk,
        async_replan=False,
        departure_look_enabled=False,
    )

    # Pre-acquire gk_non_nominal; entering sensor_stale via sample() acquires "sensor_stale"
    # and releases "gk_non_nominal", keeping TTL held under "sensor_stale".
    tracker.acquire_depth_ttl_lease("gk_non_nominal")
    assert om.grid.depth_ttl_held is True
    assert om.active_depth_ttl_leases() == frozenset({"gk_non_nominal"})

    fresh[0] = False
    tracker.sample(0.1)
    assert om.grid.depth_ttl_held is True
    assert om.active_depth_ttl_leases() == frozenset({"sensor_stale"})

    # Releasing another owner while stale MUST keep "sensor_stale" held.
    tracker.acquire_depth_ttl_lease("departure_look")
    tracker.release_depth_ttl_lease("departure_look")
    assert om.grid.depth_ttl_held is True
    assert om.active_depth_ttl_leases() == frozenset({"sensor_stale"})

    # Recovering sensor freshness releases "sensor_stale" via sample()'s single recovery path.
    fresh[0] = True
    gk.state = GatekeeperState.NOMINAL
    tracker.sample(0.2)
    assert om.grid.depth_ttl_held is False
    assert om.active_depth_ttl_leases() == frozenset()
    tracker.close()


def test_ts_wt_not_polluted_by_gk_aux_and_recovery_gen_rejects_old_replan():
    om = _MinimalLeaseMap()
    gk = _StubGatekeeper()
    t_now = [0.0]
    tracker = ReplanTrajectoryTracker(
        p0=np.zeros(3),
        p_target=np.array([2.0, 0.0, 0.0]),
        pose_fn=lambda: (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), t_now[0]),
        tf_fresh_fn=lambda _s: True,
        q0=np.array([0.0, 0.0, 0.0, 1.0]),
        planner=_DummyPlanner(lambda _n, t: _make_plan(ts_wt=t)),
        obstacle_map=om,
        safety_gatekeeper=gk,
        async_replan=False,
        departure_look_enabled=False,
        replan_period=10.0,
    )

    # First committed plan at ts_WT=1.0
    p1 = _make_plan(ts_wt=1.0)
    tracker._adopt(p1, start_t=1.0, lag=0.0, source="sync", recovery_gen=0)
    assert tracker._active is p1

    # Simulate BACKUP_STOP with aux_start_t=10.0 far in the future.
    gk.aux_start_t = 10.0
    gk.active_aux_trajectory = _StraightTraj(dur=1.0)
    gk._next_decision = GatekeeperDecision(
        state=GatekeeperState.BACKUP_STOP,
        reason="backup_stop_test",
        transitioned=True,
        trajectory=_StraightTraj(dur=1.0),
        traj_start_t=10.0,
    )
    t_now[0] = 2.0
    tracker.sample(t_now[0])

    # Pre-recovery plan (recovery_gen=0 < current 1) must be discarded.
    old_gen_plan = _make_plan(ts_wt=3.0)
    tracker._adopt(old_gen_plan, start_t=3.0, lag=0.0, source="async", recovery_gen=0)
    assert tracker._active is p1
    assert any(
        (ev[0] if isinstance(ev, tuple) else ev) == "stale_recovery_gen"
        for ev in tracker.fallback_events
    )

    # Current-generation replan at ts_WT=2.5 (< aux_start_t=10.0, > committed=1.0)
    # MUST be accepted (NOT falsely rejected as ts_wt_regression).
    fresh_plan = _make_plan(ts_wt=2.5)
    tracker._adopt(fresh_plan, start_t=2.5, lag=0.0, source="sync", recovery_gen=1)
    assert tracker._active is fresh_plan
    assert not any(
        (ev[0] if isinstance(ev, tuple) else ev) == "ts_wt_regression"
        for ev in tracker.fallback_events
    )

    # Truly regressive plan within the same recovery_gen IS still rejected.
    reg_plan = _make_plan(ts_wt=1.5)
    tracker._adopt(reg_plan, start_t=1.5, lag=0.0, source="sync", recovery_gen=1)
    assert tracker._active is fresh_plan
    assert any(
        (ev[0] if isinstance(ev, tuple) else ev) == "ts_wt_regression"
        for ev in tracker.fallback_events
    )
    tracker.close()


def test_departure_look_bounded_wait_holds_past_6s_and_aborts_at_10s():
    known_free = [False]
    om = _MinimalLeaseMap(known_free_fn=lambda: known_free[0])
    t_now = [0.0]
    tracker = ReplanTrajectoryTracker(
        p0=np.zeros(3),
        p_target=np.array([2.0, 0.0, 0.0]),
        pose_fn=lambda: (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), t_now[0]),
        tf_fresh_fn=lambda _s: True,
        q0=np.array([0.0, 0.0, 0.0, 1.0]),
        planner=_DummyPlanner(),
        obstacle_map=om,
        async_replan=False,
        replan_period=100.0,
        departure_look_enabled=True,
        departure_look_timeout_s=6.0,
        departure_look_max_wait_s=10.0,
    )

    # Step through t=0..7s while path remains unconfirmed -> must NOT Fail-Open at 6s.
    for k in range(15):
        t_now[0] = k * 0.5
        _p, v_cmd, _a, _q = tracker.sample(t_now[0])
        assert np.allclose(v_cmd, np.zeros(3))
        assert tracker.last_departure_look_active is True
        assert tracker.failed is None
        assert om.has_depth_ttl_lease("departure_look") is True

    assert any(
        (ev[0] if isinstance(ev, tuple) else ev) == "departure_look_timeout"
        for ev in tracker.fallback_events
    )

    # Advance to t=10.0s still unconfirmed -> fail-safe abort, zero velocity, lease released.
    t_now[0] = 10.0
    _p, v_cmd, _a, _q = tracker.sample(t_now[0])
    assert np.allclose(v_cmd, np.zeros(3))
    assert tracker.failed is not None
    assert "departure_look_max_wait_exceeded" in tracker.failed
    assert om.has_depth_ttl_lease("departure_look") is False
    tracker.close()


def test_departure_look_recovers_between_6s_and_10s_when_confirmed_free():
    known_free = [False]
    om = _MinimalLeaseMap(known_free_fn=lambda: known_free[0])
    t_now = [0.0]
    tracker = ReplanTrajectoryTracker(
        p0=np.zeros(3),
        p_target=np.array([2.0, 0.0, 0.0]),
        pose_fn=lambda: (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), t_now[0]),
        tf_fresh_fn=lambda _s: True,
        q0=np.array([0.0, 0.0, 0.0, 1.0]),
        planner=_DummyPlanner(),
        obstacle_map=om,
        async_replan=False,
        replan_period=100.0,
        departure_look_enabled=True,
        departure_look_timeout_s=6.0,
        departure_look_max_wait_s=10.0,
    )

    for k in range(14):
        t_now[0] = k * 0.5
        tracker.sample(t_now[0])
    assert tracker.last_departure_look_active is True
    assert tracker.failed is None

    # Now observation confirms free space at 7.5s -> proceeds cleanly.
    known_free[0] = True
    t_now[0] = 7.5
    _p, v_cmd, _a, _q = tracker.sample(t_now[0])
    assert tracker.last_departure_look_active is False
    assert tracker.failed is None
    assert np.linalg.norm(v_cmd) > 0.0
    assert om.has_depth_ttl_lease("departure_look") is False
    tracker.close()


def test_close_is_idempotent_bounded_and_discards_late_async_result():
    started = threading.Event()
    release = threading.Event()
    late_plan = _make_plan(ts_wt=99.0, p1=np.array([9.0, 0.0, 0.0]))

    def slow_plan(call_idx, t_now):
        if call_idx == 1:
            return _make_plan(ts_wt=0.0)
        started.set()
        release.wait(timeout=5.0)
        return late_plan

    om = _MinimalLeaseMap()
    tracker = ReplanTrajectoryTracker(
        p0=np.zeros(3),
        p_target=np.array([2.0, 0.0, 0.0]),
        pose_fn=lambda: (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), 1.0),
        tf_fresh_fn=lambda _s: True,
        q0=np.array([0.0, 0.0, 0.0, 1.0]),
        planner=_DummyPlanner(slow_plan),
        obstacle_map=om,
        async_replan=True,
        replan_period=0.5,
        departure_look_enabled=False,
    )
    initial_active = tracker._active

    tracker.sample(0.0)
    tracker.sample(1.0)
    assert started.wait(timeout=2.0)

    t0 = time.monotonic()
    tracker.close(join_timeout_s=0.1)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.8  # Bounded join, must not block waiting for release event

    # Second close() call is idempotent.
    tracker.close(join_timeout_s=0.1)

    # Unblock the late worker thread and verify its result is discarded.
    release.set()
    time.sleep(0.05)
    tracker.sample(2.0)
    assert tracker._active is initial_active
    assert tracker._active is not late_plan

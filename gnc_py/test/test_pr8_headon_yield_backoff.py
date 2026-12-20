#!/usr/bin/env python3
"""Unit tests for PR-8: head-on/oblique yield, pi_backoff fallback, and hold-clearance delegation."""

from __future__ import annotations

import numpy as np
import pytest

from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlan
from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_local_planner import (
    GcopterConfig,
    GcopterLocalPlanner,
    HOLD_CLEARANCE_VIOLATED,
)
from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_trajectory import (
    GcopterTrajectory,
)
from sobits_intball2_gnc.guidance.safety.backup_generator import (
    generate_backoff_trajectory,
)
from sobits_intball2_gnc.guidance.safety.gatekeeper import SafetyGatekeeper
from sobits_intball2_gnc.guidance.safety.types import (
    GatekeeperState,
    SafetyGatekeeperConfig,
)
from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import (
    ReplanTrajectoryTracker,
)


def _identity_envelope(force: float = 0.20):
    H = np.vstack([np.hstack([np.eye(3), np.zeros((3, 3))]), np.hstack([-np.eye(3), np.zeros((3, 3))])])
    g = np.full((6,), force, dtype=float)
    return H, g


def _make_gk(**overrides) -> SafetyGatekeeper:
    kwargs = dict(
        enabled=True,
        monitor_rate_hz=10.0,
        robot_radius_m=0.10,
        human_hard_floor_m=0.09,
        safe_hold_resume_m=0.15,
        static_hard_floor_m=0.04,
        backup_stop_resume_s=0.2,
    )
    kwargs.update(overrides)
    cfg = SafetyGatekeeperConfig(**kwargs)
    return SafetyGatekeeper(
        cfg,
        mass=3.0,
        wrench_envelope=_identity_envelope(0.25),
        physical_wrench_envelope=_identity_envelope(0.25),
    )


def test_fallback_order_stop_to_backoff_to_brake(monkeypatch):
    gk = _make_gk(
        retreat_min_dist_m=0.05,
        retreat_max_dist_m=0.15,
        max_retreat_attempts=2,
        vision_backup_history_s=10.0,
    )
    # Populate traversed known-free history along -X.
    for i, x in enumerate([-0.12, -0.06, 0.0]):
        gk._record_pos_history(float(i) * 0.1, np.array([x, 0.0, 0.0]))

    # 1. Hard-floor obstacle on lookahead triggers pi_stop (BACKUP_STOP, preserve_heading=False).
    # Current surface dist = 0.21 - 0.10 = 0.11 m (> 0.09 m), lookahead (x=0.05) dist = 0.06 m (< 0.09 m).
    from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_trajectory import GcopterTrajectory
    coeffs = np.zeros((1, 3, 6), dtype=float)
    coeffs[0, 0, 1] = 0.04
    fwd_traj = GcopterTrajectory(coeffs, np.array([5.0], dtype=float))
    depth_pts = np.array([[0.21, 0.0, 0.0]], dtype=float)
    dec_stop = gk.evaluate(
        t=1.0,
        pos=np.zeros(3),
        vel=np.zeros(3),
        active_trajectory=fwd_traj,
        t_active=0.0,
        depth_points=depth_pts,
    )
    assert dec_stop.state == GatekeeperState.BACKUP_STOP
    assert dec_stop.preserve_heading is False

    # 2. After stopping, backup_stop_handle_settle_timeout fires pi_backoff along known-free history.
    dec_wait = gk.evaluate(
        t=1.1,
        pos=np.zeros(3),
        vel=np.zeros(3),
        depth_points=depth_pts,
    )
    assert dec_wait.state == GatekeeperState.BACKUP_STOP
    assert dec_wait.reason == "backup_stop_settle_wait"

    dec_settle = gk.evaluate(
        t=1.1 + gk.config.backup_stop_resume_s + 0.5,
        pos=np.zeros(3),
        vel=np.zeros(3),
        depth_points=depth_pts,
    )
    assert dec_settle.state == GatekeeperState.BACKUP_STOP
    assert dec_settle.preserve_heading is True
    assert "backup_stop_retreat" in dec_settle.reason

    # 3. When pi_stop fails -> EMERGENCY_BRAKE.
    import sobits_intball2_gnc.guidance.safety.recovery_actions as ra_mod

    gk.reset()
    monkeypatch.setattr(ra_mod, "generate_stop_trajectory", lambda *a, **k: (None, True))
    dec_brake = gk.evaluate(
        t=3.0,
        pos=np.zeros(3),
        vel=np.zeros(3),
        active_trajectory=fwd_traj,
        t_active=0.0,
        depth_points=depth_pts,
    )
    assert dec_brake.state == GatekeeperState.EMERGENCY_BRAKE
    assert "pi_stop failed" in dec_brake.reason


def test_backoff_returns_none_without_traversed_history():
    traj, dist = generate_backoff_trajectory(
        np.zeros(3),
        np.zeros(3),
        np.zeros(3),
        [],
        config=SafetyGatekeeperConfig(enabled=True),
    )
    assert traj is None
    assert dist == 0.0


def test_gcopter_strict_hold_clearance_returns_failure_kind(monkeypatch):
    cfg = GcopterConfig(strict_hold_clearance=True)
    planner = GcopterLocalPlanner(
        route=np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=float),
        grid=None,
        bounds=(np.array([-1.0, -1.0, -1.0]), np.array([3.0, 1.0, 1.0])),
        wrench_envelope=_identity_envelope(0.25),
        mass=3.0,
        inertia=0.05,
        v_max=0.3,
        depth_inflation=0.10,
        config=cfg,
    )
    # Build an active plan with no reusable tail and place an obstacle right ahead
    # so the hold brake trajectory violates clearance at max deceleration.
    coeffs = np.zeros((1, 3, 6), dtype=float)
    active = LocalPlan(
        trajectory=GcopterTrajectory(coeffs, np.array([0.5], dtype=float)),
        waypoints=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float),
        v_tail=np.zeros(3, dtype=float),
        reaches_goal=False,
        reused=False,
        replan_failure=False,
        info={},
    )
    monkeypatch.setattr(
        planner._guide,
        "reuse_tail",
        lambda *a, **k: (None, "no_tail"),
    )
    monkeypatch.setattr(
        planner,
        "_build_clearance_trees",
        lambda *a, **k: object(),
    )
    monkeypatch.setattr(
        planner,
        "_check_trees_clearance",
        lambda *a, **k: False,
    )
    monkeypatch.setattr(
        planner._guide,
        "walked_goal",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("forced_replan_error")),
    )
    plan = planner.plan(
        p0=np.zeros(3),
        v0=np.array([0.20, 0.0, 0.0]),
        static_points=np.array([[0.05, 0.0, 0.0]], dtype=float),
        depth_points=np.zeros((0, 3), dtype=float),
        active=active,
        t_active=0.4,
    )
    assert plan.trajectory is None
    assert plan.replan_failure is True
    assert plan.failure_kind == HOLD_CLEARANCE_VIOLATED
    assert plan.info.get("failure_kind") == HOLD_CLEARANCE_VIOLATED


def test_hold_clearance_delegation_same_tick_and_cooldown():
    gk = _make_gk(hold_clearance_brake_cooldown_s=1.0)
    # Initial nominal tick at t=0.0 sets _last_monitor_t=0.0.
    d0 = gk.evaluate(t=0.0, pos=np.zeros(3), vel=np.zeros(3))
    assert d0.state == GatekeeperState.NOMINAL

    # Immediately at t=0.02 (before 10 Hz monitor tick is normally due),
    # hold_clearance_violated=True delegates to EMERGENCY_BRAKE on the SAME tick.
    d1 = gk.evaluate(
        t=0.02,
        pos=np.zeros(3),
        vel=np.zeros(3),
        hold_clearance_violated=True,
    )
    assert d1.state == GatekeeperState.EMERGENCY_BRAKE
    assert d1.transitioned is True
    assert d1.monitor_ran is True
    assert d1.reason == "hold_clearance_violated"

    # Reset back to NOMINAL manually and verify cooldown suppresses immediate re-trigger.
    gk._state = GatekeeperState.NOMINAL
    d2 = gk.evaluate(
        t=0.5,
        pos=np.zeros(3),
        vel=np.zeros(3),
        hold_clearance_violated=True,
    )
    assert d2.state == GatekeeperState.NOMINAL

    # After cooldown expires (t >= 1.02), delegation fires again.
    d3 = gk.evaluate(
        t=1.05,
        pos=np.zeros(3),
        vel=np.zeros(3),
        hold_clearance_violated=True,
    )
    assert d3.state == GatekeeperState.EMERGENCY_BRAKE
    assert d3.reason == "hold_clearance_violated"


def test_stop_settled_replan_limit_enters_safe_hold():
    gk = _make_gk(
        max_stop_settled_replans=1,
        max_retreat_attempts=2,
        backup_stop_resume_s=0.1,
    )
    depth_pts = np.array([[0.21, 0.0, 0.0]], dtype=float)
    gk._state = GatekeeperState.BACKUP_STOP
    gk._aux_traj = None
    gk._stopped_since_t = 0.0

    # First settle timeout transitions BACKUP_STOP -> NOMINAL ("stop_settled_replan").
    d1 = gk.evaluate(t=1.0, pos=np.zeros(3), vel=np.zeros(3), depth_points=depth_pts)
    assert d1.state == GatekeeperState.NOMINAL
    assert d1.reason == "stop_settled_replan"

    # Second settle timeout hits max_stop_settled_replans=1 -> SAFE_HOLD.
    gk._state = GatekeeperState.BACKUP_STOP
    gk._aux_traj = None
    gk._stopped_since_t = 1.5
    d2 = gk.evaluate(t=2.5, pos=np.zeros(3), vel=np.zeros(3), depth_points=depth_pts)
    assert d2.state == GatekeeperState.SAFE_HOLD
    assert d2.reason == "stop_settled_replan_limit_safe_hold"


def test_tracker_adopt_latches_hold_clearance_violated_without_crashing():
    tracker = object.__new__(ReplanTrajectoryTracker)
    import threading
    tracker._gen_lock = threading.Lock()
    tracker._closed = False
    tracker._recovery_gen = 0
    tracker._last_replan_failed = False
    tracker._hold_clearance_violated_pending = False
    tracker._awaiting_post_recovery_replan = False
    tracker._consecutive_replan_failures = 0
    tracker._first_replan_failure_t = None
    tracker._max_consecutive_failures = None
    tracker._replan_failure_timeout_s = None
    tracker._gatekeeper = _make_gk()
    tracker.plans = []
    tracker.failed = None
    tracker._record_fallback = lambda *a, **k: None

    class _Sup:
        def record_replan_failure(self, *a, **k):
            pass

        def clear_replan_failure(self):
            pass

        def is_non_nominal_protected(self, *a, **k):
            return False

    tracker._recovery_supervisor = _Sup()

    bad_plan = LocalPlan(
        trajectory=None,
        waypoints=np.zeros((1, 3), dtype=float),
        v_tail=np.zeros(3, dtype=float),
        reaches_goal=False,
        reused=False,
        replan_failure=True,
        info={"error": "hold clearance violated", "failure_kind": HOLD_CLEARANCE_VIOLATED},
        failure_kind=HOLD_CLEARANCE_VIOLATED,
    )
    tracker._adopt(bad_plan, start_t=1.0, lag=0.0, source="bg")
    assert tracker._hold_clearance_violated_pending is True
    assert tracker._last_replan_failed is True
    assert tracker._consecutive_replan_failures == 1
    assert tracker.failed is None


def test_stop_settled_replan_count_resets_on_reset_escalation_and_nominal_resume():
    gk = _make_gk(
        max_stop_settled_replans=1,
        max_retreat_attempts=2,
        backup_stop_resume_s=0.1,
    )
    depth_pts = np.array([[0.21, 0.0, 0.0]], dtype=float)
    gk._state = GatekeeperState.BACKUP_STOP
    gk._aux_traj = None
    gk._stopped_since_t = 0.0

    # First settle timeout increments _stop_settled_replan_count to 1.
    d1 = gk.evaluate(t=1.0, pos=np.zeros(3), vel=np.zeros(3), depth_points=depth_pts)
    assert d1.state == GatekeeperState.NOMINAL
    assert d1.reason == "stop_settled_replan"
    assert gk._stop_settled_replan_count == 1

    # reset_escalation() (default full=False) must clear _stop_settled_replan_count.
    gk.reset_escalation()
    assert gk._stop_settled_replan_count == 0

    # A subsequent unrelated BACKUP_STOP settle must NOT immediately enter SAFE_HOLD.
    gk._state = GatekeeperState.BACKUP_STOP
    gk._aux_traj = None
    gk._stopped_since_t = 1.5
    d2 = gk.evaluate(t=2.5, pos=np.zeros(3), vel=np.zeros(3), depth_points=depth_pts)
    assert d2.state == GatekeeperState.NOMINAL
    assert d2.reason == "stop_settled_replan"
    assert gk._stop_settled_replan_count == 1

    # Clean resume BACKUP_STOP -> NOMINAL (backup_stop_resume) must also clear the counter.
    gk._state = GatekeeperState.BACKUP_STOP
    gk._aux_traj = None
    gk._stopped_since_t = 3.0
    gk._clear_since_t = None
    d3 = gk.evaluate(t=3.1, pos=np.zeros(3), vel=np.zeros(3), depth_points=np.zeros((0, 3)))
    assert d3.reason == "backup_stop_resume_wait"
    d4 = gk.evaluate(t=3.3, pos=np.zeros(3), vel=np.zeros(3), depth_points=np.zeros((0, 3)))
    assert d4.state == GatekeeperState.NOMINAL
    assert d4.reason == "backup_stop_resume"
    assert gk._stop_settled_replan_count == 0

    # Unrelated BACKUP_STOP after clean resume again gets a fresh settle allowance.
    gk._state = GatekeeperState.BACKUP_STOP
    gk._aux_traj = None
    gk._stopped_since_t = 4.0
    d5 = gk.evaluate(t=5.0, pos=np.zeros(3), vel=np.zeros(3), depth_points=depth_pts)
    assert d5.state == GatekeeperState.NOMINAL
    assert d5.reason == "stop_settled_replan"


def test_tracker_adopt_hold_clearance_violated_without_gatekeeper_uses_normal_failure_path():
    tracker = object.__new__(ReplanTrajectoryTracker)
    import threading
    tracker._gen_lock = threading.Lock()
    tracker._closed = False
    tracker._recovery_gen = 0
    tracker._last_replan_failed = False
    tracker._hold_clearance_violated_pending = False
    tracker._awaiting_post_recovery_replan = False
    tracker._consecutive_replan_failures = 0
    tracker._first_replan_failure_t = None
    tracker._max_consecutive_failures = 1
    tracker._replan_failure_timeout_s = None
    tracker._gatekeeper = None
    tracker.plans = []
    tracker.failed = None
    fallbacks = []
    tracker._record_fallback = lambda kind, detail: fallbacks.append((kind, detail))

    class _Sup:
        def record_replan_failure(self, *a, **k):
            pass

        def clear_replan_failure(self):
            pass

        def is_non_nominal_protected(self, *a, **k):
            return False

    tracker._recovery_supervisor = _Sup()

    bad_plan = LocalPlan(
        trajectory=None,
        waypoints=np.zeros((1, 3), dtype=float),
        v_tail=np.zeros(3, dtype=float),
        reaches_goal=False,
        reused=False,
        replan_failure=True,
        info={"error": "hold clearance violated", "failure_kind": HOLD_CLEARANCE_VIOLATED},
        failure_kind=HOLD_CLEARANCE_VIOLATED,
    )
    tracker._adopt(bad_plan, start_t=1.0, lag=0.0, source="bg")
    assert tracker._hold_clearance_violated_pending is False
    assert tracker._last_replan_failed is True
    assert tracker._consecutive_replan_failures == 1
    assert tracker.failed == "hold clearance violated"
    assert any(k == "hold_clearance_violated" for k, _ in fallbacks)


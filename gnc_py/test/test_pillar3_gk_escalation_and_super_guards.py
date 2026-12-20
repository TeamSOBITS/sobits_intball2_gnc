#!/usr/bin/env python3
"""Unit tests for Pillar 3: GK redesign, C5 v_meas wiring, finite escalation,
3D ProgressChecker, observability, source delay margins, and SUPER guards.
"""

from __future__ import annotations

import numpy as np
import pytest

from eval.gazebo.recording.log_scan import parse_gatekeeper
from sobits_intball2_gnc.guidance.estimation.velocity_estimator import (
    VelocityEstimate,
    VelocityEstimator,
)
from sobits_intball2_gnc.guidance.planners.common.local_guide import LocalGuide, PolylineRoute
from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlan
from sobits_intball2_gnc.guidance.safety import (
    EscalationLevel,
    GatekeeperState,
    ProgressChecker,
    SafetyGatekeeper,
    SafetyGatekeeperConfig,
    clip_eval_accel,
    select_conservative_velocity,
)
from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_trajectory import (
    GcopterTrajectory,
)
from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import (
    ReplanTrajectoryTracker,
)
from sobits_intball2_gnc.guidance.utils.quintic_hermite import (
    solve_quintic_hermite_coeffs,
)


def _make_straight_traj(p0=(0.0, 0.0, 0.0), v=(0.15, 0.0, 0.0), dur=10.0):
    p0_a = np.asarray(p0, dtype=float)
    v_a = np.asarray(v, dtype=float)
    z = np.zeros(3, dtype=float)
    p1 = p0_a + v_a * dur
    coeffs = solve_quintic_hermite_coeffs(p0_a, v_a, z, p1, v_a, z, dur)
    return GcopterTrajectory(coeffs[None, :, :], np.array([dur], dtype=float))


class _DummyMap:
    def __init__(self, grid=None, depth_pts=None, static_pts=None):
        self.grid = grid
        self._depth_pts = np.zeros((0, 3), dtype=float) if depth_pts is None else np.asarray(depth_pts, dtype=float)
        self.static_points = static_pts
        self.static_esdf = None
        self.sensor_fresh_fn = lambda: True

    def depth_occupied_cells(self):
        return self._depth_pts


class _DummyPlanner:
    def __init__(self, plans=None):
        self._plans = list(plans or [])
        self._idx = 0

    def plan(self, p0, v0, static_points, depth_points, active=None, t_active=0.0, t_now=0.0):
        if self._idx < len(self._plans):
            out = self._plans[self._idx]
            self._idx += 1
            return out
        traj = _make_straight_traj(p0=p0, v=(0.10, 0.0, 0.0), dur=8.0)
        return LocalPlan(
            trajectory=traj,
            waypoints=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            v_tail=np.zeros(3),
            reaches_goal=True,
            replan_failure=False,
            reused=False,
            info={"solve_s": 0.05, "collides": False},
        )


# ---------------------------------------------------------------------------
# 1. C5: VelocityEstimate stale, 3D vector selection, clip_eval_accel, stopped
# ---------------------------------------------------------------------------


def test_velocity_estimate_is_stale():
    est_empty = VelocityEstimate(pos=None, vel=[0.0, 0.0, 0.0], stamp=None)
    assert est_empty.is_stale(1.0, timeout=1.0) is True

    est_no_stamp = VelocityEstimate(pos=[0.0, 0.0, 0.0], vel=[0.1, 0.0, 0.0], stamp=None)
    assert est_no_stamp.is_stale(1.0, timeout=1.0) is True

    est = VelocityEstimate(pos=[0.0, 0.0, 0.0], vel=[0.1, 0.0, 0.0], stamp=10.0, max_dt=1.0)
    assert est.is_stale(10.5) is False
    assert est.is_stale(11.1) is True
    assert est.is_stale(11.1, timeout=2.0) is False

    ve = VelocityEstimator(alpha=0.5, max_dt=0.8)
    assert ve.is_stale(0.0) is True
    ve.update([0.0, 0.0, 0.0], 5.0)
    assert ve.is_stale(5.5) is False
    assert ve.is_stale(6.0) is True


def test_c5_3d_vector_selection_and_accel_clip():
    # Default: uses v_meas when ||v_meas|| >= ||v_eval||
    v_sel, stale = select_conservative_velocity([0.20, 0.0, 0.0], [0.10, 0.0, 0.0], False)
    assert not stale
    assert np.allclose(v_sel, [0.20, 0.0, 0.0])

    # ||v_eval|| > ||v_meas|| and same direction -> conservatively select v_eval
    v_sel2, _ = select_conservative_velocity([0.05, 0.0, 0.0], [0.20, 0.02, 0.0], False)
    assert np.allclose(v_sel2, [0.20, 0.02, 0.0])

    # ||v_eval|| > ||v_meas|| but opposite direction -> keep v_meas
    v_sel3, _ = select_conservative_velocity([0.10, 0.0, 0.0], [-0.20, 0.0, 0.0], False)
    assert np.allclose(v_sel3, [0.10, 0.0, 0.0])

    # Stale -> fallback to v_eval and stale=True
    v_sel4, stale4 = select_conservative_velocity([0.20, 0.0, 0.0], [0.05, 0.0, 0.0], True)
    assert stale4 is True
    assert np.allclose(v_sel4, [0.05, 0.0, 0.0])

    # clip_eval_accel strips opposing braking component
    a_clipped = clip_eval_accel([-0.05, 0.01, 0.0], [0.15, 0.0, 0.0])
    assert np.allclose(a_clipped, [0.0, 0.01, 0.0])
    a_fwd = clip_eval_accel([0.03, 0.0, 0.0], [0.15, 0.0, 0.0])
    assert np.allclose(a_fwd, [0.03, 0.0, 0.0])


def test_c5_stopped_judgment_uses_vel_meas_and_stale():
    cfg = SafetyGatekeeperConfig(
        enabled=True,
        monitor_rate_hz=10.0,
        human_hard_floor_m=0.09,
        stop_speed_tol_mps=0.02,
        backup_stop_resume_s=0.3,
        progress_check_enabled=False,
    )
    gk = SafetyGatekeeper(cfg)
    traj = _make_straight_traj(p0=(0.0, 0.0, 0.0), v=(0.04, 0.0, 0.0), dur=10.0)
    pos = np.array([0.0, 0.0, 0.0])
    # At x=0.0, surface clearance is 0.15 m; over 2.0 s lookahead (x=0.08 m) clearance drops to 0.07 m < 0.09 m -> BACKUP_STOP
    obs_close = np.array([[0.25, 0.0, 0.0]])

    dec0 = gk.evaluate(0.0, pos, np.array([0.04, 0.0, 0.0]), active_trajectory=traj, t_active=0.0, depth_points=obs_close)
    assert dec0.state == GatekeeperState.BACKUP_STOP

    # Even if v_eval=0 and aux_done, if v_meas is stale -> NOT stopped (stays in BACKUP_STOP)
    dec1 = gk.evaluate(
        3.0, pos, np.zeros(3), active_trajectory=traj, t_active=0.0,
        depth_points=np.empty((0, 3)), vel_meas=np.zeros(3), vel_meas_stale=True,
    )
    assert dec1.state == GatekeeperState.BACKUP_STOP
    assert dec1.reason == "backup_stop_active"

    # If v_meas is still moving (> 0.02 m/s) -> NOT stopped
    dec2 = gk.evaluate(
        4.0, pos, np.zeros(3), active_trajectory=traj, t_active=0.0,
        depth_points=np.empty((0, 3)), vel_meas=np.array([0.08, 0.0, 0.0]), vel_meas_stale=False,
    )
    assert dec2.state == GatekeeperState.BACKUP_STOP
    assert dec2.reason == "backup_stop_active"


# ---------------------------------------------------------------------------
# 2. Delay margin
# ---------------------------------------------------------------------------


def test_source_delay_margin_stereo_vs_gt():
    cfg_gt = SafetyGatekeeperConfig(enabled=True, active_depth_source="gt")
    cfg_st = SafetyGatekeeperConfig(enabled=True, active_depth_source="stereo")
    gk_gt = SafetyGatekeeper(cfg_gt)
    gk_st = SafetyGatekeeper(cfg_st)

    assert gk_gt.depth_delay_margin_for_source(v_close=0.0) == pytest.approx(0.0)
    assert gk_gt.depth_delay_margin_for_source(v_close=0.24) == pytest.approx(0.13)
    assert gk_st.depth_delay_margin_for_source(v_close=0.24) == pytest.approx(0.31)


# ---------------------------------------------------------------------------
# 3. Finite escalation (Level 0 -> 1 -> 2 RetreatAlongHistory -> 3 SAFE_HOLD -> ABORT)
# ---------------------------------------------------------------------------


class _KnownFreeMockGrid:
    def __init__(self, unknown_points=None):
        self._unknown = set(tuple(np.round(p, 2)) for p in (unknown_points or []))

    def depth_state(self, pt):
        key = tuple(np.round(pt, 2))
        if key in self._unknown:
            return 1  # UNKNOWN
        return 0  # FREE

    def static_occupied(self, pt):
        return False


def test_finite_escalation_to_retreat_safe_hold_and_abort():
    cfg = SafetyGatekeeperConfig(
        enabled=True,
        monitor_rate_hz=10.0,
        human_hard_floor_m=0.09,
        safe_hold_resume_m=0.145,
        backup_stop_resume_s=0.2,
        retreat_min_dist_m=0.05,
        retreat_max_dist_m=0.15,
        retreat_max_speed_mps=0.05,
        max_retreat_attempts=1,
        safe_hold_max_duration_s=2.0,
        progress_check_enabled=False,
    )
    gk = SafetyGatekeeper(cfg)
    traj = _make_straight_traj(p0=(0.20, 0.0, 0.0), v=(0.04, 0.0, 0.0), dur=10.0)
    grid = _KnownFreeMockGrid()
    obs = np.array([[0.42, 0.0, 0.0]])  # cur surface dist 0.12 m > 0.09 m; lookahead (0.08 m) -> 0.04 m < 0.09 m -> BACKUP_STOP

    # Seed traversed history from x=0.08 -> 0.20 (known free)
    gk.evaluate(0.0, np.array([0.08, 0.0, 0.0]), np.zeros(3), active_trajectory=traj, depth_points=np.empty((0, 3)), grid=grid)
    gk.evaluate(0.2, np.array([0.14, 0.0, 0.0]), np.zeros(3), active_trajectory=traj, depth_points=np.empty((0, 3)), grid=grid)

    pos = np.array([0.20, 0.0, 0.0])
    vel = np.array([0.01, 0.0, 0.0])

    # Hard floor on lookahead -> BACKUP_STOP
    d1 = gk.evaluate(0.4, pos, vel, active_trajectory=traj, t_active=0.0, depth_points=obs, grid=grid)
    assert d1.state == GatekeeperState.BACKUP_STOP

    # Start settle wait while stopped with obstacle still present
    d2 = gk.evaluate(0.6, pos, np.zeros(3), active_trajectory=traj, t_active=0.0, depth_points=obs, vel_meas=np.zeros(3), grid=grid)
    assert d2.state == GatekeeperState.BACKUP_STOP
    assert d2.reason == "backup_stop_settle_wait"

    # Settle timeout -> Level 2 RetreatAlongHistory (BACKUP_STOP with preserve_heading)
    d4 = gk.evaluate(1.6, pos, np.zeros(3), active_trajectory=traj, t_active=0.0, depth_points=obs, vel_meas=np.zeros(3), grid=grid)
    assert d4.state == GatekeeperState.BACKUP_STOP
    assert d4.escalation_level == EscalationLevel.RETREAT
    assert d4.preserve_heading is True
    assert d4.trajectory is not None
    ts = np.linspace(0.0, d4.trajectory.duration, 20)
    pts, vels, _ = d4.trajectory.sample_many(ts)
    assert float(np.max(np.linalg.norm(vels, axis=1))) <= cfg.retreat_max_speed_mps + 1e-3
    assert 0.05 - 1e-3 <= float(np.linalg.norm(pts[-1] - pos)) <= 0.15 + 1e-3

    # Wait for retreat to settle -> SAFE_HOLD
    d5 = gk.evaluate(8.0, pos, np.zeros(3), active_trajectory=traj, t_active=0.0, depth_points=obs, vel_meas=np.zeros(3), grid=grid)
    assert d5.state == GatekeeperState.SAFE_HOLD
    assert d5.escalation_level == EscalationLevel.SAFE_HOLD

    # SAFE_HOLD timeout -> ABORT
    d7 = gk.evaluate(11.5, pos, np.zeros(3), active_trajectory=traj, t_active=0.0, depth_points=obs, vel_meas=np.zeros(3), grid=grid)
    assert d7.state == GatekeeperState.ABORT
    assert d7.abort_requested is True
    assert d7.info["abort_triggered"] is True

    # reset_escalation restores NOMINAL
    gk.reset_escalation()
    assert gk.state == GatekeeperState.NOMINAL
    assert gk.escalation_level == EscalationLevel.NOMINAL


def test_retreat_along_history_allows_unknown_forbids_occupied():
    class _AllUnknownGrid:
        def depth_state(self, pt):
            return 1  # UNKNOWN

        def static_occupied(self, pt):
            return False

    class _AllOccupiedGrid:
        def depth_state(self, pt):
            return 2  # OCCUPIED

        def static_occupied(self, pt):
            return False

    cfg = SafetyGatekeeperConfig(enabled=True, progress_check_enabled=False)
    gk_unk = SafetyGatekeeper(cfg)
    gk_unk._record_pos_history(0.0, np.array([0.0, 0.0, 0.0]))
    gk_unk._record_pos_history(1.0, np.array([0.10, 0.0, 0.0]))
    ok_unk, _ = gk_unk._try_enter_retreat_along_history(
        1.5, np.array([0.10, 0.0, 0.0]), np.zeros(3), np.zeros(3),
        np.empty((0, 3)), np.empty((0, 3)), None, float("inf"),
        grid=_AllUnknownGrid(),
    )
    assert ok_unk is True

    gk_occ = SafetyGatekeeper(cfg)
    gk_occ._record_pos_history(0.0, np.array([0.0, 0.0, 0.0]))
    gk_occ._record_pos_history(1.0, np.array([0.10, 0.0, 0.0]))
    ok_occ, _ = gk_occ._try_enter_retreat_along_history(
        1.5, np.array([0.10, 0.0, 0.0]), np.zeros(3), np.zeros(3),
        np.empty((0, 3)), np.empty((0, 3)), None, float("inf"),
        grid=_AllOccupiedGrid(),
    )
    assert ok_occ is False


# ---------------------------------------------------------------------------
# 4. 3D ProgressChecker (retreat-loop detection + YIELD pause)
# ---------------------------------------------------------------------------


def test_3d_progress_checker_ignores_retreat_and_pauses_in_yield():
    pc = ProgressChecker(window_s=15.0, min_net_dist_m=0.08, min_angle_deg=15.0)
    goal = np.array([5.0, 0.0, 0.0])
    q = np.array([0.0, 0.0, 0.0, 1.0])

    assert pc.update(0.0, np.array([0.0, 0.0, 0.0]), q, goal) is False
    # Forward progress: d_goal drops 5.0 -> 4.85 (0.15 m >= 0.08 m)
    assert pc.update(3.0, np.array([0.15, 0.0, 0.0]), q, goal) is False
    # Retreat to x=0.05 (d_goal=4.95), then re-approach to x=0.14 (d_goal=4.86): NOT progress!
    assert pc.update(8.0, np.array([0.05, 0.0, 0.0]), q, goal) is False
    # Paused during YIELD for 10s -> does NOT fire
    assert pc.update(18.0, np.array([0.14, 0.0, 0.0]), q, goal, paused=True) is False
    # Unpaused at t=29.0 (active elapsed = (29 - 3) - 10 = 16s >= 15s) -> stalled!
    assert pc.update(29.0, np.array([0.14, 0.0, 0.0]), q, goal, paused=False) is True


# ---------------------------------------------------------------------------
# 5. Observability & log_scan.parse_gatekeeper
# ---------------------------------------------------------------------------


def test_observability_metrics_and_log_scan():
    cfg = SafetyGatekeeperConfig(enabled=True, active_depth_source="stereo")
    gk = SafetyGatekeeper(cfg)
    traj = _make_straight_traj()
    dec = gk.evaluate(0.0, np.zeros(3), np.zeros(3), active_trajectory=traj, depth_points=np.empty((0, 3)))
    for key in (
        "escalation_level", "suppress_reason",
        "active_cluster_id",
        "safe_hold_dwell_s", "abort_triggered", "collides", "v_meas_stale",
        "active_depth_source", "depth_delay_margin_m", "progress_stalled",
    ):
        assert key in dec.info
        assert dec.info[key] is not None

    log_line = (
        "[GuidanceExecutor] gatekeeper: summary (state=SAFE_HOLD, yield_dwell_s=1.200, "
        "backup_stop_dwell_s=0.500, emergency_brake_dwell_s=0.000, transition_count=4, "
        "escalation_level=3, escape_latch=True, safe_hold_dwell_s=2.500, "
        "max_cluster_yield=2, collides=False, suppress_reason=cluster_yield_limit, "
        "abort_triggered=False) [reason=cluster_yield_limit_safe_hold]"
    )
    parsed = parse_gatekeeper(log_line)
    assert parsed is not None
    assert parsed["final_state"] == "SAFE_HOLD"
    assert parsed["max_escalation_level"] == 3
    assert parsed["max_cluster_yield_count"] == 2
    assert parsed["escape_latch_ever_active"] is True
    assert parsed["safe_hold_dwell_s"] == pytest.approx(2.5)
    assert parsed["safe_hold_count"] == 1
    assert parsed["last_suppress_reason"] == "cluster_yield_limit"


# ---------------------------------------------------------------------------
# 6. SUPER 2-stage escapePathSearch & solve_overrun / ts_WT regression guards
# ---------------------------------------------------------------------------


class _EscapeMockGrid:
    def __init__(self):
        self.resolution = 0.05

    def static_occupied(self, pt):
        return False

    def depth_occupied(self, pt):
        return False

    def inflated_occupied(self, pt):
        # x < 0.12 is inside plan_hard
        return float(pt[0]) < 0.12


def test_super_two_stage_escape_path_search():
    route = PolylineRoute([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    grid = _EscapeMockGrid()
    guide = LocalGuide(route, grid, (np.array([-1.0, -1.0, -1.0]), np.array([2.0, 2.0, 2.0])))
    chain = guide.escape_path_search(np.array([0.0, 0.0, 0.0]), grid=grid)
    assert chain is not None
    assert len(chain) >= 2
    assert not grid.inflated_occupied(chain[-1].tolist())


def test_super_solve_overrun_and_ts_wt_regression_guards():
    planner = _DummyPlanner()
    om = _DummyMap()
    tracker = ReplanTrajectoryTracker(
        p0=np.zeros(3),
        p_target=np.array([2.0, 0.0, 0.0]),
        pose_fn=lambda: (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), 0.0),
        tf_fresh_fn=lambda _s: True,
        q0=np.array([0.0, 0.0, 0.0, 1.0]),
        planner=planner,
        obstacle_map=om,
        async_replan=False,
        replan_forward_dt=0.5,
    )
    initial_active = tracker._active
    assert tracker.last_replan_collides is False

    # Solve overrun: pending_lag_sim_s=0.8 > replan_forward_dt=0.5 -> rejected
    overrun_plan = LocalPlan(
        trajectory=_make_straight_traj(dur=5.0),
        waypoints=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        v_tail=np.zeros(3),
        reaches_goal=True,
        replan_failure=False,
        reused=False,
        info={"solve_s": 0.1, "ts_WT": 1.0, "collides": False},
    )
    tracker._adopt(overrun_plan, start_t=1.0, lag=0.8, source="async")
    assert tracker._active is initial_active
    assert any(
        (ev[0] if isinstance(ev, tuple) else ev) == "solve_overrun"
        for ev in tracker.fallback_events
    )

    # Valid plan at ts_WT=2.0 -> accepted
    good_plan = LocalPlan(
        trajectory=_make_straight_traj(dur=5.0),
        waypoints=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        v_tail=np.zeros(3),
        reaches_goal=True,
        replan_failure=False,
        reused=False,
        info={"solve_s": 0.1, "ts_WT": 2.0, "collides": False},
    )
    tracker._adopt(good_plan, start_t=2.0, lag=0.0, source="sync")
    assert tracker._active is good_plan
    assert tracker._committed_ts_WT == pytest.approx(2.0)

    # Regressive plan: new_ts_WT=1.5 < committed_ts_WT=2.0 -> rejected
    reg_plan = LocalPlan(
        trajectory=_make_straight_traj(dur=5.0),
        waypoints=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        v_tail=np.zeros(3),
        reaches_goal=True,
        replan_failure=False,
        reused=False,
        info={"solve_s": 0.1, "ts_WT": 1.5, "collides": False},
    )
    tracker._adopt(reg_plan, start_t=1.5, lag=0.0, source="sync")
    assert tracker._active is good_plan
    assert any(
        (ev[0] if isinstance(ev, tuple) else ev) == "ts_wt_regression"
        for ev in tracker.fallback_events
    )


def test_c1_max_retreat_attempts_transitions_to_safe_hold_and_abort():
    cfg = SafetyGatekeeperConfig(
        enabled=True,
        monitor_rate_hz=10.0,
        max_retreat_attempts=2,
        retreat_min_dist_m=0.05,
        retreat_max_dist_m=0.15,
        retreat_max_speed_mps=0.05,
        backup_stop_resume_s=0.3,
        safe_hold_max_duration_s=1.5,
        progress_check_enabled=True,
        progress_window_s=0.5,
        progress_min_net_dist_m=0.20,
    )
    gk = SafetyGatekeeper(cfg)
    traj = _make_straight_traj(p0=(0.20, 0.0, 0.0), v=(0.0, 0.0, 0.0), dur=10.0)
    grid = _KnownFreeMockGrid()
    goal = np.array([2.0, 0.0, 0.0])

    gk.evaluate(0.0, np.array([0.08, 0.0, 0.0]), np.zeros(3), active_trajectory=traj, depth_points=np.empty((0, 3)), grid=grid, goal_pos=goal)
    gk.evaluate(0.2, np.array([0.14, 0.0, 0.0]), np.zeros(3), active_trajectory=traj, depth_points=np.empty((0, 3)), grid=grid, goal_pos=goal)
    pos = np.array([0.20, 0.0, 0.0])
    gk.evaluate(0.4, pos, np.zeros(3), active_trajectory=traj, depth_points=np.empty((0, 3)), grid=grid, goal_pos=goal)

    # Progress stall -> Retreat #1
    d1 = gk.evaluate(1.0, pos, np.zeros(3), active_trajectory=traj, depth_points=np.empty((0, 3)), grid=grid, goal_pos=goal)
    assert d1.state == GatekeeperState.BACKUP_STOP
    assert gk._retreat_attempts == 1

    # Manually return to NOMINAL (simulating retreat settled without clear)
    gk._transition(4.0, GatekeeperState.NOMINAL, "test_resume")
    gk._vision_backup_active = False
    gk._aux_traj = None

    # Progress stall -> Retreat #2
    d2 = gk.evaluate(4.2, pos, np.zeros(3), active_trajectory=traj, depth_points=np.empty((0, 3)), grid=grid, goal_pos=goal)
    assert d2.state == GatekeeperState.BACKUP_STOP
    assert gk._retreat_attempts == 2

    gk._transition(7.0, GatekeeperState.NOMINAL, "test_resume_2")
    gk._vision_backup_active = False
    gk._aux_traj = None

    # Progress stall with _retreat_attempts == max_retreat_attempts -> SAFE_HOLD -> ABORT
    d3 = gk.evaluate(7.2, pos, np.zeros(3), active_trajectory=traj, depth_points=np.empty((0, 3)), grid=grid, goal_pos=goal)
    assert d3.state == GatekeeperState.SAFE_HOLD
    # Keep an obstacle within safe_hold_resume_m so SAFE_HOLD does not recover and times out to ABORT
    close_obs = np.array([[0.41, 0.0, 0.0]])
    d4 = gk.evaluate(9.0, pos, np.zeros(3), active_trajectory=traj, depth_points=close_obs, grid=grid, goal_pos=goal)
    assert d4.state == GatekeeperState.ABORT
    assert d4.abort_requested is True


def test_c2_async_replan_allows_14s_solve_and_post_recovery():
    planner = _DummyPlanner()
    om = _DummyMap()
    tracker = ReplanTrajectoryTracker(
        p0=np.zeros(3),
        p_target=np.array([2.0, 0.0, 0.0]),
        pose_fn=lambda: (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), 0.0),
        tf_fresh_fn=lambda _s: True,
        q0=np.array([0.0, 0.0, 0.0, 1.0]),
        planner=planner,
        obstacle_map=om,
        async_replan=True,
        replan_forward_dt=1.0,
    )
    # Async replan with solve_s=1.4s must NOT be rejected when replan_forward_dt=1.0
    plan_14s = LocalPlan(
        trajectory=_make_straight_traj(dur=5.0),
        waypoints=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        v_tail=np.zeros(3),
        reaches_goal=True,
        replan_failure=False,
        reused=False,
        info={"solve_s": 1.4, "collides": False},
    )
    tracker._adopt(plan_14s, start_t=1.0, lag=0.0, source="async")
    assert tracker._active is plan_14s

    # Post-recovery replan must NOT be rejected for solve_overrun even if solve_s is large
    tracker._awaiting_post_recovery_replan = True
    tracker._post_recovery_t = 2.0
    post_rec_plan = LocalPlan(
        trajectory=_make_straight_traj(dur=5.0),
        waypoints=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        v_tail=np.zeros(3),
        reaches_goal=True,
        replan_failure=False,
        reused=False,
        info={"solve_s": 5.0, "collides": False},
    )
    tracker._adopt(post_rec_plan, start_t=2.5, lag=0.0, source="async")
    assert tracker._active is post_rec_plan
    assert tracker._awaiting_post_recovery_replan is False


def test_m3_vel_meas_stale_max_stop_wait_transitions_to_safe_hold():
    cfg = SafetyGatekeeperConfig(
        enabled=True,
        monitor_rate_hz=10.0,
        human_hard_floor_m=0.09,
        max_stop_wait_s=5.0,
        progress_check_enabled=False,
    )
    gk = SafetyGatekeeper(cfg)
    traj = _make_straight_traj(p0=(0.0, 0.0, 0.0), v=(0.04, 0.0, 0.0), dur=10.0)
    pos = np.zeros(3)
    obs_close = np.array([[0.25, 0.0, 0.0]])

    d0 = gk.evaluate(0.0, pos, np.array([0.04, 0.0, 0.0]), active_trajectory=traj, t_active=0.0, depth_points=obs_close)
    assert d0.state == GatekeeperState.BACKUP_STOP

    d1 = gk.evaluate(3.0, pos, np.zeros(3), active_trajectory=traj, t_active=0.0, depth_points=np.empty((0, 3)), vel_meas=np.zeros(3), vel_meas_stale=True)
    assert d1.state == GatekeeperState.BACKUP_STOP

    # Exceeding max_stop_wait_s while vel_meas_stale -> SAFE_HOLD
    d2 = gk.evaluate(5.1, pos, np.zeros(3), active_trajectory=traj, t_active=0.0, depth_points=np.empty((0, 3)), vel_meas=np.zeros(3), vel_meas_stale=True)
    assert d2.state == GatekeeperState.SAFE_HOLD


def test_m5_safe_hold_recovers_to_nominal_and_resets_escalation():
    cfg = SafetyGatekeeperConfig(
        enabled=True,
        monitor_rate_hz=10.0,
        safe_hold_resume_m=0.145,
        backup_stop_resume_s=0.5,
        safe_hold_max_duration_s=10.0,
        progress_check_enabled=False,
    )
    gk = SafetyGatekeeper(cfg)
    traj = _make_straight_traj(p0=(0.0, 0.0, 0.0), v=(0.0, 0.0, 0.0), dur=10.0)
    pos = np.zeros(3)

    gk._retreat_attempts = 2
    gk._enter_safe_hold(1.0, "test_safe_hold")
    assert gk.state == GatekeeperState.SAFE_HOLD

    # Clear for 0.5s -> recover to NOMINAL and reset escalation counters
    d1 = gk.evaluate(1.2, pos, np.zeros(3), active_trajectory=traj, depth_points=np.empty((0, 3)))
    assert d1.state == GatekeeperState.SAFE_HOLD
    assert d1.reason == "safe_hold_resume_wait"

    d2 = gk.evaluate(1.8, pos, np.zeros(3), active_trajectory=traj, depth_points=np.empty((0, 3)))
    assert d2.state == GatekeeperState.NOMINAL
    assert d2.reason == "safe_hold_resume"
    assert gk.escalation_level == EscalationLevel.NOMINAL
    assert gk._retreat_attempts == 0


def test_m2_minor_progress_checker_skips_when_goal_reached():
    cfg = SafetyGatekeeperConfig(
        enabled=True,
        monitor_rate_hz=10.0,
        progress_check_enabled=True,
        progress_window_s=1.0,
        progress_min_net_dist_m=0.10,
    )
    gk = SafetyGatekeeper(cfg)
    traj = _make_straight_traj(p0=(0.0, 0.0, 0.0), v=(0.0, 0.0, 0.0), dur=10.0)
    pos = np.zeros(3)
    goal = np.array([1.0, 0.0, 0.0])

    gk.evaluate(0.0, pos, np.zeros(3), active_trajectory=traj, depth_points=np.empty((0, 3)), goal_pos=goal, goal_reached=True)
    dec = gk.evaluate(2.0, pos, np.zeros(3), active_trajectory=traj, depth_points=np.empty((0, 3)), goal_pos=goal, goal_reached=True)
    assert dec.state == GatekeeperState.NOMINAL
    assert dec.info["progress_stalled"] is False


def test_progress_checker_spatial_detour_no_false_stall_and_oscillation_stalls():
    goal = np.array([5.0, 0.0, 0.0])
    q = np.array([0.0, 0.0, 0.0, 1.0])

    # Straight detour moving away from goal at constant attitude (v=0.05 m/s, 1.5 m over 30 s)
    pc_detour = ProgressChecker(window_s=18.0, min_net_dist_m=0.08, min_angle_deg=15.0, spatial_progress_m=0.25)
    for k in range(31):
        t = float(k)
        pos = np.array([-0.05 * t, 0.0, 0.0])
        assert pc_detour.update(t, pos, q, goal) is False

    # Back-and-forth oscillation within radius < 0.20 m (peak-to-peak < 0.25 m) DOES trigger stall at window_s
    pc_osc = ProgressChecker(window_s=18.0, min_net_dist_m=0.08, min_angle_deg=15.0, spatial_progress_m=0.25)
    assert pc_osc.update(0.0, np.array([0.0, 0.0, 0.0]), q, goal) is False
    for k in range(1, 18):
        y = 0.10 if (k % 2 == 1) else -0.10
        assert pc_osc.update(float(k), np.array([0.0, y, 0.0]), q, goal) is False
    assert pc_osc.update(18.0, np.array([0.0, -0.10, 0.0]), q, goal) is True


def test_retreat_along_history_after_stationary_unknown_and_occupied():
    class _AllUnknownGrid:
        def depth_state(self, pt):
            return 1  # UNKNOWN

        def static_occupied(self, pt):
            return False

    class _AllOccupiedGrid:
        def depth_state(self, pt):
            return 2  # OCCUPIED

        def static_occupied(self, pt):
            return False

    cfg = SafetyGatekeeperConfig(
        enabled=True,
        progress_check_enabled=False,
        vision_backup_history_s=10.0,
    )
    gk = SafetyGatekeeper(cfg)
    for k, x in enumerate((0.0, 0.04, 0.08, 0.12)):
        gk._record_pos_history(float(k), np.array([x, 0.0, 0.0]))

    # Stationary for >= 10 s at [0.12, 0, 0]: time-windowed _pos_history prunes older points
    gk._record_pos_history(15.0, np.array([0.12, 0.0, 0.0]))
    assert len(gk._pos_history) == 1

    # Spatial history retains traversed path -> RetreatAlongHistory succeeds with UNKNOWN (1)
    ok_unk, _ = gk._try_enter_retreat_along_history(
        15.5, np.array([0.12, 0.0, 0.0]), np.zeros(3), np.zeros(3),
        np.empty((0, 3)), np.empty((0, 3)), None, float("inf"),
        grid=_AllUnknownGrid(),
    )
    assert ok_unk is True
    assert gk.active_aux_trajectory is not None

    # OCCUPIED (2) must still be rejected
    gk.reset_escalation()
    ok_occ, _ = gk._try_enter_retreat_along_history(
        15.6, np.array([0.12, 0.0, 0.0]), np.zeros(3), np.zeros(3),
        np.empty((0, 3)), np.empty((0, 3)), None, float("inf"),
        grid=_AllOccupiedGrid(),
    )
    assert ok_occ is False

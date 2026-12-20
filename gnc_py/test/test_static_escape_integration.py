"""Integration tests for Commit B: Trial 2 two-phase static wall-escape wiring (Items 3-9)."""

import contextlib
import threading
import time
import math

import numpy as np
import pytest

from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlan, LocalPlanError
from sobits_intball2_gnc.guidance.safety import (
    GatekeeperDecision,
    GatekeeperState,
    SafetyGatekeeper,
    SafetyGatekeeperConfig,
)
from sobits_intball2_gnc.guidance.planners.gcopter_minco.gcopter_trajectory import (
    GcopterTrajectory,
)
from sobits_intball2_gnc.guidance.trajectory_tracking.replan_trajectory_tracker import (
    ReplanTrajectoryTracker,
)
from sobits_intball2_gnc.guidance.utils.static_escape import (
    CAMERA_AXIS_MAIN,
    select_escape_camera_axis,
)


def _make_straight_traj(p0=(0.0, 0.0, 0.0), vx=0.1, dur=10.0):
    coeffs = np.zeros((1, 3, 6), dtype=float)
    coeffs[0, :, 0] = np.asarray(p0, dtype=float)
    coeffs[0, 0, 1] = float(vx)
    return GcopterTrajectory(coeffs, np.array([float(dur)], dtype=float))


def _make_plan(p0=(0.0, 0.0, 0.0), vx=0.1, dur=10.0):
    return LocalPlan(
        trajectory=_make_straight_traj(p0=p0, vx=vx, dur=dur),
        waypoints=np.array([list(p0), [p0[0] + 1.0, p0[1], p0[2]]], dtype=float),
        v_tail=np.zeros(3, dtype=float),
        reaches_goal=False,
        replan_failure=False,
        reused=False,
        info={"solve_s": 0.01, "collides": False},
    )


class _PlaneEsdf:
    """Analytic ESDF for a single infinite plane wall.

    Signed center-to-wall distance is ``(pos[axis] - wall_coord) * normal_sign``.
    """

    def __init__(self, axis=0, wall_coord=-0.13, normal_sign=1.0):
        self._axis = int(axis)
        self._wall = float(wall_coord)
        self._sign = float(normal_sign)

    def distance(self, pt):
        return (float(pt[self._axis]) - self._wall) * self._sign


class _ConstantEsdf:
    def __init__(self, dist_m=1.0):
        self._d = float(dist_m)

    def distance(self, _pt):
        return self._d


class _MockGrid:
    """Lightweight offline OccupancyGrid stub for segment_known_free & depth frame counter."""

    def __init__(self, resolution=0.05, depth_state_fn=None):
        self.resolution = float(resolution)
        self.depth_ttl_s = 4.5
        self._depth_state_fn = depth_state_fn or (lambda _pt: 0)
        self._frame_count = 1
        self._last_seen_s = 0.0

    def depth_layer_enabled(self):
        return True

    def depth_state(self, pt):
        return int(self._depth_state_fn(pt))

    def depth_last_seen_s(self, _pt):
        return float(self._last_seen_s)

    def depth_update_count(self):
        return int(self._frame_count)

    def advance_frame(self, now_s, depth_state_fn=None):
        self._frame_count += 1
        self._last_seen_s = float(now_s)
        if depth_state_fn is not None:
            self._depth_state_fn = depth_state_fn


class _MockMap:
    def __init__(self, static_esdf, grid, depth_points=None, depth_source="virtual"):
        self.static_esdf = static_esdf
        self.static_points = np.zeros((0, 3), dtype=float)
        self.grid = grid
        self._depth_points = (
            np.zeros((0, 3), dtype=float)
            if depth_points is None
            else np.asarray(depth_points, dtype=float).reshape(-1, 3)
        )
        self._depth_source = depth_source
        self.last_depth_stamp = 0.0

    def depth_occupied_cells(self):
        return self._depth_points

    def depth_source_frame_count(self):
        return self.grid.depth_update_count() if self.grid is not None else 0

    def sensor_fresh_fn(self):
        return True

    @contextlib.contextmanager
    def hold_depth_ttl(self, now_s=None):
        yield self


class _RecordingPlanner:
    def __init__(self, fail_near_wall=False, esdf=None, min_center_dist=0.18):
        self.grid = None
        self.calls = []
        self._fail_near_wall = fail_near_wall
        self._esdf = esdf
        self._min_center_dist = float(min_center_dist)

    def plan(self, p, v, static, depth, active=None, t_active=0.0, t_now=None):
        p_arr = np.asarray(p, dtype=float).reshape(3)
        self.calls.append((p_arr.copy(), np.asarray(v, dtype=float).reshape(3), t_now))
        if self._fail_near_wall and self._esdf is not None:
            if self._esdf.distance(p_arr) < self._min_center_dist:
                raise LocalPlanError("start inside plan_hard_static")
        return _make_plan(p0=p_arr)


def test_item3_wall_start_known_free_push_without_rotation_settle_handoff():
    """Item 3: Wall start + KNOWN FREE -> PUSH without rotation -> SETTLE -> HANDOFF."""
    esdf = _PlaneEsdf(axis=0, wall_coord=-0.13, normal_sign=1.0)  # d_stat(0) = 0.03 m
    grid = _MockGrid(depth_state_fn=lambda _pt: 0)
    obs_map = _MockMap(static_esdf=esdf, grid=grid)
    planner = _RecordingPlanner(fail_near_wall=True, esdf=esdf, min_center_dist=0.18)

    # Start rotated 90 deg (-Y) to verify PUSH does not rotate when KNOWN_FREE.
    q0 = np.array([0.0, 0.0, -np.sin(np.pi / 4.0), np.cos(np.pi / 4.0)], dtype=float)
    pos = np.array([0.0, 0.0, 0.0], dtype=float)
    t_now = [0.0]

    tracker = ReplanTrajectoryTracker(
        pos.copy(),
        np.array([2.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q0.copy(), t_now[0]),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=obs_map,
        async_replan=False,
        departure_look_enabled=True,
        braking_cap_enabled=True,
        fov_alignment_enabled=True,
        static_escape_enabled=True,
    )

    states = []
    push_speeds = []
    dt = 0.1
    for step_idx in range(30):
        t_now[0] = step_idx * dt
        grid._last_seen_s = t_now[0]
        p_ref, v_ref, _a_ref, q_ref = tracker.sample(t_now[0])
        states.append(tracker.static_escape_state)
        if tracker.static_escape_state == "PUSH":
            assert np.allclose(q_ref, q0, atol=1e-9)
            spd = float(np.linalg.norm(v_ref))
            push_speeds.append(spd)
            if spd > 1e-6:
                assert spd == pytest.approx(0.04, abs=1e-6)
                assert v_ref[0] > 0.039
        pos = p_ref.copy()
        if step_idx > 0 and tracker.static_escape_state == "IDLE":
            break

    assert "LOOK" not in states
    assert "PUSH" in states
    assert sum(1 for s in push_speeds if abs(s - 0.04) < 1e-6) >= 10
    assert tracker.static_escape_state == "IDLE"
    assert tracker.failed is None
    assert pos[0] >= 0.06 - 1e-6  # d_stat >= 0.09 m
    assert len(planner.calls) >= 2
    assert not any(
        (ev == "departure_look_timeout" or (isinstance(ev, tuple) and ev[0] == "departure_look_timeout"))
        for ev in tracker.fallback_events
    )
    assert tracker.freeze_timeout_triggered is False


def test_item4_rear_unknown_look_fixed_direction_aligns_and_pushes_on_new_depth_frame():
    """Item 4: Rear UNKNOWN -> LOOK direction stays fixed, aligns <=15 deg + new depth frame -> PUSH."""
    # Wall at x=+0.13 (normal -X): escape direction is [-1, 0, 0], behind initial camera +X.
    esdf = _PlaneEsdf(axis=0, wall_coord=0.13, normal_sign=-1.0)  # d_stat(0) = 0.03 m
    grid = _MockGrid(depth_state_fn=lambda pt: 1 if pt[0] < -0.02 else 0)
    obs_map = _MockMap(static_esdf=esdf, grid=grid)
    planner = _RecordingPlanner(fail_near_wall=True, esdf=esdf, min_center_dist=0.18)

    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    q_meas = [q0.copy()]
    pos = np.array([0.0, 0.0, 0.0], dtype=float)
    t_now = [0.0]

    tracker = ReplanTrajectoryTracker(
        pos.copy(),
        np.array([-2.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q_meas[0].copy(), t_now[0]),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=obs_map,
        path_facing_max_rate_deg=90.0,
        async_replan=False,
        static_escape_enabled=True,
    )

    dt = 0.1
    frozen_dirs = []
    aligned_step = None
    checked_a = False
    checked_b = False
    checked_c = False
    for step_idx in range(40):
        t_now[0] = step_idx * dt
        p_ref, v_ref, _a_ref, q_ref = tracker.sample(t_now[0])
        q_meas[0] = q_ref.copy()
        if aligned_step is not None:
            if step_idx == aligned_step + 1:
                assert tracker.static_escape_state == "LOOK"
                checked_a = True
            elif step_idx == aligned_step + 2:
                assert tracker.static_escape_state == "LOOK"
                checked_b = True
            elif step_idx == aligned_step + 3:
                assert tracker.static_escape_state == "PUSH"
                checked_c = True
        if tracker.static_escape_state == "LOOK":
            frozen_dirs.append(tracker.static_escape_direction.copy())
            assert np.allclose(p_ref, pos, atol=1e-9)
            assert np.allclose(v_ref, 0.0, atol=1e-9)
            sel = select_escape_camera_axis(
                tracker.static_escape_direction, q_ref, {"main": CAMERA_AXIS_MAIN}
            )
            if sel.rotation_angle_deg <= 15.0 and aligned_step is None:
                aligned_step = step_idx
        elif tracker.static_escape_state == "PUSH":
            break

        if aligned_step is not None:
            if step_idx == aligned_step:
                # (a) Map becomes FREE with NO new depth frame -> must stay in LOOK.
                grid._depth_state_fn = lambda _pt: 0
            elif step_idx == aligned_step + 1:
                # (b) New depth frame arrives while map is still UNKNOWN -> must stay in LOOK.
                grid.advance_frame(t_now[0], depth_state_fn=lambda pt: 1 if pt[0] < -0.02 else 0)
                obs_map.last_depth_stamp = t_now[0]
            elif step_idx == aligned_step + 2:
                # (c) New depth frame arrives when map is FREE -> transitions to PUSH.
                grid.advance_frame(t_now[0], depth_state_fn=lambda _pt: 0)
                obs_map.last_depth_stamp = t_now[0]

    assert aligned_step is not None
    assert checked_a and checked_b and checked_c
    assert len(frozen_dirs) >= 3
    for d in frozen_dirs:
        assert np.allclose(d, frozen_dirs[0], atol=1e-12)
        assert d[0] < -0.9
    assert tracker.static_escape_state == "PUSH"
    assert tracker.failed is None


def test_item5_look_timeout_no_movement_and_aborts():
    """Item 5: LOOK timeout -> no movement, ABORT(static_escape_look_timeout)."""
    esdf = _PlaneEsdf(axis=0, wall_coord=0.13, normal_sign=-1.0)
    grid = _MockGrid(depth_state_fn=lambda _pt: 1)  # Always UNKNOWN
    obs_map = _MockMap(static_esdf=esdf, grid=grid)
    planner = _RecordingPlanner(fail_near_wall=True, esdf=esdf, min_center_dist=0.18)

    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    pos = np.array([0.0, 0.0, 0.0], dtype=float)
    t_now = [0.0]

    tracker = ReplanTrajectoryTracker(
        pos.copy(),
        np.array([-2.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q0.copy(), t_now[0]),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=obs_map,
        path_facing_max_rate_deg=90.0,
        async_replan=False,
        static_escape_enabled=True,
        static_escape_look_timeout_s=2.5,
    )

    dt = 0.25
    for step_idx in range(15):
        t_now[0] = step_idx * dt
        p_ref, v_ref, _a_ref, _q_ref = tracker.sample(t_now[0])
        assert np.linalg.norm(p_ref - pos) < 1e-6
        assert np.linalg.norm(v_ref) < 1e-9
        if tracker.failed is not None:
            break

    assert tracker.static_escape_state == "ABORT"
    assert tracker.failed == "static_escape_look_timeout"


def test_item6_normal_start_inactive_identical_vref_to_baseline():
    """Item 6: Normal start (d_stat >= 0.06 m) -> escape inactive, v_ref identical to baseline."""
    esdf = _ConstantEsdf(dist_m=1.0)  # d_stat = 0.90 m >= 0.06 m
    grid = _MockGrid(depth_state_fn=lambda _pt: 0)
    obs_map = _MockMap(static_esdf=esdf, grid=grid)
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)

    def _run(enabled):
        pos = np.array([0.0, 0.0, 0.0], dtype=float)
        t_now = [0.0]
        planner = _RecordingPlanner()
        tracker = ReplanTrajectoryTracker(
            pos.copy(),
            np.array([2.0, 0.0, 0.0]),
            pose_fn=lambda: (pos.copy(), q0.copy(), t_now[0]),
            tf_fresh_fn=lambda _s: True,
            q0=q0,
            planner=planner,
            obstacle_map=obs_map,
            async_replan=False,
            departure_look_enabled=False,
            static_escape_enabled=enabled,
        )
        out = []
        for i in range(20):
            t_now[0] = i * 0.1
            p_r, v_r, a_r, q_r = tracker.sample(t_now[0])
            pos = p_r.copy()
            out.append((p_r, v_r, a_r, q_r))
            assert tracker.static_escape_state == "IDLE"
            assert tracker.static_escape_attempts == 0
        return out

    base_seq = _run(False)
    esc_seq = _run(True)
    for (p0, v0, a0, q0_s), (p1, v1, a1, q1_s) in zip(base_seq, esc_seq):
        assert np.allclose(p0, p1, atol=1e-12)
        assert np.allclose(v0, v1, atol=1e-12)
        assert np.allclose(a0, a1, atol=1e-12)
        assert np.allclose(q0_s, q1_s, atol=1e-12)


def test_item7_dynamic_obstacle_during_push_triggers_gk_and_stops_pushing():
    """Item 7: Dynamic obstacle enters during PUSH (Gatekeeper BACKUP_STOP/EMERGENCY_BRAKE) -> pushing stops."""
    esdf = _PlaneEsdf(axis=0, wall_coord=-0.13, normal_sign=1.0)  # d_stat(0) = 0.03 m
    grid = _MockGrid(depth_state_fn=lambda _pt: 0)
    obs_map = _MockMap(static_esdf=esdf, grid=grid)
    planner = _RecordingPlanner(fail_near_wall=True, esdf=esdf, min_center_dist=0.18)

    gk = SafetyGatekeeper(
        SafetyGatekeeperConfig(
            enabled=True,
            monitor_rate_hz=10.0,
            robot_radius_m=0.10,
            human_hard_floor_m=0.09,
            static_hard_floor_m=0.04,
            static_resume_margin_m=0.02,
            backup_require_known_free=False,
        )
    )
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    pos = np.array([0.0, 0.0, 0.0], dtype=float)
    t_now = [0.0]

    tracker = ReplanTrajectoryTracker(
        pos.copy(),
        np.array([2.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q0.copy(), t_now[0]),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=obs_map,
        safety_gatekeeper=gk,
        async_replan=False,
        static_escape_enabled=True,
    )

    dt = 0.1
    # Step 3 ticks in PUSH: should move cleanly in +X.
    for i in range(3):
        t_now[0] = i * dt
        grid._last_seen_s = t_now[0]
        p_ref, v_ref, _a_ref, _q_ref = tracker.sample(t_now[0])
        assert tracker.static_escape_state == "PUSH"
        assert tracker.gatekeeper_state == GatekeeperState.NOMINAL
        assert v_ref[0] == pytest.approx(0.04, abs=1e-6)
        pos = p_ref.copy()

    # Inject human obstacle directly in front of robot within human_hard_floor_m (0.06 m < 0.09 m).
    obs_map._depth_points = np.array([[pos[0] + 0.16, 0.0, 0.0]], dtype=float)
    push_s_before_hold = tracker._static_escape.push_s
    prev_timer = None
    for i in range(3, 7):
        t_now[0] = i * dt
        grid._last_seen_s = t_now[0]
        p_ref, v_ref, _a_ref, _q_ref = tracker.sample(t_now[0])
        assert tracker.static_escape_state == "PUSH"
        assert tracker.gatekeeper_state in (
            GatekeeperState.BACKUP_STOP,
            GatekeeperState.EMERGENCY_BRAKE,
        )
        assert v_ref[0] <= 1e-6
        assert tracker._static_escape.push_s == pytest.approx(push_s_before_hold, abs=1e-12)
        push_timer = t_now[0] - tracker._static_escape.push_start_t
        if prev_timer is not None:
            assert push_timer > prev_timer
        prev_timer = push_timer


def test_item8_post_recovery_near_wall_triggers_static_escape():
    """Item 8: Post-recovery near-wall state -> triggers static escape."""
    esdf = _PlaneEsdf(axis=0, wall_coord=-0.13, normal_sign=1.0)
    grid = _MockGrid(depth_state_fn=lambda _pt: 0)
    obs_map = _MockMap(static_esdf=esdf, grid=grid)
    planner = _RecordingPlanner(fail_near_wall=False)

    class _PostRecoveryGK:
        def __init__(self):
            self.config = SafetyGatekeeperConfig(enabled=True)
            self.state = GatekeeperState.BACKUP_STOP
            self.active_aux_trajectory = None
            self.aux_start_t = None
            self._step = 0

        def is_monitor_due(self, _t, replan_failed=False):
            return True

        def evaluate(self, **_kwargs):
            self._step += 1
            if self._step == 1:
                self.state = GatekeeperState.BACKUP_STOP
                return GatekeeperDecision(state=self.state, transitioned=False, reason="stop")
            if self._step == 2:
                self.state = GatekeeperState.NOMINAL
                return GatekeeperDecision(state=self.state, transitioned=True, reason="resume")
            self.state = GatekeeperState.NOMINAL
            return GatekeeperDecision(state=self.state, transitioned=False, reason="nominal")

    gk = _PostRecoveryGK()
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    # Start in open space (0.20 m -> d_stat = 0.23 >= 0.06 m).
    pos = np.array([0.20, 0.0, 0.0], dtype=float)
    t_now = [0.0]

    tracker = ReplanTrajectoryTracker(
        pos.copy(),
        np.array([2.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q0.copy(), t_now[0]),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=obs_map,
        safety_gatekeeper=gk,
        async_replan=False,
        static_escape_enabled=True,
    )

    # Tick 0: GK is BACKUP_STOP while robot drifts near wall (x=0.0 -> d_stat = 0.03 m).
    t_now[0] = 0.0
    tracker.sample(t_now[0])
    assert tracker.static_escape_state == "IDLE"

    # Tick 1: GK transitions BACKUP_STOP -> NOMINAL -> awaiting_post_recovery_replan=True,
    # robot is at x=0.0 (d_stat=0.03 < 0.06 m). Next tick should trigger static escape.
    pos = np.array([0.0, 0.0, 0.0], dtype=float)
    t_now[0] = 0.1
    tracker.sample(t_now[0])

    states = []
    for i in range(2, 30):
        t_now[0] = i * 0.1
        grid._last_seen_s = t_now[0]
        p_ref, _v_ref, _a_ref, _q_ref = tracker.sample(t_now[0])
        states.append(tracker.static_escape_state)
        pos = p_ref.copy()
        if tracker.static_escape_state == "IDLE" and "PUSH" in states:
            break

    assert "PUSH" in states
    assert tracker.static_escape_state == "IDLE"
    assert pos[0] >= 0.06 - 1e-6


def test_item9_real_gatekeeper_classifies_push_as_escaping_static_no_backup_stop():
    """Item 9: Real SafetyGatekeeper classifies escape PUSH as escaping_static and does NOT emit BACKUP_STOP."""
    esdf = _PlaneEsdf(axis=0, wall_coord=-0.13, normal_sign=1.0)
    grid = _MockGrid(depth_state_fn=lambda _pt: 0)
    obs_map = _MockMap(static_esdf=esdf, grid=grid)
    planner = _RecordingPlanner(fail_near_wall=True, esdf=esdf, min_center_dist=0.18)

    gk = SafetyGatekeeper(
        SafetyGatekeeperConfig(
            enabled=True,
            monitor_rate_hz=10.0,
            lookahead_s=2.0,
            robot_radius_m=0.10,
            static_hard_floor_m=0.04,
            static_resume_margin_m=0.02,
            backup_require_known_free=False,
        )
    )
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    # Start at x=-0.01 -> d_stat = 0.02 m (< static_hard_floor_m = 0.04 m).
    pos = np.array([-0.01, 0.0, 0.0], dtype=float)
    t_now = [0.0]

    tracker = ReplanTrajectoryTracker(
        pos.copy(),
        np.array([2.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q0.copy(), t_now[0]),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=obs_map,
        safety_gatekeeper=gk,
        async_replan=False,
        static_escape_enabled=True,
    )

    dt = 0.1
    push_steps = 0
    for i in range(35):
        t_now[0] = i * dt
        grid._last_seen_s = t_now[0]
        p_ref, _v_ref, _a_ref, _q_ref = tracker.sample(t_now[0])
        if tracker.static_escape_state == "PUSH":
            push_steps += 1
            assert tracker.gatekeeper_state == GatekeeperState.NOMINAL
        pos = p_ref.copy()
        if push_steps > 0 and tracker.static_escape_state == "IDLE":
            break

    assert push_steps >= 5
    assert tracker.gatekeeper_state == GatekeeperState.NOMINAL
    assert tracker.static_escape_state == "IDLE"
    assert tracker.failed is None


def test_async_replan_handoff_no_attribute_error():
    """async_replan=True after HANDOFF holds _p_hold safely until first plan arrives."""
    esdf = _PlaneEsdf(axis=0, wall_coord=-0.13, normal_sign=1.0)
    grid = _MockGrid(depth_state_fn=lambda _pt: 0)
    obs_map = _MockMap(static_esdf=esdf, grid=grid)
    gate = threading.Event()

    class _GatedPlanner(_RecordingPlanner):
        def plan(self, p, v, static, depth, active=None, t_active=0.0, t_now=None):
            if active is None and self._esdf.distance(p) >= self._min_center_dist:
                gate.wait(timeout=2.0)
            return super().plan(p, v, static, depth, active=active, t_active=t_active, t_now=t_now)

    planner = _GatedPlanner(fail_near_wall=True, esdf=esdf, min_center_dist=0.18)
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    pos = np.array([0.0, 0.0, 0.0], dtype=float)
    t_now = [0.0]

    tracker = ReplanTrajectoryTracker(
        pos.copy(),
        np.array([2.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q0.copy(), t_now[0]),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=obs_map,
        async_replan=True,
        static_escape_enabled=True,
    )
    assert tracker._active is None

    handoff_step = None
    for i in range(30):
        t_now[0] = i * 0.1
        grid._last_seen_s = t_now[0]
        p_ref, v_ref, _a_ref, _q_ref = tracker.sample(t_now[0])
        pos = p_ref.copy()
        if i > 0 and tracker.static_escape_state == "IDLE":
            handoff_step = i
            assert tracker._active is None
            assert np.allclose(v_ref, 0.0, atol=1e-9)
            break

    assert handoff_step is not None
    # One more tick while background solve is still gated and _active is None.
    t_now[0] = (handoff_step + 1) * 0.1
    p_hold, v_hold, _a_hold, _q_hold = tracker.sample(t_now[0])
    assert np.allclose(p_hold, pos, atol=1e-9)
    assert np.allclose(v_hold, 0.0, atol=1e-9)

    gate.set()
    for _ in range(50):
        if tracker._pending_thread is None or not tracker._pending_thread.is_alive():
            break
        time.sleep(0.01)
    t_now[0] = (handoff_step + 2) * 0.1
    _p2, v2, _a2, _q2 = tracker.sample(t_now[0])
    assert tracker._active is not None
    assert v2[0] > 0.0
    assert tracker.failed is None


def test_max_attempts_aborts_with_static_escape_infeasible():
    """Exceeding static_escape_max_attempts aborts with static_escape_infeasible."""
    esdf = _PlaneEsdf(axis=0, wall_coord=-0.13, normal_sign=1.0)
    grid = _MockGrid(depth_state_fn=lambda _pt: 0)
    obs_map = _MockMap(static_esdf=esdf, grid=grid)
    planner = _RecordingPlanner(fail_near_wall=True, esdf=esdf, min_center_dist=0.18)
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    pos = np.array([0.0, 0.0, 0.0], dtype=float)

    tracker = ReplanTrajectoryTracker(
        pos.copy(),
        np.array([2.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q0.copy(), 0.0),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=obs_map,
        async_replan=False,
        static_escape_enabled=True,
        static_escape_max_attempts=0,
    )
    p_ref, v_ref, _a_ref, _q_ref = tracker.sample(0.0)
    assert tracker.static_escape_state == "ABORT"
    assert tracker.failed == "static_escape_infeasible"
    assert np.allclose(p_ref, pos, atol=1e-9)
    assert np.allclose(v_ref, 0.0, atol=1e-9)


def test_push_timeout_aborts_with_static_escape_push_timeout():
    """PUSH exceeding static_escape_push_timeout_s aborts with static_escape_push_timeout."""
    esdf = _PlaneEsdf(axis=0, wall_coord=-0.13, normal_sign=1.0)
    grid = _MockGrid(depth_state_fn=lambda _pt: 0)
    obs_map = _MockMap(static_esdf=esdf, grid=grid)
    planner = _RecordingPlanner(fail_near_wall=True, esdf=esdf, min_center_dist=0.18)
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    pos = np.array([0.0, 0.0, 0.0], dtype=float)
    t_now = [0.0]

    tracker = ReplanTrajectoryTracker(
        pos.copy(),
        np.array([2.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q0.copy(), t_now[0]),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=obs_map,
        async_replan=False,
        static_escape_enabled=True,
        static_escape_push_timeout_s=0.4,
    )
    for i in range(10):
        t_now[0] = i * 0.1
        grid._last_seen_s = t_now[0]
        # Keep robot pinned at x=0 so exit clearance is never reached.
        tracker.sample(t_now[0])
        if tracker.failed is not None:
            break

    assert tracker.static_escape_state == "ABORT"
    assert tracker.failed == "static_escape_push_timeout"


def test_push_reaches_verified_limit_without_exit_aborts():
    """PUSH never advances past verified _static_escape_dist and aborts if exit not met."""
    esdf = _PlaneEsdf(axis=0, wall_coord=-0.13, normal_sign=1.0)
    grid = _MockGrid(depth_state_fn=lambda _pt: 0)
    obs_map = _MockMap(static_esdf=esdf, grid=grid)
    planner = _RecordingPlanner(fail_near_wall=True, esdf=esdf, min_center_dist=0.18)
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    pos = np.array([0.0, 0.0, 0.0], dtype=float)
    t_now = [0.0]

    tracker = ReplanTrajectoryTracker(
        pos.copy(),
        np.array([2.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q0.copy(), t_now[0]),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=obs_map,
        async_replan=False,
        static_escape_enabled=True,
    )
    # Enter PUSH on tick 0, then tighten exit_m above what verified _static_escape_dist reaches.
    t_now[0] = 0.0
    p_ref, _v_ref, _a_ref, _q_ref = tracker.sample(t_now[0])
    assert tracker.static_escape_state == "PUSH"
    pos = p_ref.copy()
    tracker._static_escape.exit_m = 0.50
    verified_limit = min(tracker._static_escape.dist, tracker._static_escape.max_dist_m)
    for i in range(1, 30):
        t_now[0] = i * 0.1
        grid._last_seen_s = t_now[0]
        p_ref, _v_ref, _a_ref, _q_ref = tracker.sample(t_now[0])
        assert tracker._static_escape.push_s <= verified_limit + 1e-9
        pos = p_ref.copy()
        if tracker.failed is not None:
            break

    assert tracker.static_escape_state == "ABORT"
    assert tracker.failed == "static_escape_push_timeout"
    assert tracker._static_escape.push_s <= verified_limit + 1e-9


def test_push_stale_velocity_stops_and_freezes_progress():
    """Stale velocity measurement during PUSH commands zero velocity and freezes push_s."""
    esdf = _PlaneEsdf(axis=0, wall_coord=-0.13, normal_sign=1.0)
    grid = _MockGrid(depth_state_fn=lambda _pt: 0)
    obs_map = _MockMap(static_esdf=esdf, grid=grid)
    planner = _RecordingPlanner(fail_near_wall=True, esdf=esdf, min_center_dist=0.18)
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    pos = np.array([0.0, 0.0, 0.0], dtype=float)
    t_now = [0.0]

    class _VelEst:
        def __init__(self, vel, stale):
            self.pos = pos.copy()
            self.vel = np.asarray(vel, dtype=float)
            self.stamp = t_now[0]
            self._stale = stale

        def is_stale(self, _now, timeout=0.5):
            return self._stale

    stale_flag = [False]
    tracker = ReplanTrajectoryTracker(
        pos.copy(),
        np.array([2.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q0.copy(), t_now[0]),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=obs_map,
        velocity_fn=lambda: _VelEst([0.04, 0.0, 0.0], stale_flag[0]),
        async_replan=False,
        static_escape_enabled=True,
    )

    t_now[0] = 0.0
    p0, v0, _, _ = tracker.sample(0.0)
    assert tracker.static_escape_state == "PUSH"
    assert v0[0] == pytest.approx(0.04, abs=1e-6)
    pos = p0.copy()
    push_s_before = tracker._static_escape.push_s

    stale_flag[0] = True
    t_now[0] = 0.1
    p1, v1, _, _ = tracker.sample(0.1)
    assert tracker.static_escape_state == "PUSH"
    assert np.allclose(v1, 0.0, atol=1e-9)
    assert np.allclose(p1, pos, atol=1e-9)
    assert tracker._static_escape.push_s == pytest.approx(push_s_before, abs=1e-12)


def test_departure_look_rearmed_after_handoff():
    """departure_look is re-armed on SETTLE->HANDOFF and triggers if post-escape path is UNKNOWN."""
    esdf = _PlaneEsdf(axis=0, wall_coord=-0.13, normal_sign=1.0)
    grid = _MockGrid(depth_state_fn=lambda pt: 0 if pt[0] < 0.25 else 1)
    obs_map = _MockMap(static_esdf=esdf, grid=grid)
    planner = _RecordingPlanner(fail_near_wall=True, esdf=esdf, min_center_dist=0.18)
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    pos = np.array([0.0, 0.0, 0.0], dtype=float)
    t_now = [0.0]

    tracker = ReplanTrajectoryTracker(
        pos.copy(),
        np.array([2.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q0.copy(), t_now[0]),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=obs_map,
        async_replan=False,
        departure_look_enabled=True,
        static_escape_enabled=True,
    )

    saw_dep_look = False
    for i in range(30):
        t_now[0] = i * 0.1
        grid._last_seen_s = t_now[0]
        p_ref, _v_ref, _a_ref, _q_ref = tracker.sample(t_now[0])
        pos = p_ref.copy()
        if tracker.last_departure_look_active:
            saw_dep_look = True
            break

    assert saw_dep_look is True
    assert tracker.static_escape_state == "IDLE"


def test_goal_start_check_retries_after_gk_becomes_nominal():
    """If Gatekeeper is non-NOMINAL on tick 1, goal-start static-escape check retries once NOMINAL."""
    esdf = _PlaneEsdf(axis=0, wall_coord=-0.13, normal_sign=1.0)
    grid = _MockGrid(depth_state_fn=lambda _pt: 0)
    obs_map = _MockMap(static_esdf=esdf, grid=grid)
    planner = _RecordingPlanner(fail_near_wall=False)

    class _Tick1NonNominalGK:
        def __init__(self):
            self.config = SafetyGatekeeperConfig(enabled=True)
            self.state = GatekeeperState.BACKUP_STOP
            self.active_aux_trajectory = None
            self.aux_start_t = None

        def is_monitor_due(self, _t, replan_failed=False):
            return True

        def evaluate(self, **_kwargs):
            self.state = GatekeeperState.NOMINAL
            return GatekeeperDecision(state=self.state, transitioned=False, reason="nominal")

    gk = _Tick1NonNominalGK()
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    pos = np.array([0.0, 0.0, 0.0], dtype=float)

    tracker = ReplanTrajectoryTracker(
        pos.copy(),
        np.array([2.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q0.copy(), 0.0),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=obs_map,
        safety_gatekeeper=gk,
        async_replan=False,
        static_escape_enabled=True,
    )

    tracker.sample(0.0)
    assert tracker.static_escape_state == "IDLE"
    assert tracker._static_escape.goal_start_checked is False

    tracker.sample(0.1)
    assert tracker._static_escape.goal_start_checked is True
    assert tracker.static_escape_state == "PUSH"


def test_look_alignment_drift_resets_baseline_and_recheck_refreshes_token():
    """LOOK refreshes baseline token on failed recheck and resets aligned state on attitude drift."""
    esdf = _PlaneEsdf(axis=0, wall_coord=0.13, normal_sign=-1.0)
    grid = _MockGrid(depth_state_fn=lambda _pt: 1)
    obs_map = _MockMap(static_esdf=esdf, grid=grid)
    planner = _RecordingPlanner(fail_near_wall=True, esdf=esdf, min_center_dist=0.18)
    # Start already aligned with -X (yaw = 180 deg).
    q0 = np.array([0.0, 0.0, 1.0, 0.0], dtype=float)
    pos = np.array([0.0, 0.0, 0.0], dtype=float)
    t_now = [0.0]

    tracker = ReplanTrajectoryTracker(
        pos.copy(),
        np.array([-2.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q0.copy(), t_now[0]),
        tf_fresh_fn=lambda _s: True,
        q0=q0,
        planner=planner,
        obstacle_map=obs_map,
        async_replan=False,
        static_escape_enabled=True,
    )

    tracker.sample(0.0)
    assert tracker.static_escape_state == "LOOK"
    tok0 = tracker._static_escape.aligned_obs_token

    # New frame arrives, still UNKNOWN -> stays LOOK and refreshes baseline token.
    t_now[0] = 0.1
    grid.advance_frame(0.1, depth_state_fn=lambda _pt: 1)
    tracker.sample(0.1)
    assert tracker.static_escape_state == "LOOK"
    assert tracker._static_escape.aligned_obs_token != tok0

    # Simulate attitude drift outside tol -> aligned state/baseline reset.
    tracker._q = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    t_now[0] = 0.2
    tracker.sample(0.2)
    assert tracker._static_escape.aligned_t is None
    assert tracker._static_escape.aligned_obs_token is None


def _make_cone_depth_fn(origin, direction, half_angle_deg=45.0, camera_offset_m=0.14):
    orig = np.asarray(origin, dtype=float)
    u = np.asarray(direction, dtype=float)
    u = u / np.linalg.norm(u)
    half_rad = math.radians(half_angle_deg)

    def _fn(pt):
        rel = np.asarray(pt, dtype=float) - orig
        s = float(np.dot(rel, u))
        z_cam = s - camera_offset_m
        if z_cam <= 0.0:
            return 1
        r_perp = float(np.linalg.norm(rel - s * u))
        return 0 if math.atan2(r_perp, z_cam) <= half_rad else 1

    return _fn


def test_look_to_push_forward_fov_cone_transitions_and_rejects_unknown_or_occupied():
    """LOOK->PUSH succeeds on 45-deg forward cone KNOWN_FREE, rejects forward UNKNOWN and swept OCCUPIED."""
    esdf = _PlaneEsdf(axis=0, wall_coord=0.13, normal_sign=-1.0)
    pos = np.array([0.0, 0.0, 0.0], dtype=float)
    q_aligned = np.array([0.0, 0.0, 1.0, 0.0], dtype=float)  # +X body -> -X world (escape dir)
    cone_fn = _make_cone_depth_fn(pos, [-1.0, 0.0, 0.0], half_angle_deg=45.0)

    # Case 1: Forward cone has UNKNOWN beyond s > 0.16 -> stays LOOK even after new frame.
    grid_unk = _MockGrid(depth_state_fn=lambda pt: 1 if pt[0] < -0.15 else cone_fn(pt))
    obs_unk = _MockMap(static_esdf=esdf, grid=grid_unk)
    t_now = [0.0]
    tr_unk = ReplanTrajectoryTracker(
        pos.copy(),
        np.array([-2.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q_aligned.copy(), t_now[0]),
        tf_fresh_fn=lambda _s: True,
        q0=q_aligned,
        planner=_RecordingPlanner(fail_near_wall=True, esdf=esdf, min_center_dist=0.18),
        obstacle_map=obs_unk,
        async_replan=False,
        static_escape_enabled=True,
    )
    tr_unk.sample(0.0)
    assert tr_unk.static_escape_state == "LOOK"
    t_now[0] = 0.1
    grid_unk.advance_frame(0.1)
    tr_unk.sample(0.1)
    assert tr_unk.static_escape_state == "LOOK"

    # Case 2: Lateral OCCUPIED on swept capsule outside FOV cone -> refuses PUSH.
    lat_obs = np.array([-0.05, 0.09, 0.0])
    grid_occ = _MockGrid(
        depth_state_fn=lambda pt: 2 if np.linalg.norm(pt - lat_obs) <= 0.03 else cone_fn(pt)
    )
    obs_occ = _MockMap(static_esdf=esdf, grid=grid_occ)
    t_now[0] = 0.0
    tr_occ = ReplanTrajectoryTracker(
        pos.copy(),
        np.array([-2.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q_aligned.copy(), t_now[0]),
        tf_fresh_fn=lambda _s: True,
        q0=q_aligned,
        planner=_RecordingPlanner(fail_near_wall=True, esdf=esdf, min_center_dist=0.18),
        obstacle_map=obs_occ,
        async_replan=False,
        static_escape_enabled=True,
    )
    tr_occ.sample(0.0)
    assert tr_occ.static_escape_state == "LOOK"
    t_now[0] = 0.1
    grid_occ.advance_frame(0.1)
    tr_occ.sample(0.1)
    assert tr_occ.static_escape_state == "LOOK"

    # Case 3: Forward 45-deg cone KNOWN_FREE (rear hemisphere & outside-FOV UNKNOWN) -> PUSH.
    grid_ok = _MockGrid(depth_state_fn=lambda _pt: 1)
    obs_ok = _MockMap(static_esdf=esdf, grid=grid_ok)
    t_now[0] = 0.0
    tr_ok = ReplanTrajectoryTracker(
        pos.copy(),
        np.array([-2.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q_aligned.copy(), t_now[0]),
        tf_fresh_fn=lambda _s: True,
        q0=q_aligned,
        planner=_RecordingPlanner(fail_near_wall=True, esdf=esdf, min_center_dist=0.18),
        obstacle_map=obs_ok,
        async_replan=False,
        static_escape_enabled=True,
    )
    tr_ok.sample(0.0)
    assert tr_ok.static_escape_state == "LOOK"
    t_now[0] = 0.1
    grid_ok.advance_frame(0.1, depth_state_fn=cone_fn)
    tr_ok.sample(0.1)
    assert tr_ok.static_escape_state == "PUSH"


def test_look_waits_for_measured_attitude_pose_alignment_before_push():
    """LOOK must stay in LOOK while measured pose[1] lags > tol_deg, then PUSH once converged."""
    esdf = _PlaneEsdf(axis=0, wall_coord=0.13, normal_sign=-1.0)
    pos = np.array([0.0, 0.0, 0.0], dtype=float)
    q_unaligned = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)  # +X (180 deg from -X)
    q_aligned = np.array([0.0, 0.0, 1.0, 0.0], dtype=float)    # -X (0 deg error)
    q_meas = [q_unaligned.copy()]
    cone_fn = _make_cone_depth_fn(pos, [-1.0, 0.0, 0.0], half_angle_deg=45.0)
    grid = _MockGrid(depth_state_fn=lambda _pt: 1)
    obs_map = _MockMap(static_esdf=esdf, grid=grid)
    t_now = [0.0]

    tracker = ReplanTrajectoryTracker(
        pos.copy(),
        np.array([-2.0, 0.0, 0.0]),
        pose_fn=lambda: (pos.copy(), q_meas[0].copy(), t_now[0]),
        tf_fresh_fn=lambda _s: True,
        q0=q_aligned,  # Commanded q is already aligned, but measured pose[1] lags!
        planner=_RecordingPlanner(fail_near_wall=True, esdf=esdf, min_center_dist=0.18),
        obstacle_map=obs_map,
        async_replan=False,
        static_escape_enabled=True,
    )

    # Step 0..2: Commanded q is aligned and map becomes cone-FREE with new frames,
    # but measured pose[1] is still unaligned -> MUST remain in LOOK.
    for step_idx in range(3):
        t_now[0] = step_idx * 0.1
        if step_idx > 0:
            grid.advance_frame(t_now[0], depth_state_fn=cone_fn)
        tracker.sample(t_now[0])
        assert tracker.static_escape_state == "LOOK"
        assert tracker._static_escape.aligned_t is None

    # Step 3: Measured pose[1] converges to aligned -> records aligned baseline token (still LOOK).
    q_meas[0] = q_aligned.copy()
    t_now[0] = 0.3
    tracker.sample(t_now[0])
    assert tracker.static_escape_state == "LOOK"
    assert tracker._static_escape.aligned_t is not None

    # Step 4: New depth frame arrives after measured alignment -> transitions to PUSH.
    t_now[0] = 0.4
    grid.advance_frame(t_now[0], depth_state_fn=cone_fn)
    tracker.sample(t_now[0])
    assert tracker.static_escape_state == "PUSH"

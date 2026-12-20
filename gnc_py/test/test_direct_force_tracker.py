"""Unit tests for DirectForceTracker and GuidanceExecutor direct-force wiring."""
import time

import numpy as np
import pytest

from sobits_intball2_gnc.guidance.executor.guidance_executor import (
    STATUS_SUCCESS,
    GuidanceExecutor,
)
from sobits_intball2_gnc.guidance.trajectory_tracking.direct_force_tracker import (
    DirectForcePlan,
    DirectForceTracker,
)
from sobits_intball2_gnc.guidance.params import ExecutionRequest


def _const_accel_plan(p0, v0, accel, t_solve, dt=0.20, horizon=10, collided=False):
    p_seq = np.zeros((horizon + 1, 3), dtype=float)
    v_seq = np.zeros((horizon + 1, 3), dtype=float)
    a_seq = np.tile(np.asarray(accel, dtype=float), (horizon, 1))
    p_seq[0] = np.asarray(p0, dtype=float)
    v_seq[0] = np.asarray(v0, dtype=float)
    for k in range(horizon):
        v_seq[k + 1] = v_seq[k] + a_seq[k] * dt
        p_seq[k + 1] = p_seq[k] + v_seq[k] * dt + 0.5 * a_seq[k] * (dt * dt)
    return DirectForcePlan(
        p_seq=p_seq,
        v_seq=v_seq,
        a_seq=a_seq,
        dt=dt,
        t_solve=t_solve,
        collided=collided,
        info={"solve_s": 0.005},
    )


class _StubPlanner:
    def __init__(self, accel=(0.02, 0.0, 0.0), fail_after=None, collide_after=None, delay_s=0.0):
        self.accel = np.asarray(accel, dtype=float)
        self.fail_after = fail_after
        self.collide_after = collide_after
        self.delay_s = float(delay_s)
        self.calls = 0

    def solve(self, pos, vel, quat, a_prev, obs_snapshot, *, shift_s=0.10, t_now=0.0, initial=False):
        del quat, a_prev, obs_snapshot, shift_s, initial
        self.calls += 1
        if self.delay_s > 0.0 and self.calls > 1:
            time.sleep(self.delay_s)
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("simulated solver failure")
        collided = self.collide_after is not None and self.calls > self.collide_after
        return _const_accel_plan(pos, vel, self.accel, t_solve=t_now, collided=collided)


def test_direct_force_tracker_rejects_look_at_mode():
    planner = _StubPlanner()
    with pytest.raises(ValueError, match="look_at"):
        DirectForceTracker(
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            pose_fn=None,
            tf_fresh_fn=None,
            q0=[0.0, 0.0, 0.0, 1.0],
            planner=planner,
            attitude_mode="look_at",
            async_solve=False,
        )


def test_direct_force_tracker_sync_50hz_zoh_and_10hz_dispatch():
    planner = _StubPlanner(accel=(0.02, 0.0, 0.0))
    mass = 3.216
    tracker = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=planner,
        mass=mass,
        solve_period=0.10,
        async_solve=False,
        dist_obs_gain=0.0,
    )
    assert planner.calls == 1  # initial t=0 solve

    # Step at 50 Hz from t=0.00 to t=0.08 (no new 10 Hz solve yet)
    for k in range(5):
        t = k * 0.02
        cmd = tracker.step(t, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.0, 0.0, 0.0])
        assert not cmd.emergency_braking
        assert cmd.f_req_world is not None
        assert cmd.solve_age == pytest.approx(t, abs=1e-9)
        np.testing.assert_allclose(cmd.a_des, [0.02, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(cmd.v_des, [0.02 * t, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(cmd.f_req_world, [mass * 0.02, 0.0, 0.0], atol=1e-6)
    assert planner.calls == 1

    # At t=0.10, 10 Hz solve triggers synchronously
    cmd_10 = tracker.step(0.10, [0.01, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.002, 0.0, 0.0])
    assert planner.calls == 2
    assert cmd_10.solve_age == pytest.approx(0.0, abs=1e-9)
    assert tracker.last_replan_occurred


def test_direct_force_tracker_disturbance_observer_accumulates_and_clamps():
    planner = _StubPlanner(accel=(0.01, 0.0, 0.0))
    tracker = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=planner,
        mass=3.216,
        solve_period=10.0,
        stale_timeout_s=10.0,
        async_solve=False,
        dist_obs_gain=0.5,
        dist_est_max_n=0.015,
    )
    # Vehicle stays at v=0 despite commanded +x accel -> negative velocity residual -> +x dist comp
    for k in range(30):
        tracker.step(k * 0.02, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.0, 0.0, 0.0])
    f_dist = tracker.disturbance_force_est
    assert f_dist[0] > 0.0
    assert np.linalg.norm(f_dist) <= 0.015 + 1e-9


def test_direct_force_tracker_emergency_brake_on_failure_and_collision():
    # H-7: Single solver failure while previous valid plan has remaining horizon
    # keeps following the previous plan instead of immediately emergency-braking.
    planner_fail = _StubPlanner(accel=(0.02, 0.0, 0.0), fail_after=1)
    tracker = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=planner_fail,
        solve_period=0.10,
        async_solve=False,
    )
    tracker.step(0.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.1, 0.0, 0.0])
    cmd_kept = tracker.step(0.10, [0.01, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.1, 0.0, 0.0])
    assert not cmd_kept.emergency_braking
    assert tracker.n_replan_failures == 1
    assert "emergency_brake" not in tracker.fallback_events

    # Once the previous plan's horizon (20 * 0.10 = 2.0 s) is exhausted, a failure drops to emergency_brake.
    cmd_expired = tracker.step(2.10, [0.20, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.1, 0.0, 0.0])
    assert cmd_expired.emergency_braking
    assert cmd_expired.a_des[0] < 0.0  # braking against +x velocity
    assert cmd_expired.f_req_world is None  # no active plan -> stale -> suppressed
    assert "emergency_brake" in tracker.fallback_events

    # Collision hazard
    planner_col = _StubPlanner(accel=(0.02, 0.0, 0.0), collide_after=1)
    tracker_col = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=planner_col,
        solve_period=0.10,
        async_solve=False,
    )
    tracker_col.step(0.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.1, 0.0, 0.0])
    cmd_col = tracker_col.step(0.10, [0.01, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.1, 0.0, 0.0])
    assert cmd_col.emergency_braking
    assert cmd_col.a_des[0] < 0.0
    assert "collision_hazard" in tracker_col.fallback_events


def test_direct_force_tracker_stale_timeout_suppresses_direct_force():
    planner = _StubPlanner(accel=(0.02, 0.0, 0.0))
    tracker = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=planner,
        solve_period=10.0,  # prevent re-solve so initial plan ages out
        stale_timeout_s=0.30,
        async_solve=False,
    )
    cmd_ok = tracker.step(0.25, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.05, 0.0, 0.0])
    assert cmd_ok.f_req_world is not None
    assert not cmd_ok.emergency_braking

    # B-1: When stale but within plan horizon (2.0 s), suppress direct force but continue ZOH.
    cmd_stale = tracker.step(0.35, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.05, 0.0, 0.0])
    assert cmd_stale.solve_age == pytest.approx(0.35, abs=1e-9)
    assert cmd_stale.f_req_world is None
    assert not cmd_stale.emergency_braking

    # Once plan horizon expires (>= 2.0 s), fall back to emergency brake.
    cmd_expired = tracker.step(2.05, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.05, 0.0, 0.0])
    assert cmd_expired.f_req_world is None
    assert cmd_expired.emergency_braking


def test_direct_force_tracker_async_worker_adopts_result():
    planner = _StubPlanner(accel=(0.015, 0.0, 0.0), delay_s=0.01)
    tracker = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=planner,
        solve_period=0.10,
        async_solve=True,
    )
    tracker.step(0.10, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.0, 0.0, 0.0])
    deadline = time.monotonic() + 2.0
    adopted = False
    t = 0.12
    while time.monotonic() < deadline:
        tracker.step(t, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.0, 0.0, 0.0])
        if tracker.last_replan_occurred:
            adopted = True
            break
        time.sleep(0.01)
        t += 0.02
    assert adopted
    assert tracker.last_replan_source == "async"


def test_guidance_executor_shared_nonzero_stamp_and_stale_suppression():
    class _Stamp:
        def __init__(self, sec, nanosec):
            self.sec = sec
            self.nanosec = nanosec

    class _DummyLogger:
        def info(self, _m):
            pass

        def warn(self, _m):
            pass

        def error(self, _m):
            pass

    class _FakeTf:
        def __init__(self, clock):
            self._clock = clock

        def get_pose(self):
            return (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0]), self._clock[0])

    class _SpySetpointPub:
        def __init__(self):
            self.calls = []

        def publish(self, p, v, a, q, omega_des=(0, 0, 0), alpha_des=(0, 0, 0), stamp=None):
            self.calls.append((p, v, a, q, stamp))

    class _SpyDirectForcePub:
        def __init__(self):
            self.calls = []

        def publish(self, force_world, stamp=None):
            self.calls.append((np.asarray(force_world, dtype=float).copy(), stamp))

    class _FakeDirectTracker:
        supports_direct_force = True
        total_duration = 0.20
        last_body_angular = (np.zeros(3), np.zeros(3))
        failed = None
        fallback_events = []
        last_replan_occurred = False
        stale_timeout_s = 0.30

        def __init__(self):
            self.last_direct_force = np.array([0.05, 0.0, 0.0])
            self.last_solve_age = 0.05
            self.ticks = 0

        def sample(self, t):
            self.ticks += 1
            # Make tick 2 stale (> 0.30 s) to verify executor suppresses direct_force_cmd
            if self.ticks == 2:
                self.last_solve_age = 0.35
            else:
                self.last_solve_age = 0.05
            return np.zeros(3), np.zeros(3), np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])

    clock = [10.0]

    def _spin(dt):
        clock[0] += dt

    def _stamp_fn():
        ns = int(round(clock[0] * 1e9))
        return _Stamp(ns // 1_000_000_000, ns % 1_000_000_000)

    sp_pub = _SpySetpointPub()
    df_pub = _SpyDirectForcePub()
    executor = GuidanceExecutor(
        _FakeTf(clock),
        sp_pub,
        checkpoint_publisher=None,
        clock_seconds_fn=lambda: clock[0],
        spin_fn=_spin,
        logger=_DummyLogger(),
        rate=10.0,
        align_pos_tolerance_m=0.5,
        align_pos_settle_time=0.05,
        direct_force_publisher=df_pub,
        stamp_fn=_stamp_fn,
    )
    tracker = _FakeDirectTracker()
    status = executor._run_trajectory(
        tracker, np.zeros(3), feedback_cb=lambda *_: None, is_cancel_requested=lambda: False
    )
    assert status == STATUS_SUCCESS
    assert len(sp_pub.calls) >= 3
    # Tick 1 published both with identical non-zero stamp
    s0 = sp_pub.calls[0][4]
    f0_stamp = df_pub.calls[0][1]
    assert s0 is f0_stamp
    assert s0.sec * 1_000_000_000 + s0.nanosec > 0
    # Tick 2 was stale (0.35 s > 0.30 s), so direct_force_pub was suppressed on that tick
    assert len(df_pub.calls) == len(sp_pub.calls) - 1
    df_stamps = [c[1] for c in df_pub.calls]
    assert sp_pub.calls[1][4] not in df_stamps


def test_direct_force_tracker_close_joins_worker_and_blocks_dispatch():
    import threading

    started = threading.Event()
    release = threading.Event()

    class _BlockingPlanner(_StubPlanner):
        def solve(self, pos, vel, quat, a_prev, obs_snapshot, *, shift_s=0.10, t_now=0.0, initial=False):
            if not initial:
                started.set()
                release.wait(timeout=2.0)
            return super().solve(
                pos, vel, quat, a_prev, obs_snapshot, shift_s=shift_s, t_now=t_now, initial=initial
            )

    planner = _BlockingPlanner(accel=(0.02, 0.0, 0.0))
    tracker = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=planner,
        solve_period=0.10,
        async_solve=True,
    )
    assert tracker.n_solves == 1
    tracker.step(0.10, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.0, 0.0, 0.0])
    assert started.wait(timeout=1.0)
    worker_thread = tracker._pending_thread
    assert worker_thread is not None

    # Release shortly after close() begins so close() joins the in-flight worker cleanly.
    threading.Timer(0.03, release.set).start()
    tracker.close(timeout=1.0)
    assert not worker_thread.is_alive()
    assert tracker._pending_thread is None
    calls_after_close = planner.calls

    # Further steps must neither adopt the closed worker result nor dispatch new solves.
    tracker.step(0.30, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.0, 0.0, 0.0])
    tracker.step(0.50, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.0, 0.0, 0.0])
    assert tracker.n_solves == 1
    assert planner.calls == calls_after_close
    assert not tracker.last_replan_occurred


def test_direct_force_tracker_tf_dropout_recovery_resets_observer_and_no_fd_spike():
    planner = _StubPlanner(accel=(0.01, 0.0, 0.0))
    tracker = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=planner,
        mass=3.216,
        solve_period=10.0,
        stale_timeout_s=10.0,
        async_solve=False,
        dist_obs_gain=0.5,
        dist_est_max_n=0.015,
    )
    # Build up nonzero disturbance estimate with FD velocity (vel=None)
    for k in range(15):
        tracker.step(k * 0.02, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=None)
    assert float(np.linalg.norm(tracker.disturbance_force_est)) > 0.0

    # TF outage for several ticks while vehicle drifts by +1.0 m
    cmd_out = tracker.step(0.30, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=None, tf_fresh=False)
    assert cmd_out.emergency_braking
    assert cmd_out.f_req_world is None
    np.testing.assert_allclose(tracker.disturbance_force_est, [0.0, 0.0, 0.0], atol=1e-12)
    assert tracker._last_pos_for_fd is None
    assert tracker._last_t is None

    # Recovery tick at jumped position [1.0, 0.0, 0.0] must NOT produce a huge FD velocity spike
    # (1.0 m / 0.02 s = 50 m/s) or corrupt the disturbance observer.
    cmd_rec = tracker.step(1.30, [1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=None, tf_fresh=True)
    assert not cmd_rec.emergency_braking
    np.testing.assert_allclose(tracker._last_v_obs, [0.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(tracker.disturbance_force_est, [0.0, 0.0, 0.0], atol=1e-12)


def test_direct_force_tracker_observer_resets_on_stale_and_emergency_brake():
    # 1. Reset on stale timeout
    planner_stale = _StubPlanner(accel=(0.01, 0.0, 0.0))
    tracker_stale = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=planner_stale,
        mass=3.216,
        solve_period=10.0,
        stale_timeout_s=0.30,
        async_solve=False,
        dist_obs_gain=0.5,
        dist_est_max_n=0.015,
    )
    for k in range(12):
        tracker_stale.step(k * 0.02, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.0, 0.0, 0.0])
    assert float(np.linalg.norm(tracker_stale.disturbance_force_est)) > 0.0

    cmd_stale = tracker_stale.step(0.35, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.0, 0.0, 0.0])
    assert cmd_stale.f_req_world is None
    assert not cmd_stale.emergency_braking
    np.testing.assert_allclose(tracker_stale.disturbance_force_est, [0.0, 0.0, 0.0], atol=1e-12)

    # 2. Reset on collision-triggered emergency braking (plan is fresh, not stale)
    planner_col = _StubPlanner(accel=(0.01, 0.0, 0.0), collide_after=1)
    tracker_col = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=planner_col,
        mass=3.216,
        solve_period=0.20,
        stale_timeout_s=1.0,
        async_solve=False,
        dist_obs_gain=0.5,
        dist_est_max_n=0.015,
    )
    for k in range(8):
        tracker_col.step(k * 0.02, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.0, 0.0, 0.0])
    assert float(np.linalg.norm(tracker_col.disturbance_force_est)) > 0.0

    cmd_col = tracker_col.step(0.20, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.05, 0.0, 0.0])
    assert cmd_col.emergency_braking
    np.testing.assert_allclose(tracker_col.disturbance_force_est, [0.0, 0.0, 0.0], atol=1e-12)


def test_direct_force_tracker_zero_dist_max_and_clamp_validation():
    from sobits_intball2_gnc.guidance.trajectory_tracking.direct_force_tracker import _clamp_force_norm

    np.testing.assert_allclose(_clamp_force_norm(np.array([0.1, 0.2, 0.0]), 0.0), [0.0, 0.0, 0.0])
    np.testing.assert_allclose(_clamp_force_norm(np.array([0.1, 0.2, 0.0]), -0.5), [0.0, 0.0, 0.0])

    planner = _StubPlanner(accel=(0.01, 0.0, 0.0))
    with pytest.raises(ValueError, match="max_force_norm_n"):
        DirectForceTracker(
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            pose_fn=None,
            tf_fresh_fn=None,
            q0=[0.0, 0.0, 0.0, 1.0],
            planner=planner,
            async_solve=False,
            max_force_norm_n=0.0,
        )

    tracker = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=planner,
        mass=3.216,
        solve_period=10.0,
        stale_timeout_s=10.0,
        async_solve=False,
        dist_obs_gain=0.5,
        dist_est_max_n=0.0,
    )
    for k in range(15):
        tracker.step(k * 0.02, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.0, 0.0, 0.0])
    np.testing.assert_allclose(tracker.disturbance_force_est, [0.0, 0.0, 0.0], atol=1e-12)


def test_guidance_executor_execute_calls_tracker_close_on_exit():
    class _DummyLogger:
        def info(self, _m):
            pass

        def warn(self, _m):
            pass

        def error(self, _m):
            pass

    class _FakeTf:
        def __init__(self, clock):
            self._clock = clock

        def get_pose(self):
            return (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0]), self._clock[0])

    class _SpySetpointPub:
        def publish(self, *args, **kwargs):
            pass

    class _ClosableTracker:
        supports_direct_force = True
        total_duration = 0.05
        last_body_angular = (np.zeros(3), np.zeros(3))
        failed = None
        fallback_events = []
        last_replan_occurred = False
        last_direct_force = np.zeros(3)
        last_solve_age = 0.0

        def __init__(self):
            self.closed = False

        def sample(self, _t):
            return np.zeros(3), np.zeros(3), np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])

        def close(self):
            self.closed = True

    clock = [1.0]
    executor = GuidanceExecutor(
        _FakeTf(clock),
        _SpySetpointPub(),
        checkpoint_publisher=None,
        clock_seconds_fn=lambda: clock[0],
        spin_fn=lambda dt: clock.__setitem__(0, clock[0] + dt),
        logger=_DummyLogger(),
        rate=20.0,
        align_pos_tolerance_m=0.5,
        align_pos_settle_time=0.05,
    )
    tracker = _ClosableTracker()
    executor._tracker_builder.build = lambda *args, **kwargs: (tracker, None)
    status = executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *_: None,
        is_cancel_requested=lambda: True,
        request=ExecutionRequest.from_kwargs(
            global_planner="straight",
            pre_align=False,
            align_at_arrival=False,
        ),
    )
    assert status == "canceled"
    assert tracker.closed


def test_direct_force_tracker_post_arrival_settling_handoff():
    planner = _StubPlanner(accel=(0.015, 0.0, 0.0))
    goal = np.array([1.0, 0.0, 0.0])
    tracker = DirectForceTracker(
        [0.0, 0.0, 0.0],
        goal,
        pose_fn=None,
        tf_fresh_fn=None,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=planner,
        mass=3.216,
        solve_period=10.0,
        stale_timeout_s=10.0,
        async_solve=False,
        dist_obs_gain=0.5,
        dist_est_max_n=0.015,
        goal_tolerance_m=0.08,
        goal_speed_tolerance_mps=0.02,
    )
    # Pre-arrival: build nonzero disturbance estimate and verify active direct force.
    for k in range(10):
        cmd_pre = tracker.step(
            k * 0.02, [0.5, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.0, 0.0, 0.0]
        )
        assert not cmd_pre.finished
        assert cmd_pre.f_req_world is not None
    assert float(np.linalg.norm(tracker.disturbance_force_est)) > 0.0

    # Arrival tick: within goal_tolerance_m and goal_speed_tolerance_mps -> latches _goal_reached_t.
    t_arrive = 0.20
    cmd_arr = tracker.step(
        t_arrive, [0.97, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.005, 0.0, 0.0]
    )
    assert cmd_arr.finished
    assert tracker.total_duration == pytest.approx(t_arrive)
    assert cmd_arr.f_req_world is None
    assert tracker.last_direct_force is None
    assert not cmd_arr.emergency_braking
    np.testing.assert_allclose(cmd_arr.p_des, goal, atol=1e-12)
    np.testing.assert_allclose(cmd_arr.v_des, [0.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(cmd_arr.a_des, [0.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(tracker.disturbance_force_est, [0.0, 0.0, 0.0], atol=1e-12)

    # Subsequent settling ticks with t_now clamped to total_duration must stay handed off
    # to closed-loop TRAJECTORY PD hold (f_req_world=None, stationary goal setpoint).
    for _ in range(5):
        cmd_settle = tracker.step(
            tracker.total_duration,
            [0.98, 0.01, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            vel=[0.002, 0.0, 0.0],
        )
        assert cmd_settle.finished
        assert cmd_settle.f_req_world is None
        assert tracker.last_direct_force is None
        assert not cmd_settle.emergency_braking
        np.testing.assert_allclose(cmd_settle.p_des, goal, atol=1e-12)
        np.testing.assert_allclose(cmd_settle.v_des, [0.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(cmd_settle.a_des, [0.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(tracker.disturbance_force_est, [0.0, 0.0, 0.0], atol=1e-12)


def test_direct_force_tracker_sample_accepts_a_velocity_estimate():
    """Guidance passes VelocityEstimator.get(), which returns a VelocityEstimate, not an array."""
    from sobits_intball2_gnc.guidance.estimation.velocity_estimator import VelocityEstimate

    planner = _StubPlanner(accel=(0.02, 0.0, 0.0))
    seen = []
    orig_solve = planner.solve

    def solve(pos, vel, *args, **kwargs):
        seen.append(np.asarray(vel, dtype=float))
        return orig_solve(pos, vel, *args, **kwargs)

    planner.solve = solve
    estimate = VelocityEstimate(pos=[0.0, 0.0, 0.0], vel=[0.01, 0.0, 0.0], stamp=1.0)
    tracker = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        pose_fn=lambda: ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], 1.0),
        tf_fresh_fn=lambda _stamp: True,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=planner,
        velocity_fn=lambda: estimate,
        angular_velocity_fn=lambda: np.zeros(3),
        mass=3.216,
        solve_period=0.10,
        async_solve=False,
    )
    p, v, a, q = tracker.sample(0.0)
    tracker.sample(0.12)  # a 10 Hz solve reads the estimate
    assert np.all(np.isfinite(p)) and np.all(np.isfinite(v)) and np.all(np.isfinite(a))
    assert any(np.allclose(x, [0.01, 0.0, 0.0]) for x in seen)


def test_direct_force_tracker_coupled_torque_subtraction_and_ipc_floor():
    H_f = np.vstack([np.eye(3), -np.eye(3)])
    H_t = np.vstack([np.eye(3) * 10.0, np.eye(3) * 10.0])
    H_env = np.hstack([H_f, H_t])
    h_true = np.array([0.18, 0.10, 0.12, 0.18, 0.10, 0.12], dtype=float)
    h_env = h_true * 0.70

    # Uncapped mode (direct_dial_mpc): extreme torque drives residual to 0
    tracker_uncapped = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=_StubPlanner(accel=(0.05, 0.0, 0.0)),
        wrench_envelope=(H_env, h_env),
        mass=3.216,
        async_solve=False,
        input_envelope_safety=0.70,
        dist_envelope_cap=0.90,
    )
    tau_mod = np.array([0.008, 0.003, 0.002])
    h_inner_mod = tracker_uncapped._coupled_envelope_rhs(tau_mod, outer=False)
    h_outer_mod = tracker_uncapped._coupled_envelope_rhs(tau_mod, outer=True)
    assert np.all(h_outer_mod < h_true * 0.90)
    assert np.all(h_inner_mod < h_env)

    tau_extreme = np.array([0.50, 0.50, 0.50])
    assert np.all(tracker_uncapped._coupled_envelope_rhs(tau_extreme, outer=True) == 0.0)

    # Guarded mode (direct_ipc): torque deduction cap + residual floor prevent zeroing force
    tracker_ipc = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=_StubPlanner(accel=(0.05, 0.0, 0.0)),
        wrench_envelope=(H_env, h_env),
        mass=3.216,
        async_solve=False,
        input_envelope_safety=0.70,
        dist_envelope_cap=0.90,
        max_torque_deduction_ratio=0.75,
        min_residual_ratio=0.25,
    )
    h_ipc_outer = tracker_ipc._coupled_envelope_rhs(tau_extreme, outer=True)
    h_ipc_inner = tracker_ipc._coupled_envelope_rhs(tau_extreme, outer=False)
    assert np.all(h_ipc_outer > 0.0)
    assert np.all(h_ipc_inner > 0.0)

    # Step under a large angular rate spike -> direct force remains strictly positive
    cmd = tracker_ipc.step(
        0.02,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        vel=[0.0, 0.0, 0.0],
        omega=[-2.0, -2.0, -2.0],
    )
    assert cmd.f_req_world is not None
    assert float(cmd.f_req_world[0]) > 1e-3


def test_direct_force_tracker_forwards_tau_est_body_and_uses_omega_des():
    from scipy.spatial.transform import Rotation
    from sobits_intball2_gnc.guidance.trajectory_tracking.direct_force_tracker import (
        estimate_attitude_pd_torque,
    )

    recorded_taus = []

    class _TauRecordingPlanner(_StubPlanner):
        def solve(self, pos, vel, quat, a_prev, obs_snapshot=None, *, shift_s=0.1, t_now=0.0, initial=False, tau_est_body=None):
            recorded_taus.append((float(t_now), bool(initial), None if tau_est_body is None else tau_est_body.copy()))
            return super().solve(pos, vel, quat, a_prev, obs_snapshot, shift_s=shift_s, t_now=t_now, initial=initial)

    # (a) attitude_mode="fixed": moving in -X (180 deg opposite +X forward axis) must NOT
    # inject a fake 180 deg face_travel torque; forwarded tau_est_body matches fixed attitude PD.
    q_fixed = np.array([0.0, 0.0, 0.0, 1.0])
    planner_fixed = _TauRecordingPlanner(accel=(-0.02, 0.0, 0.0))
    tracker_fixed = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [-2.0, 0.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=q_fixed,
        planner=planner_fixed,
        attitude_mode="fixed",
        solve_period=0.10,
        async_solve=False,
    )
    # Initial solve at t=0 forwarded zero torque
    assert len(recorded_taus) == 1
    np.testing.assert_allclose(recorded_taus[0][2], [0.0, 0.0, 0.0], atol=1e-12)

    # Step at t=0.10 moving backward (-X) with small roll error & angular rate
    q_tilted = Rotation.from_rotvec([0.05, 0.0, 0.0]).as_quat()
    omega_meas = np.array([0.02, -0.01, 0.0])
    tracker_fixed.step(0.10, [-0.1, 0.0, 0.0], q_tilted, vel=[-0.15, 0.0, 0.0], omega=omega_meas)
    assert len(recorded_taus) == 2
    expected_tau_fixed = estimate_attitude_pd_torque(q_tilted, omega_meas, q_fixed, np.zeros(3))
    np.testing.assert_allclose(recorded_taus[1][2], expected_tau_fixed, rtol=1e-12, atol=1e-12)

    # (b) Custom attitude hook (simulating future look_at aiming) also forwards tracker tau_est_body
    q_aim = Rotation.from_euler("z", np.deg2rad(35.0)).as_quat()
    recorded_taus.clear()
    planner_aim = _TauRecordingPlanner(accel=(0.02, 0.0, 0.0))
    tracker_aim = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=q_aim,
        planner=planner_aim,
        attitude_mode="fixed",
        solve_period=0.10,
        async_solve=False,
    )
    tracker_aim._resolve_attitude_target = lambda *_a, **_k: q_aim.copy()
    tracker_aim.step(0.10, [0.1, 0.0, 0.0], q_fixed, vel=[0.1, 0.0, 0.0], omega=np.zeros(3))
    expected_tau_aim = estimate_attitude_pd_torque(q_fixed, np.zeros(3), q_aim, np.zeros(3))
    np.testing.assert_allclose(recorded_taus[-1][2], expected_tau_aim, rtol=1e-12, atol=1e-12)

    # (c) face_travel slewing: pass computed body-frame omega_des (not zero) into
    # estimate_attitude_pd_torque so matching omega == omega_des yields zero damping torque.
    H_f = np.vstack([np.eye(3), -np.eye(3)])
    H_t = np.vstack([np.eye(3) * 10.0, np.eye(3) * 10.0])
    H_env = np.hstack([H_f, H_t])
    h_true = np.array([0.18, 0.10, 0.12, 0.18, 0.10, 0.12], dtype=float)
    tracker_slew = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=np.array([0.0, 0.0, 0.0, 1.0]),
        planner=_StubPlanner(accel=(0.0, 0.20, 0.0)),
        wrench_envelope=(H_env, h_true * 0.70),
        attitude_mode="face_travel",
        path_facing_max_rate_deg=30.0,
        solve_period=10.0,
        async_solve=False,
    )
    # Capture arguments passed to estimate_attitude_pd_torque on a slewing tick
    captured_wd = []
    import sobits_intball2_gnc.guidance.trajectory_tracking.direct_force_tracker as dft_mod
    orig_est = dft_mod.estimate_attitude_pd_torque

    def _spy_est(q, w, qd, wd=None, **kw):
        captured_wd.append(None if wd is None else np.asarray(wd, dtype=float).copy())
        return orig_est(q, w, qd, wd, **kw)

    dft_mod.estimate_attitude_pd_torque = _spy_est
    try:
        # Tick at t=0.20 gives v_des=[0, 0.04, 0] (> 0.02 m/s threshold), forcing a +Z yaw slew
        cmd_slew = tracker_slew.step(
            0.20, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.0, 0.15, 0.0], omega=[0.0, 0.0, 0.0]
        )
    finally:
        dft_mod.estimate_attitude_pd_torque = orig_est

    assert float(np.linalg.norm(cmd_slew.omega_des)) > 1e-3
    assert len(captured_wd) >= 1
    np.testing.assert_allclose(captured_wd[-1], cmd_slew.omega_des, rtol=1e-12, atol=1e-12)


def test_direct_force_tracker_clamps_outer_envelope_scale_against_h_true():
    H_f = np.vstack([np.eye(3), -np.eye(3)])
    H_t = np.vstack([np.eye(3) * 10.0, np.eye(3) * 10.0])
    H_env = np.hstack([H_f, H_t])
    h_true = np.array([0.12, 0.10, 0.10, 0.12, 0.10, 0.10], dtype=float)
    h_env = h_true * 0.70

    # Large commanded acceleration (0.10 m/s^2 -> 0.3216 N) and outer_envelope_scale=1.5
    # must still be clamped to h_true (0.12 N on +X), never 0.90 * 1.5 * 0.12 = 0.162 N.
    tracker = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=_StubPlanner(accel=(0.10, 0.0, 0.0)),
        wrench_envelope=(H_env, h_env),
        mass=3.216,
        attitude_mode="fixed",
        solve_period=10.0,
        async_solve=False,
        input_envelope_safety=0.70,
        dist_envelope_cap=0.90,
        outer_envelope_scale=1.5,
        dist_obs_gain=2.0,
        dist_est_max_n=0.10,
        max_force_norm_n=0.50,
    )
    # Build up disturbance estimate along +X so f_raw > h_true[0]
    cmd = None
    for k in range(15):
        cmd = tracker.step(
            k * 0.02,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            vel=[0.0, 0.0, 0.0],
            omega=[0.0, 0.0, 0.0],
        )
    assert cmd is not None and cmd.f_req_world is not None
    assert np.all(H_f @ cmd.f_req_world <= h_true + 1e-9)
    assert float(cmd.f_req_world[0]) <= h_true[0] + 1e-9


def test_direct_force_tracker_single_worker_latest_overwrite_and_shift_s_h1():
    import threading

    snapshot_threads = []
    recorded_solves = []

    class _SpyMap:
        def snapshot(self, include_esdf=True):
            snapshot_threads.append(threading.current_thread().ident)
            return None

    started = threading.Event()
    release_first = threading.Event()

    class _SlowFirstPlanner(_StubPlanner):
        def solve(self, pos, vel, quat, a_prev, obs_snapshot, *, shift_s=0.10, t_now=0.0, initial=False):
            if not initial and self.calls == 1:
                started.set()
                release_first.wait(timeout=2.0)
            recorded_solves.append((float(t_now), float(shift_s), bool(initial)))
            return super().solve(
                pos, vel, quat, a_prev, obs_snapshot, shift_s=shift_s, t_now=t_now, initial=initial
            )

    main_tid = threading.current_thread().ident
    planner = _SlowFirstPlanner(accel=(0.01, 0.0, 0.0))
    tracker = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=planner,
        obstacle_map=_SpyMap(),
        solve_period=0.10,
        async_solve=True,
    )
    assert tracker._max_in_flight == 1
    assert snapshot_threads == [main_tid]

    # Dispatch 1 at t=0.10 (blocks in single worker)
    tracker.step(0.10, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.0, 0.0, 0.0])
    assert started.wait(timeout=1.0)

    # Dispatch 2 (t=0.20) and Dispatch 3 (t=0.30) while Dispatch 1 is still in flight:
    # single worker stays at 1 thread, t=0.20 is overwritten/discarded, only t=0.30 runs next.
    tracker.step(0.20, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.0, 0.0, 0.0])
    tracker.step(0.30, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.0, 0.0, 0.0])
    assert len(tracker._pending_threads) == 1

    release_first.set()
    deadline = time.monotonic() + 2.0
    t = 0.32
    while time.monotonic() < deadline and tracker.n_solves < 3:
        tracker.step(t, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.0, 0.0, 0.0])
        time.sleep(0.01)
        t += 0.02

    tracker.close(timeout=1.0)
    assert tracker.n_solves == 3
    assert len(snapshot_threads) == 3
    assert all(tid != main_tid for tid in snapshot_threads[1:])
    assert [s[0] for s in recorded_solves] == pytest.approx([0.0, 0.10, 0.30])
    # shift_s for t=0.30 is computed in worker relative to previous solver t_solve=0.10 -> 0.20
    assert recorded_solves[2][1] == pytest.approx(0.20, abs=1e-9)
    assert tracker.last_replan_solve_seconds is not None and tracker.last_replan_solve_seconds > 0.0


def test_direct_force_tracker_single_worker_age_not_degraded_h1():
    # High-1: With solve_s=0.06s and solve_period=0.05s, single-worker overwrite queue
    # keeps adoption age around [P, 2P] rather than degrading to [2P, 3P].
    solve_dur = 0.06
    planner = _StubPlanner(accel=(0.01, 0.0, 0.0), delay_s=solve_dur)
    tracker = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=planner,
        solve_period=0.05,
        async_solve=True,
    )
    adoption_ages = []
    t_start = time.monotonic()
    for _ in range(30):
        t_now = time.monotonic() - t_start
        cmd = tracker.step(t_now, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.0, 0.0, 0.0])
        if tracker.last_replan_occurred:
            adoption_ages.append(cmd.solve_age)
        time.sleep(0.015)
    tracker.close(timeout=1.0)

    assert len(adoption_ages) >= 2
    assert max(adoption_ages) < 2.2 * solve_dur + 0.03


def test_direct_force_tracker_h7_continuation_rechecks_clearance_and_timeout_h2():
    from sobits_intball2_gnc.guidance.search.obstacle_types import ObstacleSnapshot

    class _DynamicMap:
        def __init__(self):
            self.depth_pts = np.zeros((0, 3), dtype=float)

        def snapshot(self, include_esdf=True):
            return ObstacleSnapshot(
                version=1,
                static_points=np.zeros((0, 3)),
                depth_points=self.depth_pts,
                static_esdf=None,
                depth_stamp=0.0,
                depth_point_count=len(self.depth_pts),
                static_point_count=0,
                inflation=0.20,
            )

    # Case 1: New obstacle appears on remaining p_seq -> H-7 continuation immediately aborts to emergency_brake
    obs_map = _DynamicMap()
    planner_fail = _StubPlanner(accel=(0.05, 0.0, 0.0), fail_after=1)
    tracker = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=planner_fail,
        obstacle_map=obs_map,
        solve_period=0.10,
        stale_timeout_s=0.80,
        async_solve=False,
    )
    # Initial plan accelerates along +x: at t=0.10, remaining horizon is clear -> continues
    cmd_ok = tracker.step(0.10, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.01, 0.0, 0.0])
    assert not cmd_ok.emergency_braking
    assert "emergency_brake" not in tracker.fallback_events

    # Place a new obstacle directly on a future point of the active plan's remaining p_seq
    obs_map.depth_pts = np.array([tracker._active.p_seq[5].copy()], dtype=float)
    cmd_blocked = tracker.step(0.20, [0.002, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.05, 0.0, 0.0])
    assert cmd_blocked.emergency_braking
    assert cmd_blocked.a_des[0] < 0.0
    assert "emergency_brake" in tracker.fallback_events

    # Case 2: Even without obstacles, H-7 continuation is capped by stale_timeout_s (0.30 s < 2.0 s horizon)
    planner_timeout = _StubPlanner(accel=(0.02, 0.0, 0.0), fail_after=1)
    tracker_to = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=planner_timeout,
        solve_period=0.10,
        stale_timeout_s=0.30,
        async_solve=False,
    )
    cmd_within = tracker_to.step(0.10, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.05, 0.0, 0.0])
    assert not cmd_within.emergency_braking
    cmd_over = tracker_to.step(0.40, [0.01, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.05, 0.0, 0.0])
    assert cmd_over.emergency_braking
    assert "emergency_brake" in tracker_to.fallback_events


def test_direct_force_tracker_stale_only_hard_cap_and_periodic_recheck_m4():
    from sobits_intball2_gnc.guidance.search.obstacle_types import ObstacleSnapshot

    class _DynamicMap:
        def __init__(self):
            self.depth_pts = np.zeros((0, 3), dtype=float)
            self.snapshot_calls = 0

        def snapshot(self, include_esdf=True):
            self.snapshot_calls += 1
            return ObstacleSnapshot(
                version=self.snapshot_calls,
                static_points=np.zeros((0, 3)),
                depth_points=self.depth_pts,
                static_esdf=None,
                depth_stamp=0.0,
                depth_point_count=len(self.depth_pts),
                static_point_count=0,
                inflation=0.20,
            )

    # Case 1: Stale-only (no solve failure, e.g., solve hangs) still caps at 2.0 * stale_timeout_s.
    planner_cap = _StubPlanner(accel=(0.03, 0.0, 0.0))
    tracker_cap = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=planner_cap,
        solve_period=10.0,  # simulate no new solve result arriving
        stale_timeout_s=0.40,
        async_solve=False,
    )
    cmd_stale = tracker_cap.step(0.50, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.05, 0.0, 0.0])
    assert cmd_stale.f_req_world is None
    assert not cmd_stale.emergency_braking

    # At t=0.82 (> 2.0 * 0.40 = 0.80, well before 2.0s horizon), must transition to emergency brake.
    cmd_capped = tracker_cap.step(0.82, [0.01, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.05, 0.0, 0.0])
    assert cmd_capped.f_req_world is None
    assert cmd_capped.emergency_braking
    assert cmd_capped.a_des[0] < 0.0
    assert tracker_cap.n_emergency_stops == 1
    assert "emergency_brake" in tracker_cap.fallback_events

    # Case 2: During stale-only window (stale_timeout_s < age <= 2 * stale_timeout_s),
    # _recheck_plan_clearance runs periodically (0.20 s) and brakes immediately on clearance violation.
    obs_map = _DynamicMap()
    planner_recheck = _StubPlanner(accel=(0.05, 0.0, 0.0))
    tracker_recheck = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=planner_recheck,
        obstacle_map=obs_map,
        solve_period=10.0,
        stale_timeout_s=0.80,
        async_solve=False,
    )
    calls_at_init = obs_map.snapshot_calls
    cmd_s1 = tracker_recheck.step(0.85, [0.01, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.04, 0.0, 0.0])
    assert not cmd_s1.emergency_braking
    assert obs_map.snapshot_calls == calls_at_init + 1

    # Place obstacle on remaining horizon and step within 0.20s (not rechecked yet)
    obs_map.depth_pts = np.array([tracker_recheck._active.p_seq[-2].copy()], dtype=float)
    cmd_s2 = tracker_recheck.step(0.95, [0.015, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.04, 0.0, 0.0])
    assert not cmd_s2.emergency_braking
    assert obs_map.snapshot_calls == calls_at_init + 1

    # Step >= 0.20s after previous recheck (t=1.06 < 1.60): periodic recheck catches obstacle and brakes.
    cmd_s3 = tracker_recheck.step(1.06, [0.02, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.04, 0.0, 0.0])
    assert cmd_s3.emergency_braking
    assert cmd_s3.a_des[0] < 0.0
    assert "emergency_brake" in tracker_recheck.fallback_events


def test_direct_force_tracker_recheck_snapshot_exception_returns_false_l2():
    class _FlakyMap:
        def __init__(self):
            self.fail = False

        def snapshot(self, include_esdf=True):
            if self.fail:
                raise RuntimeError("snapshot unavailable")
            return None

    obs_map = _FlakyMap()
    planner = _StubPlanner(accel=(0.02, 0.0, 0.0))
    tracker = DirectForceTracker(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        pose_fn=None,
        tf_fresh_fn=None,
        q0=[0.0, 0.0, 0.0, 1.0],
        planner=planner,
        obstacle_map=obs_map,
        solve_period=10.0,
        stale_timeout_s=0.40,
        async_solve=False,
    )
    obs_map.fail = True
    assert tracker._recheck_plan_clearance(tracker._active, 0.50, None) is False
    cmd = tracker.step(0.50, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.05, 0.0, 0.0])
    assert cmd.emergency_braking

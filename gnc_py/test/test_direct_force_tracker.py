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
    # Solver failure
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
    cmd = tracker.step(0.10, [0.01, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.1, 0.0, 0.0])
    assert cmd.emergency_braking
    assert cmd.a_des[0] < 0.0  # braking against +x velocity
    assert cmd.f_req_world is None  # no active plan -> stale -> suppressed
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

    cmd_stale = tracker.step(0.35, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], vel=[0.05, 0.0, 0.0])
    assert cmd_stale.solve_age == pytest.approx(0.35, abs=1e-9)
    assert cmd_stale.f_req_world is None
    assert cmd_stale.emergency_braking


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
        _stale_timeout_s = 0.30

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
    assert cmd_stale.emergency_braking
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
        pre_align=False,
        align_at_arrival=False,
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

"""Unit and integration tests for ReplanScheduler DI hooks and headless latency."""
from __future__ import annotations

import contextlib
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from eval.headless.core.defaults import load_defaults
from eval.headless.core.esdf import JemEsdf
from eval.headless.core.executor_harness import FakeClock, InMemoryGncHarness
from eval.headless.core.scenarios import LEVEL_SPECS, build_scenario
from sobits_intball2_gnc.guidance.executor.reference_route_runner import (
    plan_reference_route_with_retry,
)
from sobits_intball2_gnc.guidance.trajectory_tracking import (
    replan_trajectory_tracker as rt,
)
from sobits_intball2_gnc.guidance.trajectory_tracking.replan_scheduler import (
    SimulatedLatencyScheduler,
    ThreadReplanScheduler,
)

GOAL = np.array([2.0, 0.0, 0.0])


class _LineTraj:
    def __init__(self, p0, v, duration):
        self.p0 = np.asarray(p0, float)
        self.v = np.asarray(v, float)
        self.duration = float(duration)

    def sample(self, t):
        t = float(np.clip(t, 0.0, self.duration))
        return self.p0 + self.v * t, self.v.copy(), np.zeros(3)

    def sample_many(self, times):
        rows = [self.sample(t) for t in times]
        return tuple(np.array([r[k] for r in rows]) for k in range(3))


class _FakePlanner:
    def __init__(self):
        self.calls = []

    def plan(self, p0, v0, static_points, depth_points, active=None, t_active=0.0):
        self.calls.append((np.asarray(p0, float).copy(), np.asarray(v0, float).copy()))
        p0_arr = np.asarray(p0, float)
        dist = float(np.linalg.norm(GOAL - p0_arr))
        vel = (GOAL - p0_arr) / max(dist, 1e-9) * 0.1
        return SimpleNamespace(
            trajectory=_LineTraj(p0_arr, vel, dist / 0.1),
            reaches_goal=True,
            reused=False,
            replan_failure=False,
            info={"solve_s": 0.01},
        )


class _FakeMap:
    def __init__(self):
        self.static_points = np.zeros((0, 3))
        self.sensor_fresh_fn = None

    def depth_occupied_cells(self):
        return []


class _Pose:
    def __init__(self, p):
        self.p = np.asarray(p, float)
        self.fresh = True

    def __call__(self):
        return self.p, np.array([0.0, 0.0, 0.0, 1.0]), 0.0


def _advance(clock: FakeClock, seconds: float) -> None:
    for _ in range(clock.consume_ticks(seconds)):
        clock.step_one_tick()


def _make_tracker(planner, pose, *, async_replan=False, scheduler_factory=None, **kwargs):
    return rt.ReplanTrajectoryTracker(
        pose.p,
        GOAL,
        pose_fn=pose,
        tf_fresh_fn=lambda _stamp: pose.fresh,
        q0=np.array([0.0, 0.0, 0.0, 1.0]),
        planner=planner,
        obstacle_map=_FakeMap(),
        replan_period=1.0,
        goal_facing_hold_m=0.3,
        path_facing_max_rate_deg=20.0,
        async_replan=async_replan,
        replan_scheduler_factory=scheduler_factory,
        **kwargs,
    )


def test_simulated_latency_zero_ms_matches_sync_same_tick_adoption():
    clock = FakeClock(base_dt=0.01, t0=0.0)
    sync_planner, sync_pose = _FakePlanner(), _Pose([0.0, 0.0, 0.0])
    sim_planner, sim_pose = _FakePlanner(), _Pose([0.0, 0.0, 0.0])

    t_sync = _make_tracker(sync_planner, sync_pose, async_replan=False)
    t_sim = _make_tracker(
        sim_planner,
        sim_pose,
        async_replan=False,
        scheduler_factory=lambda: SimulatedLatencyScheduler(
            fixed_latency_s=0.0, clock_seconds_fn=clock.now_seconds
        ),
    )

    p_sync, v_sync, a_sync, q_sync = t_sync.sample(0.0)
    p_sim, v_sim, a_sim, q_sim = t_sim.sample(0.0)
    assert np.allclose(p_sim, p_sync)
    assert np.allclose(v_sim, v_sync)

    # First periodic replan at t=1.0 adopts on the same tick for 0 ms latency.
    _advance(clock, 1.0)
    p_sync, v_sync, a_sync, q_sync = t_sync.sample(1.0)
    p_sim, v_sim, a_sim, q_sim = t_sim.sample(1.0)

    assert np.allclose(p_sim, p_sync)
    assert np.allclose(v_sim, v_sync)
    assert np.allclose(a_sim, a_sync)
    assert np.allclose(q_sim, q_sync)
    assert t_sim.last_replan_occurred is True
    assert t_sim.last_replan_lag_seconds == pytest.approx(0.0)
    t_sim.close()


def test_simulated_latency_delayed_adoption_and_in_flight_rejection():
    clock = FakeClock(base_dt=0.01, t0=0.0)
    sched = SimulatedLatencyScheduler(fixed_latency_s=0.05, clock_seconds_fn=clock.now_seconds)
    assert sched.is_async_like is True
    assert sched.submit(lambda: "first", (0.0, False, 0, 0)) is True
    assert sched.is_busy is True
    # Single in-flight job enforcement.
    assert sched.submit(lambda: "second", (0.01, False, 0, 0)) is False

    # Not ready yet before 50 ms.
    _advance(clock, 0.04)
    assert sched.poll(0.04) is None
    assert sched.is_busy is True

    # Ready at 50 ms.
    _advance(clock, 0.01)
    job = sched.poll(0.01)
    assert job is not None
    assert job.result == "first"
    assert job.lag_s == pytest.approx(0.05)
    assert sched.is_busy is False

    # Exceptions captured as job result.
    assert sched.submit(lambda: (_ for _ in ()).throw(RuntimeError("boom")), (1.0, False, 0, 0))
    _advance(clock, 0.05)
    err_job = sched.poll(0.05)
    assert err_job is not None
    assert isinstance(err_job.result, RuntimeError)
    sched.close()


def test_simulated_latency_100ms_stale_gen_and_overrun_limit():
    clock = FakeClock(base_dt=0.01, t0=0.0)
    planner, pose = _FakePlanner(), _Pose([0.0, 0.0, 0.0])
    tracker = _make_tracker(
        planner,
        pose,
        async_replan=False,
        replan_forward_dt=0.5,
        scheduler_factory=lambda: SimulatedLatencyScheduler(
            fixed_latency_s=0.10, clock_seconds_fn=clock.now_seconds
        ),
    )

    tracker.sample(0.0)
    # Periodic replan trigger at t=1.0 starts a 100 ms simulated job; not adopted yet.
    _advance(clock, 1.0)
    tracker.sample(1.0)
    assert tracker.last_replan_occurred is False
    _advance(clock, 0.05)
    tracker.sample(1.05)
    assert tracker.last_replan_occurred is False
    _advance(clock, 0.05)
    tracker.sample(1.10)
    assert tracker.last_replan_occurred is True
    assert tracker.last_replan_lag_seconds == pytest.approx(0.10)

    # stale goal_gen discard via reset().
    _advance(clock, 1.0)
    tracker.sample(2.10)
    n_plans_before_reset = len(tracker.plans)
    tracker.reset()
    _advance(clock, 0.10)
    tracker.sample(2.20)
    assert len(tracker.plans) == n_plans_before_reset

    # async_replan=False + is_async_like=True uses max(forward_dt, 3.0) = 3.0s overrun limit.
    # A lag of 1.0s (> 0.5s sync limit, <= 3.0s async limit) must be adopted.
    plan = _FakePlanner().plan([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], np.zeros((0, 3)), [])
    tracker._adopt(plan, 2.5, 1.0, "async", recovery_gen=tracker._recovery_gen)
    assert "solve_overrun" not in [
        e[0] if isinstance(e, tuple) else e for e in tracker.fallback_events
    ]

    # stale_recovery_gen discard.
    tracker._recovery_gen = 2
    n_plans_before = len(tracker.plans)
    tracker._adopt(plan, 3.0, 0.05, "async", recovery_gen=1)
    assert len(tracker.plans) == n_plans_before
    assert any(
        (e[0] if isinstance(e, tuple) else e) == "stale_recovery_gen"
        for e in tracker.fallback_events
    )
    tracker.close()


def test_thread_replan_scheduler_idempotent_close_no_leaked_threads():
    before = {t.ident for t in threading.enumerate()}
    sched = ThreadReplanScheduler()
    started = threading.Event()
    release = threading.Event()

    def _work():
        started.set()
        release.wait(timeout=2.0)
        return 42

    assert sched.is_async_like is True
    assert sched.submit(_work, ("meta",)) is True
    assert started.wait(timeout=1.0)
    assert sched.is_busy is True
    assert sched.submit(lambda: 99, ("meta2",)) is False

    # Close while worker is active, then call close() again (idempotent).
    release.set()
    sched.close(join_timeout_s=1.0)
    sched.close(join_timeout_s=1.0)
    assert sched.is_busy is False
    assert sched.pending_thread is None
    after = {t.ident for t in threading.enumerate()}
    assert after == before


def test_hold_delay_hook_advances_fake_clock_during_astar():
    clock = FakeClock(base_dt=0.01, t0=5.0)
    hook_calls = []

    class _FakeExecutor:
        def __init__(self):
            self._obstacle_map = SimpleNamespace(
                grid=None,
                depth_bounds=None,
                hold_depth_ttl=lambda: contextlib.nullcontext(),
            )
            self._clock_seconds = clock.now_seconds
            self._log = SimpleNamespace(info=lambda *_: None, warn=lambda *_: None)
            self._event_logger = SimpleNamespace(enabled=False, emit=lambda *_, **__: None)
            self._active_goal_id = None
            self._reference_route_callback = None

        def _wait_for_depth(self, **_kwargs):
            return None

        def _solve_route(self, p0, p_target, **_kwargs):
            return [np.asarray(p0, float), np.asarray(p_target, float)]

        def _obstacle_snapshot(self):
            return (
                SimpleNamespace(resolution=0.1, inflated_occupied=lambda _p: False),
                ([-5.0, -5.0, -5.0], [5.0, 5.0, 5.0]),
            )

        def _fetch_static_esdf_and_depth_points(self):
            return None, None

    ex = _FakeExecutor()

    def _hook():
        hook_calls.append(clock.now_seconds())
        _advance(clock, 0.25)

    route, _, _ = plan_reference_route_with_retry(
        ex,
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        can_align=False,
        is_cancel_requested=lambda: False,
        hold_delay_hook=_hook,
    )
    assert len(route) == 2
    assert len(hook_calls) == 1
    assert clock.now_seconds() == pytest.approx(5.25)


def test_level_4_default_compute_latency_and_harness_wiring():
    assert LEVEL_SPECS["realistic"].enable_compute_latency is True
    assert LEVEL_SPECS["realistic"].default_compute_latency_ms == pytest.approx(50.0)
    assert LEVEL_SPECS["nominal"].default_compute_latency_ms == pytest.approx(0.0)

    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)
    sc4 = build_scenario(ssot, pattern="a", level="realistic", max_time_s=5.0)
    h4 = InMemoryGncHarness(sc4, ssot, esdf)
    assert h4.compute_latency_ms == pytest.approx(50.0)

    h_override = InMemoryGncHarness(sc4, ssot, esdf, compute_latency_ms=100.0, hold_delay_s=0.1)
    assert h_override.compute_latency_ms == pytest.approx(100.0)
    assert h_override.hold_delay_s == pytest.approx(0.1)

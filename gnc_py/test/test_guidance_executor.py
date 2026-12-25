"""Unit tests for GuidanceExecutor (ROS-agnostic, no rclpy)."""
import numpy as np
import pytest

from sobits_intball2_gnc.control.utils.quat_math import geodesic_angle
from sobits_intball2_gnc.control.allocators.thrust_allocator import ThrustAllocator
from sobits_intball2_gnc.common.dynamics.wrench_envelope import (
    wrench_envelope_halfspaces,
)
from sobits_intball2_gnc.guidance.utils.attitude_reference import (
    compute_camera_relative_quat,
    compute_q_des,
)
from sobits_intball2_gnc.guidance.executor.guidance_executor import (
    STATUS_ABORTED,
    STATUS_CANCELED,
    STATUS_PLANNING_FAILED,
    STATUS_SUCCESS,
    GuidanceExecutor,
)
from sobits_intball2_gnc.guidance.params import ExecutionRequest

def _legacy_request(**kwargs):
    """Build an ExecutionRequest with legacy straight/static_minco defaults for unit tests."""
    kwargs.setdefault("trajectory_tracking_mode", "static_minco")
    kwargs.setdefault("global_planner", "straight")
    kwargs.setdefault("target_speed", None)
    return ExecutionRequest.from_kwargs(**kwargs)

_ALLOC = ThrustAllocator()
WRENCH_KWARGS = {
    "wrench_envelope": wrench_envelope_halfspaces(_ALLOC.A, _ALLOC.fj_max),
    "mass": 3.216,
    "inertia": 0.0136,
    "max_angular_rate": np.radians(90.0),
}


def _make_executor(*args, **kwargs):
    for key, value in WRENCH_KWARGS.items():
        kwargs.setdefault(key, value)
    return GuidanceExecutor(*args, **kwargs)


class FakeTf:
    """``stamp=None`` (default) auto-advances by 1.0 per call, so this fake
    reads as a live TF stream for staleness purposes unless a test
    explicitly wants a frozen stamp -- pass a fixed ``stamp`` to simulate a
    stalled TF publisher (get_pose() keeps succeeding from tf2's buffer, but
    the stamp stops advancing)."""

    def __init__(self, pos, quat, stamp=None):
        self.pos = pos
        self.quat = quat
        self._stamp = stamp
        self._state = {"n": 0}

    def get_pose(self):
        if self.pos is None:
            return None
        return list(self.pos), list(self.quat), _next_stamp(self._state, self._stamp)


class SetpointFollowingTf:
    """Ideal-tracking TF fake: reports the last commanded setpoint position
    (or ``pos`` before any command). Needed for trackers that replan from
    their own reference state rather than from measured pose."""

    def __init__(self, pos, quat, setpoint_pub, offset=(0.0, 0.0, 0.0)):
        self._initial = list(pos)
        self.quat = quat
        self._setpoint_pub = setpoint_pub
        self._offset = np.asarray(offset, dtype=float)
        self._state = {"n": 0}

    def get_pose(self):
        calls = self._setpoint_pub.calls
        pos = np.asarray(calls[-1][0] if calls else self._initial, dtype=float)
        return (pos + self._offset).tolist(), list(self.quat), _next_stamp(self._state, None)


class FakeVelocityEstimate:
    def __init__(self, vel):
        self.vel = vel


class FakeSetpointPublisher:
    def __init__(self):
        self.calls = []
        self.angular_calls = []

    def publish(self, p, v, a, q, omega_des=(0.0, 0.0, 0.0),
                alpha_des=(0.0, 0.0, 0.0)):
        self.calls.append((list(p), list(v), list(a), list(q)))
        self.angular_calls.append((list(omega_des), list(alpha_des)))


class FakeCheckpointPublisher:
    def __init__(self):
        self.published = []

    def publish(self, pos, quat):
        self.published.append((list(pos), list(quat)))

    def wait_for_subscriber(self, timeout_sec=5.0, spin_fn=None):
        return True


class FakeLogger:
    def __init__(self):
        self.warnings = []
        self.errors = []

    def info(self, msg):
        pass

    def warn(self, msg):
        self.warnings.append(msg)

    def error(self, msg):
        self.errors.append(msg)


class FakeSpeedPathPublisher:
    """Records each ``publish()`` call's sample count, for asserting how
    many times (and roughly when) GuidanceExecutor re-publishes the RViz
    speed-path preview -- once at goal start, and again on every re-plan
    ([G] "再計画軌道のRVizプレビュー更新" task)."""

    def __init__(self):
        self.calls = []

    def publish(self, samples):
        self.calls.append(list(samples))


def _next_stamp(state, stamp_spec):
    """Shared stamp-generation logic for the Scripted*Tf fakes below.

    ``stamp_spec`` is None (auto-advance by 1.0 per call -- always reads as
    a live TF), a single float (frozen for every call -- simulates a TF
    publisher that died before this fake was ever queried), or a list of
    floats (advances through the list, then freezes on its last entry once
    exhausted -- simulates a publisher that was alive for a while and then
    died, the realistic staleness scenario).
    """
    state["n"] += 1
    if stamp_spec is None:
        return float(state["n"])
    if isinstance(stamp_spec, (list, tuple)):
        return float(stamp_spec[min(state["n"] - 1, len(stamp_spec) - 1)])
    return float(stamp_spec)


class ScriptedTf:
    """Returns a scripted sequence of quats, one per get_pose() call (the
    last entry repeats once the sequence is exhausted) -- for exercising
    _align_to's convergence-over-time behavior against a TF that changes
    between polls, unlike FakeTf's fixed pose. ``stamp=None`` (default)
    auto-advances per call like FakeTf; see :func:`_next_stamp` for the
    other forms (a fixed value, or a list that advances then freezes) used
    to simulate a stalled TF publisher."""

    def __init__(self, pos, quat_sequence, stamp=None):
        self.pos = pos
        self._seq = list(quat_sequence)
        self._i = 0
        self._stamp = stamp
        self._state = {"n": 0}

    def get_pose(self):
        if self.pos is None:
            return None
        quat = self._seq[min(self._i, len(self._seq) - 1)]
        self._i += 1
        return list(self.pos), list(quat), _next_stamp(self._state, self._stamp)


class ScriptedPosTf:
    """Returns a scripted sequence of positions, one per get_pose() call (the
    last entry repeats once the sequence is exhausted) -- for exercising
    _run_trajectory's post-duration position-convergence poll against a TF
    that changes between polls, unlike FakeTf's fixed pose. Mirrors
    ScriptedTf but scripts position instead of attitude. ``stamp=None``
    (default) auto-advances per call like FakeTf; see :func:`_next_stamp`
    for the other forms used to simulate a stalled TF publisher."""

    def __init__(self, pos_sequence, quat, stamp=None):
        self._seq = list(pos_sequence)
        self._i = 0
        self.quat = quat
        self._stamp = stamp
        self._state = {"n": 0}

    def get_pose(self):
        pos = self._seq[min(self._i, len(self._seq) - 1)]
        self._i += 1
        return list(pos), list(self.quat), _next_stamp(self._state, self._stamp)


class ScriptedPosOrNoneTf:
    """Like ScriptedPosTf, but entries may be ``None`` to script a transient
    TF outage (get_pose() returning None) -- for exercising
    _run_trajectory's post-duration position-convergence poll against a TF
    that goes briefly unavailable mid-wait, a known recurring failure mode
    in this stack (bridge stalls/bursts, see docs/archive/achieved/
    recording_cpu_load_control_degradation.md). ``stamp=None`` (default)
    auto-advances per non-None call like FakeTf; pass a fixed ``stamp`` to
    simulate a stalled TF publisher."""

    def __init__(self, pos_or_none_sequence, quat, stamp=None):
        self._seq = list(pos_or_none_sequence)
        self._i = 0
        self.quat = quat
        self._stamp = stamp
        self._n = 0

    def get_pose(self):
        entry = self._seq[min(self._i, len(self._seq) - 1)]
        self._i += 1
        if entry is None:
            return None
        self._n += 1
        stamp = self._n if self._stamp is None else self._stamp
        return list(entry), list(self.quat), float(stamp)


def _make_clock(dt_per_spin=0.05):
    state = {"t": 0.0}

    def clock_seconds_fn():
        return state["t"]

    def spin_fn(_seconds):
        state["t"] += dt_per_spin

    return clock_seconds_fn, spin_fn


def test_execute_returns_aborted_when_no_tf_pose():
    executor = _make_executor(
        FakeTf(None, None), FakeSetpointPublisher(), FakeCheckpointPublisher(),
        *_make_clock(), FakeLogger(),
    )
    status = executor.execute(
        [1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None, is_cancel_requested=lambda: False,
    )
    assert status == STATUS_ABORTED


def test_execute_face_travel_false_never_touches_checkpoints():
    """docs/archive/achieved/2026-08-20_guidance_node_implementation_plan.md decision 1: no heading
    requirement -> no pre-alignment, straight to the translation loop."""
    setpoint_pub = FakeSetpointPublisher()
    checkpoint_pub = FakeCheckpointPublisher()
    executor = _make_executor(
        FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
        setpoint_pub, checkpoint_pub, *_make_clock(), FakeLogger(),
        target_speed=1.0,
        # FakeTf's pose is fixed, so it never enters align_pos_tolerance_m;
        # kept short so this unrelated test doesn't pay the default 10s
        # position-convergence timeout in loop iterations.
        align_pos_timeout=0.1,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(face_travel=False, align_at_arrival=False),
    )
    assert status == STATUS_ABORTED
    assert checkpoint_pub.published == []
    # q_des must stay fixed at the starting attitude throughout.
    for _p, _v, _a, q in setpoint_pub.calls:
        assert np.allclose(q, [0.0, 0.0, 0.0, 1.0])


def test_execute_face_travel_straight_leg_keeps_facing_travel_and_reaches_target():
    setpoint_pub = FakeSetpointPublisher()
    logger = FakeLogger()
    # index 0: execute()'s initial (p0, q0) fetch. Indices 1+: _run_trajectory's
    # post-duration position-convergence poll -- starts one tick short of
    # align_pos_tolerance_m, then settles at p_target and stays there, to
    # exercise the settle-time dwell (not just an instant match).
    tf = ScriptedPosTf(
        [[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [1.0, 0.0, 0.0]],
        [0.0, 0.0, 0.0, 1.0],
    )
    executor = _make_executor(
        tf, setpoint_pub, FakeCheckpointPublisher(), *_make_clock(dt_per_spin=0.2),
        logger, target_speed=1.0, align_tolerance_deg=180.0,
        align_pos_tolerance_m=0.05, align_pos_settle_time=0.3,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(face_travel=True, align_at_arrival=False),
    )
    assert status == STATUS_SUCCESS
    assert not any("did not converge" in w for w in logger.warnings)
    assert len(setpoint_pub.calls) > 0
    final_p, final_v, _a, _q = setpoint_pub.calls[-1]
    assert np.allclose(final_p, [1.0, 0.0, 0.0], atol=1e-6)
    assert np.allclose(final_v, [0.0, 0.0, 0.0], atol=1e-6)
    for _p, _v, _a, q in setpoint_pub.calls:
        assert np.degrees(geodesic_angle(q, [0.0, 0.0, 0.0, 1.0])) < 1.0


def test_run_trajectory_times_out_and_proceeds_when_position_never_converges():
    """If TF position never enters align_pos_tolerance_m after the planned
    duration elapses, _run_trajectory must not hang forever or falsely return
    STATUS_SUCCESS -- it gives up after align_pos_timeout and returns
    STATUS_ABORTED with a warning (PR-1a2a)."""
    setpoint_pub = FakeSetpointPublisher()
    logger = FakeLogger()
    tf = FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])  # never moves toward p_target
    executor = _make_executor(
        tf, setpoint_pub, FakeCheckpointPublisher(), *_make_clock(dt_per_spin=0.2),
        logger, target_speed=1.0, align_pos_tolerance_m=0.05,
        align_pos_settle_time=0.5, align_pos_timeout=0.5,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(face_travel=False, align_at_arrival=False),
    )
    assert status == STATUS_ABORTED
    assert any("did not converge" in w for w in logger.warnings)


def test_run_trajectory_survives_transient_tf_outage_without_losing_dwell_progress():
    """A brief TF outage (get_pose() returning None) mid-dwell must not
    reset the settle-time counter -- otherwise a transient bridge stall
    (a real, recurring failure mode in this stack, see docs/archive/
    achieved/recording_cpu_load_control_degradation.md) would repeatedly
    knock out an almost-converged wait and never let it complete quickly.

    Sequence (consumed one entry per get_pose() call): index 0 is execute()'s
    initial (p0, q0) fetch. Index 1: first post-duration poll, already at
    p_target -- dwell starts. Indices 2-3: TF outage (None) while still
    within align_pos_settle_time of the outage. Index 4: TF back, still at
    p_target -- if the outage preserved the dwell start time, elapsed dwell
    is now 3 ticks * 0.2s = 0.6s >= align_pos_settle_time (0.5s), so this
    must succeed on this very tick. A cancellation fires on the 6th
    is_cancel_requested() call (one past what the correct behavior needs) to
    turn "took longer than expected" into a hard test failure instead of a
    silently-slow pass.
    """
    tf = ScriptedPosOrNoneTf(
        [[1.0 - 1e-4, 0.0, 0.0], [1.0, 0.0, 0.0], None, None, [1.0, 0.0, 0.0]],
        [0.0, 0.0, 0.0, 1.0],
    )
    logger = FakeLogger()
    calls = {"n": 0}

    def is_cancel_requested():
        calls["n"] += 1
        return calls["n"] >= 6

    executor = _make_executor(
        tf, FakeSetpointPublisher(), FakeCheckpointPublisher(),
        # p0 is 0.1mm short of p_target, so the first spin (0.2s) already
        # exceeds total_duration -- the translation phase takes exactly one
        # iteration, keeping this test's is_cancel_requested call-count
        # math (see docstring) exact.
        *_make_clock(dt_per_spin=0.2), logger,
        target_speed=1.0, align_pos_tolerance_m=0.05,
        align_pos_settle_time=0.5, align_pos_timeout=5.0,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=is_cancel_requested,
        request=_legacy_request(face_travel=False, align_at_arrival=False),
    )
    assert status == STATUS_SUCCESS
    assert not any("did not converge" in w for w in logger.warnings)


def test_run_trajectory_ignores_a_transient_position_pass_through():
    """Position-error counterpart of test_align_to_ignores_a_transient_pass_
    through_tolerance: a single in-tolerance TF sample (e.g. an overshoot
    swinging through p_target) must not be mistaken for having settled. The
    position briefly enters align_pos_tolerance_m once, then drifts back out
    and stays out -- align_pos_settle_time is never satisfied, so this must
    run to align_pos_timeout rather than returning success early. (Live-sim
    verification attempted first: a real move_to with a 5mm tolerance
    converged monotonically without ever re-crossing the boundary, so this
    exact failure mode wasn't observed on real dynamics -- this test
    exercises the dwell-reset branch directly instead.)
    """
    tf = ScriptedPosTf(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.9, 0.0, 0.0]],
        [0.0, 0.0, 0.0, 1.0],
    )
    logger = FakeLogger()
    executor = _make_executor(
        tf, FakeSetpointPublisher(), FakeCheckpointPublisher(),
        *_make_clock(dt_per_spin=0.2), logger,
        target_speed=1000.0, align_pos_tolerance_m=0.05,
        align_pos_settle_time=0.5, align_pos_timeout=0.5,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(face_travel=False, align_at_arrival=False),
    )
    assert status == STATUS_ABORTED
    assert any("did not converge" in w for w in logger.warnings)


def test_run_trajectory_restarts_settle_time_after_leaving_tolerance():
    """In -> out -> back in: settle time counts from re-entry, not the first entry."""
    clock_seconds_fn, spin_fn = _make_clock(dt_per_spin=0.2)
    tf = ScriptedPosTf(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.9, 0.0, 0.0], [1.0, 0.0, 0.0]],
        [0.0, 0.0, 0.0, 1.0],
    )
    poll_times = []
    get_pose = tf.get_pose

    def timed_get_pose():
        poll_times.append(clock_seconds_fn())
        return get_pose()

    tf.get_pose = timed_get_pose
    logger = FakeLogger()
    executor = _make_executor(
        tf, FakeSetpointPublisher(), FakeCheckpointPublisher(), clock_seconds_fn, spin_fn,
        logger, target_speed=1000.0, align_pos_tolerance_m=0.05,
        align_pos_settle_time=0.5, align_pos_timeout=5.0,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(face_travel=False, align_at_arrival=False),
    )
    assert status == STATUS_SUCCESS
    assert not any("did not converge" in w for w in logger.warnings)
    reentry_time = poll_times[3]
    assert poll_times[-1] - reentry_time >= 0.5 - 1e-9


def test_execute_seeds_face_travel_from_the_attitude_pre_align_reached():
    """docs/archive/achieved/2026-08-25_guidance_attitude_saturation_investigation.md 7: seeding the
    trajectory with the pre-pre_align attitude made the first in-flight q_des
    ~127 deg off the already-aligned vehicle."""
    q_start = [0.0, 0.0, 0.0, 1.0]  # facing +X
    q_aligned = [0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)]  # facing +Y, the first leg
    setpoint_pub = FakeSetpointPublisher()
    checkpoint_pub = FakeCheckpointPublisher()
    logger = FakeLogger()
    executor = _make_executor(
        ScriptedTf([0.0, 0.0, 0.0], [q_start, q_aligned]), setpoint_pub, checkpoint_pub,
        *_make_clock(dt_per_spin=0.1), logger, target_speed=1.0,
        align_tolerance_deg=3.0, align_settle_time=0.2, align_timeout=5.0,
        align_pos_timeout=0.1,
    )
    executor.execute(
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(face_travel=True, align_at_arrival=False),
    )
    assert len(checkpoint_pub.published) == 1
    assert not any("timed out" in w for w in logger.warnings)
    assert setpoint_pub.calls
    for _p, _v, _a, q in setpoint_pub.calls:
        assert np.degrees(geodesic_angle(q, q_aligned)) < 1.0


def test_execute_cancels_mid_trajectory():
    calls = {"n": 0}

    def is_cancel_requested():
        calls["n"] += 1
        return calls["n"] > 2

    executor = _make_executor(
        FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
        FakeSetpointPublisher(), FakeCheckpointPublisher(),
        *_make_clock(dt_per_spin=0.01), FakeLogger(),
        target_speed=0.01,  # slow -> long trajectory, won't finish in a few ticks
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=is_cancel_requested,
        request=_legacy_request(face_travel=False, align_at_arrival=False),
    )
    assert status == STATUS_CANCELED


def test_execute_pre_aligns_when_facing_travel_and_misaligned():
    checkpoint_pub = FakeCheckpointPublisher()
    tf = FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0])  # 180 deg off from +X-facing

    executor = _make_executor(
        tf, FakeSetpointPublisher(), checkpoint_pub, *_make_clock(dt_per_spin=0.1),
        FakeLogger(), target_speed=1.0, align_tolerance_deg=3.0, align_timeout=0.2,
        align_pos_tolerance_m=2.0, align_pos_settle_time=0.01,
        align_pos_timeout=0.1,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(face_travel=True, align_at_arrival=False),
    )
    assert status == STATUS_SUCCESS
    assert len(checkpoint_pub.published) == 1


def test_execute_pre_aligns_even_when_target_speed_is_slow():
    """Regression test for
    docs/archive/achieved/2026-08-21_pre_align_skipped_low_speed_bug.md:
    a slow target_speed keeps the trajectory's early-segment velocity below
    attitude_speed_threshold throughout, which previously made compute_q_des
    silently hold q0 and skip pre_align even for a ~180 deg misalignment."""
    checkpoint_pub = FakeCheckpointPublisher()
    tf = FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0])  # 180 deg off from +X-facing

    executor = _make_executor(
        tf, FakeSetpointPublisher(), checkpoint_pub, *_make_clock(dt_per_spin=0.1),
        FakeLogger(), target_speed=0.01, attitude_speed_threshold=0.02,
        align_tolerance_deg=3.0, align_timeout=0.2, align_pos_timeout=0.1,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(face_travel=True, align_at_arrival=False),
    )
    assert status == STATUS_ABORTED
    assert len(checkpoint_pub.published) == 1


def test_execute_skips_pre_align_when_pre_align_false():
    checkpoint_pub = FakeCheckpointPublisher()
    tf = FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0])  # 180 deg off from +X-facing

    executor = _make_executor(
        tf, FakeSetpointPublisher(), checkpoint_pub, *_make_clock(dt_per_spin=0.1),
        FakeLogger(), target_speed=1.0, align_tolerance_deg=3.0, align_timeout=0.2,
        align_pos_tolerance_m=2.0, align_pos_settle_time=0.01,
        align_pos_timeout=0.1,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(
            face_travel=True,
            align_at_arrival=False,
            pre_align=False,
        ),
    )
    assert status == STATUS_SUCCESS
    assert checkpoint_pub.published == []


def test_align_to_ignores_a_transient_pass_through_tolerance():
    """Regression test for docs/archive/achieved/
    2026-08-21_pre_align_skipped_low_speed_bug.md's second bug: a single
    in-tolerance TF sample mid-oscillation must not be mistaken for having
    settled. q_target is briefly matched once, then drifts back out and
    stays out -- align_settle_time (0.5s) is never satisfied, so this must
    run to align_timeout rather than returning success early."""
    q_target = [0.0, 0.0, 0.0, 1.0]
    q_far = [0.0, 0.0, 1.0, 0.0]  # 180 deg off
    # index 0 is consumed by execute()'s own initial (p0, q0) TF fetch, index
    # 1 by align_at_arrival's pre-check (still far -> triggers _align_to),
    # then the brief pass-through happens inside _align_to's own loop.
    tf = ScriptedTf([0.0, 0.0, 0.0], [q_far, q_far, q_target, q_far])
    logger = FakeLogger()

    executor = _make_executor(
        tf, FakeSetpointPublisher(), FakeCheckpointPublisher(),
        *_make_clock(dt_per_spin=0.1), logger,
        target_speed=1.0, align_tolerance_deg=3.0, align_timeout=1.0,
        align_settle_time=0.5, align_pos_tolerance_m=2.0,
        align_pos_settle_time=0.01, align_pos_timeout=0.1,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        q_target,
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(face_travel=False, align_at_arrival=True),
    )
    assert status == STATUS_SUCCESS
    assert any("did not converge" in w for w in logger.warnings)


def test_align_to_converges_once_settle_time_elapses():
    """Counterpart to the transient-pass-through test: once q_target is
    reached and STAYS reached for align_settle_time, _align_to must return
    promptly rather than waiting out the full align_timeout."""
    q_target = [0.0, 0.0, 0.0, 1.0]
    q_far = [0.0, 0.0, 1.0, 0.0]  # 180 deg off
    # index 0: execute()'s initial (p0, q0) fetch. index 1: align_at_arrival's
    # pre-check (still far -> triggers _align_to). From index 2 on, in
    # tolerance and staying there.
    tf = ScriptedTf([0.0, 0.0, 0.0], [q_far, q_far] + [q_target] * 20)
    logger = FakeLogger()

    executor = _make_executor(
        tf, FakeSetpointPublisher(), FakeCheckpointPublisher(),
        *_make_clock(dt_per_spin=0.1), logger,
        target_speed=1.0, align_tolerance_deg=3.0, align_timeout=5.0,
        align_settle_time=0.5,
        # This test's TF fixture never moves in position, so make the
        # position-convergence check trivially pass (this test is about
        # attitude convergence, not translation) -- keeps the "no timeout
        # warning at all" assertion below meaningful for the attitude stage.
        align_pos_tolerance_m=2.0,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        q_target,
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(face_travel=False, align_at_arrival=True),
    )
    assert status == STATUS_SUCCESS
    assert not any("did not converge" in w for w in logger.warnings)


def test_align_to_ramps_via_slerp_when_configured():
    """docs/archive/achieved/2026-08-27_align_slerp_trapezoid_next_steps.md: with both
    align_angular_speed_deg/align_angular_accel_deg set, _align_to must
    publish a sequence of moving SLERP checkpoints (not just the final one),
    monotonically closing the angle to hold_quat, ending exactly at it."""
    q_from = [0.0, 0.0, 1.0, 0.0]  # 180 deg off
    q_target = [0.0, 0.0, 0.0, 1.0]
    tf = FakeTf([0.0, 0.0, 0.0], q_from)
    checkpoint_pub = FakeCheckpointPublisher()

    executor = _make_executor(
        tf, FakeSetpointPublisher(), checkpoint_pub, *_make_clock(dt_per_spin=1.0),
        FakeLogger(), target_speed=1.0, align_tolerance_deg=3.0, align_timeout=0.2,
        align_pos_tolerance_m=2.0, align_pos_settle_time=0.01,
        align_pos_timeout=0.1,
        align_angular_speed_deg=15.0, align_angular_accel_deg=2.4,
        align_traj_publish_rate_hz=20.0,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        q_target,
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(face_travel=False, align_at_arrival=True),
    )
    assert status == STATUS_SUCCESS
    assert len(checkpoint_pub.published) > 1

    angles_to_target = [
        geodesic_angle(quat, q_target) for _pos, quat in checkpoint_pub.published
    ]
    assert all(b <= a + 1e-9 for a, b in zip(angles_to_target, angles_to_target[1:]))
    _last_pos, last_quat = checkpoint_pub.published[-1]
    assert np.allclose(last_quat, q_target, atol=1e-9)


def test_align_to_skips_ramp_when_already_at_target():
    """theta_total==0 (already at hold_quat) must still take the fast,
    single-publish path even with the ramp configured -- mirrors the
    pre-ramp behavior for a no-op align."""
    q_target = [0.0, 0.0, 0.0, 1.0]
    tf = FakeTf([0.0, 0.0, 0.0], q_target)
    checkpoint_pub = FakeCheckpointPublisher()

    executor = _make_executor(
        tf, FakeSetpointPublisher(), checkpoint_pub, *_make_clock(dt_per_spin=0.1),
        FakeLogger(), target_speed=1.0, align_tolerance_deg=3.0, align_timeout=0.2,
        align_pos_tolerance_m=2.0, align_pos_settle_time=0.01,
        align_pos_timeout=0.1,
        align_angular_speed_deg=15.0, align_angular_accel_deg=2.4,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        q_target,
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(face_travel=False, align_at_arrival=True),
    )
    # cur_quat already matches arrival_target_quat within tolerance, so
    # execute() never even calls _align_to here (see the geodesic_angle
    # pre-check in execute()) -- no checkpoint is published at all.
    assert status == STATUS_SUCCESS
    assert checkpoint_pub.published == []


def test_align_to_ramp_respects_cancel():
    """A cancel request mid-ramp must return STATUS_CANCELED immediately,
    same contract as the rest of this class's cancel-checking loops."""
    q_from = [0.0, 0.0, 1.0, 0.0]  # 180 deg off -> long ramp duration
    q_target = [0.0, 0.0, 0.0, 1.0]
    tf = FakeTf([0.0, 0.0, 0.0], q_from)
    checkpoint_pub = FakeCheckpointPublisher()

    calls = {"n": 0}

    def is_cancel_requested():
        calls["n"] += 1
        return calls["n"] > 2

    executor = _make_executor(
        tf, FakeSetpointPublisher(), checkpoint_pub, *_make_clock(dt_per_spin=1.0),
        FakeLogger(), target_speed=1.0, align_tolerance_deg=3.0, align_timeout=0.2,
        align_pos_timeout=0.1,
        align_angular_speed_deg=15.0, align_angular_accel_deg=2.4,
        align_traj_publish_rate_hz=20.0,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        q_target,
        feedback_cb=lambda *a: None,
        is_cancel_requested=is_cancel_requested,
        request=_legacy_request(face_travel=False, align_at_arrival=True),
    )
    assert status == STATUS_CANCELED


def test_execute_align_at_arrival_camera_main_uses_target_orientation_as_is():
    checkpoint_pub = FakeCheckpointPublisher()
    tf = FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0])  # 180 deg off from q_target

    executor = _make_executor(
        tf, FakeSetpointPublisher(), checkpoint_pub, *_make_clock(dt_per_spin=0.1),
        FakeLogger(), target_speed=1.0, align_tolerance_deg=3.0, align_timeout=0.2,
        align_pos_tolerance_m=2.0, align_pos_settle_time=0.01,
        align_pos_timeout=0.1,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(
            face_travel=False,
            align_at_arrival=True,
            align_at_arrival_camera="main",
        ),
    )
    assert status == STATUS_SUCCESS
    assert len(checkpoint_pub.published) == 1
    _pos, published_quat = checkpoint_pub.published[0]
    assert np.allclose(published_quat, [0.0, 0.0, 0.0, 1.0])


@pytest.mark.parametrize("face_travel", [False, True])
def test_execute_zero_translation_reorients_in_place_without_a_trajectory(face_travel):
    setpoint_pub = FakeSetpointPublisher()
    checkpoint_pub = FakeCheckpointPublisher()
    p0 = [1.0, 2.0, 3.0]
    q_target = [0.0, 0.0, 0.7071067811865476, 0.7071067811865476]
    executor = _make_executor(
        FakeTf(p0, [0.0, 0.0, 0.0, 1.0]), setpoint_pub, checkpoint_pub,
        *_make_clock(dt_per_spin=0.1), FakeLogger(),
        align_tolerance_deg=3.0, align_timeout=0.2, align_pos_timeout=0.1,
    )
    status = executor.execute(
        [1.003, 2.0, 3.0],
        q_target,
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(face_travel=face_travel, align_at_arrival=True),
    )
    assert status == STATUS_SUCCESS
    assert setpoint_pub.calls == []
    assert len(checkpoint_pub.published) == 1
    pos, quat = checkpoint_pub.published[0]
    assert np.allclose(pos, [1.003, 2.0, 3.0])
    assert np.allclose(quat, q_target)


def test_execute_zero_translation_without_align_at_arrival_does_nothing():
    setpoint_pub = FakeSetpointPublisher()
    checkpoint_pub = FakeCheckpointPublisher()
    executor = _make_executor(
        FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]), setpoint_pub, checkpoint_pub,
        *_make_clock(), FakeLogger(),
    )
    status = executor.execute(
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(face_travel=False, align_at_arrival=False),
    )
    assert status == STATUS_SUCCESS
    assert setpoint_pub.calls == []
    assert checkpoint_pub.published == []


def test_execute_align_at_arrival_camera_stereo_offsets_from_target_orientation():
    checkpoint_pub = FakeCheckpointPublisher()
    tf = FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0])  # far from either candidate

    executor = _make_executor(
        tf, FakeSetpointPublisher(), checkpoint_pub, *_make_clock(dt_per_spin=0.1),
        FakeLogger(), target_speed=1.0, align_tolerance_deg=3.0, align_timeout=0.2,
        align_pos_tolerance_m=2.0, align_pos_settle_time=0.01,
        align_pos_timeout=0.1,
    )
    q_target = [0.0, 0.0, 0.0, 1.0]
    status = executor.execute(
        [1.0, 0.0, 0.0],
        q_target,
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(
            face_travel=False,
            align_at_arrival=True,
            align_at_arrival_camera="stereo",
        ),
    )
    assert status == STATUS_SUCCESS
    assert len(checkpoint_pub.published) == 1
    expected_quat = compute_camera_relative_quat(
        q_target, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    )
    _pos, published_quat = checkpoint_pub.published[0]
    assert np.allclose(published_quat, expected_quat, atol=1e-9)
    assert not np.allclose(published_quat, q_target, atol=1e-6)


def test_execute_align_at_arrival_unknown_camera_falls_back_to_target_orientation():
    checkpoint_pub = FakeCheckpointPublisher()
    tf = FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0])  # 180 deg off from q_target

    executor = _make_executor(
        tf, FakeSetpointPublisher(), checkpoint_pub, *_make_clock(dt_per_spin=0.1),
        FakeLogger(), target_speed=1.0, align_tolerance_deg=3.0, align_timeout=0.2,
        align_pos_tolerance_m=2.0, align_pos_settle_time=0.01,
        align_pos_timeout=0.1,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(
            face_travel=False,
            align_at_arrival=True,
            align_at_arrival_camera="wide",
        ),
    )
    assert status == STATUS_SUCCESS
    assert len(checkpoint_pub.published) == 1
    _pos, published_quat = checkpoint_pub.published[0]
    assert np.allclose(published_quat, [0.0, 0.0, 0.0, 1.0])  # fell back to q_target


def test_execute_aborts_when_initial_tf_pose_is_stale():
    """A dead TF publisher leaves tf2's buffer handing back the same frozen
    sample forever -- get_pose() keeps succeeding, but its stamp never
    advances. A goal that starts against such a stream must abort rather
    than plan against a pose GuidanceExecutor cannot confirm is current
    (docs/archive/achieved/2026-08-25_guidance_realtime_replanning_design.md 6-8)."""
    tf = FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], stamp=5.0)
    logger = FakeLogger()
    executor = _make_executor(
        tf, FakeSetpointPublisher(), FakeCheckpointPublisher(),
        *_make_clock(dt_per_spin=0.1), logger,
        target_speed=1000.0, align_pos_tolerance_m=2.0,
        align_pos_settle_time=0.01, align_pos_timeout=0.2,
        tf_staleness_timeout=0.05,
    )
    # First goal: the frozen stamp is this executor's very first-ever
    # observation, so it is (correctly) treated as fresh and the goal
    # completes normally -- staleness can only be judged relative to a
    # prior sighting.
    first_status = executor.execute(
        [0.1, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(face_travel=False, align_at_arrival=False),
    )
    assert first_status == STATUS_ABORTED

    # Second goal: same frozen stamp, but by now well beyond
    # tf_staleness_timeout since it was first observed (the first goal's own
    # loop already advanced sim time past it) -- the initial pose fetch must
    # be rejected as stale.
    status = executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(face_travel=False, align_at_arrival=False),
    )
    assert status == STATUS_ABORTED
    assert any("stale" in w for w in logger.warnings)


def test_run_trajectory_ignores_stale_tf_position_for_convergence():
    """Once TF stops advancing mid-wait, a frozen position sample must not
    count toward arrival convergence even though its value already matches
    p_target -- otherwise a dead TF publisher would look identical to
    'arrived'."""
    setpoint_pub = FakeSetpointPublisher()
    logger = FakeLogger()
    # Stamp advances through execute()'s init fetch (1.0) and the first two
    # post-duration polls (2.0, 3.0), then freezes at 3.0 -- as if the TF
    # publisher died right as the position-convergence wait began.
    tf = ScriptedPosTf(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        [0.0, 0.0, 0.0, 1.0],
        stamp=[1.0, 2.0, 3.0],
    )
    executor = _make_executor(
        tf, setpoint_pub, FakeCheckpointPublisher(), *_make_clock(dt_per_spin=0.2),
        logger, target_speed=1000.0, align_pos_tolerance_m=0.05,
        align_pos_settle_time=0.3, align_pos_timeout=0.5,
        tf_staleness_timeout=0.1,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(face_travel=False, align_at_arrival=False),
    )
    assert status == STATUS_ABORTED
    assert any("did not converge" in w for w in logger.warnings)


def test_execute_replan_minco_mode_reaches_target():
    """trajectory_tracking_mode="replan_minco" (docs/
    2026-09-20_ego_v2_style_replan_migration_plan.md). Does NOT pass
    velocity_fn -- ReplanMincoTracker never reads it. Uses an
    ideal-tracking TF fake: this tracker replans from its own reference
    state (EGO-Planner v2), so a TF fake advancing independently of the
    commanded setpoint would converge while the reference is still mid-route."""
    pytest.importorskip("sobits_intball2_gnc_cpp")

    setpoint_pub = FakeSetpointPublisher()
    logger = FakeLogger()
    tf = SetpointFollowingTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], setpoint_pub)
    executor = _make_executor(
        tf, setpoint_pub, FakeCheckpointPublisher(), *_make_clock(dt_per_spin=0.05),
        logger, target_speed=1.0, max_accel=0.02,
        align_pos_tolerance_m=0.05, align_pos_settle_time=1.5, align_pos_timeout=8.0,
        velocity_fn=None,
    )
    status = executor.execute(
        [2.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(
            face_travel=False,
            align_at_arrival=False,
            trajectory_tracking_mode="replan_minco",
        ),
    )
    assert status == STATUS_SUCCESS
    assert not any("falling back to 'static_minco'" in w for w in logger.warnings)
    assert not any("did not converge" in w for w in logger.warnings)
    final_p, _v, _a, _q = setpoint_pub.calls[-1]
    assert np.allclose(final_p, [2.0, 0.0, 0.0], atol=1e-3)


def test_execute_replan_minco_mode_terminates_with_steady_state_offset():
    """Live-sim regression (docs/2026-09-23_replanning_minco_v3_fix_live_sim_
    verification.md): a constant in-tolerance TF offset used to keep the
    ETA-based total_duration ahead of elapsed forever, so the goal never ended."""
    pytest.importorskip("sobits_intball2_gnc_cpp")

    setpoint_pub = FakeSetpointPublisher()
    logger = FakeLogger()
    tf = SetpointFollowingTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], setpoint_pub,
                             offset=(0.0, 0.02, 0.0))
    clock_seconds_fn, spin_fn = _make_clock(dt_per_spin=0.05)
    local_speed_path_pub = FakeSpeedPathPublisher()
    executor = _make_executor(
        tf, setpoint_pub, FakeCheckpointPublisher(), clock_seconds_fn, spin_fn,
        logger, target_speed=1.0, max_accel=0.02,
        align_pos_tolerance_m=0.05, align_pos_settle_time=1.5, align_pos_timeout=8.0,
        velocity_fn=None,
        local_speed_path_publisher=local_speed_path_pub,
    )
    status = executor.execute(
        [2.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: clock_seconds_fn() > 300.0,
        request=_legacy_request(
            face_travel=False,
            align_at_arrival=False,
            trajectory_tracking_mode="replan_minco",
        ),
    )
    assert status == STATUS_SUCCESS
    assert not any("did not converge" in w for w in logger.warnings)
    final_p, _v, _a, _q = setpoint_pub.calls[-1]
    assert np.allclose(final_p, [2.0, 0.0, 0.0], atol=1e-3)
    assert len(local_speed_path_pub.calls) >= 1
    last_local_end, _speed = local_speed_path_pub.calls[-1][-1]
    assert np.allclose(last_local_end, [2.0, 0.0, 0.0], atol=1e-3)


def test_execute_replan_minco_mode_falls_back_to_static_without_max_accel():
    setpoint_pub = FakeSetpointPublisher()
    logger = FakeLogger()
    tf = FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
    executor = _make_executor(
        tf, setpoint_pub, FakeCheckpointPublisher(), *_make_clock(dt_per_spin=0.05),
        logger, target_speed=1.0, max_accel=None,
        align_pos_tolerance_m=0.05, align_pos_settle_time=0.1, align_pos_timeout=1.0,
    )
    executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(
            face_travel=False,
            align_at_arrival=False,
            trajectory_tracking_mode="replan_minco",
        ),
    )
    assert any(
        "replan_minco' requires max_accel" in w for w in logger.warnings
    )


def test_execute_replan_minco_mode_passes_via_waypoints_to_the_tracker(monkeypatch):
    """Wiring check: execute()'s via_waypoints must reach the
    ReplanMincoTracker constructor, not just the static-mode
    Trajectory (covered by
    test_execute_via_waypoints_routes_the_planned_curve_through_the_relay_points)."""
    pytest.importorskip("sobits_intball2_gnc_cpp")
    import sobits_intball2_gnc.guidance.planners.minco.replan_minco_tracker as ge_module

    captured = {}
    real_tracker_cls = ge_module.ReplanMincoTracker

    class SpyTracker(real_tracker_cls):
        def __init__(self, *args, **kwargs):
            captured["route_waypoints"] = kwargs.get("route_waypoints")
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(ge_module, "ReplanMincoTracker", SpyTracker)

    tf = FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
    via_waypoints = [[0.5, 0.5, 0.0]]
    executor = _make_executor(
        tf, FakeSetpointPublisher(), FakeCheckpointPublisher(),
        *_make_clock(dt_per_spin=0.05), FakeLogger(),
        target_speed=1.0, max_accel=0.02,
    )
    executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: True,
        request=_legacy_request(
            face_travel=False,
            align_at_arrival=False,
            trajectory_tracking_mode="replan_minco",
            via_waypoints=via_waypoints,
        ),
    )
    assert np.allclose(captured["route_waypoints"], via_waypoints)


def test_execute_replan_minco_mode_passes_local_replan_params_to_the_tracker(monkeypatch):
    pytest.importorskip("sobits_intball2_gnc_cpp")
    import sobits_intball2_gnc.guidance.planners.minco.replan_minco_tracker as ge_module

    captured = {}
    real_tracker_cls = ge_module.ReplanMincoTracker

    class SpyTracker(real_tracker_cls):
        def __init__(self, *args, **kwargs):
            captured["local_replan_period"] = kwargs.get("local_replan_period")
            captured["planning_horizon_m"] = kwargs.get("planning_horizon_m")
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(ge_module, "ReplanMincoTracker", SpyTracker)

    tf = FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
    executor = _make_executor(
        tf, FakeSetpointPublisher(), FakeCheckpointPublisher(),
        *_make_clock(dt_per_spin=0.05), FakeLogger(),
        target_speed=1.0, max_accel=0.02,
    )
    executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: True,
        request=_legacy_request(
            face_travel=False,
            align_at_arrival=False,
            trajectory_tracking_mode="replan_minco",
            minco_local_replan_period=0.5,
            minco_planning_horizon_m=1.5,
        ),
    )
    assert captured == {"local_replan_period": 0.5, "planning_horizon_m": 1.5}


def test_execute_replan_minco_mode_passes_face_travel_speed_cap_and_async_to_the_tracker(
        monkeypatch):
    pytest.importorskip("sobits_intball2_gnc_cpp")
    import sobits_intball2_gnc.guidance.planners.minco.replan_minco_tracker as ge_module

    captured = []
    real_tracker_cls = ge_module.ReplanMincoTracker

    class SpyTracker(real_tracker_cls):
        def __init__(self, *args, **kwargs):
            captured.append({key: kwargs.get(key) for key in
                             ("face_travel", "async_replan", "local_max_vel")})
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(ge_module, "ReplanMincoTracker", SpyTracker)

    executor = _make_executor(
        FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]), FakeSetpointPublisher(),
        FakeCheckpointPublisher(), *_make_clock(dt_per_spin=0.05), FakeLogger(),
        target_speed=1.0, max_accel=0.02,
    )
    for face_travel in (True, False):
        executor.execute(
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            feedback_cb=lambda *a: None,
            is_cancel_requested=lambda: True,
            request=_legacy_request(
                face_travel=face_travel,
                align_at_arrival=False,
                trajectory_tracking_mode="replan_minco",
                minco_local_max_vel=0.15,
                minco_async_replan=True,
            ),
        )
    # face_travel comes directly from the unified attitude mode (minco_replan_face_travel removed).
    assert captured == [
        {"face_travel": True, "async_replan": True, "local_max_vel": 0.15},
        {"face_travel": False, "async_replan": True, "local_max_vel": 0.15},
    ]


@pytest.mark.slow
def test_execute_replan_minco_with_production_settings_faces_travel_under_speed_cap(
        monkeypatch):
    """config/gnc_params.yaml's replan_minco settings, through a corner longer
    than the 4 m horizon so it replans."""
    pytest.importorskip("sobits_intball2_gnc_cpp")
    import threading

    import sobits_intball2_gnc.guidance.planners.minco.replan_minco_tracker as tracker_module

    class ZeroSimTimeSolveThread(threading.Thread):
        # A real solve's wall time maps to an arbitrary amount of this fake clock.
        def start(self):
            super().start()
            self.join()

    monkeypatch.setattr(tracker_module.threading, "Thread", ZeroSimTimeSolveThread)

    setpoint_pub = FakeSetpointPublisher()
    speed_path_pub = FakeSpeedPathPublisher()
    logger = FakeLogger()
    tf = SetpointFollowingTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], setpoint_pub)
    clock_seconds_fn, spin_fn = _make_clock(dt_per_spin=0.02)
    executor = _make_executor(
        tf, setpoint_pub, FakeCheckpointPublisher(), clock_seconds_fn, spin_fn, logger,
        target_speed=0.5, max_accel=min(0.181, 0.0996, 0.122) / 3.216,
        align_pos_tolerance_m=0.05, align_pos_settle_time=0.5, align_pos_timeout=10.0,
        velocity_fn=None, speed_path_publisher=speed_path_pub,
    )
    target, via = [3.0, 3.0, 0.0], [[3.0, 0.0, 0.0]]
    status = executor.execute(
        target,
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: clock_seconds_fn() > 300.0,
        request=_legacy_request(
            face_travel=True,
            align_at_arrival=False,
            via_waypoints=via,
            trajectory_tracking_mode="replan_minco",
            minco_via_half_width=0.0,
            minco_attitude_resample_spacing_m=0.3,
            minco_wrench_safety_margin=0.7,
            minco_local_replan_period=1.0,
            minco_planning_horizon_m=4.0,
            minco_local_max_vel=0.15,
            minco_async_replan=True,
        ),
    )
    assert status == STATUS_SUCCESS
    assert logger.warnings == []
    assert len(speed_path_pub.calls) > 1
    assert np.allclose(setpoint_pub.calls[-1][0], target, atol=1e-3)
    speeds = [np.linalg.norm(v) for _p, v, _a, _q in setpoint_pub.calls]
    assert max(speeds) < 0.15 * 1.03
    facing_errors_deg = [
        np.degrees(geodesic_angle(q, compute_q_des(v, q, 0.0)))
        for _p, v, _a, q in setpoint_pub.calls if np.linalg.norm(v) > 0.05
    ]
    # ~15 deg at departure: pre_align faces the first leg, but the 4 m local already
    # cuts the corner (docs/archive/achieved/2026-09-23_replanning_minco_v3_remaining_tasks.md 4).
    assert facing_errors_deg and max(facing_errors_deg) < 20.0


def test_execute_replan_minco_mode_falls_back_to_static_on_non_positive_horizon():
    pytest.importorskip("sobits_intball2_gnc_cpp")
    logger = FakeLogger()
    tf = FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
    executor = _make_executor(
        tf, FakeSetpointPublisher(), FakeCheckpointPublisher(),
        *_make_clock(dt_per_spin=0.05), logger,
        target_speed=1.0, max_accel=0.02,
    )
    executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: True,
        request=_legacy_request(
            face_travel=False,
            align_at_arrival=False,
            trajectory_tracking_mode="replan_minco",
            minco_planning_horizon_m=0.0,
        ),
    )
    assert any("falling back to 'static_minco'" in w for w in logger.warnings)


def test_execute_replan_minco_mode_republishes_speed_path_preview_on_replan():
    """The speed-path preview must be re-published beyond the initial
    goal-start call once the tracker actually re-plans, so RViz doesn't show
    a stale first-plan path ([G] "再計画軌道のRVizプレビュー更新" task). The
    goal lies beyond the default 2m planning horizon, otherwise the first
    local plan already touches the goal and never re-plans."""
    pytest.importorskip("sobits_intball2_gnc_cpp")

    setpoint_pub = FakeSetpointPublisher()
    speed_path_pub = FakeSpeedPathPublisher()
    tf = SetpointFollowingTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], setpoint_pub)
    logger = FakeLogger()
    executor = _make_executor(
        tf, setpoint_pub, FakeCheckpointPublisher(), *_make_clock(dt_per_spin=0.05),
        logger, target_speed=1.0, max_accel=0.02,
        align_pos_tolerance_m=0.05, align_pos_settle_time=1.5, align_pos_timeout=8.0,
        speed_path_publisher=speed_path_pub,
    )
    status = executor.execute(
        [5.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(
            face_travel=False,
            align_at_arrival=False,
            trajectory_tracking_mode="replan_minco",
        ),
    )
    assert status == STATUS_SUCCESS
    assert not any("did not converge" in w for w in logger.warnings)
    # 1 initial goal-start preview + at least one more from an actual re-plan.
    assert len(speed_path_pub.calls) > 1


def test_execute_static_mode_publishes_speed_path_preview_only_once():
    """Contrast with the re-planning case: static mode never re-plans,
    so the preview must stay published exactly once per goal, unchanged
    from prior behavior."""
    setpoint_pub = FakeSetpointPublisher()
    logger = FakeLogger()
    speed_path_pub = FakeSpeedPathPublisher()
    tf = FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
    executor = _make_executor(
        tf, setpoint_pub, FakeCheckpointPublisher(), *_make_clock(dt_per_spin=0.1),
        logger, target_speed=1.0, align_pos_timeout=0.1,
        speed_path_publisher=speed_path_pub,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(face_travel=False, align_at_arrival=False),
    )
    assert status == STATUS_ABORTED
    assert len(speed_path_pub.calls) == 1


def _execute_planning(executor, trajectory_tracking_mode="static_minco"):
    return executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(
            face_travel=False,
            align_at_arrival=False,
            trajectory_tracking_mode=trajectory_tracking_mode,
        ),
    )


@pytest.mark.parametrize(
    "unknown_mode",
    ["bogus", "static", "static_toppra", "replanning", "replanning_minco",
     "replanning_minco_v2", "replanning_minco_v3"])
def test_execute_unknown_trajectory_tracking_mode_fails_planning(unknown_mode):
    setpoint_pub = FakeSetpointPublisher()
    logger = FakeLogger()
    executor = _make_executor(
        FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]), setpoint_pub,
        FakeCheckpointPublisher(), *_make_clock(), logger, target_speed=1.0,
    )
    assert _execute_planning(executor, unknown_mode) == STATUS_PLANNING_FAILED
    assert any("unknown trajectory_tracking_mode" in e for e in logger.errors)
    assert setpoint_pub.calls == []


def test_execute_static_minco_with_production_settings_pins_via_and_faces_travel():
    pytest.importorskip("sobits_intball2_gnc_cpp")
    setpoint_pub = FakeSetpointPublisher()
    logger = FakeLogger()
    tf = SetpointFollowingTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], setpoint_pub)
    clock_seconds_fn, spin_fn = _make_clock(dt_per_spin=0.02)
    executor = _make_executor(
        tf, setpoint_pub, FakeCheckpointPublisher(), clock_seconds_fn, spin_fn, logger,
        target_speed=0.5, align_pos_tolerance_m=0.05, align_pos_settle_time=0.5,
        align_pos_timeout=10.0,
    )
    target, via = [1.5, 1.5, 0.0], [1.5, 0.0, 0.0]
    status = executor.execute(
        target,
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: clock_seconds_fn() > 300.0,
        request=_legacy_request(
            face_travel=True,
            align_at_arrival=False,
            via_waypoints=[via],
            trajectory_tracking_mode="static_minco",
            minco_via_half_width=0.0,
            minco_attitude_resample_spacing_m=0.3,
            minco_wrench_safety_margin=0.7,
        ),
    )
    assert status == STATUS_SUCCESS
    assert logger.warnings == []
    positions = np.array([p for p, _v, _a, _q in setpoint_pub.calls])
    assert np.min(np.linalg.norm(positions - via, axis=1)) < 0.01
    assert np.allclose(positions[-1], target, atol=1e-3)
    # Slower than this, the body is still turning in place at the pinned corner.
    facing_errors_deg = [
        np.degrees(geodesic_angle(q, compute_q_des(v, q, 0.0)))
        for _p, v, _a, q in setpoint_pub.calls if np.linalg.norm(v) > 0.1
    ]
    assert facing_errors_deg and max(facing_errors_deg) < 5.0


def test_execute_static_minco_mode_fails_planning_when_infeasible(monkeypatch):
    from sobits_intball2_gnc.guidance.planners.minco import minco_trajectory

    def infeasible(*_a, **_k):
        raise minco_trajectory.MincoInfeasibleError("test")

    monkeypatch.setattr(minco_trajectory, "MincoTrajectory", infeasible)
    logger = FakeLogger()
    executor = _make_executor(
        FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]), FakeSetpointPublisher(),
        FakeCheckpointPublisher(), *_make_clock(), logger, target_speed=1.0,
    )
    assert _execute_planning(executor, "static_minco") == STATUS_PLANNING_FAILED
    assert any("static MINCO" in e for e in logger.errors)


def test_execute_static_min_snap_passes_the_via_waypoint_with_a_fixed_attitude():
    setpoint_pub = FakeSetpointPublisher()
    logger = FakeLogger()
    q0 = [0.0, 0.0, 0.3826834, 0.9238795]
    tf = SetpointFollowingTf([0.0, 0.0, 0.0], q0, setpoint_pub)
    clock_seconds_fn, spin_fn = _make_clock(dt_per_spin=0.05)
    executor = _make_executor(
        tf, setpoint_pub, FakeCheckpointPublisher(), clock_seconds_fn, spin_fn, logger,
        target_speed=0.5, max_accel=0.031, align_pos_tolerance_m=0.05,
        align_pos_settle_time=0.5, align_pos_timeout=10.0,
    )
    target, via = [1.0, 1.0, 0.0], [1.0, 0.0, 0.0]
    status = executor.execute(
        target,
        q0,
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: clock_seconds_fn() > 600.0,
        request=_legacy_request(
            face_travel=True,
            pre_align=False,
            align_at_arrival=False,
            via_waypoints=[via],
            trajectory_tracking_mode="static_min_snap",
        ),
    )
    assert status == STATUS_SUCCESS
    assert logger.warnings == []
    positions = np.array([p for p, _v, _a, _q in setpoint_pub.calls])
    assert np.min(np.linalg.norm(positions - via, axis=1)) < 0.01
    assert np.allclose(positions[-1], target, atol=1e-3)
    assert all(np.allclose(q, q0) for _p, _v, _a, q in setpoint_pub.calls)
    speeds = [np.linalg.norm(v) for _p, v, _a, _q in setpoint_pub.calls]
    accels = [np.linalg.norm(a) for _p, _v, a, _q in setpoint_pub.calls]
    assert max(speeds) <= 0.5 * (1.0 + 1e-3)
    assert max(accels) <= 0.031 * (1.0 + 1e-3)


def test_execute_static_min_snap_fails_planning_without_max_accel():
    logger = FakeLogger()
    executor = _make_executor(
        FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]), FakeSetpointPublisher(),
        FakeCheckpointPublisher(), *_make_clock(), logger, target_speed=1.0,
    )
    assert _execute_planning(executor, "static_min_snap") == STATUS_PLANNING_FAILED
    assert any("static_min_snap needs max_accel" in e for e in logger.errors)


def test_execute_static_min_snap_fails_planning_on_coincident_waypoints():
    logger = FakeLogger()
    executor = _make_executor(
        FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]), FakeSetpointPublisher(),
        FakeCheckpointPublisher(), *_make_clock(), logger, target_speed=1.0,
        max_accel=0.031,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(
            face_travel=False,
            align_at_arrival=False,
            via_waypoints=[[0.0, 0.0, 0.0]],
            trajectory_tracking_mode="static_min_snap",
        ),
    )
    assert status == STATUS_PLANNING_FAILED
    assert any("minimum snap trajectory infeasible" in e for e in logger.errors)


def test_execute_static_min_snap_forwards_order_and_time_optimization(monkeypatch):
    from sobits_intball2_gnc.guidance.planners.min_snap import min_snap_trajectory

    seen = {}

    def fake(*_a, **kwargs):
        seen.update(kwargs)
        raise min_snap_trajectory.MinSnapInfeasibleError("stop here")

    monkeypatch.setattr(min_snap_trajectory, "MinSnapTrajectory", fake)
    executor = _make_executor(
        FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]), FakeSetpointPublisher(),
        FakeCheckpointPublisher(), *_make_clock(), FakeLogger(), target_speed=0.4,
        max_accel=0.02,
    )
    executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(
            face_travel=False,
            align_at_arrival=False,
            trajectory_tracking_mode="static_min_snap",
            min_snap_order=3,
            min_snap_optimize_segment_times=False,
        ),
    )
    # the fan envelope, mass and inertia ride along (they replace max_accel in the planner)
    assert {"wrench_envelope", "mass", "inertia"} <= set(seen)
    assert {k: seen[k] for k in ("max_vel", "max_accel", "order", "optimize_segment_times")} == {
        "max_vel": 0.4, "max_accel": 0.02, "order": 3, "optimize_segment_times": False}


def test_execute_static_min_snap_applies_dynamic_target_speed_override(monkeypatch):
    from types import SimpleNamespace
    from sobits_intball2_gnc.guidance.guidance_params import (
        GUIDANCE_PARAM_DEFAULTS,
        goal_motion_profile,
    )
    from sobits_intball2_gnc.guidance.planners.min_snap import min_snap_trajectory

    seen = {}

    def fake(*_a, **kwargs):
        seen.update(kwargs)
        raise min_snap_trajectory.MinSnapInfeasibleError("stop here")

    monkeypatch.setattr(min_snap_trajectory, "MinSnapTrajectory", fake)
    executor = _make_executor(
        FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]), FakeSetpointPublisher(),
        FakeCheckpointPublisher(), *_make_clock(), FakeLogger(), target_speed=0.5,
        max_accel=0.02,
    )
    executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(
            face_travel=False,
            align_at_arrival=False,
            trajectory_tracking_mode="static_min_snap",
            target_speed=0.15,
        ),
    )
    assert seen["max_vel"] == pytest.approx(0.15)

    # goal_motion_profile latches guidance.target_speed into execute kwargs.
    params = dict(GUIDANCE_PARAM_DEFAULTS)
    params["guidance.motion_profile"] = "custom"
    params["guidance.trajectory_tracking_mode"] = "static_min_snap"
    params["guidance.target_speed"] = 0.22
    fake_node = SimpleNamespace(
        get_parameter=lambda name: SimpleNamespace(value=params[name])
    )
    _profile, _mode, kwargs = goal_motion_profile(fake_node)
    assert kwargs["target_speed"] == pytest.approx(0.22)


def test_on_set_parameters_rejects_non_positive_target_speed():
    from types import SimpleNamespace
    from sobits_intball2_gnc.guidance.guidance import GuidanceNode

    node = SimpleNamespace(_motion_profile_overrides=frozenset())
    for bad in (0.0, -0.1, float("nan"), float("inf")):
        res = GuidanceNode._on_set_parameters(
            node, [SimpleNamespace(name="guidance.target_speed", value=bad)]
        )
        assert res.successful is False
        assert "guidance.target_speed" in res.reason

    ok = GuidanceNode._on_set_parameters(
        node, [SimpleNamespace(name="guidance.target_speed", value=0.15)]
    )
    assert ok.successful is True


def test_execute_replan_minco_mode_without_max_accel_falls_back_to_static_minco():
    logger = FakeLogger()
    executor = _make_executor(
        FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]), FakeSetpointPublisher(),
        FakeCheckpointPublisher(), *_make_clock(), logger, target_speed=1.0,
        max_accel=None, wrench_envelope=None,
    )
    # static_minco needs no max_accel, so the fallback itself succeeds.
    assert _execute_planning(executor, "replan_minco") == "aborted"
    assert any("falling back to 'static_minco'" in w for w in logger.warnings)


def test_align_to_ignores_stale_tf_attitude_for_convergence():
    """Same staleness protection as the position-convergence test above,
    but for _align_to's attitude-convergence wait."""
    q_target = [0.0, 0.0, 0.0, 1.0]
    q_far = [0.0, 0.0, 1.0, 0.0]
    # Calls 0-3 (execute()'s initial fetch, _run_trajectory's two
    # position-convergence polls, and align_at_arrival's own pre-check) all
    # see q_far with a distinct, fresh stamp each time -- all four correctly
    # read as live TF, and the pre-check correctly finds the vehicle still
    # misaligned, triggering _align_to. From call 4 on (inside _align_to's
    # own poll loop), the pose reports q_target (would-be convergence), but
    # the stamp freezes at 5.0 -- as if the TF publisher died right as the
    # alignment wait began.
    tf = ScriptedTf(
        [0.0, 0.0, 0.0], [q_far] * 4 + [q_target] * 20,
        stamp=[1.0, 2.0, 3.0, 4.0, 5.0],
    )
    logger = FakeLogger()

    executor = _make_executor(
        tf, FakeSetpointPublisher(), FakeCheckpointPublisher(),
        *_make_clock(dt_per_spin=0.2), logger,
        target_speed=1000.0, align_tolerance_deg=3.0, align_timeout=0.6,
        align_settle_time=0.3, tf_staleness_timeout=0.1,
        # Position convergence isn't under test here -- make it trivial and
        # fast so it doesn't interfere with the attitude-side assertion.
        align_pos_tolerance_m=2.0, align_pos_settle_time=0.01,
        align_pos_timeout=0.1,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        q_target,
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(face_travel=False, align_at_arrival=True),
    )
    assert status == STATUS_SUCCESS
    assert any("alignment did not converge" in w for w in logger.warnings)


def test_execute_via_waypoints_routes_the_planned_curve_through_the_relay_points():
    """Static-mode routing check (docs/
    2026-08-25_guidance_waypoint_insertion_curve_verification.md, generalized
    from a single point to a list 2026-08-31): with a non-collinear via
    waypoint, the planned curve must actually pass near it -- unlike
    the old 2-waypoint straight line p0->p_target, which would never come
    near an off-line via waypoint."""
    setpoint_pub = FakeSetpointPublisher()
    tf = FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])  # stationary; only used
    # for the (irrelevant here) post-duration convergence poll, not for the
    # static trajectory's own shape.
    via_waypoints = [[1.0, 1.0, 0.0]]
    p_target = [2.0, 0.0, 0.0]

    executor = _make_executor(
        tf, setpoint_pub, FakeCheckpointPublisher(), *_make_clock(dt_per_spin=0.1),
        FakeLogger(), target_speed=1.0, align_pos_timeout=0.1,
    )
    status = executor.execute(
        p_target,
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(
            face_travel=False,
            align_at_arrival=False,
            pre_align=False,
            via_waypoints=via_waypoints,
        ),
    )
    assert status == STATUS_ABORTED
    positions = np.array([p for p, _v, _a, _q in setpoint_pub.calls])
    min_dist_to_via = np.min(
        np.linalg.norm(positions - np.array(via_waypoints[0]), axis=1)
    )
    assert min_dist_to_via < 0.05
    assert np.allclose(positions[-1], p_target, atol=1e-6)


def test_execute_pre_aligns_toward_via_waypoint_not_final_target():
    """pre_align must face the first leg (p0 -> first via waypoint), not the
    chord to the final target, when via waypoints are given."""
    checkpoint_pub = FakeCheckpointPublisher()
    q0 = [0.0, 0.0, 0.0, 1.0]  # facing +X
    tf = FakeTf([0.0, 0.0, 0.0], q0)
    via_waypoints = [[0.0, 1.0, 0.0]]  # +Y -- a very different direction from
    p_target = [1.0, 1.0, 0.0]         # the chord straight to p_target

    executor = _make_executor(
        tf, FakeSetpointPublisher(), checkpoint_pub, *_make_clock(dt_per_spin=0.1),
        FakeLogger(), target_speed=1.0, align_tolerance_deg=3.0, align_timeout=0.2,
        align_pos_tolerance_m=2.0, align_pos_settle_time=0.01,
        align_pos_timeout=0.1,
    )
    status = executor.execute(
        p_target,
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(
            face_travel=True,
            align_at_arrival=False,
            via_waypoints=via_waypoints,
        ),
    )
    assert status == STATUS_SUCCESS
    assert len(checkpoint_pub.published) == 1
    _pos, quat = checkpoint_pub.published[0]
    expected = compute_q_des(
        np.array(via_waypoints[0]) - np.array([0.0, 0.0, 0.0]),
        q0, 0.02, (1.0, 0.0, 0.0),
    )
    assert np.allclose(quat, expected, atol=1e-6)




def _brake_executor(tf, setpoint_pub, checkpoint_pub, logger, allocator=True,
                    vel=(0.2, 0.0, 0.0), gyro=(0.0, 0.0, 0.0)):
    from sobits_intball2_gnc.control.allocators.thrust_allocator import ThrustAllocator
    return _make_executor(
        tf, setpoint_pub, checkpoint_pub, *_make_clock(dt_per_spin=0.05), logger,
        mass=3.216, inertia=0.0136,
        velocity_fn=lambda: FakeVelocityEstimate(list(vel)),
        angular_velocity_fn=lambda: list(gyro),
        allocator=ThrustAllocator(minimax_objective=True) if allocator else None,
        stopping_profile_kwargs={"eta": 0.7, "max_axis_force": 0.1},
    )


def test_brake_without_allocator_leaves_stop_to_control():
    setpoint_pub, checkpoint_pub = FakeSetpointPublisher(), FakeCheckpointPublisher()
    executor = _brake_executor(FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                               setpoint_pub, checkpoint_pub, FakeLogger(),
                               allocator=False)
    assert executor.brake() == STATUS_ABORTED
    assert setpoint_pub.calls == [] and checkpoint_pub.published == []


def test_brake_decelerates_along_motion_then_holds_stop_point():
    setpoint_pub, checkpoint_pub = FakeSetpointPublisher(), FakeCheckpointPublisher()
    tf = SetpointFollowingTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], setpoint_pub)
    executor = _brake_executor(tf, setpoint_pub, checkpoint_pub, FakeLogger())
    assert executor.brake() == STATUS_SUCCESS

    speeds = [np.linalg.norm(v) for _, v, _, _ in setpoint_pub.calls]
    assert speeds[0] == pytest.approx(0.2, abs=1e-3)
    assert speeds[-1] == pytest.approx(0.0, abs=1e-9)
    assert all(b <= a + 1e-12 for a, b in zip(speeds, speeds[1:]))
    assert all(p[1] == 0.0 and p[2] == 0.0 for p, *_ in setpoint_pub.calls)

    # max_axis_force=0.1 N caps the x-axis decel at 0.1/3.216 m/s^2.
    expected_stop = 0.2 ** 2 / (2 * 0.1 / 3.216)
    (hold_pos, hold_quat), = checkpoint_pub.published
    assert hold_pos[0] == pytest.approx(expected_stop, rel=1e-3)
    assert hold_pos[0] == pytest.approx(setpoint_pub.calls[-1][0][0])
    assert geodesic_angle(hold_quat, [0.0, 0.0, 0.0, 1.0]) < 1e-9


def test_brake_at_rest_holds_current_pose():
    setpoint_pub, checkpoint_pub = FakeSetpointPublisher(), FakeCheckpointPublisher()
    tf = SetpointFollowingTf([1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 1.0], setpoint_pub)
    executor = _brake_executor(tf, setpoint_pub, checkpoint_pub, FakeLogger(),
                               vel=(0.0, 0.0, 0.0))
    assert executor.brake() == STATUS_SUCCESS
    (hold_pos, _), = checkpoint_pub.published
    np.testing.assert_allclose(hold_pos, [1.0, 2.0, 3.0])


class _MovedGoalTracker:
    """Ends at ``goal_position`` instead of the requested target, like
    ReplanMincoTracker after moving a goal out of an obstacle."""

    total_duration = 0.1
    last_body_angular = (np.zeros(3), np.zeros(3))

    def __init__(self, goal_position):
        self.goal_position = np.asarray(goal_position, dtype=float)

    def sample(self, _t):
        return self.goal_position, np.zeros(3), np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])


def test_run_trajectory_converges_on_the_trackers_moved_goal():
    moved_goal = [0.55, 0.0, 0.0]
    logger = FakeLogger()
    executor = _make_executor(
        FakeTf(moved_goal, [0.0, 0.0, 0.0, 1.0]), FakeSetpointPublisher(),
        FakeCheckpointPublisher(), *_make_clock(dt_per_spin=0.05), logger,
        target_speed=1.0, align_pos_tolerance_m=0.05, align_pos_settle_time=0.2,
        align_pos_timeout=5.0,
    )
    status = executor._run_trajectory(
        _MovedGoalTracker(moved_goal), [1.0, 0.0, 0.0],
        feedback_cb=lambda *a: None, is_cancel_requested=lambda: False)
    assert status == STATUS_SUCCESS
    assert not any("did not converge" in w for w in logger.warnings)


def test_execute_aligns_at_arrival_on_the_trackers_moved_goal(monkeypatch):
    moved_goal = [0.55, 0.0, 0.0]
    executor = _make_executor(
        FakeTf(moved_goal, [0.0, 0.0, 0.0, 1.0]), FakeSetpointPublisher(),
        FakeCheckpointPublisher(), *_make_clock(dt_per_spin=0.05), FakeLogger(),
        target_speed=1.0, align_tolerance_deg=3.0, align_timeout=0.2,
        align_pos_tolerance_m=0.05, align_pos_settle_time=0.2, align_pos_timeout=5.0,
    )
    monkeypatch.setattr(executor._tracker_builder, "build",
                        lambda *a, **k: (_MovedGoalTracker(moved_goal), None))
    aligned_at = []
    monkeypatch.setattr(executor._aligner, "align_to",
                        lambda p, q, cancel: aligned_at.append(np.asarray(p)) or STATUS_SUCCESS)
    q_target = [0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)]
    status = executor.execute(
        [1.0, 0.0, 0.0],
        q_target,
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(face_travel=False, align_at_arrival=True),
    )
    assert status == STATUS_SUCCESS
    assert len(aligned_at) == 1 and np.allclose(aligned_at[0], moved_goal)


class _UntimedTracker(_MovedGoalTracker):
    """replan_rrt_star-like: total_duration is inf until the goal is reached."""

    def __init__(self, goal_position):
        super().__init__(goal_position)
        self.total_duration = np.inf
        self.failed = None
        self._calls = 0

    def sample(self, t):
        self._calls += 1
        if self._calls == 3:
            self.total_duration = t
        return super().sample(t)


def test_run_trajectory_feedback_is_finite_while_total_duration_is_inf():
    goal = [0.55, 0.0, 0.0]
    executor = _make_executor(
        FakeTf(goal, [0.0, 0.0, 0.0, 1.0]), FakeSetpointPublisher(),
        FakeCheckpointPublisher(), *_make_clock(dt_per_spin=0.05), FakeLogger(),
        target_speed=1.0, align_pos_tolerance_m=0.05, align_pos_settle_time=0.2,
        align_pos_timeout=5.0,
    )
    times = []
    status = executor._run_trajectory(
        _UntimedTracker(goal), goal, feedback_cb=lambda t, *_a: times.append(t),
        is_cancel_requested=lambda: False)
    assert status == STATUS_SUCCESS
    assert times and all(np.isfinite(t) for t in times)


def test_run_trajectory_returns_planning_failed_when_the_tracker_fails():
    goal = [0.55, 0.0, 0.0]
    executor = _make_executor(
        FakeTf(goal, [0.0, 0.0, 0.0, 1.0]), FakeSetpointPublisher(),
        FakeCheckpointPublisher(), *_make_clock(dt_per_spin=0.05), FakeLogger(),
        target_speed=1.0, align_pos_tolerance_m=0.05, align_pos_settle_time=0.2,
        align_pos_timeout=5.0,
    )
    tracker = _UntimedTracker(goal)
    tracker.failed = "RRT* found no path"
    status = executor._run_trajectory(tracker, goal, feedback_cb=lambda *a: None,
                                      is_cancel_requested=lambda: False)
    assert status == STATUS_PLANNING_FAILED


class _Recorder:
    def __init__(self):
        self.published = []

    def publish(self, value):
        self.published.append(value)


def test_run_trajectory_publishes_the_local_plan_path_and_tracking_point():
    goal = [0.55, 0.0, 0.0]
    path_pub, point_pub = _Recorder(), _Recorder()
    executor = _make_executor(
        FakeTf(goal, [0.0, 0.0, 0.0, 1.0]), FakeSetpointPublisher(),
        FakeCheckpointPublisher(), *_make_clock(dt_per_spin=0.05), FakeLogger(),
        target_speed=1.0, align_pos_tolerance_m=0.05, align_pos_settle_time=0.2,
        align_pos_timeout=5.0, local_plan_path_publisher=path_pub,
        tracking_point_publisher=point_pub,
    )
    tracker = _UntimedTracker(goal)
    tracker.path = np.array([[0.0, 0.0, 0.0], goal])
    executor._publish_local_plan_path(tracker)
    status = executor._run_trajectory(tracker, goal, feedback_cb=lambda *a: None,
                                      is_cancel_requested=lambda: False)
    assert status == STATUS_SUCCESS
    assert len(path_pub.published[0]) == 2
    np.testing.assert_allclose(point_pub.published[0], goal)


class _InfoLogger(FakeLogger):
    def __init__(self):
        super().__init__()
        self.infos = []

    def info(self, msg):
        self.infos.append(msg)


class _FallbackTracker(_UntimedTracker):
    """Trips two fallbacks on different ticks, like repeated failed local replans."""

    replanning_stopped = False

    def __init__(self, goal_position):
        super().__init__(goal_position)
        self.fallback_events = []
        self.last_fallback_reason = None

    def sample(self, t):
        if self._calls in (0, 1):
            self.fallback_events.append("minco_infeasible_local")
            self.last_fallback_reason = "minco_infeasible_local"
        return super().sample(t)


def test_run_trajectory_logs_every_fallback_event_not_only_the_first():
    goal = [0.55, 0.0, 0.0]
    log = _InfoLogger()
    executor = _make_executor(
        FakeTf(goal, [0.0, 0.0, 0.0, 1.0]), FakeSetpointPublisher(),
        FakeCheckpointPublisher(), *_make_clock(dt_per_spin=0.05), log,
        target_speed=1.0, align_pos_tolerance_m=0.05, align_pos_settle_time=0.2,
        align_pos_timeout=5.0,
    )
    status = executor._run_trajectory(_FallbackTracker(goal), goal, feedback_cb=lambda *a: None,
                                      is_cancel_requested=lambda: False)
    assert status == STATUS_SUCCESS
    fallbacks = [m for m in log.infos if "replanning: fallback (reason=minco_infeasible_local)" in m]
    assert len(fallbacks) == 2


def test_execute_look_at_aborts_when_neither_frame_nor_position_is_set():
    logger = FakeLogger()
    executor = _make_executor(
        FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
        FakeSetpointPublisher(),
        FakeCheckpointPublisher(),
        *_make_clock(dt_per_spin=0.05),
        logger,
    )
    status = executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(attitude_mode="look_at", align_at_arrival=False),
    )
    assert status == STATUS_ABORTED
    assert any("look_at" in w for w in logger.warnings)


def test_execute_look_at_pre_aligns_to_target_and_passes_callback_to_tracker(monkeypatch):
    from sobits_intball2_gnc.control.utils.quat_math import quat_rotate
    from sobits_intball2_gnc.guidance.executor.guidance_executor import DEFAULT_CAMERA_FORWARD_AXIS
    from sobits_intball2_gnc.guidance.executor.tracker_builder import TrajectoryBuildError

    captured = {}

    def spy_builder(ctx, options):
        captured["attitude_mode"] = ctx.attitude_mode
        captured["face_travel"] = ctx.face_travel
        captured["forward_axis"] = tuple(ctx.forward_axis)
        captured["target_pos"] = ctx.look_at_target_fn()
        raise TrajectoryBuildError("stop after spy")

    checkpoint_pub = FakeCheckpointPublisher()
    tf = FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
    # Let pre_align converge immediately by updating tf when checkpoint is published.
    orig_pub = checkpoint_pub.publish

    def follow_publish(pos, quat):
        orig_pub(pos, quat)
        tf.pos = list(pos)
        tf.quat = list(quat)

    checkpoint_pub.publish = follow_publish

    executor = _make_executor(
        tf, FakeSetpointPublisher(), checkpoint_pub,
        *_make_clock(dt_per_spin=0.05), FakeLogger(),
    )
    executor._tracker_builder.register("spy_look_at", spy_builder)

    status = executor.execute(
        [2.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(
            attitude_mode="look_at",
            look_at_target_position=[0.0, 3.0, 0.0],
            look_at_camera="stereo",
            pre_align=True,
            align_at_arrival=False,
            trajectory_tracking_mode="spy_look_at",
        ),
    )
    assert status == STATUS_PLANNING_FAILED
    assert captured["attitude_mode"] == "look_at"
    assert captured["face_travel"] is False
    assert captured["forward_axis"] == DEFAULT_CAMERA_FORWARD_AXIS["stereo"]
    assert np.allclose(captured["target_pos"], [0.0, 3.0, 0.0])
    # Starting at identity with stereo axis = +Y and target at +Y -> already aligned (no checkpoint needed).
    assert np.allclose(quat_rotate(tf.quat, DEFAULT_CAMERA_FORWARD_AXIS["stereo"]), [0.0, 1.0, 0.0], atol=1e-6)


def test_execute_look_at_pre_align_rotates_toward_target_before_departure():
    from sobits_intball2_gnc.control.utils.quat_math import quat_rotate
    from sobits_intball2_gnc.guidance.executor.guidance_executor import DEFAULT_CAMERA_FORWARD_AXIS
    from sobits_intball2_gnc.guidance.executor.tracker_builder import TrajectoryBuildError

    checkpoint_pub = FakeCheckpointPublisher()
    tf = FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
    orig_pub = checkpoint_pub.publish

    def follow_publish(pos, quat):
        orig_pub(pos, quat)
        tf.pos = list(pos)
        tf.quat = list(quat)

    checkpoint_pub.publish = follow_publish

    captured = {}

    def spy_builder(ctx, options):
        captured["q0"] = np.asarray(ctx.q0, dtype=float)
        raise TrajectoryBuildError("stop after spy")

    executor = _make_executor(
        tf, FakeSetpointPublisher(), checkpoint_pub,
        *_make_clock(dt_per_spin=0.05), FakeLogger(),
    )
    executor._tracker_builder.register("spy_look_at_rot", spy_builder)

    status = executor.execute(
        [2.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(
            attitude_mode="look_at",
            look_at_target_position=[0.0, 0.0, 3.0],
            look_at_camera="main",
            pre_align=True,
            align_at_arrival=False,
            trajectory_tracking_mode="spy_look_at_rot",
        ),
    )
    assert status == STATUS_PLANNING_FAILED
    assert len(checkpoint_pub.published) > 0
    assert np.allclose(
        quat_rotate(captured["q0"], DEFAULT_CAMERA_FORWARD_AXIS["main"]),
        [0.0, 0.0, 1.0],
        atol=1e-3,
    )


@pytest.mark.parametrize("df_mode", ["direct_dial_mpc", "direct_ipc"])
def test_execute_rejects_look_at_for_direct_force_modes_before_pre_align(df_mode):
    sp = FakeSetpointPublisher()
    cp = FakeCheckpointPublisher()
    logger = FakeLogger()
    executor = _make_executor(
        FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
        sp,
        cp,
        *_make_clock(dt_per_spin=0.05),
        logger,
    )
    pre_align_called = []
    executor._pre_align_look_at = lambda *a, **kw: pre_align_called.append(True)
    status = executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
        request=_legacy_request(
            attitude_mode="look_at",
            look_at_target_position=[0.0, 2.0, 0.0],
            pre_align=True,
            trajectory_tracking_mode=df_mode,
        ),
    )
    assert status == STATUS_PLANNING_FAILED
    assert not pre_align_called
    assert len(sp.calls) == 0
    assert len(cp.published) == 0


def test_run_trajectory_nonfinite_setpoint_falls_back_to_safe_hold_and_logs_error():
    sp = FakeSetpointPublisher()
    logger = FakeLogger()
    executor = _make_executor(
        FakeTf([1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 1.0]),
        sp,
        FakeCheckpointPublisher(),
        *_make_clock(dt_per_spin=0.05),
        logger,
    )

    class _NanTracker:
        total_duration = 0.05
        last_body_angular = (np.zeros(3), np.zeros(3))

        def sample(self, _t):
            return (
                np.array([float("nan"), 0.0, 0.0]),
                np.array([0.1, 0.0, 0.0]),
                np.zeros(3),
                np.array([0.0, 0.0, 0.0, 1.0]),
            )

        def close(self):
            pass

    executor._run_trajectory(
        _NanTracker(),
        np.array([1.0, 2.0, 3.0]),
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: False,
    )

    assert len(sp.calls) >= 1
    for call in sp.calls:
        for arr in call[:6]:
            assert np.all(np.isfinite(arr))
    # Safe hold setpoint zeroes vel/acc/omega/alpha.
    np.testing.assert_allclose(sp.calls[0][0], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(sp.calls[0][1], np.zeros(3))
    np.testing.assert_allclose(sp.calls[0][2], np.zeros(3))
    assert any("non-finite setpoint" in msg for msg in logger.errors)


def test_run_trajectory_cancel_and_exception_publish_stop_setpoint():
    sp_cancel = FakeSetpointPublisher()
    exec_cancel = _make_executor(
        FakeTf([0.5, -0.5, 1.0], [0.0, 0.0, 0.0, 1.0]),
        sp_cancel,
        FakeCheckpointPublisher(),
        *_make_clock(dt_per_spin=0.05),
        FakeLogger(),
    )

    class _HoldTracker:
        total_duration = 1.0
        last_body_angular = (np.zeros(3), np.zeros(3))

        def sample(self, _t):
            return (
                np.array([0.5, -0.5, 1.0]),
                np.array([0.2, 0.0, 0.0]),
                np.array([0.05, 0.0, 0.0]),
                np.array([0.0, 0.0, 0.0, 1.0]),
            )

        def close(self):
            pass

    status = exec_cancel._run_trajectory(
        _HoldTracker(),
        np.array([1.0, 0.0, 0.0]),
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: True,
    )
    assert status == STATUS_CANCELED
    assert len(sp_cancel.calls) == 1
    np.testing.assert_allclose(sp_cancel.calls[0][0], [0.5, -0.5, 1.0])
    np.testing.assert_allclose(sp_cancel.calls[0][1], np.zeros(3))
    np.testing.assert_allclose(sp_cancel.calls[0][2], np.zeros(3))

    sp_exc = FakeSetpointPublisher()
    exec_exc = _make_executor(
        FakeTf([0.2, 0.3, 0.4], [0.0, 0.0, 0.0, 1.0]),
        sp_exc,
        FakeCheckpointPublisher(),
        *_make_clock(dt_per_spin=0.05),
        FakeLogger(),
    )

    class _BoomTracker:
        total_duration = 1.0
        last_body_angular = (np.zeros(3), np.zeros(3))

        def sample(self, _t):
            raise RuntimeError("boom")

        def close(self):
            pass

    with pytest.raises(RuntimeError, match="boom"):
        exec_exc._run_trajectory(
            _BoomTracker(),
            np.array([1.0, 0.0, 0.0]),
            feedback_cb=lambda *a: None,
            is_cancel_requested=lambda: False,
        )
    assert len(sp_exc.calls) == 1
    np.testing.assert_allclose(sp_exc.calls[0][0], [0.2, 0.3, 0.4])
    np.testing.assert_allclose(sp_exc.calls[0][1], np.zeros(3))
    np.testing.assert_allclose(sp_exc.calls[0][2], np.zeros(3))


def test_execute_calls_tracker_close_exactly_once():
    close_calls = []

    class _CountingTracker:
        total_duration = 0.05
        last_body_angular = (np.zeros(3), np.zeros(3))

        def sample(self, _t):
            return (
                np.array([0.0, 0.0, 0.0]),
                np.zeros(3),
                np.zeros(3),
                np.array([0.0, 0.0, 0.0, 1.0]),
            )

        def close(self):
            close_calls.append(1)

    executor = _make_executor(
        FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
        FakeSetpointPublisher(),
        FakeCheckpointPublisher(),
        *_make_clock(dt_per_spin=0.05),
        FakeLogger(),
    )
    executor._tracker_builder.register("counting_once", lambda _ctx, _opt: (_CountingTracker(), None))

    status = executor.execute(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        feedback_cb=lambda *a: None,
        is_cancel_requested=lambda: True,
        request=_legacy_request(trajectory_tracking_mode="counting_once"),
    )
    assert status == STATUS_CANCELED
    assert len(close_calls) == 1


def test_tf_pose_fresh_handles_sim_time_rewind():
    clock = {"t": 10.0}
    tf = FakeTf([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
    executor = _make_executor(
        tf,
        FakeSetpointPublisher(),
        FakeCheckpointPublisher(),
        lambda: clock["t"],
        lambda _dt: None,
        FakeLogger(),
    )
    assert executor._tf_pose_fresh(10.0) is True
    clock["t"] = 5.0  # simulated clock rewind
    assert executor._tf_pose_fresh(11.0) is False
    clock["t"] = 5.1
    assert executor._tf_pose_fresh(12.0) is True


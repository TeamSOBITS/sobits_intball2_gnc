"""Unit tests for DirectForceSubscriber validation and subscriber stamp/freshness tracking."""
from types import SimpleNamespace

import pytest

from sobits_intball2_gnc.control.ros.direct_force_subscriber import (
    DEFAULT_MAX_FORCE_NORM,
    DirectForceSubscriber,
    stamp_to_ns,
    stamp_to_sec,
    validate_direct_force,
)
from sobits_intball2_gnc.control.ros.imu_subscriber import ImuSubscriber
from sobits_intball2_gnc.control.ros.multi_dof_joint_trajectory_subscriber import (
    MultiDOFJointTrajectorySubscriber,
)


class _FakeClock:
    def __init__(self, t_sec=0.0):
        self.t_sec = float(t_sec)

    def now(self):
        return SimpleNamespace(nanoseconds=int(round(self.t_sec * 1e9)))


class _FakeLogger:
    def __init__(self):
        self.infos = []
        self.warns = []

    def info(self, msg):
        self.infos.append(msg)

    def warn(self, msg):
        self.warns.append(msg)


class _FakeNode:
    def __init__(self, t_sec=0.0):
        self._clock = _FakeClock(t_sec)
        self._logger = _FakeLogger()
        self.subscriptions = []

    def get_clock(self):
        return self._clock

    def get_logger(self):
        return self._logger

    def create_subscription(self, msg_type, topic, cb, qos):
        self.subscriptions.append((msg_type, topic, cb, qos))
        return SimpleNamespace(topic=topic, cb=cb, qos=qos)


def _wrench_msg(frame_id, fx, fy, fz, sec=1, nanosec=0):
    return SimpleNamespace(
        header=SimpleNamespace(
            frame_id=frame_id,
            stamp=SimpleNamespace(sec=sec, nanosec=nanosec),
        ),
        wrench=SimpleNamespace(
            force=SimpleNamespace(x=fx, y=fy, z=fz),
            torque=SimpleNamespace(x=0.0, y=0.0, z=0.0),
        ),
    )


def _traj_msg(frame_id="iss_body", sec=20, nanosec=200_000_000):
    pt = SimpleNamespace(
        transforms=[
            SimpleNamespace(
                translation=SimpleNamespace(x=1.0, y=2.0, z=3.0),
                rotation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            )
        ],
        velocities=[
            SimpleNamespace(
                linear=SimpleNamespace(x=0.1, y=0.0, z=0.0),
                angular=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            )
        ],
        accelerations=[
            SimpleNamespace(
                linear=SimpleNamespace(x=0.0, y=0.0, z=0.0),
                angular=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            )
        ],
    )
    return SimpleNamespace(
        header=SimpleNamespace(
            frame_id=frame_id,
            stamp=SimpleNamespace(sec=sec, nanosec=nanosec),
        ),
        points=[pt],
    )


def test_validate_direct_force_accepts_valid_and_boundary():
    ok, _ = validate_direct_force("iss_body", "iss_body", [0.0, 0.0, 0.0])
    assert ok is True
    ok, _ = validate_direct_force("iss_body", "iss_body", [DEFAULT_MAX_FORCE_NORM, 0.0, 0.0])
    assert ok is True


@pytest.mark.parametrize(
    "frame_id,force",
    [
        ("body", [0.05, 0.0, 0.0]),
        ("", [0.05, 0.0, 0.0]),
        ("iss_body", [float("nan"), 0.0, 0.0]),
        ("iss_body", [0.0, float("inf"), 0.0]),
        ("iss_body", [0.0, 0.0, float("-inf")]),
        ("iss_body", [0.251, 0.0, 0.0]),
        ("iss_body", [0.2, 0.2, 0.0]),
    ],
)
def test_validate_direct_force_rejects_invalid(frame_id, force):
    ok, reason = validate_direct_force(frame_id, "iss_body", force)
    assert ok is False and reason != ""


def test_stamp_to_ns_and_sec_treat_zero_and_negative_as_none():
    assert stamp_to_ns(None) is None
    assert stamp_to_ns(SimpleNamespace(sec=0, nanosec=0)) is None
    assert stamp_to_ns(SimpleNamespace(sec=-1, nanosec=0)) is None
    assert stamp_to_ns(SimpleNamespace(sec=-1, nanosec=500_000_000)) is None
    assert stamp_to_sec(SimpleNamespace(sec=0, nanosec=0)) is None
    assert stamp_to_sec(SimpleNamespace(sec=-2, nanosec=0)) is None

    assert stamp_to_ns(SimpleNamespace(sec=0, nanosec=1)) == 1
    assert stamp_to_ns(SimpleNamespace(sec=10, nanosec=500_000_000)) == 10_500_000_000
    assert stamp_to_sec(SimpleNamespace(sec=10, nanosec=500_000_000)) == pytest.approx(10.5)


def test_direct_force_subscriber_preserves_previous_valid_on_invalid_sample():
    node = _FakeNode(t_sec=10.0)
    sub = DirectForceSubscriber(node)
    assert not sub.ready

    sub._callback(_wrench_msg("iss_body", 0.05, -0.03, 0.02, sec=10, nanosec=500_000_000))
    assert sub.ready
    assert sub.force == [0.05, -0.03, 0.02]
    assert sub.last_stamp == pytest.approx(10.5)
    assert sub.last_stamp_ns == 10_500_000_000
    assert sub.last_received_t == pytest.approx(10.0)
    assert sub.invalid_count == 0

    # Inject NaN, wrong frame, and oversized force: previous valid sample must remain intact.
    node._clock.t_sec = 10.05
    sub._callback(_wrench_msg("iss_body", float("nan"), 0.0, 0.0, sec=10, nanosec=550_000_000))
    sub._callback(_wrench_msg("body", 0.01, 0.0, 0.0, sec=10, nanosec=560_000_000))
    sub._callback(_wrench_msg("iss_body", 0.30, 0.0, 0.0, sec=10, nanosec=570_000_000))

    assert sub.invalid_count == 3
    assert sub.force == [0.05, -0.03, 0.02]
    assert sub.last_stamp == pytest.approx(10.5)
    assert sub.last_stamp_ns == 10_500_000_000
    assert sub.last_received_t == pytest.approx(10.0)


def test_direct_force_subscriber_zero_and_negative_stamp_treated_as_none():
    node = _FakeNode(t_sec=11.0)
    sub = DirectForceSubscriber(node)
    sub._callback(_wrench_msg("iss_body", 0.05, 0.0, 0.0, sec=0, nanosec=0))
    assert sub.ready
    assert sub.last_stamp is None
    assert sub.last_stamp_ns is None

    sub._callback(_wrench_msg("iss_body", 0.05, 0.0, 0.0, sec=-1, nanosec=0))
    assert sub.last_stamp is None
    assert sub.last_stamp_ns is None


def test_trajectory_subscriber_records_last_stamp_and_received_t():
    node = _FakeNode(t_sec=20.25)
    sub = MultiDOFJointTrajectorySubscriber(node, expected_frame="iss_body")
    sub._callback(_traj_msg("iss_body", sec=20, nanosec=200_000_000))
    assert sub.ready
    assert sub.last_stamp == pytest.approx(20.2)
    assert sub.last_stamp_ns == 20_200_000_000
    assert sub.last_received_t == pytest.approx(20.25)


def test_trajectory_subscriber_zero_and_negative_stamp_treated_as_none():
    node = _FakeNode(t_sec=21.0)
    sub = MultiDOFJointTrajectorySubscriber(node, expected_frame="iss_body")
    sub._callback(_traj_msg("iss_body", sec=0, nanosec=0))
    assert sub.ready
    assert sub.last_stamp is None
    assert sub.last_stamp_ns is None

    sub._callback(_traj_msg("iss_body", sec=-5, nanosec=0))
    assert sub.last_stamp is None
    assert sub.last_stamp_ns is None


def test_imu_subscriber_records_last_received_t():
    node = _FakeNode(t_sec=30.75)
    sub = ImuSubscriber(node)
    assert sub.last_received_t is None
    msg = SimpleNamespace(
        gyro_x=0.01, gyro_y=-0.02, gyro_z=0.03, acc_x=0.0, acc_y=0.0, acc_z=0.0
    )
    sub._callback(msg)
    assert sub.ready
    assert sub.gyro == [0.01, -0.02, 0.03]
    assert sub.last_received_t == pytest.approx(30.75)

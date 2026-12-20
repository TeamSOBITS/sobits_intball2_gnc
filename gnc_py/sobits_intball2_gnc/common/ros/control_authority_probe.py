"""Observe ``/ctl/wrench``, ``/ctl/duty``, and ``/ctl/status`` to judge who controls the vehicle.

ROS I/O wrapper (does not subclass Node, does not spin on its own except in
:meth:`observe`): counts ``/ctl/wrench`` and ``/ctl/duty`` messages and keeps
the latest ``/ctl/status`` type seen since the last :meth:`reset`.  The rule
itself lives in ``common/utils/control_authority.py``.  Read-only: it only
subscribes.  ``ib2_msgs`` is imported lazily so the package builds without it
present.
"""
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sobits_intball2_gnc.common.utils.control_authority import (
    ControlAuthority,
    has_control_node,
    judge_control_authority,
)

WRENCH_TOPIC = "/ctl/wrench"
DUTY_TOPIC = "/ctl/duty"
STATUS_TOPIC = "/ctl/status"


class ControlAuthorityProbe:
    def __init__(
        self,
        node: Node,
        wrench_topic: str = WRENCH_TOPIC,
        status_topic: str = STATUS_TOPIC,
        duty_topic: str = DUTY_TOPIC,
    ) -> None:
        from geometry_msgs.msg import WrenchStamped
        from ib2_msgs.msg import CtlStatus
        from std_msgs.msg import Float64MultiArray

        self._node = node
        self._wrench_count = 0
        self._duty_count = 0
        self._status_type = None
        self._subs = [
            node.create_subscription(
                WrenchStamped, wrench_topic, self._on_wrench, qos_profile_sensor_data
            ),
            node.create_subscription(
                Float64MultiArray, duty_topic, self._on_duty, qos_profile_sensor_data
            ),
            node.create_subscription(
                CtlStatus, status_topic, self._on_status, qos_profile_sensor_data
            ),
        ]

    def _on_wrench(self, _msg) -> None:
        self._wrench_count += 1

    def _on_duty(self, _msg) -> None:
        self._duty_count += 1

    def _on_status(self, msg) -> None:
        self._status_type = int(msg.type.type)

    def reset(self) -> None:
        self._wrench_count = 0
        self._duty_count = 0
        self._status_type = None

    @property
    def wrench_count(self) -> int:
        return self._wrench_count

    @property
    def duty_count(self) -> int:
        return self._duty_count

    @property
    def status_type(self):
        """Latest ``CtlStatusType.type`` since :meth:`reset`, or None."""
        return self._status_type

    def judge(
        self,
        node_names,
        window_sec: float,
        expect_direct_duty: bool = False,
    ) -> ControlAuthority:
        """Judge from the counts gathered over ``window_sec`` wall seconds."""
        rate = self._wrench_count / window_sec if window_sec > 0.0 else None
        duty_rate = self._duty_count / window_sec if window_sec > 0.0 else 0.0
        return judge_control_authority(
            has_control_node(node_names),
            rate,
            self._status_type,
            duty_hz=duty_rate,
            expect_direct_duty=expect_direct_duty,
        )

    def observe(self, duration_sec: float) -> float:
        """Reset, spin the node for ``duration_sec`` wall seconds; return the window."""
        self.reset()
        start = time.monotonic()
        while rclpy.ok() and time.monotonic() - start < duration_sec:
            rclpy.spin_once(self._node, timeout_sec=0.05)
        return max(1e-6, time.monotonic() - start)

    def destroy(self) -> None:
        for sub in self._subs:
            self._node.destroy_subscription(sub)
        self._subs = []

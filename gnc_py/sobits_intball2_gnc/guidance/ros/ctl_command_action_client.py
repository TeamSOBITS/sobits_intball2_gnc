"""ROS action client for ``ib2_msgs/action/CtlCommand`` goals."""

import time

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from ib2_msgs.action import CtlCommand
from ib2_msgs.msg import CtlStatusType

ACTION_NAME = "/gnc/move_to"
DEFAULT_REFERENCE_FRAME = "iss_body"
SPIN_POLL_SEC = 0.1
CANCEL_WAIT_SEC = 5.0
INTERRUPT_CANCEL_POLL_SEC = 0.05
INTERRUPT_CANCEL_TIMEOUT_SEC = 0.5


class CtlCommandActionClient:
    """Send an absolute or body-relative goal using a caller-owned node."""

    def __init__(self, node: Node, action_name: str = ACTION_NAME,
                 reference_frame: str = DEFAULT_REFERENCE_FRAME) -> None:
        self._node = node
        self._reference_frame = reference_frame
        self._action_name = action_name
        self._client = ActionClient(node, CtlCommand, action_name)
        self._active_goal_handle = None
        self.last_failure_reason = None

    def cancel_active_goal(
        self, flush_timeout_sec: float = INTERRUPT_CANCEL_TIMEOUT_SEC
    ) -> bool:
        """Best-effort cancel of the active goal handle with a short DDS flush."""
        goal_handle = self._active_goal_handle
        if goal_handle is None:
            return False
        self._active_goal_handle = None
        try:
            cancel_future = goal_handle.cancel_goal_async()
        except Exception:
            return False

        timeout = max(0.0, float(flush_timeout_sec))
        max_steps = (
            max(1, int(round(timeout / INTERRUPT_CANCEL_POLL_SEC)))
            if timeout > 0.0
            else 0
        )
        deadline = time.monotonic() + timeout
        done_fn = getattr(cancel_future, "done", None)
        for _ in range(max_steps):
            if callable(done_fn) and done_fn():
                break
            try:
                rclpy.spin_once(self._node, timeout_sec=INTERRUPT_CANCEL_POLL_SEC)
            except Exception:
                break
            if time.monotonic() >= deadline:
                break
        return True

    def send_goal(self, pos, quat, feedback_cb=None, timeout_sec: float = 10.0,
                  result_timeout_sec=None,
                  goal_type: int = CtlStatusType.MOVE_TO_ABSOLUTE_TARGET,
                  frame_id=None):
        """Send a goal and wait for its result, canceling on a sim-time timeout.

        ``timeout_sec`` bounds the server wait. ``result_timeout_sec`` bounds
        the accepted goal's result wait; ``None`` waits indefinitely.
        Returns a ``CtlCommand.Result`` or ``None``.
        """
        self.last_failure_reason = None
        if not self._client.wait_for_server(timeout_sec=timeout_sec):
            self.last_failure_reason = "action_server_unavailable"
            self._node.get_logger().error(
                "[CtlCommandActionClient] action server '%s' not available"
                % self._action_name
            )
            return None

        goal = CtlCommand.Goal()
        goal.target.header.frame_id = self._reference_frame if frame_id is None else frame_id
        goal.target.header.stamp = self._node.get_clock().now().to_msg()
        (goal.target.pose.position.x, goal.target.pose.position.y,
         goal.target.pose.position.z) = pos
        (goal.target.pose.orientation.x, goal.target.pose.orientation.y,
         goal.target.pose.orientation.z, goal.target.pose.orientation.w) = quat
        goal.type.type = goal_type

        send_future = self._client.send_goal_async(
            goal,
            feedback_callback=(
                (lambda fb: feedback_cb(fb.feedback)) if feedback_cb else None
            ),
        )
        rclpy.spin_until_future_complete(self._node, send_future)
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.last_failure_reason = "goal_rejected"
            self._node.get_logger().error("[CtlCommandActionClient] goal rejected")
            return None

        self._active_goal_handle = goal_handle
        try:
            result_future = goal_handle.get_result_async()
            if result_timeout_sec is None:
                rclpy.spin_until_future_complete(self._node, result_future)
                wrapped = result_future.result()
                res = None if wrapped is None else wrapped.result
                if res is None:
                    self.last_failure_reason = "result=None"
                return res

            if self._spin_until_done_or_sim_timeout(result_future, result_timeout_sec):
                wrapped = result_future.result()
                res = None if wrapped is None else wrapped.result
                if res is None:
                    self.last_failure_reason = "result=None"
                return res

            self.last_failure_reason = (
                "timeout (result=None after %.1fs sim time)" % result_timeout_sec
            )
            self._node.get_logger().warn(
                "[CtlCommandActionClient] no result within %.1fs (sim time) "
                "(result=None), canceling goal"
                % result_timeout_sec
            )
            cancel_future = goal_handle.cancel_goal_async()
            self._spin_until_done_or_sim_timeout(cancel_future, CANCEL_WAIT_SEC)
            self._spin_until_done_or_sim_timeout(result_future, CANCEL_WAIT_SEC)
            return None
        except KeyboardInterrupt:
            self.cancel_active_goal()
            raise
        finally:
            self._active_goal_handle = None

    def _spin_until_done_or_sim_timeout(self, future, timeout_sec) -> bool:
        clock = self._node.get_clock()
        deadline_ns = None
        while not future.done():
            rclpy.spin_once(self._node, timeout_sec=SPIN_POLL_SEC)
            now_ns = clock.now().nanoseconds
            # Sim clock reads 0 until the first /clock arrives.
            if now_ns == 0:
                continue
            if deadline_ns is None:
                deadline_ns = now_ns + int(timeout_sec * 1e9)
            elif now_ns >= deadline_ns:
                return future.done()
        return True

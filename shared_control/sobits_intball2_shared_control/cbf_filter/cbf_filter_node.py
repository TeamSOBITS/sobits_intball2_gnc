"""CBF filter node: only the ROS side (the filter is velocity_filter.py).

Replaces the pass-through shared_control node of teleop/ (same topics):
  /joycon/intent  (TwistStamped) -> /joycon/command (TwistStamped), /joycon/assist (Float32)
Also reads TF iss_body <- body and /gnc/teleop/state.  Parameters are read once at start-up.
"""
import csv
import os
import signal
import time

import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TwistStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float32, String

from ..esdf import load as load_esdf
from .teleop_limits import parse_limits
from .tf_client import TfClient
from .velocity_filter import CbfParams, step

PKG = "sobits_intball2_shared_control"
LOG_COLUMNS = ["t", "tf_t", "status", "px", "py", "pz", "d", "h", "approach", "allowed", "intervened",
               "assist", "reason", "in_x", "in_y", "in_z", "out_x", "out_y", "out_z",
               "ref_vx", "ref_vy", "ref_vz", "speed_cap", "accel_frac"]


class CbfFilterNode(Node):
    def __init__(self):
        super().__init__("cbf_filter_node")
        default = CbfParams()
        self._enabled = self.declare_parameter("enabled", True).value
        self._params = CbfParams(
            alpha=self.declare_parameter("alpha", default.alpha).value,
            robot_radius=self.declare_parameter("robot_radius", default.robot_radius).value,
            margin=self.declare_parameter("margin", default.margin).value,
            lag_time=self.declare_parameter("lag_time", default.lag_time).value,
            axis_accel_max=tuple(
                self.declare_parameter("axis_accel_max", list(default.axis_accel_max)).value))
        path = self.declare_parameter("esdf_file", "jem_esdf.json").value
        if not os.path.isabs(path):
            path = os.path.join(get_package_share_directory(PKG), "maps", path)
        self._esdf = load_esdf(path)

        self._limits = None
        self._teleop = None                # last parsed state
        self._last_reason = ""
        self._last_log = -1e9
        self._log_period = 1.0 / self.declare_parameter("log_rate", 20.0).value
        self._log_file = self._log = None
        self._open_log(self.declare_parameter("log_csv", "").value)

        self._tf = TfClient(self)
        self._command_pub = self.create_publisher(TwistStamped, "/joycon/command", 10)
        self._assist_pub = self.create_publisher(Float32, "/joycon/assist", 10)
        self.create_subscription(String, "/gnc/teleop/state", self._on_state, 10)
        self.create_subscription(TwistStamped, "/joycon/intent", self._on_intent, 10)
        self.create_timer(1.0, self._check_single_publisher)
        self.get_logger().info(f"CbfFilterNode up: enabled={self._enabled}, {self._params}, esdf={path}")

    def _open_log(self, path):
        if not path:
            return
        if os.path.exists(path):           # never overwrite an earlier record
            root, ext = os.path.splitext(path)
            path = f"{root}_{time.strftime('%Y%m%d_%H%M%S')}{ext}"
        self._log_file = open(path, "x", newline="")
        self._log_file.write(f"# enabled={self._enabled} {self._params}\n")
        self._log = csv.writer(self._log_file)
        self._log.writerow(LOG_COLUMNS)
        self.get_logger().info(f"logging to {path}")

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_state(self, msg):
        parsed = parse_limits(msg.data)
        if parsed is not None:
            self._teleop = parsed
            self._limits = (parsed.speed_cap, parsed.accel_frac)

    def _on_intent(self, msg):
        t = msg.twist.linear
        cmd_in = [t.x, t.y, t.z]
        found = self._tf.lookup_stamped()
        pose = None if found is None else found[:2]
        out, assist, res = step(self._enabled, self._esdf, pose, self._limits, cmd_in, self._params)

        cmd = TwistStamped()
        cmd.header = msg.header
        cmd.twist.angular = msg.twist.angular
        cmd.twist.linear.x, cmd.twist.linear.y, cmd.twist.linear.z = (float(x) for x in out)
        self._command_pub.publish(cmd)
        self._assist_pub.publish(Float32(data=float(assist)))

        if res.reason != self._last_reason:      # log a change only, not every message
            self._last_reason = res.reason
            if res.reason:
                self.get_logger().warn(
                    f"distance unknown ({res.reason}): "
                    + ("translation stopped" if self._enabled else "passing through"))
            else:
                self.get_logger().info("distance available")
        self._write_log(found, cmd_in, out, assist, res)

    def _write_log(self, found, cmd_in, out, assist, res):
        now = self._now()
        if self._log is None or now - self._last_log < self._log_period:
            return
        self._last_log = now
        nan3 = [float("nan")] * 3
        p = nan3 if found is None else found[0]
        ref = nan3 if self._teleop is None else self._teleop.v_body
        cap, frac = self._limits or (float("nan"), float("nan"))
        f = "{:.4f}".format
        self._log.writerow([
            f"{now:.3f}", f"{found[2]:.3f}" if found else "nan",
            self._teleop.status if self._teleop else "", *map(f, p), f(res.distance), f(res.h),
            f(res.approach_speed), f(res.allowed_speed), int(self._enabled and res.intervened),
            f(assist), res.reason, *map(f, cmd_in), *map(f, out), *map(f, ref), f(cap), f(frac)])
        self._log_file.flush()

    def _check_single_publisher(self):
        if self.count_publishers("/joycon/command") > 1:
            self.get_logger().error(
                "another node also publishes /joycon/command: start joycon.launch.py with "
                "shared_control:=false", throttle_duration_sec=5.0)

    def destroy_node(self):
        if self._log_file:
            self._log_file.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CbfFilterNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # Ctrl+C arrives twice (terminal + launch): ignore the second one while shutting down.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

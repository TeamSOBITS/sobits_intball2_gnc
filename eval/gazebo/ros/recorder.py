"""Record one trial: control.csv, direct_force.csv, world.csv, humans.csv, look_at.csv, and logs."""

from __future__ import annotations

import math
import os
import threading

import numpy as np
import rclpy
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import WrenchStamped
from nav_msgs.msg import Path
from rcl_interfaces.msg import Log
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import MultiDOFJointTrajectory
from visualization_msgs.msg import Marker

from eval.gazebo.recording import schema
from eval.gazebo.recording.csv_writer import CsvWriter
from eval.gazebo.recording.log_scan import parse_reference_route
from eval.gazebo.ros.tf_cache import StaticOffset, compose_pose, tf_client

RATE_HZ = 20.0
WORLD_MIN_DT_S = 1.0 / RATE_HZ
IB2_MODEL = "ib2"
ISS_MODEL = "iss"
WRENCH_TOPIC = "/ctl/wrench_total"
DIRECT_FORCE_TOPIC = "/gnc/direct_force_cmd"
CONTROL_STATUS_MARKER_TOPIC = "/gnc/control_status_marker"
DIRECT_FORCE_STALE_S = 0.15
GLOBAL_ROUTE_TOPIC = "/gnc/global_corridor_astar"
DEPTH_OCCUPIED_TOPIC = "/guidance/depth_occupied"
DEPTH_OCCUPIED_FILE = "depth_occupied.npz"
GLOBAL_ROUTE_QOS = QoSProfile(
    depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE
)
LOG_LEVELS = {ord(Log.WARN): "WARN", ord(Log.ERROR): "ERROR", ord(Log.FATAL): "FATAL"}


def _pose_row(pose):
    return [
        pose.position.x,
        pose.position.y,
        pose.position.z,
        pose.orientation.x,
        pose.orientation.y,
        pose.orientation.z,
        pose.orientation.w,
    ]


class TrialRecorder:
    def __init__(
        self,
        caller_node,
        out_dir,
        human_names,
        *,
        attitude_mode="face_travel",
        look_at_camera="main",
        look_at_frame="",
        look_at_pos=None,
    ):
        sim_time = caller_node.get_parameter("use_sim_time").value
        node = rclpy.create_node(
            "trial_recorder",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, sim_time)],
        )
        self._node = node
        self._out_dir = out_dir
        self._human_names = list(human_names)
        self._duty = None
        self._setpoint = None
        self._wrench = None
        self._df_cmd = None  # (sim_t, [fx, fy, fz], valid_flag)
        self._control_mode = ""
        self._last_t = None
        self._latest_sim_time_s = None
        self._global_route = None
        self._occupied = []
        self.occupied_cell_size = None
        self._start_t = node.get_clock().now().nanoseconds * 1e-9
        self.reference_route = None
        self._tf = tf_client(node, "iss_body", "body")

        self._record_look_at = attitude_mode == "look_at"
        self._look_at_pos = list(look_at_pos) if look_at_pos is not None else None
        self._cam_offset = None
        self._tgt_tf = None
        self._look_at_writer = None
        if self._record_look_at:
            from sobits_intball2_gnc.guidance.evaluation.look_at_metrics import (
                resolve_camera_link_frame,
            )

            cam_frame = resolve_camera_link_frame(look_at_camera)
            # The camera link is a static child of "body" (only on /tf_static), so its pose is
            # the live body pose composed with that fixed mount offset.
            self._cam_offset = StaticOffset(node, "body", cam_frame)
            if look_at_frame:
                self._tgt_tf = tf_client(node, "iss_body", look_at_frame)
            self._look_at_writer = CsvWriter(
                os.path.join(out_dir, schema.LOOK_AT_CSV), schema.LOOK_AT_COLUMNS
            )

        self._control = CsvWriter(os.path.join(out_dir, schema.CONTROL_CSV), schema.CONTROL_COLUMNS)
        self._direct_force = CsvWriter(
            os.path.join(out_dir, schema.DIRECT_FORCE_CSV), schema.DIRECT_FORCE_COLUMNS
        )
        self._world = CsvWriter(os.path.join(out_dir, schema.WORLD_CSV), schema.WORLD_COLUMNS)
        self._humans = CsvWriter(os.path.join(out_dir, schema.HUMANS_CSV), schema.HUMANS_COLUMNS)
        self.log_path = os.path.join(out_dir, "rosout.log")
        self._log = open(self.log_path, "w", encoding="utf-8", buffering=1)
        self._replan_log = open(
            os.path.join(out_dir, schema.REPLAN_LOG), "w", encoding="utf-8", buffering=1
        )
        self._subs = [
            node.create_subscription(
                Clock, "/clock", self._on_clock, qos_profile_sensor_data
            ),
            node.create_subscription(
                ModelStates, "/gazebo/model_states", self._on_states, qos_profile_sensor_data
            ),
            node.create_subscription(
                Float64MultiArray, "/ctl/duty", self._on_duty, qos_profile_sensor_data
            ),
            node.create_subscription(
                MultiDOFJointTrajectory,
                "/gnc/trajectory_setpoint",
                self._on_setpoint,
                qos_profile_sensor_data,
            ),
            node.create_subscription(WrenchStamped, WRENCH_TOPIC, self._on_wrench, QoSProfile(depth=10)),
            node.create_subscription(
                WrenchStamped, DIRECT_FORCE_TOPIC, self._on_direct_force, qos_profile_sensor_data
            ),
            node.create_subscription(
                Marker, CONTROL_STATUS_MARKER_TOPIC, self._on_control_status, QoSProfile(depth=10)
            ),
            node.create_subscription(Marker, DEPTH_OCCUPIED_TOPIC, self._on_occupied, QoSProfile(depth=2)),
            node.create_subscription(Path, GLOBAL_ROUTE_TOPIC, self._on_global_route, GLOBAL_ROUTE_QOS),
            node.create_subscription(
                Log,
                "/rosout",
                self._on_log,
                QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE),
            ),
        ]
        self._timer = node.create_timer(1.0 / RATE_HZ, self._on_timer)
        self._last_world_t = None
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(node)
        self._thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._thread.start()

    def _on_states(self, msg):
        t = self._node.get_clock().now().nanoseconds * 1e-9
        if t == 0.0 or (self._last_world_t is not None and t - self._last_world_t < WORLD_MIN_DT_S):
            return
        if IB2_MODEL not in msg.name or ISS_MODEL not in msg.name:
            return
        self._last_world_t = t
        self._world.write(
            [t]
            + _pose_row(msg.pose[msg.name.index(IB2_MODEL)])
            + _pose_row(msg.pose[msg.name.index(ISS_MODEL)])
        )
        for name in self._human_names:
            if name in msg.name:
                self._humans.write([t, name] + _pose_row(msg.pose[msg.name.index(name)]))

    def _on_global_route(self, msg):
        if not msg.poses or msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9 < self._start_t:
            return
        self._global_route = [
            [p.pose.position.x, p.pose.position.y, p.pose.position.z] for p in msg.poses
        ]

    def _on_occupied(self, msg):
        t = self._node.get_clock().now().nanoseconds * 1e-9
        self.occupied_cell_size = msg.scale.x
        self._occupied.append(
            (t, np.array([[p.x, p.y, p.z] for p in msg.points], dtype=np.float32).reshape(-1, 3))
        )

    def _on_duty(self, msg):
        self._duty = list(msg.data)

    def _on_wrench(self, msg):
        w = msg.wrench
        self._wrench = [w.force.x, w.force.y, w.force.z, w.torque.x, w.torque.y, w.torque.z]

    def _on_direct_force(self, msg):
        t = self._node.get_clock().now().nanoseconds * 1e-9
        f = msg.wrench.force
        vals = [float(f.x), float(f.y), float(f.z)]
        valid = 1.0 if all(math.isfinite(v) for v in vals) else 0.0
        self._df_cmd = (t, vals if valid > 0.5 else [0.0, 0.0, 0.0], valid)

    def _on_control_status(self, msg):
        text = str(msg.text or "").strip()
        if text:
            self._control_mode = text

    def _on_setpoint(self, msg):
        if msg.points and msg.points[0].transforms:
            tr = msg.points[0].transforms[0]
            self._setpoint = [
                tr.translation.x,
                tr.translation.y,
                tr.translation.z,
                tr.rotation.x,
                tr.rotation.y,
                tr.rotation.z,
                tr.rotation.w,
            ]

    def _on_clock(self, msg):
        clock = getattr(msg, "clock", None)
        if clock is None:
            return
        sec = getattr(clock, "sec", 0)
        nanosec = getattr(clock, "nanosec", 0)
        val = float(sec) + float(nanosec) * 1e-9
        if math.isfinite(val) and val > 0.0:
            self._latest_sim_time_s = val

    def _msg_sim_time_s(self, msg) -> float:
        latest = getattr(self, "_latest_sim_time_s", None)
        if latest is not None and math.isfinite(latest) and latest > 0.0:
            return latest
        stamp = getattr(msg, "stamp", None)
        if stamp is not None:
            sec = getattr(stamp, "sec", 0)
            nanosec = getattr(stamp, "nanosec", 0)
            val = float(sec) + float(nanosec) * 1e-9
            if math.isfinite(val) and val > 0.0:
                return val
        return float(self._node.get_clock().now().nanoseconds) * 1e-9

    def _on_log(self, msg):
        sim_prefix = f"[sim={self._msg_sim_time_s(msg):.3f}] "
        if msg.name == "guidance_node":
            route = parse_reference_route(msg.msg)
            if route is not None:
                self.reference_route = route
            if (
                "replanning:" in msg.msg
                or "latched options:" in msg.msg
                or "gatekeeper:" in msg.msg
            ):
                self._replan_log.write(f"{sim_prefix}{msg.msg}\n")
        level = LOG_LEVELS.get(msg.level)
        if level and msg.name.startswith(("guidance", "jaxa_control", "control", "virtual_camera")):
            self._log.write(f"{sim_prefix}[{level}] [{msg.name}] {msg.msg}\n")

    def _on_timer(self):
        t = self._node.get_clock().now().nanoseconds * 1e-9
        pose = self._tf.get_pose()
        if t == self._last_t or t == 0.0 or pose is None:
            return
        self._last_t = t
        pos, quat, _ = pose
        duty = (self._duty or [0.0] * schema.N_FANS)[: schema.N_FANS]

        df_fx, df_fy, df_fz, df_valid = 0.0, 0.0, 0.0, 0.0
        if self._df_cmd is not None:
            df_t, df_vals, valid = self._df_cmd
            if valid > 0.5 and 0.0 <= (t - df_t) <= DIRECT_FORCE_STALE_S:
                df_fx, df_fy, df_fz = df_vals
                df_valid = 1.0

        self._control.write(
            [t]
            + pos
            + quat
            + (self._setpoint or [0.0] * 7)
            + duty
            + [0.0] * (schema.N_FANS - len(duty))
            + (self._wrench or [0.0] * 6)
            + [df_fx, df_fy, df_fz, df_valid]
        )
        self._direct_force.write([t, df_fx, df_fy, df_fz, df_valid, self._control_mode])

        if self._look_at_writer is not None:
            mount = self._cam_offset.get() if self._cam_offset is not None else None
            if mount is not None:
                cam_p, cam_q = compose_pose(pos, quat, *mount)
                if self._tgt_tf is not None:
                    tgt_pose = self._tgt_tf.get_pose()
                    if tgt_pose is not None:
                        tgt_p = tgt_pose[0]
                        tgt_valid = 1.0
                    else:
                        tgt_p = [math.nan, math.nan, math.nan]
                        tgt_valid = 0.0
                elif self._look_at_pos is not None:
                    tgt_p = self._look_at_pos
                    tgt_valid = 1.0
                else:
                    tgt_p = [math.nan, math.nan, math.nan]
                    tgt_valid = 0.0
                self._look_at_writer.write([t] + cam_p + cam_q + tgt_p + [tgt_valid])

    def stop(self):
        self._executor.shutdown()
        self._thread.join(timeout=2.0)
        self._node.destroy_node()
        for out in (self._control, self._direct_force, self._world, self._humans):
            out.close()
        if self._look_at_writer is not None:
            self._look_at_writer.close()
        self._log.close()
        self._replan_log.close()
        if self._occupied:
            np.savez_compressed(
                os.path.join(self._out_dir, DEPTH_OCCUPIED_FILE),
                sim_time=np.array([t for t, _ in self._occupied]),
                counts=np.array([len(c) for _, c in self._occupied]),
                cells=np.concatenate([c for _, c in self._occupied]),
                cell_size=np.float32(self.occupied_cell_size),
            )
        if self._global_route:
            route = CsvWriter(
                os.path.join(self._out_dir, schema.GLOBAL_ROUTE_CSV), schema.GLOBAL_ROUTE_COLUMNS
            )
            for row in self._global_route:
                route.write(row)
            route.close()

#!/usr/bin/env python3
"""One-shot move_to verification: drives a real move_to goal (CtlCommandActionClient)
while recording everything relevant, event-driven (TF, `/gnc/trajectory_setpoint`,
`/gnc/checkpoints`, `/ctl/wrench_correction`, `/ctl/wrench_achieved`, `/ctl/duty`, and every published
global/local path preview `/gnc/trajectory_path_speed(_local)`), then computes and prints a
single tracking-quality report -- position/attitude tracking error, fan-duty
saturation, wrench desired-vs-achieved, and final arrival accuracy -- without
needing a separate script per metric or manual CSV post-processing.

Supersedes running `move_to_wrench_duty_trace.py` +
`measure_position_tracking_error.py` + `measure_attitude_tracking_error.py`
separately: those each recorded/measured one slice of this (see
tools/gazebo/README.md); this merges event-driven multi-topic recording
(no dropped samples under CPU load) with all four topics from `move_to_wrench_duty_trace.py`
(`/ctl/wrench_achieved` included) plus the actual error computation
(position/attitude vs setpoint) that neither of those scripts did.

Works with any `guidance.trajectory_tracking_mode` value (``static_toppra``,
``static_minco``, ``static_min_snap``, ``replan_minco``) -- pass
`--set-mode` to set it first, or leave whatever is already configured.

Also works against the JAXA move function (``/ctl/command_ros2``, goal frame
``dock_body``): pass ``--action-name /ctl/command_ros2 --reference-frame dock_body``
(run ``location_broadcaster`` so the location frames exist). The JAXA side publishes
no reference trajectory, so the setpoint-based tracking error reads "no samples";
the straight-line section below is what compares both stacks. All recorded poses
and the CSVs are then expressed in ``--reference-frame``.

Straight-line section (printed for every run): the line runs from the position at
goal send to the target. Lateral deviation is the distance from that line (and
from the line to the *measured* final position, which removes a constant offset
between the controller's pose and the TF ``body``). Motion time runs from the
first move beyond ``--move-threshold-mm`` to the last time the position was
farther than ``--settle-tol-mm`` from its final value; "reached" is the final
position error against the target within ``--reach-tol-mm``.

Optional look-at evaluation (enabled only when ``--look-at-frame`` is given):
records synchronized measured camera TF (``cameraF_link`` for ``main`` or
``cameraL_link`` for ``stereo``) and target TF over the active goal window,
reports pointing error / FOV retention statistics, and writes
``<tag>_look_at.csv``, ``metrics.json``, and ``tracked_trajectory.npz`` under
``--out-dir``. Pass ``--save-snapshots`` to additionally capture raw camera
images and per-frame metadata on start/distance/angle/end triggers.

Usage:
    python3 tools/gazebo/move_to_full_analysis.py nav_entry
    python3 tools/gazebo/move_to_full_analysis.py nav_entry --set-mode static_minco --out-dir /tmp/trace --tag run1
    python3 tools/gazebo/move_to_full_analysis.py jaxa_paper_goal --action-name /ctl/command_ros2 --reference-frame dock_body
    python3 tools/gazebo/move_to_full_analysis.py nav_entry --look-at-frame laptop --look-at-camera main --save-snapshots

Tracking error is split by phase: ``trajectory`` samples are compared with the
nearest-in-time `/gnc/trajectory_setpoint`; ``align`` samples (the latest
reference received is a `/gnc/checkpoints` hold, i.e. pre_align/
align_at_arrival) are compared with that checkpoint instead -- the aligner
never updates the setpoint topic, so comparing against it would report the
stale trajectory attitude.

`--timeout-sec` bounds the wait for the goal result in sim time; on expiry
the goal is canceled and whatever was recorded is analyzed.

Raw per-topic CSVs are still written to `--out-dir` (tf/setpoint/checkpoint/
wrench/wrench_achieved/duty/tracking_error/global_path/local_path) for deeper inspection, but are
written even on Ctrl-C/exception (not only on clean completion).
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np
import rclpy
import rclpy.duration
import rclpy.time
import tf2_ros
from geometry_msgs.msg import PoseArray, WrenchStamped
from rcl_interfaces.msg import Parameter as ParameterMsg
from rcl_interfaces.msg import ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import Image as ImageMsg
from std_msgs.msg import Float64MultiArray
from tf2_msgs.msg import TFMessage
from tf2_ros import ConnectivityException, ExtrapolationException, LookupException
from trajectory_msgs.msg import MultiDOFJointTrajectory
from visualization_msgs.msg import Marker

from sobits_intball2_gnc.control.utils.quat_math import quat_conj, quat_mul
from sobits_intball2_gnc.guidance.evaluation.look_at_metrics import (
    CAMERA_LINK_FRAMES,
    DEFAULT_HALF_FOV_DEG,
    SnapshotTrigger,
    compute_pointing_error_deg,
    evaluate_look_at,
    resolve_camera_link_frame,
)
from sobits_intball2_gnc.guidance.move_to import resolve_location
from sobits_intball2_gnc.guidance.ros.ctl_command_action_client import (
    ACTION_NAME,
    CtlCommandActionClient,
)

REFERENCE_FRAME = "iss_body"
STATIC_QOS = QoSProfile(
    depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.RELIABLE,
)
TARGET_FRAME = "body"
GUIDANCE_NODE = "guidance_node"
DUTY_SATURATION_THRESHOLD = 0.99
PHASE_TRAJECTORY = "trajectory"
PHASE_ALIGN = "align"
DEFAULT_SNAPSHOT_TOPICS = {
    "main": "/camera_main/image_raw",
    "stereo": "/camera_left/image_raw",
}

_NO_WAIT = rclpy.duration.Duration(seconds=0)

# Matches the actual publishers' QoS (a RELIABLE reader on a BEST_EFFORT /tf
# publisher would silently receive nothing at all).
TF_QOS = QoSProfile(
    depth=200, durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.BEST_EFFORT,
)
RELIABLE_QOS = QoSProfile(
    depth=200, durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.RELIABLE,
)
# SpeedPathPublisher is transient-local; a volatile reader would still work, but
# depth must cover a burst of replans between spins.
PATH_QOS = QoSProfile(
    depth=50, durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.RELIABLE,
)


def geodesic_angle_deg(q_a, q_b):
    """Quaternion geodesic angle [deg] between two [x,y,z,w] orientations."""
    qe = quat_mul(quat_conj(np.asarray(q_a)), np.asarray(q_b))
    w = float(np.clip(abs(qe[3]), 0.0, 1.0))
    return np.degrees(2.0 * np.arccos(w))


def resolve_snapshot_topic(camera, override_topic=""):
    """Resolve camera image topic for snapshot capture."""
    if override_topic:
        return override_topic
    return DEFAULT_SNAPSHOT_TOPICS.get(camera, DEFAULT_SNAPSHOT_TOPICS["main"])


def _ros_image_to_rgb_or_gray(msg):
    """Convert a ``sensor_msgs/Image`` to a uint8 NumPy array (H, W) or (H, W, 3)."""
    encoding = (msg.encoding or "").lower()
    height, width = int(msg.height), int(msg.width)
    if height <= 0 or width <= 0:
        return None
    buf = bytes(msg.data)
    if encoding in ("rgb8", "8uc3"):
        arr = np.frombuffer(buf, dtype=np.uint8)
        row_bytes = max(int(msg.step), width * 3)
        arr = arr[: height * row_bytes].reshape(height, row_bytes)[:, : width * 3]
        return arr.reshape(height, width, 3)
    if encoding == "bgr8":
        arr = np.frombuffer(buf, dtype=np.uint8)
        row_bytes = max(int(msg.step), width * 3)
        arr = arr[: height * row_bytes].reshape(height, row_bytes)[:, : width * 3]
        return arr.reshape(height, width, 3)[:, :, ::-1].copy()
    if encoding in ("rgba8", "8uc4"):
        arr = np.frombuffer(buf, dtype=np.uint8)
        row_bytes = max(int(msg.step), width * 4)
        arr = arr[: height * row_bytes].reshape(height, row_bytes)[:, : width * 4]
        return arr.reshape(height, width, 4)[:, :, :3].copy()
    if encoding == "bgra8":
        arr = np.frombuffer(buf, dtype=np.uint8)
        row_bytes = max(int(msg.step), width * 4)
        arr = arr[: height * row_bytes].reshape(height, row_bytes)[:, : width * 4]
        return arr.reshape(height, width, 4)[:, :, 2::-1].copy()
    if encoding in ("mono8", "8uc1"):
        arr = np.frombuffer(buf, dtype=np.uint8)
        row_bytes = max(int(msg.step), width)
        arr = arr[: height * row_bytes].reshape(height, row_bytes)[:, :width]
        return arr.copy()
    if encoding in ("mono16", "16uc1"):
        arr = np.frombuffer(buf, dtype=np.uint16)
        row_px = max(int(msg.step) // 2, width)
        arr = arr[: height * row_px].reshape(height, row_px)[:, :width]
        return (arr >> 8).astype(np.uint8)
    return None


def _save_image_safe(img_array, base_path):
    """Save a uint8 image array to PNG (PIL/cv2) or pure-Python PPM/PGM fallback.

    Returns the written filename (basename) or ``None`` if saving failed.
    Never raises.
    """
    if img_array is None:
        return None
    try:
        from PIL import Image as PilImage  # type: ignore

        out_path = base_path + ".png"
        PilImage.fromarray(img_array).save(out_path)
        return os.path.basename(out_path)
    except Exception:  # noqa: BLE001
        pass

    try:
        import cv2  # type: ignore

        out_path = base_path + ".png"
        to_write = img_array[:, :, ::-1] if img_array.ndim == 3 else img_array
        if cv2.imwrite(out_path, to_write):
            return os.path.basename(out_path)
    except Exception:  # noqa: BLE001
        pass

    try:
        if img_array.ndim == 3 and img_array.shape[2] == 3:
            out_path = base_path + ".ppm"
            h, w, _ = img_array.shape
            with open(out_path, "wb") as f:
                f.write(("P6\n%d %d\n255\n" % (w, h)).encode("ascii"))
                f.write(np.ascontiguousarray(img_array, dtype=np.uint8).tobytes())
            return os.path.basename(out_path)
        if img_array.ndim == 2:
            out_path = base_path + ".pgm"
            h, w = img_array.shape
            with open(out_path, "wb") as f:
                f.write(("P5\n%d %d\n255\n" % (w, h)).encode("ascii"))
                f.write(np.ascontiguousarray(img_array, dtype=np.uint8).tobytes())
            return os.path.basename(out_path)
    except Exception:  # noqa: BLE001
        pass
    return None


class SnapshotRecorder:
    """Captures raw camera images and metadata JSON on ``SnapshotTrigger`` events."""

    def __init__(
        self,
        node,
        topic,
        out_dir,
        tag,
        camera,
        camera_frame,
        target_frame,
        dist_m=0.4,
        angle_deg=20.0,
    ):
        self._node = node
        self.topic = topic
        self.snapshot_dir = os.path.join(out_dir, "%s_snapshots" % tag)
        self.camera = camera
        self.camera_frame = camera_frame
        self.target_frame = target_frame
        self.trigger = SnapshotTrigger(dist_m=dist_m, angle_deg=angle_deg)
        self._latest_image = None
        self._latest_image_stamp = None
        self.records = []
        os.makedirs(self.snapshot_dir, exist_ok=True)
        node.create_subscription(
            ImageMsg, topic, self._on_image, qos_profile_sensor_data
        )

    def _on_image(self, msg):
        self._latest_image = msg
        self._latest_image_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def maybe_capture(
        self,
        t_sim,
        cam_pos,
        cam_quat,
        target_pos,
        target_valid,
        *,
        is_start=False,
        is_end=False,
    ):
        reason = self.trigger.should_capture(
            cam_pos, cam_quat, is_start=is_start, is_end=is_end
        )
        if reason is None:
            return None

        if target_valid:
            theta_err = compute_pointing_error_deg(cam_pos, cam_quat, target_pos)
            theta_err_json = float(theta_err) if math.isfinite(theta_err) else None
        else:
            theta_err_json = None

        idx = len(self.records)
        safe_reason = reason.replace("+", "_")
        stem = "snap_%04d_%s" % (idx, safe_reason)
        base_path = os.path.join(self.snapshot_dir, stem)

        image_file = None
        if self._latest_image is not None:
            try:
                img_arr = _ros_image_to_rgb_or_gray(self._latest_image)
                image_file = _save_image_safe(img_arr, base_path)
            except Exception as exc:  # noqa: BLE001
                self._node.get_logger().warning(
                    "[move_to_full_analysis] snapshot image save failed: %r" % (exc,)
                )

        meta = {
            "index": idx,
            "t": float(t_sim),
            "cumulative_dist_m": float(self.trigger.cumulative_dist_m),
            "theta_err_deg": theta_err_json,
            "trigger_reason": reason,
            "camera": self.camera,
            "camera_frame": self.camera_frame,
            "target_frame": self.target_frame,
            "image_topic": self.topic,
            "image_file": image_file,
            "image_available": image_file is not None,
            "image_stamp": self._latest_image_stamp,
        }
        try:
            with open(base_path + ".json", "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
        except Exception as exc:  # noqa: BLE001
            self._node.get_logger().warning(
                "[move_to_full_analysis] snapshot metadata save failed: %r" % (exc,)
            )
        self.records.append(meta)
        return meta


class TfRawRecorder:
    """Records every distinct ``reference_frame <- body`` TF sample, event-driven.

    Owns its own ``tf2_ros.Buffer`` (not ``TfClient``'s -- sharing a buffer
    via a second subscription would race the read against the write for the
    same incoming message).

    A reference frame other than ``iss_body`` (JAXA's ``dock_body``) is a
    static transform, so ``/tf_static`` is read too -- but only that frame's
    own transform: ``/tf_static`` also holds a frozen identity for ``iss_body``
    and ``body`` that would shadow the real pose.
    """

    def __init__(self, node, reference_frame=REFERENCE_FRAME):
        self._buffer = tf2_ros.Buffer()
        self._reference_frame = reference_frame
        self._last_stamp = None
        self.rows = []  # (t_sim, px, py, pz, qx, qy, qz, qw)
        node.create_subscription(TFMessage, "/tf", self._on_tf, TF_QOS)
        if reference_frame != REFERENCE_FRAME:
            node.create_subscription(TFMessage, "/tf_static", self._on_tf_static, STATIC_QOS)

    def _on_tf_static(self, msg):
        for transform in msg.transforms:
            if transform.child_frame_id == self._reference_frame:
                self._buffer.set_transform_static(transform, "move_to_full_analysis")

    def _on_tf(self, msg):
        for transform in msg.transforms:
            self._buffer.set_transform(transform, "move_to_full_analysis")
        try:
            t = self._buffer.lookup_transform(
                self._reference_frame, TARGET_FRAME, rclpy.time.Time(), timeout=_NO_WAIT
            )
        except (LookupException, ConnectivityException, ExtrapolationException):
            return
        stamp = t.header.stamp.sec + t.header.stamp.nanosec * 1e-9
        if stamp == self._last_stamp:
            return
        self._last_stamp = stamp
        tr, q = t.transform.translation, t.transform.rotation
        self.rows.append((stamp, tr.x, tr.y, tr.z, q.x, q.y, q.z, q.w))


class LookAtTfRecorder:
    """Records synchronized camera TF and look-at target TF in ``reference_frame``.

    Uses its own ``tf2_ros.Buffer`` and reads ``/tf_static`` for camera link
    offsets and static target frames while skipping frozen ``body`` identity
    transforms on ``/tf_static``. When target TF is unavailable at the camera
    timestamp, records ``target_valid=0`` and ``NaN`` (never reusing stale
    target poses).
    """

    def __init__(
        self,
        node,
        reference_frame,
        camera_frame,
        target_frame,
        snapshot_recorder=None,
    ):
        self._buffer = tf2_ros.Buffer()
        self._reference_frame = reference_frame
        self._camera_frame = camera_frame
        self._target_frame = target_frame
        self._snapshot_recorder = snapshot_recorder
        self._last_stamp = None
        self._active = False
        self._captured_start = False
        # (t_sim, cx, cy, cz, qx, qy, qz, qw, tx, ty, tz, target_valid)
        self.rows = []
        node.create_subscription(TFMessage, "/tf_static", self._on_tf_static, STATIC_QOS)
        node.create_subscription(TFMessage, "/tf", self._on_tf, TF_QOS)

    def set_active(self, active):
        self._active = bool(active)

    def capture_end_snapshot(self):
        if self._snapshot_recorder is None or not self.rows:
            return
        last = self.rows[-1]
        self._snapshot_recorder.maybe_capture(
            last[0],
            last[1:4],
            last[4:8],
            last[8:11],
            bool(last[11]),
            is_end=True,
        )

    def _on_tf_static(self, msg):
        for transform in msg.transforms:
            if transform.child_frame_id == TARGET_FRAME:
                continue
            self._buffer.set_transform_static(transform, "move_to_full_analysis_look_at")

    def _on_tf(self, msg):
        for transform in msg.transforms:
            self._buffer.set_transform(transform, "move_to_full_analysis_look_at")
        try:
            t_cam = self._buffer.lookup_transform(
                self._reference_frame, self._camera_frame, rclpy.time.Time(), timeout=_NO_WAIT
            )
        except (LookupException, ConnectivityException, ExtrapolationException):
            return
        stamp = t_cam.header.stamp.sec + t_cam.header.stamp.nanosec * 1e-9
        if stamp == self._last_stamp:
            return
        self._last_stamp = stamp

        cam_tr = t_cam.transform.translation
        cam_q = t_cam.transform.rotation
        lookup_time = rclpy.time.Time.from_msg(t_cam.header.stamp)
        try:
            t_tgt = self._buffer.lookup_transform(
                self._reference_frame, self._target_frame, lookup_time, timeout=_NO_WAIT
            )
            tgt_tr = t_tgt.transform.translation
            tx, ty, tz = float(tgt_tr.x), float(tgt_tr.y), float(tgt_tr.z)
            target_valid = 1
        except (LookupException, ConnectivityException, ExtrapolationException):
            tx, ty, tz = math.nan, math.nan, math.nan
            target_valid = 0

        row = (
            stamp,
            float(cam_tr.x),
            float(cam_tr.y),
            float(cam_tr.z),
            float(cam_q.x),
            float(cam_q.y),
            float(cam_q.z),
            float(cam_q.w),
            tx,
            ty,
            tz,
            target_valid,
        )
        self.rows.append(row)

        if self._active and self._snapshot_recorder is not None:
            is_start = not self._captured_start
            meta = self._snapshot_recorder.maybe_capture(
                stamp,
                row[1:4],
                row[4:8],
                row[8:11],
                bool(target_valid),
                is_start=is_start,
            )
            if meta is not None and is_start:
                self._captured_start = True


class SetpointRawRecorder:
    """Records every ``/gnc/trajectory_setpoint`` message, in arrival order."""

    def __init__(self, node):
        self.rows = []  # (t_sim, px,py,pz, qx,qy,qz,qw)
        node.create_subscription(
            MultiDOFJointTrajectory, "/gnc/trajectory_setpoint", self._on_msg, RELIABLE_QOS
        )

    def _on_msg(self, msg):
        if not msg.points:
            return
        point = msg.points[0]
        tr = point.transforms[0].translation
        q = point.transforms[0].rotation
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.rows.append((stamp, tr.x, tr.y, tr.z, q.x, q.y, q.z, q.w))


class CheckpointRecorder:
    """Records every ``/gnc/checkpoints`` hold target (first pose only --
    Guidance always publishes a single-pose array)."""

    def __init__(self, node):
        self.rows = []  # (t_sim, px,py,pz, qx,qy,qz,qw)
        node.create_subscription(PoseArray, "/gnc/checkpoints", self._on_msg, RELIABLE_QOS)

    def _on_msg(self, msg):
        if not msg.poses:
            return
        pose = msg.poses[0]
        tr, q = pose.position, pose.orientation
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.rows.append((stamp, tr.x, tr.y, tr.z, q.x, q.y, q.z, q.w))


class PathRecorder:
    """Records every speed-path preview (a ``LINE_STRIP`` marker) as numbered paths,
    so the planned shape (not just the sampled setpoint) can be inspected afterwards."""

    def __init__(self, node, topic):
        self.rows = []  # (t_sim, path_id, point_idx, x, y, z)
        self._count = 0
        node.create_subscription(Marker, topic, self._on_msg, PATH_QOS)

    def _on_msg(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        for i, pt in enumerate(msg.points):
            self.rows.append((stamp, self._count, i, pt.x, pt.y, pt.z))
        self._count += 1


class WrenchRecorder:
    """Records ``/ctl/wrench_correction`` (desired) or ``/ctl/wrench_achieved``
    (event-driven, whichever topic it's pointed at)."""

    def __init__(self, node, topic):
        self.rows = []  # (t_sim, fx, fy, fz, tx, ty, tz)
        node.create_subscription(WrenchStamped, topic, self._on_msg, RELIABLE_QOS)

    def _on_msg(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        f, t = msg.wrench.force, msg.wrench.torque
        self.rows.append((stamp, f.x, f.y, f.z, t.x, t.y, t.z))


class DutyRecorder:
    """Records ``/ctl/duty`` (per-fan duty, ``[0, 1]``) -- no header/stamp on
    ``Float64MultiArray``, so timestamped on reception with the node's own
    (sim-time) clock instead."""

    def __init__(self, node):
        self._node = node
        self.rows = []  # (t_sim, duty0, ..., dutyN)
        node.create_subscription(Float64MultiArray, "/ctl/duty", self._on_msg, RELIABLE_QOS)

    def _on_msg(self, msg):
        t = self._node.get_clock().now().nanoseconds * 1e-9
        self.rows.append((t,) + tuple(msg.data))


def set_tracking_mode(node, mode):
    client = node.create_client(SetParameters, f"/{GUIDANCE_NODE}/set_parameters")
    if not client.wait_for_service(timeout_sec=5.0):
        node.get_logger().error(
            "[move_to_full_analysis] /guidance_node/set_parameters unavailable "
            "-- is guidance_node running?"
        )
        return False
    value = ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=mode)
    req = SetParameters.Request(
        parameters=[ParameterMsg(name="guidance.trajectory_tracking_mode", value=value)]
    )
    future = client.call_async(req)
    rclpy.spin_until_future_complete(node, future, timeout_sec=5.0)
    result = future.result()
    ok = result is not None and result.results and result.results[0].successful
    if not ok:
        reason = result.results[0].reason if result and result.results else "no response"
        node.get_logger().error(
            "[move_to_full_analysis] failed to set trajectory_tracking_mode=%s (%s)"
            % (mode, reason)
        )
    return ok


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def tracking_errors(tf_rows, sp_rows, cp_rows):
    """For each TF sample, pick the reference the controller is following
    and compute position/attitude error against it: the latest checkpoint if
    it arrived after the latest setpoint (align phase), otherwise the
    nearest-in-time setpoint. TF samples before the first reference are
    skipped. All lists are time-ordered; O(n)."""
    rows = []
    n_sp, n_cp = len(sp_rows), len(cp_rows)
    j = 0            # nearest setpoint
    sp_before = -1   # latest setpoint with stamp <= t
    cp_before = -1   # latest checkpoint with stamp <= t
    for tf_row in tf_rows:
        t = tf_row[0]
        while j + 1 < n_sp and abs(sp_rows[j + 1][0] - t) <= abs(sp_rows[j][0] - t):
            j += 1
        while sp_before + 1 < n_sp and sp_rows[sp_before + 1][0] <= t:
            sp_before += 1
        while cp_before + 1 < n_cp and cp_rows[cp_before + 1][0] <= t:
            cp_before += 1
        # Before Guidance's first reference the vehicle holds a target this
        # script never saw; the nearest future setpoint is not it.
        if sp_before < 0 and cp_before < 0:
            continue
        in_align = cp_before >= 0 and (
            sp_before < 0 or cp_rows[cp_before][0] > sp_rows[sp_before][0]
        )
        if in_align:
            phase, ref_row = PHASE_ALIGN, cp_rows[cp_before]
        elif n_sp > 0:
            phase, ref_row = PHASE_TRAJECTORY, sp_rows[j]
        else:
            continue
        pos_err_m = float(np.linalg.norm(np.array(tf_row[1:4]) - np.array(ref_row[1:4])))
        att_err_deg = geodesic_angle_deg(ref_row[4:8], tf_row[4:8])
        rows.append((t, phase, pos_err_m, att_err_deg))
    return rows


def straight_line_metrics(tf_rows, t_send, target_pos, t_result=None,
                          move_threshold_m=0.005, settle_tol_m=0.010, reach_tol_m=0.050):
    """Return straight-line metrics from the TF samples, or None without samples.

    ``tf_rows``: ``(t, px, py, pz, ...)`` in time order. The start is the last
    sample at or before ``t_send`` (the first sample if none). Lateral deviation
    is the perpendicular distance to the line start->``target_pos`` and to the
    line start->measured final position. Motion time runs from the first sample
    farther than ``move_threshold_m`` from the start to the last sample farther
    than ``settle_tol_m`` from the final position (``None`` if it never moved).
    """
    if len(tf_rows) < 2:
        return None
    t = np.array([r[0] for r in tf_rows])
    p = np.array([r[1:4] for r in tf_rows], dtype=float)
    i0 = max(int(np.searchsorted(t, t_send, side="right")) - 1, 0)
    t, p = t[i0:], p[i0:]
    start, final = p[0], p[-1]
    target = np.asarray(target_pos, dtype=float)

    def lateral(end):
        direction = end - start
        length = float(np.linalg.norm(direction))
        if length < 1e-9:
            return None
        direction = direction / length
        rel = p - start
        return np.linalg.norm(rel - np.outer(rel @ direction, direction), axis=1)

    moved = np.where(np.linalg.norm(p - start, axis=1) > move_threshold_m)[0]
    out = {
        "line_length_m": float(np.linalg.norm(target - start)),
        "travelled_m": float(np.linalg.norm(final - start)),
        "lateral_target_m": lateral(target),
        "lateral_final_m": lateral(final),
        "final_error_m": float(np.linalg.norm(final - target)),
        "reached": bool(np.linalg.norm(final - target) <= reach_tol_m),
        "action_time_s": None if t_result is None else float(t_result - t_send),
        "motion_time_s": None,
    }
    if moved.size:
        t_move = float(t[moved[0]])
        unsettled = np.where(np.linalg.norm(p - final, axis=1) > settle_tol_m)[0]
        t_settle = float(t[unsettled[-1]]) if unsettled.size else t_move
        out["motion_time_s"] = max(t_settle - t_move, 0.0)
    return out


def summarize(label, values, unit, fmt="%.3f"):
    if not values:
        print("  %s: no samples" % label)
        return
    print(
        ("  %s: max=" + fmt + "%s mean=" + fmt + "%s final=" + fmt + "%s (n=%d)")
        % (label, max(values), unit, sum(values) / len(values), unit, values[-1], unit, len(values))
    )


def _stats_dict(values):
    if not values:
        return None
    return {
        "count": len(values),
        "max": float(max(values)),
        "mean": float(sum(values) / len(values)),
        "final": float(values[-1]),
    }


def build_arg_parser():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("location_name", help="destination TF frame name (maps/iss_location.yaml)")
    ap.add_argument("--set-mode", default=None,
                     help="set guidance.trajectory_tracking_mode before sending the goal "
                          "(any value the node accepts: static/static_minco/"
                          "replan_minco); default: leave as-is")
    ap.add_argument("--action-name", default=ACTION_NAME,
                     help="action server to send the goal to (default: %(default)s; "
                          "JAXA move function: /ctl/command_ros2)")
    ap.add_argument("--reference-frame", default=REFERENCE_FRAME,
                     help="frame the goal and the recorded poses are expressed in "
                          "(default: %(default)s; JAXA: dock_body)")
    ap.add_argument("--move-threshold-mm", type=float, default=5.0,
                     help="motion starts when the position leaves the start by this much")
    ap.add_argument("--settle-tol-mm", type=float, default=10.0,
                     help="motion ends at the last sample farther than this from the final position")
    ap.add_argument("--reach-tol-mm", type=float, default=50.0,
                     help="'reached' when the final position error to the target is within this")
    ap.add_argument("--out-dir", default="/tmp/move_to_full_analysis")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--timeout-sec", type=float, default=90.0,
                     help="sim-time limit on the goal result; the goal is canceled on expiry")
    ap.add_argument("--look-at-frame", default="",
                     help="optional target TF frame for look-at pointing evaluation "
                          "(disabled when empty)")
    ap.add_argument("--look-at-camera", choices=sorted(CAMERA_LINK_FRAMES.keys()),
                     default="main",
                     help="camera for look-at evaluation (default: %(default)s)")
    ap.add_argument("--half-fov-deg", type=float, default=DEFAULT_HALF_FOV_DEG,
                     help="half-FOV threshold in degrees for FOV retention (default: %(default)s)")
    ap.add_argument("--save-snapshots", action="store_true", default=False,
                     help="capture raw camera snapshots and metadata on start/distance/angle/end "
                          "(requires --look-at-frame and --out-dir; default: False)")
    ap.add_argument("--snapshot-dist-m", type=float, default=0.4,
                     help="distance trigger threshold [m] for camera snapshots (default: %(default)s)")
    ap.add_argument("--snapshot-angle-deg", type=float, default=20.0,
                     help="rotation angle trigger threshold [deg] for camera snapshots "
                          "(default: %(default)s)")
    ap.add_argument("--snapshot-topic", type=str, default="",
                     help="camera image topic for snapshots (default: auto by --look-at-camera)")
    return ap


def main(argv=None):
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)

    rclpy.init()
    node = Node("move_to_full_analysis")
    node.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])

    tf_rec = TfRawRecorder(node, args.reference_frame)
    sp_rec = SetpointRawRecorder(node)
    cp_rec = CheckpointRecorder(node)
    wrench_rec = WrenchRecorder(node, "/ctl/wrench_correction")
    wrench_achieved_rec = WrenchRecorder(node, "/ctl/wrench_achieved")
    duty_rec = DutyRecorder(node)
    global_path_rec = PathRecorder(node, "/gnc/trajectory_path_speed")
    local_path_rec = PathRecorder(node, "/gnc/trajectory_path_speed_local")
    move_client = CtlCommandActionClient(node, args.action_name, args.reference_frame)

    look_at_enabled = bool(args.look_at_frame)
    look_at_rec = None
    snapshot_rec = None
    cam_frame = None
    if look_at_enabled:
        cam_frame = resolve_camera_link_frame(args.look_at_camera)
        if args.save_snapshots and args.out_dir:
            snap_topic = resolve_snapshot_topic(args.look_at_camera, args.snapshot_topic)
            snapshot_rec = SnapshotRecorder(
                node,
                topic=snap_topic,
                out_dir=args.out_dir,
                tag=args.tag,
                camera=args.look_at_camera,
                camera_frame=cam_frame,
                target_frame=args.look_at_frame,
                dist_m=args.snapshot_dist_m,
                angle_deg=args.snapshot_angle_deg,
            )
        look_at_rec = LookAtTfRecorder(
            node,
            reference_frame=args.reference_frame,
            camera_frame=cam_frame,
            target_frame=args.look_at_frame,
            snapshot_recorder=snapshot_rec,
        )

    if args.set_mode is not None:
        if not set_tracking_mode(node, args.set_mode):
            node.destroy_node()
            rclpy.shutdown()
            return 1

    resolved = resolve_location(node, args.location_name, args.reference_frame)
    if resolved is None:
        print("could not resolve '%s' via TF" % args.location_name)
        node.destroy_node()
        rclpy.shutdown()
        return 1
    target_pos, target_quat = resolved
    print("resolved %s -> pos=%s quat=%s, sending goal..." % (args.location_name, target_pos, target_quat))

    result = None
    t_result = None
    t_send = node.get_clock().now().nanoseconds * 1e-9
    if look_at_rec is not None:
        look_at_rec.set_active(True)
    try:
        result = move_client.send_goal(
            target_pos, target_quat, result_timeout_sec=args.timeout_sec
        )
        t_result = node.get_clock().now().nanoseconds * 1e-9
    except KeyboardInterrupt:
        print("interrupted -- analyzing whatever was recorded so far")
    except Exception as exc:  # noqa: BLE001 -- still want the analysis below
        print("send_goal raised %r -- analyzing whatever was recorded so far" % exc)
    t_end = t_result if t_result is not None else node.get_clock().now().nanoseconds * 1e-9
    if look_at_rec is not None:
        look_at_rec.set_active(False)
        look_at_rec.capture_end_snapshot()

    # --- write raw per-topic CSVs (even on interrupt/exception above) ---
    write_csv(os.path.join(args.out_dir, "%s_tf.csv" % args.tag),
              ["t_sim", "px", "py", "pz", "qx", "qy", "qz", "qw"], tf_rec.rows)
    write_csv(os.path.join(args.out_dir, "%s_setpoint.csv" % args.tag),
              ["t_sim", "px", "py", "pz", "qx", "qy", "qz", "qw"], sp_rec.rows)
    write_csv(os.path.join(args.out_dir, "%s_checkpoint.csv" % args.tag),
              ["t_sim", "px", "py", "pz", "qx", "qy", "qz", "qw"], cp_rec.rows)
    write_csv(os.path.join(args.out_dir, "%s_wrench.csv" % args.tag),
              ["t_sim", "fx", "fy", "fz", "tx", "ty", "tz"], wrench_rec.rows)
    write_csv(os.path.join(args.out_dir, "%s_wrench_achieved.csv" % args.tag),
              ["t_sim", "fx", "fy", "fz", "tx", "ty", "tz"], wrench_achieved_rec.rows)
    for name, rec in (("global_path", global_path_rec), ("local_path", local_path_rec)):
        write_csv(os.path.join(args.out_dir, "%s_%s.csv" % (args.tag, name)),
                  ["t_sim", "path_id", "point_idx", "px", "py", "pz"], rec.rows)
    n_fans = (len(duty_rec.rows[0]) - 1) if duty_rec.rows else 8
    write_csv(os.path.join(args.out_dir, "%s_duty.csv" % args.tag),
              ["t_sim"] + ["duty%d" % i for i in range(n_fans)], duty_rec.rows)

    tracking_rows = tracking_errors(tf_rec.rows, sp_rec.rows, cp_rec.rows)
    write_csv(os.path.join(args.out_dir, "%s_tracking_error.csv" % args.tag),
              ["t_sim", "phase", "pos_error_m", "attitude_error_deg"], tracking_rows)

    # --- report ---
    print()
    print("=== move_to_full_analysis report: %s -> %s ===" % (args.location_name, args.tag))
    print("goal result: %s" % ("None (no result)" if result is None else "type=%d" % result.type))
    print()
    tracking_summary = {}
    for phase, title in (
        (PHASE_TRAJECTORY, "trajectory tracking error (TF vs /gnc/trajectory_setpoint, nearest-time matched):"),
        (PHASE_ALIGN, "align hold error (TF vs latest /gnc/checkpoints, pre_align/align_at_arrival):"),
    ):
        phase_rows = [r for r in tracking_rows if r[1] == phase]
        print(title)
        pos_mm = [r[2] * 1000 for r in phase_rows]
        att_deg = [r[3] for r in phase_rows]
        summarize("position error", pos_mm, "mm", fmt="%.1f")
        summarize("attitude error", att_deg, "deg")
        tracking_summary[phase] = {
            "position_error_mm": _stats_dict(pos_mm),
            "attitude_error_deg": _stats_dict(att_deg),
        }
        print()

    duty_summary = None
    if duty_rec.rows:
        duty_values = [row[1:] for row in duty_rec.rows]
        max_duty_per_sample = [max(row) for row in duty_values]
        n_saturated = sum(1 for m in max_duty_per_sample if m >= DUTY_SATURATION_THRESHOLD)
        sat_pct = 100.0 * n_saturated / len(max_duty_per_sample)
        print("fan duty (%d fans, saturation threshold=%.2f):" % (n_fans, DUTY_SATURATION_THRESHOLD))
        print("  max duty overall=%.3f, samples saturated=%d/%d (%.1f%%)"
              % (max(max_duty_per_sample), n_saturated, len(max_duty_per_sample), sat_pct))
        duty_summary = {
            "n_fans": n_fans,
            "saturation_threshold": DUTY_SATURATION_THRESHOLD,
            "max_duty": float(max(max_duty_per_sample)),
            "saturated_samples": n_saturated,
            "total_samples": len(max_duty_per_sample),
            "saturation_pct": float(sat_pct),
        }
    else:
        print("fan duty: no samples")
    print()

    wrench_summary = {}
    if wrench_rec.rows:
        force_norms = [float(np.linalg.norm(r[1:4])) for r in wrench_rec.rows]
        torque_norms = [float(np.linalg.norm(r[4:7])) for r in wrench_rec.rows]
        print("commanded wrench (desired, before fan allocation):")
        summarize("|force|", force_norms, "N")
        summarize("|torque|", torque_norms, "Nm")
        wrench_summary["desired"] = {
            "force_norm_n": _stats_dict(force_norms),
            "torque_norm_nm": _stats_dict(torque_norms),
        }
    else:
        print("commanded wrench: no samples")
    if wrench_achieved_rec.rows:
        force_norms_ach = [float(np.linalg.norm(r[1:4])) for r in wrench_achieved_rec.rows]
        torque_norms_ach = [float(np.linalg.norm(r[4:7])) for r in wrench_achieved_rec.rows]
        summarize("|force| achieved", force_norms_ach, "N")
        summarize("|torque| achieved", torque_norms_ach, "Nm")
        wrench_summary["achieved"] = {
            "force_norm_n": _stats_dict(force_norms_ach),
            "torque_norm_nm": _stats_dict(torque_norms_ach),
        }
    print()

    line = straight_line_metrics(
        tf_rec.rows, t_send, target_pos, t_result,
        move_threshold_m=args.move_threshold_mm / 1000.0,
        settle_tol_m=args.settle_tol_mm / 1000.0,
        reach_tol_m=args.reach_tol_mm / 1000.0,
    )
    print("straight-line metrics (poses in %s; line = start at goal send -> target):" % args.reference_frame)
    if line is None:
        print("  no TF samples")
    else:
        print("  line length=%.3fm, travelled=%.3fm" % (line["line_length_m"], line["travelled_m"]))
        for key, label in (("lateral_target_m", "lateral deviation from start->target line"),
                           ("lateral_final_m", "lateral deviation from start->final line")):
            if line[key] is None:
                print("  %s: n/a (no motion)" % label)
            else:
                print("  %s: max=%.1fmm mean=%.1fmm" % (
                    label, 1000.0 * float(np.max(line[key])), 1000.0 * float(np.mean(line[key]))))
        print("  motion time=%s, time to goal result=%s"
              % ("n/a" if line["motion_time_s"] is None else "%.1fs" % line["motion_time_s"],
                 "n/a" if line["action_time_s"] is None else "%.1fs" % line["action_time_s"]))
        print("  reached (final error %.1fmm <= %.0fmm): %s"
              % (1000.0 * line["final_error_m"], args.reach_tol_mm, "yes" if line["reached"] else "NO"))
    print()

    final_arrival_summary = None
    if tf_rec.rows:
        last = tf_rec.rows[-1]
        final_pos_err_m = float(np.linalg.norm(np.array(last[1:4]) - np.array(target_pos)))
        final_att_err_deg = geodesic_angle_deg(target_quat, last[4:8])
        print("final arrival accuracy (last TF sample vs resolved goal):")
        print("  position error=%.1fmm, attitude error=%.3fdeg" % (final_pos_err_m * 1000, final_att_err_deg))
        final_arrival_summary = {
            "position_error_mm": float(final_pos_err_m * 1000.0),
            "attitude_error_deg": float(final_att_err_deg),
        }
    print()

    if look_at_enabled and look_at_rec is not None:
        active_rows = [r for r in look_at_rec.rows if t_send <= r[0] <= t_end]
        if active_rows:
            t_la = np.array([r[0] for r in active_rows], dtype=np.float64)
            cam_pos_la = np.array([r[1:4] for r in active_rows], dtype=np.float64)
            cam_quat_la = np.array([r[4:8] for r in active_rows], dtype=np.float64)
            tgt_pos_la = np.array([r[8:11] for r in active_rows], dtype=np.float64)
            tgt_valid_la = np.array([r[11] for r in active_rows], dtype=np.int8)
        else:
            t_la = np.empty(0, dtype=np.float64)
            cam_pos_la = np.empty((0, 3), dtype=np.float64)
            cam_quat_la = np.empty((0, 4), dtype=np.float64)
            tgt_pos_la = np.empty((0, 3), dtype=np.float64)
            tgt_valid_la = np.empty(0, dtype=np.int8)

        la_res = evaluate_look_at(
            t_la,
            cam_pos_la,
            cam_quat_la,
            tgt_pos_la,
            target_valid=tgt_valid_la,
            camera=args.look_at_camera,
            target_frame=args.look_at_frame,
            half_fov_deg=args.half_fov_deg,
        )
        la_sum = la_res["summary"]
        theta_arr = la_res["theta_err_deg"]
        in_fov_arr = la_res["in_fov"]
        valid_arr = la_res["target_valid"]

        print("look-at metrics (camera=%s [%s], target=%s, half_fov=%.1fdeg):"
              % (args.look_at_camera, cam_frame, args.look_at_frame, args.half_fov_deg))
        if la_sum["valid_samples"] == 0:
            print("  no valid samples (total=%d)" % la_sum["total_samples"])
        else:
            print(
                "  pointing error: mean=%.2fdeg median=%.2fdeg p95=%.2fdeg max=%.2fdeg"
                % (
                    la_sum["theta_err_mean_deg"],
                    la_sum["theta_err_median_deg"],
                    la_sum["theta_err_p95_deg"],
                    la_sum["theta_err_max_deg"],
                )
            )
            print(
                "  FOV retention: %.1f%%, drops=%d, valid=%d/%d"
                % (
                    la_sum["fov_ratio"],
                    la_sum["fov_drop_count"],
                    la_sum["valid_samples"],
                    la_sum["total_samples"],
                )
            )
        if snapshot_rec is not None:
            print(
                "  snapshots: %d saved to %s"
                % (len(snapshot_rec.records), snapshot_rec.snapshot_dir)
            )
        print()

        la_csv_rows = [
            (
                float(t_la[i]),
                float(cam_pos_la[i, 0]),
                float(cam_pos_la[i, 1]),
                float(cam_pos_la[i, 2]),
                float(cam_quat_la[i, 0]),
                float(cam_quat_la[i, 1]),
                float(cam_quat_la[i, 2]),
                float(cam_quat_la[i, 3]),
                float(tgt_pos_la[i, 0]),
                float(tgt_pos_la[i, 1]),
                float(tgt_pos_la[i, 2]),
                int(valid_arr[i]),
                float(theta_arr[i]),
                int(in_fov_arr[i]),
            )
            for i in range(len(t_la))
        ]
        write_csv(
            os.path.join(args.out_dir, "%s_look_at.csv" % args.tag),
            [
                "t_sim",
                "cam_px", "cam_py", "cam_pz",
                "cam_qx", "cam_qy", "cam_qz", "cam_qw",
                "target_px", "target_py", "target_pz",
                "target_valid", "theta_err_deg", "in_fov",
            ],
            la_csv_rows,
        )
        np.savez(
            os.path.join(args.out_dir, "tracked_trajectory.npz"),
            t=t_la,
            cam_pos=cam_pos_la,
            cam_quat=cam_quat_la,
            target_pos=tgt_pos_la,
            target_valid=valid_arr,
            theta_err_deg=theta_arr,
            in_fov=in_fov_arr,
        )

        straight_line_json = None
        if line is not None:
            straight_line_json = {
                "line_length_m": line["line_length_m"],
                "travelled_m": line["travelled_m"],
                "lateral_target_max_mm": (
                    None if line["lateral_target_m"] is None
                    else float(1000.0 * np.max(line["lateral_target_m"]))
                ),
                "lateral_target_mean_mm": (
                    None if line["lateral_target_m"] is None
                    else float(1000.0 * np.mean(line["lateral_target_m"]))
                ),
                "lateral_final_max_mm": (
                    None if line["lateral_final_m"] is None
                    else float(1000.0 * np.max(line["lateral_final_m"]))
                ),
                "lateral_final_mean_mm": (
                    None if line["lateral_final_m"] is None
                    else float(1000.0 * np.mean(line["lateral_final_m"]))
                ),
                "final_error_m": line["final_error_m"],
                "reached": line["reached"],
                "action_time_s": line["action_time_s"],
                "motion_time_s": line["motion_time_s"],
            }
        metrics_payload = {
            "tag": args.tag,
            "location_name": args.location_name,
            "reference_frame": args.reference_frame,
            "goal_result_type": None if result is None else int(result.type),
            "tracking_error": tracking_summary,
            "fan_duty": duty_summary,
            "wrench": wrench_summary,
            "straight_line": straight_line_json,
            "final_arrival": final_arrival_summary,
            "look_at": la_sum,
        }
        with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics_payload, f, indent=2)

    print("raw CSVs written to %s/%s_*.csv" % (args.out_dir, args.tag))

    node.destroy_node()
    rclpy.shutdown()
    return 0 if (result is not None and result.type == 0) else 1


if __name__ == "__main__":
    sys.exit(main())

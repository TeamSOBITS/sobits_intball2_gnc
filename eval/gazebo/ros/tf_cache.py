"""One TfClient per (node, frames): every TfClient adds a /tf subscription."""

from __future__ import annotations

import weakref

import numpy as np
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from scipy.spatial.transform import Rotation
from tf2_msgs.msg import TFMessage

from sobits_intball2_gnc.common.ros.tf_client import TfClient

_CLIENTS = weakref.WeakKeyDictionary()
WAIT_SEC = 5.0


def tf_client(node, reference_frame, target_frame):
    clients = _CLIENTS.setdefault(node, {})
    key = (reference_frame, target_frame)
    if key not in clients:
        clients[key] = TfClient(node, reference_frame=reference_frame, target_frame=target_frame)
    return clients[key]


def current_pose(node, target_frame, reference_frame="iss_body"):
    client = tf_client(node, reference_frame, target_frame)
    pose = client.get_pose()
    if pose is None and client.wait_for_frame(WAIT_SEC):
        pose = client.get_pose()
    if pose is None:
        raise RuntimeError(f"TF unavailable: {reference_frame} <- {target_frame}")
    return pose[0], pose[1]


_STATIC_QOS = QoSProfile(
    depth=100,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    reliability=ReliabilityPolicy.RELIABLE,
)


class StaticOffset:
    """One fixed ``parent -> child`` transform read from ``/tf_static``.

    ``TfClient`` deliberately ignores ``/tf_static`` (a frozen identity ``base -> body`` there can
    shadow the live vehicle pose), so a link mounted on the vehicle, such as a camera, is not
    reachable through it. This keeps only the one requested edge and ignores the rest.
    """

    def __init__(self, node, parent, child):
        self._parent = parent
        self._child = child
        self._offset = None
        self._sub = node.create_subscription(TFMessage, "/tf_static", self._on_static, _STATIC_QOS)

    def _on_static(self, msg):
        for t in msg.transforms:
            if t.header.frame_id == self._parent and t.child_frame_id == self._child:
                tr, ro = t.transform.translation, t.transform.rotation
                self._offset = (
                    np.array([tr.x, tr.y, tr.z], dtype=float),
                    np.array([ro.x, ro.y, ro.z, ro.w], dtype=float),
                )

    def get(self):
        """``(position, quaternion xyzw)`` of the child in the parent frame, or None."""
        return self._offset


def compose_pose(parent_pos, parent_quat, offset_pos, offset_quat):
    """Pose of a child fixed to a parent: ``parent_pose * offset``."""
    rot = Rotation.from_quat(np.asarray(parent_quat, dtype=float))
    pos = np.asarray(parent_pos, dtype=float) + rot.apply(np.asarray(offset_pos, dtype=float))
    quat = (rot * Rotation.from_quat(np.asarray(offset_quat, dtype=float))).as_quat()
    return pos.tolist(), quat.tolist()

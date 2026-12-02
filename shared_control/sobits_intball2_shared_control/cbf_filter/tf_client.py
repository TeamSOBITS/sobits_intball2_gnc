"""Look up the vehicle pose in iss_body (TF).  ROS wrapper only."""
import numpy as np
from rclpy.node import Node
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from tf2_ros import Buffer, TransformException, TransformListener


class TfClient:
    def __init__(self, node: Node, reference_frame="iss_body", target_frame="body"):
        self._buffer = Buffer()
        self._listener = TransformListener(self._buffer, node)
        self._ref = reference_frame
        self._target = target_frame

    def lookup(self):
        """Return (position (3,), rotation matrix body->reference (3,3)), or None."""
        found = self.lookup_stamped()
        return None if found is None else found[:2]

    def lookup_stamped(self):
        """Like lookup(), plus the TF time stamp [s]."""
        try:
            t = self._buffer.lookup_transform(self._ref, self._target, Time())
        except TransformException:
            return None
        p = t.transform.translation
        q = t.transform.rotation
        try:
            r = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        except ValueError:                    # zero-norm quaternion
            return None
        stamp = t.header.stamp.sec + t.header.stamp.nanosec * 1e-9
        return np.array([p.x, p.y, p.z]), r, stamp

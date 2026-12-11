"""World pose at which an obstacle is spawned, from the ISS world pose at spawn time.

Same formula as score_manager's spawn.py: the offset is expressed in the ISS
frame, so the obstacle starts at the same place in iss_body however far the
ISS has drifted. Afterwards it stays fixed in the world while the ISS moves.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def world_spawn_pose(iss_position, iss_quat_xyzw, offset, rpy):
    iss_rot = Rotation.from_quat(iss_quat_xyzw)
    position = np.asarray(iss_position, dtype=float) + iss_rot.apply(offset)
    # tf.transformations.quaternion_from_euler(r, p, y) is extrinsic xyz.
    quat = (iss_rot * Rotation.from_euler("xyz", rpy)).as_quat()
    return position, quat

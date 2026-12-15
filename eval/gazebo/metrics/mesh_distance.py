"""Mesh-to-mesh and mesh-to-box distance between Int-Ball2 and ISS wall / obstacles (FCL).

Pure post-processing on world poses (from /gazebo/model_states); no ROS topics are used.
Optional heavy dependencies (fcl, trimesh) are imported lazily so core modules stay importable
in minimal Python environments.
"""

from __future__ import annotations

import functools
import os

import numpy as np
from scipy.spatial.transform import Rotation

IB2_MESH = "int-ball2/Int-Ball2_20241105_v2.dae"
WALL_MESH = "iss/jpm.dae"
HUMAN_MESH_DIR = "human_obstacles"

# jpm.dae collision pose offset in the iss link (identity attitude).
JPM_LOCAL_OFFSET = np.array([10.9359, -2.33647, 4.85059])

# Spawned human model visual/collision carry <pose>0 0 0 3.14159 0 0</pose>.
HUMAN_LOCAL_ROT = Rotation.from_euler("x", np.pi)


def mesh_root() -> str:
    from ament_index_python.packages import get_package_share_directory

    return os.path.join(get_package_share_directory("intball2_programs"), "media", "meshes")


@functools.lru_cache(maxsize=None)
def load_bvh(mesh_path: str):
    import trimesh

    return bvh_from_trimesh(trimesh.load(mesh_path, force="mesh"))


def bvh_from_trimesh(mesh):
    import fcl

    model = fcl.BVHModel()
    model.beginModel(len(mesh.vertices), len(mesh.faces))
    model.addSubModel(np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces))
    model.endModel()
    return model


def box_geometry(size):
    """Create an FCL Box collision geometry for a ``type: box`` obstacle."""
    import fcl

    sx, sy, sz = (float(v) for v in size)
    return fcl.Box(sx, sy, sz)


def _object(model, position, quat_xyzw):
    import fcl

    rot = Rotation.from_quat(quat_xyzw).as_matrix()
    return fcl.CollisionObject(model, fcl.Transform(rot, np.asarray(position, dtype=float)))


def mesh_distance(model_a, pose_a, model_b, pose_b) -> float:
    """Surface distance [m]; 0.0 when geometries touch or overlap. Pose = (xyz, quat_xyzw)."""
    import fcl

    obj_a = _object(model_a, *pose_a)
    obj_b = _object(model_b, *pose_b)
    if fcl.collide(obj_a, obj_b, fcl.CollisionRequest(), fcl.CollisionResult()) > 0:
        return 0.0
    return float(fcl.distance(obj_a, obj_b, fcl.DistanceRequest(), fcl.DistanceResult()))


def wall_pose(iss_pose):
    position, quat = iss_pose
    rot = Rotation.from_quat(quat)
    return np.asarray(position, dtype=float) + rot.apply(JPM_LOCAL_OFFSET), quat


def human_pose(model_pose):
    position, quat = model_pose
    return np.asarray(position, dtype=float), (Rotation.from_quat(quat) * HUMAN_LOCAL_ROT).as_quat()

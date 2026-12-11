"""Closest approach of Int-Ball2 to the ISS wall and to each obstacle (mesh or box)."""

from __future__ import annotations

import os

import numpy as np

from gazebo_eval.metrics import mesh_distance as md
from gazebo_eval.recording.schema import POSE


def _pose(data, prefix, i):
    cols = [data[prefix + c][i] for c in POSE]
    return cols[:3], cols[3:]


def wall_clearance(world, mesh_dir=None):
    t = world["sim_time"]
    if len(t) == 0:
        return t, np.zeros(0, dtype=float)
    root = mesh_dir or md.mesh_root()
    ib2 = md.load_bvh(os.path.join(root, md.IB2_MESH))
    wall = md.load_bvh(os.path.join(root, md.WALL_MESH))
    d = np.array(
        [
            md.mesh_distance(ib2, _pose(world, "ib2_", i), wall, md.wall_pose(_pose(world, "iss_", i)))
            for i in range(len(t))
        ]
    )
    return t, d


def human_clearance(world, human, mesh_path, mesh_dir=None):
    """Distance series to one mesh obstacle sampled at the world CSV's times."""
    t = world["sim_time"]
    if len(t) == 0 or len(human["sim_time"]) == 0:
        return t, np.zeros(0, dtype=float)
    root = mesh_dir or md.mesh_root()
    ib2 = md.load_bvh(os.path.join(root, md.IB2_MESH))
    model = md.load_bvh(mesh_path)
    idx = np.clip(np.searchsorted(human["sim_time"], t, side="right") - 1, 0, len(human["sim_time"]) - 1)
    d = np.array(
        [
            md.mesh_distance(
                ib2,
                _pose(world, "ib2_", i),
                model,
                md.human_pose(
                    ([human[c][idx[i]] for c in POSE[:3]], [human[c][idx[i]] for c in POSE[3:]])
                ),
            )
            for i in range(len(t))
        ]
    )
    return t, d


def box_clearance(world, obstacle, size, mesh_dir=None):
    """Distance series to one box obstacle sampled at the world CSV's times."""
    t = world["sim_time"]
    if len(t) == 0 or len(obstacle["sim_time"]) == 0:
        return t, np.zeros(0, dtype=float)
    root = mesh_dir or md.mesh_root()
    ib2 = md.load_bvh(os.path.join(root, md.IB2_MESH))
    box = md.box_geometry(size)
    idx = np.clip(
        np.searchsorted(obstacle["sim_time"], t, side="right") - 1,
        0,
        len(obstacle["sim_time"]) - 1,
    )
    d = np.array(
        [
            md.mesh_distance(
                ib2,
                _pose(world, "ib2_", i),
                box,
                ([obstacle[c][idx[i]] for c in POSE[:3]], [obstacle[c][idx[i]] for c in POSE[3:]]),
            )
            for i in range(len(t))
        ]
    )
    return t, d


def closest_approach(times, distances):
    if len(distances) == 0 or len(times) == 0:
        return {"distance_m": None, "sim_time": None}
    i = int(np.argmin(distances))
    return {"distance_m": float(distances[i]), "sim_time": float(times[i])}


CLEARANCE_THRESHOLDS_M = (0.2, 0.3)
CORRIDOR_Y_MAX_M = -4.0


def time_below(times, distances, thresholds=CLEARANCE_THRESHOLDS_M, mask=None):
    times, distances = np.asarray(times, dtype=float), np.asarray(distances, dtype=float)
    dt = np.append(np.diff(times), 0.0)
    keep = np.ones(len(times), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    return {f"{th:g}": float(dt[keep & (distances < th)].sum()) for th in thresholds}


def corridor_summary(times, distances, y, mask):
    inside = np.asarray(mask, dtype=bool) & (np.asarray(y) <= CORRIDOR_Y_MAX_M)
    if not inside.any():
        return {"min_m": None, "time_below_s": time_below(times, distances, mask=inside)}
    return {
        "min_m": float(np.min(np.asarray(distances)[inside])),
        "time_below_s": time_below(times, distances, mask=inside),
    }

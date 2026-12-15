#!/usr/bin/env python3
"""Verify obstacle patterns via exact FCL clearance, 3-view preview plots, and optional live Gazebo stability tests.

Examples:
    python3 eval/gazebo/check_patterns.py --pattern a b c
    python3 eval/gazebo/check_patterns.py --pattern custom_corridor --pattern-file /tmp/custom.yaml --plot /tmp/preview.png
    python3 eval/gazebo/check_patterns.py --pattern custom_corridor --pattern-file /tmp/custom.yaml --live-gazebo
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Allow running directly via `python3 eval/gazebo/check_patterns.py`
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from eval.gazebo.core.scenario import ObstacleSpec, load_patterns, resolve_pattern  # noqa: E402
from eval.gazebo.metrics import mesh_distance as md  # noqa: E402
from eval.headless.core.motion import (
    DEFAULT_LINEAR_SAMPLE_HORIZON_S,
    sample_motion_positions,
)  # noqa: E402
from eval.headless.core.scenarios import (
    JAXA_PAPER_GOAL,
    JAXA_PAPER_START,
    find_tf_frame_collisions,
)  # noqa: E402

DEFAULT_MIN_WALL_CLEARANCE_M = 0.05
DEFAULT_MIN_OBSTACLE_CLEARANCE_M = 0.05
DEFAULT_MIN_ROBOT_CLEARANCE_M = 0.10
DEFAULT_SETTLE_S = 1.5
DEFAULT_MAX_SPEED_MPS = 0.20
DEFAULT_MAX_DISPLACEMENT_M = 0.15
DEFAULT_ROBOT_RADIUS_M = 0.10


@dataclass
class ObstacleCheckResult:
    slot: str
    obs_type: str
    wall_clearance_m: float
    min_obstacle_clearance_m: Optional[float]
    start_clearance_m: float
    goal_clearance_m: float
    wall_ok: bool
    obstacle_ok: bool
    robot_ok: bool
    motion_wall_clearance_m: Optional[float] = None
    motion_wall_ok: bool = True
    tf_frame_collision: Optional[str] = None

    @property
    def passed(self) -> bool:
        return (
            self.wall_ok
            and self.obstacle_ok
            and self.robot_ok
            and self.motion_wall_ok
            and (self.tf_frame_collision is None)
        )


@dataclass
class PatternCheckReport:
    pattern: str
    backend: str  # "fcl" or "fallback"
    obstacles: List[ObstacleCheckResult] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(o.passed for o in self.obstacles)


def _quat_from_rpy(rpy: Sequence[float]) -> np.ndarray:
    return Rotation.from_euler("xyz", [float(v) for v in rpy]).as_quat()


def _resolve_mesh_dir(mesh_dir: Optional[str]) -> Optional[str]:
    if mesh_dir is not None:
        return str(mesh_dir)
    try:
        root = md.mesh_root()
        if os.path.isdir(root):
            return root
    except Exception:
        pass
    return None


def _has_fcl_and_trimesh() -> bool:
    try:
        import fcl  # noqa: F401
        import trimesh  # noqa: F401

        return True
    except Exception:
        return False


def _build_fcl_obstacle(obs: ObstacleSpec, mesh_root: str):
    pos = np.asarray(obs.position, dtype=float)
    quat = _quat_from_rpy(obs.rotation_rpy)
    if obs.type in ("box", "object"):
        assert obs.size is not None
        geom = md.box_geometry(obs.size)
        return geom, (pos, quat)
    assert obs.mesh is not None
    mesh_path = (
        obs.mesh
        if os.path.isabs(obs.mesh)
        else os.path.join(mesh_root, md.HUMAN_MESH_DIR, os.path.basename(obs.mesh))
    )
    if not os.path.isfile(mesh_path):
        raise FileNotFoundError(f"Obstacle mesh not found: {mesh_path}")
    geom = md.load_bvh(mesh_path)
    return geom, md.human_pose((pos, quat))


def _check_pattern_fcl(
    pattern_name: str,
    specs: Sequence[ObstacleSpec],
    mesh_root: str,
    start_xyz: np.ndarray,
    goal_xyz: np.ndarray,
    min_wall_m: float,
    min_obs_m: float,
    min_robot_m: float,
    motion_horizon_s: float = DEFAULT_LINEAR_SAMPLE_HORIZON_S,
) -> PatternCheckReport:
    ib2_path = os.path.join(mesh_root, md.IB2_MESH)
    wall_path = os.path.join(mesh_root, md.WALL_MESH)
    if not os.path.isfile(ib2_path):
        raise FileNotFoundError(f"Robot mesh not found: {ib2_path}")
    if not os.path.isfile(wall_path):
        raise FileNotFoundError(f"ISS wall mesh not found: {wall_path}")

    ib2_geom = md.load_bvh(ib2_path)
    wall_geom = md.load_bvh(wall_path)
    id_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    wall_pose = md.wall_pose((np.zeros(3, dtype=float), id_quat))
    start_pose = (np.asarray(start_xyz, dtype=float), id_quat)
    goal_pose = (np.asarray(goal_xyz, dtype=float), id_quat)

    tf_collisions = find_tf_frame_collisions(specs)
    built = [_build_fcl_obstacle(obs, mesh_root) for obs in specs]
    results: List[ObstacleCheckResult] = []
    for i, (obs, (geom_i, pose_i)) in enumerate(zip(specs, built)):
        d_wall = md.mesh_distance(geom_i, pose_i, wall_geom, wall_pose)
        d_start = md.mesh_distance(geom_i, pose_i, ib2_geom, start_pose)
        d_goal = md.mesh_distance(geom_i, pose_i, ib2_geom, goal_pose)

        pair_dists = [
            md.mesh_distance(geom_i, pose_i, built[j][0], built[j][1])
            for j in range(len(built))
            if j != i
        ]
        d_obs = min(pair_dists) if pair_dists else None

        d_motion_wall: Optional[float] = None
        motion_wall_ok = True
        if obs.motion is not None:
            quat_i = pose_i[1]
            samples = sample_motion_positions(
                np.asarray(obs.position, dtype=float),
                obs.motion,
                linear_horizon_s=motion_horizon_s,
            )
            sample_dists = [
                md.mesh_distance(geom_i, (sample_pos, quat_i), wall_geom, wall_pose)
                for _, sample_pos in samples
            ]
            d_motion_wall = float(min(sample_dists)) if sample_dists else float(d_wall)
            motion_wall_ok = d_motion_wall >= min_wall_m

        tf_err = tf_collisions.get(obs.slot)
        results.append(
            ObstacleCheckResult(
                slot=obs.slot,
                obs_type=obs.type,
                wall_clearance_m=float(d_wall),
                min_obstacle_clearance_m=float(d_obs) if d_obs is not None else None,
                start_clearance_m=float(d_start),
                goal_clearance_m=float(d_goal),
                wall_ok=d_wall >= min_wall_m,
                obstacle_ok=(d_obs is None) or (d_obs >= min_obs_m),
                robot_ok=(d_start >= min_robot_m) and (d_goal >= min_robot_m),
                motion_wall_clearance_m=d_motion_wall,
                motion_wall_ok=motion_wall_ok,
                tf_frame_collision=tf_err,
            )
        )
    warnings = [f"TF collision ({slot}): {msg}" for slot, msg in tf_collisions.items()]
    return PatternCheckReport(
        pattern=pattern_name, backend="fcl", obstacles=results, warnings=warnings
    )


def _obstacle_surface_points(obs: ObstacleSpec) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(world_vertices, faces)`` using eval.headless procedural box/capsule fallback."""
    from eval.headless.core.human_mesh import build_box_obstacle, build_human_obstacle, rpy_to_matrix

    if obs.type in ("box", "object"):
        assert obs.size is not None
        ho = build_box_obstacle(
            obs.slot,
            np.asarray(obs.position, dtype=float),
            obs.size,
            rotation_rpy=obs.rotation_rpy,
            drift_mps=np.zeros(3),
        )
    else:
        rot = rpy_to_matrix(*obs.rotation_rpy) @ rpy_to_matrix(math.pi, 0.0, 0.0)
        ho = build_human_obstacle(
            obs.slot,
            np.asarray(obs.position, dtype=float),
            mesh_uri=obs.mesh or "",
            drift_mps=np.zeros(3),
            placement_rot=rot,
        )
    return ho.vertices_at(0.0), ho.faces


def _check_pattern_fallback(
    pattern_name: str,
    specs: Sequence[ObstacleSpec],
    start_xyz: np.ndarray,
    goal_xyz: np.ndarray,
    min_wall_m: float,
    min_obs_m: float,
    min_robot_m: float,
    reason: str,
    motion_horizon_s: float = DEFAULT_LINEAR_SAMPLE_HORIZON_S,
) -> PatternCheckReport:
    """Fallback geometric check using JEM ESDF + procedural box/capsule meshes when FCL/meshes are unavailable."""
    from eval.headless.core.esdf import JemEsdf
    from eval.headless.core.human_mesh import point_to_mesh_distance
    from eval.headless.core.defaults import load_defaults

    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)
    tf_collisions = find_tf_frame_collisions(specs)
    meshes = [_obstacle_surface_points(obs) for obs in specs]
    results: List[ObstacleCheckResult] = []

    for i, (obs, (verts_i, faces_i)) in enumerate(zip(specs, meshes)):
        # Wall clearance approximated by min JEM ESDF over obstacle surface vertices
        d_wall = float(min(esdf.query(v) for v in verts_i)) if len(verts_i) else float("inf")
        d_start = max(
            0.0,
            float(point_to_mesh_distance(np.asarray(start_xyz, dtype=float), verts_i, faces_i))
            - DEFAULT_ROBOT_RADIUS_M,
        )
        d_goal = max(
            0.0,
            float(point_to_mesh_distance(np.asarray(goal_xyz, dtype=float), verts_i, faces_i))
            - DEFAULT_ROBOT_RADIUS_M,
        )
        pair_dists: List[float] = []
        for j, (verts_j, faces_j) in enumerate(meshes):
            if j == i:
                continue
            # Symmetric vertex-to-mesh minimum distance
            step_i = max(1, len(verts_i) // 200)
            step_j = max(1, len(verts_j) // 200)
            dij = min(point_to_mesh_distance(v, verts_j, faces_j) for v in verts_i[::step_i])
            dji = min(point_to_mesh_distance(v, verts_i, faces_i) for v in verts_j[::step_j])
            pair_dists.append(float(min(dij, dji)))
        d_obs = min(pair_dists) if pair_dists else None

        d_motion_wall: Optional[float] = None
        motion_wall_ok = True
        if obs.motion is not None and len(verts_i):
            base_pos = np.asarray(obs.position, dtype=float)
            rel_verts = verts_i - base_pos[None, :]
            samples = sample_motion_positions(
                base_pos, obs.motion, linear_horizon_s=motion_horizon_s
            )
            step_v = max(1, len(rel_verts) // 120)
            sampled_rel = rel_verts[::step_v]
            sample_mins = [
                float(min(esdf.query(sample_pos + rv) for rv in sampled_rel))
                for _, sample_pos in samples
            ]
            d_motion_wall = float(min(sample_mins)) if sample_mins else d_wall
            motion_wall_ok = d_motion_wall >= min_wall_m

        tf_err = tf_collisions.get(obs.slot)
        results.append(
            ObstacleCheckResult(
                slot=obs.slot,
                obs_type=obs.type,
                wall_clearance_m=d_wall,
                min_obstacle_clearance_m=d_obs,
                start_clearance_m=d_start,
                goal_clearance_m=d_goal,
                wall_ok=d_wall >= min_wall_m,
                obstacle_ok=(d_obs is None) or (d_obs >= min_obs_m),
                robot_ok=(d_start >= min_robot_m) and (d_goal >= min_robot_m),
                motion_wall_clearance_m=d_motion_wall,
                motion_wall_ok=motion_wall_ok,
                tf_frame_collision=tf_err,
            )
        )
    warnings = [f"Using ESDF/capsule fallback ({reason})"]
    warnings.extend(f"TF collision ({slot}): {msg}" for slot, msg in tf_collisions.items())
    return PatternCheckReport(
        pattern=pattern_name,
        backend="fallback",
        obstacles=results,
        warnings=warnings,
    )


def check_pattern(
    pattern: str,
    *,
    pattern_file: Optional[str | Path] = None,
    mesh_dir: Optional[str] = None,
    start_xyz: Sequence[float] = JAXA_PAPER_START,
    goal_xyz: Sequence[float] = JAXA_PAPER_GOAL,
    min_wall_clearance_m: float = DEFAULT_MIN_WALL_CLEARANCE_M,
    min_obstacle_clearance_m: float = DEFAULT_MIN_OBSTACLE_CLEARANCE_M,
    min_robot_clearance_m: float = DEFAULT_MIN_ROBOT_CLEARANCE_M,
    strict_fcl: bool = False,
    motion_horizon_s: float = DEFAULT_LINEAR_SAMPLE_HORIZON_S,
) -> PatternCheckReport:
    """Validate one pattern using exact FCL mesh distances (or ESDF/capsule fallback if unavailable)."""
    canonical, specs = resolve_pattern(pattern, pattern_file=pattern_file)
    start_arr = np.asarray(start_xyz, dtype=float).reshape(3)
    goal_arr = np.asarray(goal_xyz, dtype=float).reshape(3)

    if not specs:
        return PatternCheckReport(pattern=canonical, backend="fcl", obstacles=[])

    resolved_mesh_dir = _resolve_mesh_dir(mesh_dir)
    if _has_fcl_and_trimesh() and resolved_mesh_dir is not None:
        try:
            return _check_pattern_fcl(
                canonical,
                specs,
                resolved_mesh_dir,
                start_arr,
                goal_arr,
                min_wall_clearance_m,
                min_obstacle_clearance_m,
                min_robot_clearance_m,
                motion_horizon_s=motion_horizon_s,
            )
        except FileNotFoundError as exc:
            if strict_fcl:
                raise
            reason = str(exc)
    else:
        missing = []
        if not _has_fcl_and_trimesh():
            missing.append("python-fcl/trimesh not installed")
        if resolved_mesh_dir is None:
            missing.append("intball2_programs mesh directory not found")
        reason = "; ".join(missing)
        if strict_fcl:
            raise RuntimeError(f"Exact FCL check requested but unavailable: {reason}")

    return _check_pattern_fallback(
        canonical,
        specs,
        start_arr,
        goal_arr,
        min_wall_clearance_m,
        min_obstacle_clearance_m,
        min_robot_clearance_m,
        reason,
        motion_horizon_s=motion_horizon_s,
    )


def format_report_table(report: PatternCheckReport) -> str:
    """Format a PatternCheckReport as a readable Markdown/text table."""
    lines = [
        f"Pattern: {report.pattern} (backend={report.backend}, status={'PASS' if report.passed else 'FAIL'})"
    ]
    for w in report.warnings:
        lines.append(f"[WARN] {w}")
    if not report.obstacles:
        lines.append("  (no obstacles)")
        return "\n".join(lines)

    header = "| Slot | Type | Wall (m) | Motion Wall (m) | Obs-Obs (m) | Start (m) | Goal (m) | Status |"
    sep = "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"
    lines.extend([header, sep])
    for o in report.obstacles:
        obs_str = "-" if o.min_obstacle_clearance_m is None else f"{o.min_obstacle_clearance_m:.3f}"
        mot_str = "-" if o.motion_wall_clearance_m is None else f"{o.motion_wall_clearance_m:.3f}"
        status = "PASS" if o.passed else "FAIL"
        lines.append(
            f"| {o.slot} | {o.obs_type} | {o.wall_clearance_m:.3f} | {mot_str} | {obs_str} | "
            f"{o.start_clearance_m:.3f} | {o.goal_clearance_m:.3f} | {status} |"
        )
    return "\n".join(lines)


def _obstacle_preview_vertices(obs: ObstacleSpec, mesh_root: Optional[str]) -> np.ndarray:
    """Return 3D vertices of an obstacle in ``iss_body`` for 3-view orthographic plotting."""
    pos = np.asarray(obs.position, dtype=float)
    rot = Rotation.from_euler("xyz", [float(v) for v in obs.rotation_rpy])
    if obs.type in ("box", "object"):
        assert obs.size is not None
        hx, hy, hz = (0.5 * float(v) for v in obs.size)
        corners = np.array(
            [
                [sx * hx, sy * hy, sz * hz]
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
                for sz in (-1.0, 1.0)
            ],
            dtype=float,
        )
        return rot.apply(corners) + pos

    if mesh_root is not None and obs.mesh is not None:
        mesh_path = (
            obs.mesh
            if os.path.isabs(obs.mesh)
            else os.path.join(mesh_root, md.HUMAN_MESH_DIR, os.path.basename(obs.mesh))
        )
        if os.path.isfile(mesh_path):
            try:
                import trimesh

                mesh = trimesh.load(mesh_path, force="mesh")
                _, q_hum = md.human_pose((pos, rot.as_quat()))
                verts = Rotation.from_quat(q_hum).apply(np.asarray(mesh.vertices, dtype=float)) + pos
                if len(verts) > 600:
                    verts = verts[:: max(1, len(verts) // 600)]
                return verts
            except Exception:
                pass
    verts, _ = _obstacle_surface_points(obs)
    if len(verts) > 600:
        verts = verts[:: max(1, len(verts) // 600)]
    return verts


def plot_pattern_three_view(
    pattern: str,
    out_path: str | Path,
    *,
    report: Optional[PatternCheckReport] = None,
    pattern_file: Optional[str | Path] = None,
    mesh_dir: Optional[str] = None,
    start_xyz: Sequence[float] = JAXA_PAPER_START,
    goal_xyz: Sequence[float] = JAXA_PAPER_GOAL,
    motion_horizon_s: float = DEFAULT_LINEAR_SAMPLE_HORIZON_S,
) -> Path:
    """Render XY (top), YZ (side), and XZ (front) orthographic preview PNG of a pattern."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    canonical, specs = resolve_pattern(pattern, pattern_file=pattern_file)
    start = np.asarray(start_xyz, dtype=float).reshape(3)
    goal = np.asarray(goal_xyz, dtype=float).reshape(3)
    resolved_mesh_dir = _resolve_mesh_dir(mesh_dir)

    wall_mesh = None
    if resolved_mesh_dir is not None:
        wp = os.path.join(resolved_mesh_dir, md.WALL_MESH)
        if os.path.isfile(wp):
            try:
                import trimesh

                wall_mesh = trimesh.load(wp, force="mesh")
            except Exception:
                wall_mesh = None

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    views = [
        (axes[0], 0, 1, "x [m]", "y [m]", "Top View (XY)", [0.0, 0.0, 1.0], float(start[2])),
        (axes[1], 1, 2, "y [m]", "z [m]", "Side View (YZ)", [1.0, 0.0, 0.0], float(start[0])),
        (axes[2], 0, 2, "x [m]", "z [m]", "Front View (XZ)", [0.0, 1.0, 0.0], float(0.5 * (start[1] + goal[1]))),
    ]

    rep_by_slot = {o.slot: o for o in (report.obstacles if report is not None else [])}

    for ax, c0, c1, xl, yl, title, normal, slice_val in views:
        if wall_mesh is not None:
            try:
                import trimesh

                origin = np.zeros(3, dtype=float)
                axis_idx = int(np.argmax(np.abs(normal)))
                origin[axis_idx] = slice_val - md.JPM_LOCAL_OFFSET[axis_idx]
                segs = trimesh.intersections.mesh_plane(
                    wall_mesh, plane_normal=normal, plane_origin=origin
                )
                if len(segs):
                    shifted = segs + md.JPM_LOCAL_OFFSET
                    ax.add_collection(
                        LineCollection(shifted[:, :, [c0, c1]], colors="0.45", linewidths=0.9, zorder=1)
                    )
            except Exception:
                pass
        else:
            # Draw JEM approximate inner corridor bounds
            bounds = [(9.75, 12.10), (-9.0, -2.5), (3.85, 6.00)]
            b0, b1 = bounds[c0], bounds[c1]
            rect_x = [b0[0], b0[1], b0[1], b0[0], b0[0]]
            rect_y = [b1[0], b1[0], b1[1], b1[1], b1[0]]
            ax.plot(rect_x, rect_y, color="0.55", linestyle="--", linewidth=0.9, zorder=1)

        ax.plot([start[c0], goal[c0]], [start[c1], goal[c1]], "k--", linewidth=1.2, label="start->goal", zorder=2)
        ax.scatter([start[c0]], [start[c1]], c="tab:green", s=60, marker="o", zorder=4, label="start")
        ax.scatter([goal[c0]], [goal[c1]], c="tab:blue", s=60, marker="X", zorder=4, label="goal")

        for obs in specs:
            verts = _obstacle_preview_vertices(obs, resolved_mesh_dir)
            o_rep = rep_by_slot.get(obs.slot)
            color = "tab:orange" if obs.type in ("box", "object") else "tab:red"
            if o_rep is not None and not o_rep.passed:
                color = "magenta"
            ax.scatter(verts[:, c0], verts[:, c1], s=4, alpha=0.35, color=color, zorder=3)
            cx, cy = float(obs.position[c0]), float(obs.position[c1])
            ax.scatter([cx], [cy], c=color, s=35, marker="s" if obs.type in ("box", "object") else "^", zorder=5)
            if obs.motion is not None:
                m_pts = np.array(
                    [
                        pt
                        for _, pt in sample_motion_positions(
                            obs.position, obs.motion, linear_horizon_s=motion_horizon_s
                        )
                    ],
                    dtype=float,
                )
                if len(m_pts) >= 2:
                    ax.plot(m_pts[:, c0], m_pts[:, c1], linestyle=":", color=color, linewidth=1.3, zorder=4)
            ann = obs.slot
            if o_rep is not None:
                ann += f"\nw={o_rep.wall_clearance_m:.2f}m"
                if not o_rep.passed:
                    ann += " FAIL"
            ax.annotate(ann, (cx, cy), xytext=(4, 4), textcoords="offset points", fontsize=7)

        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=0.25)

    axes[0].legend(loc="best", fontsize=7)
    status_str = "" if report is None else f" — {'PASS' if report.passed else 'FAIL'} ({report.backend})"
    fig.suptitle(f"Pattern '{canonical}'{status_str}", fontsize=11)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def run_live_gazebo_stability_test(
    pattern: str,
    *,
    pattern_file: Optional[str | Path] = None,
    settle_s: float = DEFAULT_SETTLE_S,
    max_speed_mps: float = DEFAULT_MAX_SPEED_MPS,
    max_displacement_m: float = DEFAULT_MAX_DISPLACEMENT_M,
    spawn_phase: Optional[float] = None,
) -> Dict[str, Any]:
    """Spawn obstacles with physics in live Gazebo, monitor velocity/displacement, and delete in finally."""
    canonical, specs = resolve_pattern(pattern, pattern_file=pattern_file)
    if not specs:
        return {"pattern": canonical, "passed": True, "obstacles": []}

    import rclpy
    from gazebo_msgs.msg import ModelStates
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import qos_profile_sensor_data

    from eval.gazebo.ros.spawner import HumanSpawner, spin_until

    rclpy.init()
    node = Node(
        "gazebo_pattern_checker",
        parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
    )
    spawner = HumanSpawner(node)
    spawned = []
    samples: Dict[str, List[Tuple[float, np.ndarray, np.ndarray]]] = {}

    def _on_states(msg: ModelStates) -> None:
        t = node.get_clock().now().nanoseconds * 1e-9
        if t <= 0.0 or "iss" not in msg.name:
            return
        iss_idx = msg.name.index("iss")
        iss_p = msg.pose[iss_idx].position
        iss_q = msg.pose[iss_idx].orientation
        iss_pos = np.array([iss_p.x, iss_p.y, iss_p.z], dtype=float)
        iss_rot = Rotation.from_quat([iss_q.x, iss_q.y, iss_q.z, iss_q.w])
        for rec in spawned:
            name = rec["name"]
            if name not in msg.name:
                continue
            idx = msg.name.index(name)
            p = msg.pose[idx].position
            tw = msg.twist[idx].linear
            pos_iss = iss_rot.inv().apply(np.array([p.x, p.y, p.z], dtype=float) - iss_pos)
            vel_world = np.array([tw.x, tw.y, tw.z], dtype=float)
            samples.setdefault(name, []).append((t, pos_iss, vel_world))

    sub = node.create_subscription(ModelStates, "/gazebo/model_states", _on_states, qos_profile_sensor_data)
    try:
        spawned = spawner.spawn_obstacles(specs, "chk0", phase=spawn_phase)
        spin_until(node, settle_s, lambda: False)
    finally:
        node.destroy_subscription(sub)
        if spawned:
            spawner.delete(spawned)
        node.destroy_node()
        rclpy.shutdown()

    obs_results = []
    all_ok = True
    for rec in spawned:
        name = rec["name"]
        rows = samples.get(name, [])
        if not rows:
            obs_results.append(
                {
                    "slot": rec["slot"],
                    "name": name,
                    "samples": 0,
                    "max_speed_mps": float("nan"),
                    "max_displacement_m": float("nan"),
                    "passed": False,
                }
            )
            all_ok = False
            continue
        p0 = rows[0][1]
        max_disp = max(float(np.linalg.norm(r[1] - p0)) for r in rows)
        max_spd = max(float(np.linalg.norm(r[2])) for r in rows)
        ok = (max_spd <= max_speed_mps) and (max_disp <= max_displacement_m)
        all_ok = all_ok and ok
        obs_results.append(
            {
                "slot": rec["slot"],
                "name": name,
                "samples": len(rows),
                "max_speed_mps": max_spd,
                "max_displacement_m": max_disp,
                "passed": ok,
            }
        )
    return {"pattern": canonical, "passed": all_ok, "obstacles": obs_results}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--pattern",
        nargs="+",
        default=None,
        help="Pattern name(s) to check (default: all patterns in YAML)",
    )
    p.add_argument(
        "--pattern-file",
        default=None,
        help="Obstacle pattern YAML path (default: eval/headless/configs/patterns.yaml)",
    )
    p.add_argument("--mesh-dir", default=None, help="Override intball2_programs mesh root directory")
    p.add_argument("--start", nargs=3, type=float, default=JAXA_PAPER_START.tolist())
    p.add_argument("--goal", nargs=3, type=float, default=JAXA_PAPER_GOAL.tolist())
    p.add_argument("--min-wall-clearance", type=float, default=DEFAULT_MIN_WALL_CLEARANCE_M)
    p.add_argument("--min-obstacle-clearance", type=float, default=DEFAULT_MIN_OBSTACLE_CLEARANCE_M)
    p.add_argument("--min-robot-clearance", type=float, default=DEFAULT_MIN_ROBOT_CLEARANCE_M)
    p.add_argument("--strict-fcl", action="store_true", help="Fail if FCL or meshes are unavailable")
    p.add_argument(
        "--motion-horizon-s",
        type=float,
        default=DEFAULT_LINEAR_SAMPLE_HORIZON_S,
        help="Horizon [s] for sampling linear obstacle motion trajectories (default: 10.0)",
    )
    p.add_argument("--plot", default=None, help="Output 3-view preview PNG path (or directory for multi-pattern)")
    p.add_argument("--live-gazebo", action="store_true", help="Run live Gazebo spawn stability check")
    p.add_argument("--settle-s", type=float, default=DEFAULT_SETTLE_S)
    p.add_argument("--max-speed", type=float, default=DEFAULT_MAX_SPEED_MPS)
    p.add_argument("--max-displacement", type=float, default=DEFAULT_MAX_DISPLACEMENT_M)
    p.add_argument("--spawn-phase", type=float, default=-1.0, help="ISS phase [deg] (<0 = immediate)")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    patterns = (
        list(args.pattern)
        if args.pattern
        else sorted(load_patterns(args.pattern_file).keys())
    )

    overall_ok = True
    for idx, pat in enumerate(patterns):
        report = check_pattern(
            pat,
            pattern_file=args.pattern_file,
            mesh_dir=args.mesh_dir,
            start_xyz=args.start,
            goal_xyz=args.goal,
            min_wall_clearance_m=args.min_wall_clearance,
            min_obstacle_clearance_m=args.min_obstacle_clearance,
            min_robot_clearance_m=args.min_robot_clearance,
            strict_fcl=args.strict_fcl,
            motion_horizon_s=args.motion_horizon_s,
        )
        print(format_report_table(report))
        overall_ok = overall_ok and report.passed

        if args.plot:
            plot_target = Path(args.plot)
            if len(patterns) > 1 and plot_target.suffix.lower() == ".png":
                plot_target = plot_target.with_name(f"{plot_target.stem}_{report.pattern}.png")
            elif len(patterns) > 1 and not plot_target.suffix:
                plot_target = plot_target / f"pattern_{report.pattern}.png"
            out = plot_pattern_three_view(
                report.pattern,
                plot_target,
                report=report,
                pattern_file=args.pattern_file,
                mesh_dir=args.mesh_dir,
                start_xyz=args.start,
                goal_xyz=args.goal,
                motion_horizon_s=args.motion_horizon_s,
            )
            print(f"Saved 3-view preview: {out}")

        if args.live_gazebo:
            live = run_live_gazebo_stability_test(
                report.pattern,
                pattern_file=args.pattern_file,
                settle_s=args.settle_s,
                max_speed_mps=args.max_speed,
                max_displacement_m=args.max_displacement,
                spawn_phase=args.spawn_phase if args.spawn_phase >= 0 else None,
            )
            print(
                f"Live Gazebo stability ({live['pattern']}): "
                f"{'PASS' if live['passed'] else 'FAIL'}"
            )
            for item in live["obstacles"]:
                print(
                    f"  - {item['slot']} ({item['name']}): "
                    f"max_speed={item['max_speed_mps']:.3f} m/s, "
                    f"max_disp={item['max_displacement_m']:.3f} m -> "
                    f"{'PASS' if item['passed'] else 'FAIL'}"
                )
            overall_ok = overall_ok and live["passed"]

        if idx < len(patterns) - 1:
            print()

    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

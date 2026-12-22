#!/usr/bin/env python3
"""Rich 3D trajectory plot (PNG) and animated GIF generator for eval.headless trials.

Features:
- Real JEM ESDF-based clean CAD wireframe (4 longitudinal corner ridges + 2 end
  frames + subtle step-transition edges; no gray wall faces, no gray wall point
  cloud, no periodic interior rings).
- High-density Collada (.dae) human obstacle point cloud with dynamic motion.
- Vehicle state, velocity vector, camera axis, semi-transparent gold camera FOV
  cone, approximate in-FOV human point highlight, local plan (orange), global
  route (cyan dashed), and trial-wide closest human / wall markers.
- Adaptive-palette Pillow GIF export sized for < 4 MB delivery.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import re
import sys
import types
import warnings

import matplotlib
import mpl_toolkits

# An apt python3-matplotlib pins mpl_toolkits to its own (older) mplot3d through a
# namespace .pth, which cannot import against a newer pip matplotlib and makes
# projection="3d" fail. Prefer the mplot3d that ships with the matplotlib in use.
# This must run before pyplot is imported, which registers the 3d projection.
_mpl_toolkits_dir = Path(matplotlib.__file__).resolve().parents[1] / "mpl_toolkits"
if (_mpl_toolkits_dir / "mplot3d").is_dir() and str(_mpl_toolkits_dir) not in mpl_toolkits.__path__:
    mpl_toolkits.__path__.insert(0, str(_mpl_toolkits_dir))

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (_REPO_ROOT, _REPO_ROOT / "gnc_py"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _ensure_ros_stubs() -> None:
    """Install minimal rcl_interfaces stub for host-Python CLI runs outside ROS 2."""
    if "rcl_interfaces" in sys.modules:
        return
    try:
        import rcl_interfaces.msg  # noqa: F401
    except ImportError:
        rcl_if = types.ModuleType("rcl_interfaces")
        rcl_if_msg = types.ModuleType("rcl_interfaces.msg")

        class ParameterDescriptor:
            def __init__(self, **kwargs):
                for k, v in kwargs.items():
                    setattr(self, k, v)

        rcl_if_msg.ParameterDescriptor = ParameterDescriptor  # type: ignore[attr-defined]
        rcl_if.msg = rcl_if_msg  # type: ignore[attr-defined]
        sys.modules["rcl_interfaces"] = rcl_if
        sys.modules["rcl_interfaces.msg"] = rcl_if_msg


_ensure_ros_stubs()

from sobits_intball2_gnc.control.utils.quat_math import quat_rotate  # noqa: E402

from eval.headless.core.esdf import JemEsdf  # noqa: E402
from eval.headless.core.human_mesh import (  # noqa: E402
    discover_human_mesh_dir,
    load_dae_triangles,
    make_box_mesh,
    make_capsule_mesh,
    resolve_mesh_uri,
)
from eval.headless.core.scenarios import (  # noqa: E402
    build_scenario,
    load_patterns,
)
from eval.headless.core.metrics import INTBALL2_RADIUS_M  # noqa: E402
from eval.headless.core.defaults import load_defaults  # noqa: E402


METHOD_DISPLAY_NAMES: dict[str, str] = {
    "direct_dial_mpc": "DIAL-MPC",
    "direct_ipc": "IPC (FIRI)",
    "direct_ipc_firi": "IPC (FIRI)",
    "replan_gcopter": "GCOPTER (Box)",
    "replan_gcopter_box": "GCOPTER (Box)",
    "replan_gusto": "GuSTO",
    "replan_minco": "MINCO",
    "replan_rrt_star": "RRT*",
    "replan_scvx": "FOH-SCvx",
    "static_minco": "Static MINCO",
    "static_min_snap": "Static Min-Snap",
}


def _resolve_method_display_name(method: str, metrics: dict) -> str:
    """Map internal method/tag identifiers to clean publication-ready names."""
    for key in (metrics.get("method_tag"), metrics.get("method"), method):
        if key and str(key) in METHOD_DISPLAY_NAMES:
            return METHOD_DISPLAY_NAMES[str(key)]
    raw = str(metrics.get("method") or method or "unknown")
    return METHOD_DISPLAY_NAMES.get(raw, raw)


def _camera_frustum_segments(
    pos: np.ndarray,
    quat: np.ndarray,
    hfov_rad: float,
    depth_m: float = 1.2,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return 3D line segments representing the main camera FOV pyramid."""
    half_w = float(np.tan(0.5 * hfov_rad)) * depth_m
    corners_b = np.array(
        [
            [depth_m, -half_w, -half_w],
            [depth_m, half_w, -half_w],
            [depth_m, half_w, half_w],
            [depth_m, -half_w, half_w],
        ],
        dtype=np.float64,
    )
    corners_w = np.array([pos + quat_rotate(quat, c) for c in corners_b], dtype=np.float64)
    segs: list[tuple[np.ndarray, np.ndarray]] = []
    for c in corners_w:
        segs.append((pos, c))
    for i in range(4):
        segs.append((corners_w[i], corners_w[(i + 1) % 4]))
    return segs


def _extract_esdf_corridor_segments(
    esdf: JemEsdf,
    *,
    y_min: float = -8.78,
    y_max: float = -2.32,
    center_xz: tuple[float, float] = (10.936, 5.0),
    step_threshold_m: float = 0.15,
    min_segment_voxels: int = 8,
) -> list[tuple[float, float, float, float, float, float]]:
    """Extract clean piecewise-constant corridor sections from the real JEM ESDF.

    Returns a list of ``(y0, y1, x_min, x_max, z_min, z_max)`` segments sorted
    along ``+y`` representing the actual free-space interior cross-section
    (``esdf.grid > 0`` bounded by ``esdf.grid <= 0`` walls).
    """
    grid = esdf.grid
    origin = np.asarray(esdf.origin, dtype=np.float64)
    res = float(esdf.res)
    nx, ny, nz = grid.shape

    xs = origin[0] + np.arange(nx, dtype=np.float64) * res
    ys = origin[1] + np.arange(ny, dtype=np.float64) * res
    zs = origin[2] + np.arange(nz, dtype=np.float64) * res

    cx, cz = float(center_xz[0]), float(center_xz[1])
    ix_c = int(np.argmin(np.abs(xs - cx)))
    iz_c = int(np.argmin(np.abs(zs - cz)))
    z_band = np.where((zs >= cz - 0.25) & (zs <= cz + 0.25))[0]
    x_band = np.where((xs >= cx - 0.25) & (xs <= cx + 0.25))[0]

    iy_sel = np.where((ys >= y_min) & (ys <= y_max))[0]
    if iy_sel.size < 4 or z_band.size == 0 or x_band.size == 0:
        return []

    y_arr = ys[iy_sel]
    raw = np.full((iy_sel.size, 4), np.nan, dtype=np.float64)
    for k, iy in enumerate(iy_sel):
        occ = grid[:, int(iy), :] <= 0.0
        xmins: list[float] = []
        xmaxs: list[float] = []
        for iz in z_band:
            lo = np.where(occ[:ix_c, iz])[0]
            if lo.size:
                xmins.append(float(xs[lo[-1]]))
            hi = np.where(occ[ix_c + 1 :, iz])[0]
            if hi.size:
                xmaxs.append(float(xs[ix_c + 1 + hi[0]]))
        zmins: list[float] = []
        zmaxs: list[float] = []
        for ix in x_band:
            lo = np.where(occ[ix, :iz_c])[0]
            if lo.size:
                zmins.append(float(zs[lo[-1]]))
            hi = np.where(occ[ix, iz_c + 1 :])[0]
            if hi.size:
                zmaxs.append(float(zs[iz_c + 1 + hi[0]]))
        if xmins:
            raw[k, 0] = float(np.median(xmins))
        if xmaxs:
            raw[k, 1] = float(np.median(xmaxs))
        if zmins:
            raw[k, 2] = float(np.median(zmins))
        if zmaxs:
            raw[k, 3] = float(np.median(zmaxs))

    valid_y = ~np.isnan(raw[:, 0]) & ~np.isnan(raw[:, 1])
    if int(np.sum(valid_y)) < 4:
        return []
    y_arr = y_arr[valid_y]
    raw = raw[valid_y]

    for col in range(4):
        v = raw[:, col]
        ok = ~np.isnan(v)
        if not np.any(ok):
            return []
        if not np.all(ok):
            raw[:, col] = np.interp(y_arr, y_arr[ok], v[ok])

    win = min(13, max(3, (raw.shape[0] // 2) * 2 - 1))
    if win % 2 == 0:
        win = max(3, win - 1)
    filt = np.column_stack([median_filter(raw[:, c], size=win, mode="nearest") for c in range(4)])

    diffs = np.max(np.abs(np.diff(filt, axis=0)), axis=1)
    step_indices = np.where(diffs >= step_threshold_m)[0]
    merged_steps: list[int] = []
    for si in step_indices:
        if not merged_steps or int(si) - merged_steps[-1] > 5:
            merged_steps.append(int(si))

    bounds = [0] + [s + 1 for s in merged_steps] + [len(y_arr)]
    raw_segs: list[list[float]] = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        med = np.median(filt[a:b], axis=0)
        raw_segs.append([float(y_arr[a]), float(y_arr[b - 1]), float(med[0]), float(med[1]), float(med[2]), float(med[3]), float(b - a)])

    # Absorb tiny noise/hatch segments (< min_segment_voxels) into neighbors
    segs = raw_segs
    changed = True
    while changed and len(segs) > 1:
        changed = False
        for i, seg in enumerate(segs):
            if seg[6] < min_segment_voxels:
                if i == 0:
                    segs[1][0] = seg[0]
                    segs[1][6] += seg[6]
                elif i == len(segs) - 1:
                    segs[-2][1] = seg[1]
                    segs[-2][6] += seg[6]
                else:
                    # Merge into whichever neighbor has closer cross-section
                    d_prev = float(np.max(np.abs(np.array(segs[i - 1][2:6]) - np.array(seg[2:6]))))
                    d_next = float(np.max(np.abs(np.array(segs[i + 1][2:6]) - np.array(seg[2:6]))))
                    if d_prev <= d_next:
                        segs[i - 1][1] = seg[1]
                        segs[i - 1][6] += seg[6]
                    else:
                        segs[i + 1][0] = seg[0]
                        segs[i + 1][6] += seg[6]
                segs.pop(i)
                changed = True
                break

    # Merge adjacent segments whose cross-sections are identical within tolerance
    final_segs: list[tuple[float, float, float, float, float, float]] = []
    for s in segs:
        if final_segs and max(abs(final_segs[-1][k] - s[k]) for k in range(2, 6)) < step_threshold_m:
            prev = final_segs[-1]
            final_segs[-1] = (prev[0], s[1], prev[2], prev[3], prev[4], prev[5])
        else:
            final_segs.append((s[0], s[1], s[2], s[3], s[4], s[5]))
    return final_segs


def _draw_iss_wireframe(
    ax,
    segments: list[tuple[float, float, float, float, float, float]],
    *,
    color: str = "#111111",
    lw: float = 1.15,
    alpha: float = 0.80,
    step_lw: float = 0.9,
    step_alpha: float = 0.60,
) -> None:
    """Draw minimal CAD-style ISS wireframe from ESDF cross-section segments.

    Draws only:
    1. 4 longitudinal corner ridges following real ESDF narrowing/steps.
    2. 2 end rectangular frames (entry & exit).
    3. Subtle transition edges exclusively at genuine cross-section step locations.
    """
    if not segments:
        return

    def _rect_loop(y_val: float, xmin: float, xmax: float, zmin: float, zmax: float):
        xs_r = [xmin, xmax, xmax, xmin, xmin]
        ys_r = [y_val, y_val, y_val, y_val, y_val]
        zs_r = [zmin, zmin, zmax, zmax, zmin]
        return xs_r, ys_r, zs_r

    # Build 4 longitudinal corner polylines (stepped cleanly at section boundaries)
    # Corner order: (xmin,zmin), (xmax,zmin), (xmax,zmax), (xmin,zmax)
    corner_pts: list[list[tuple[float, float, float]]] = [[], [], [], []]
    for idx, (y0, y1, xmin, xmax, zmin, zmax) in enumerate(segments):
        corners = [
            (xmin, zmin),
            (xmax, zmin),
            (xmax, zmax),
            (xmin, zmax),
        ]
        # Snap boundary y between adjacent segments to their midpoint for crisp step
        y_start = y0 if idx == 0 else 0.5 * (segments[idx - 1][1] + y0)
        y_end = y1 if idx == len(segments) - 1 else 0.5 * (y1 + segments[idx + 1][0])
        for c_i, (cx_v, cz_v) in enumerate(corners):
            corner_pts[c_i].append((cx_v, y_start, cz_v))
            corner_pts[c_i].append((cx_v, y_end, cz_v))

    for c_i in range(4):
        arr = np.asarray(corner_pts[c_i], dtype=np.float64)
        ax.plot(
            arr[:, 0],
            arr[:, 1],
            arr[:, 2],
            color=color,
            linewidth=lw,
            alpha=alpha,
            label="ISS JEM wireframe" if c_i == 0 else None,
        )

    # 2 end rectangular frames
    first = segments[0]
    last = segments[-1]
    for y_end, seg in ((first[0], first), (last[1], last)):
        rx, ry, rz = _rect_loop(y_end, seg[2], seg[3], seg[4], seg[5])
        ax.plot(rx, ry, rz, color=color, linewidth=lw, alpha=alpha)

    # Subtle transition frames ONLY at genuine step boundaries (no periodic rings)
    for idx in range(len(segments) - 1):
        s_a = segments[idx]
        s_b = segments[idx + 1]
        y_step = 0.5 * (s_a[1] + s_b[0])
        for seg in (s_a, s_b):
            rx, ry, rz = _rect_loop(y_step, seg[2], seg[3], seg[4], seg[5])
            ax.plot(rx, ry, rz, color=color, linewidth=step_lw, alpha=step_alpha)


def _extract_local_plans(
    data: np.lib.npyio.NpzFile,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Parse local planned trajectories from either eval.headless or legacy npz schema."""
    if "plan_times" in data and "plan_lengths" in data and "plan_points" in data:
        plan_times = np.asarray(data["plan_times"], dtype=np.float64)
        plan_lengths = np.asarray(data["plan_lengths"], dtype=np.int64)
        plan_points = np.asarray(data["plan_points"], dtype=np.float64)
        plans: list[np.ndarray] = []
        offset = 0
        for length in plan_lengths:
            n_pts = int(length)
            plans.append(plan_points[offset : offset + n_pts])
            offset += n_pts
        return plan_times, plans

    if "plan_t0" in data and "plan_pos" in data and "plan_len" in data:
        plan_times = np.asarray(data["plan_t0"], dtype=np.float64)
        plan_pos = np.asarray(data["plan_pos"], dtype=np.float64)
        plan_len = np.asarray(data["plan_len"], dtype=np.int64)
        plans = [plan_pos[i, : int(plan_len[i])] for i in range(len(plan_times))]
        return plan_times, plans

    return np.zeros(0, dtype=np.float64), []


def _sample_obstacle_vertices(
    obstacles: list,
    ti: float,
    max_total_points: int = 45000,
) -> np.ndarray:
    """Collect dense surface vertices across all obstacles at time ``ti``."""
    if not obstacles:
        return np.zeros((0, 3), dtype=np.float64)
    chunks = [obs.vertices_at(ti) for obs in obstacles]
    non_empty = [c for c in chunks if c.shape[0] > 0]
    if not non_empty:
        return np.zeros((0, 3), dtype=np.float64)
    pts = np.vstack(non_empty)
    if pts.shape[0] > max_total_points:
        idx = np.linspace(0, pts.shape[0] - 1, max_total_points, dtype=np.int64)
        pts = pts[idx]
    return pts


def _obstacles_are_dynamic(obstacles: list) -> bool:
    for obs in obstacles:
        if getattr(obs, "motion", None) is not None:
            return True
        if getattr(obs, "is_dynamic", False):
            return True
        drift = getattr(obs, "drift_mps", None)
        if drift is not None and float(np.linalg.norm(drift)) > 1e-9:
            return True
    return False


def _find_closest_human(
    pos: np.ndarray,
    t: np.ndarray,
    obstacles: list,
    *,
    hint_times: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Return ``(robot_pos, human_pt, surface_clearance_m)`` at minimum human approach."""
    if not obstacles or pos.shape[0] == 0:
        return None

    best_dist = float("inf")
    best_pair: tuple[np.ndarray, np.ndarray] | None = None

    for obs in obstacles:
        has_motion = (
            getattr(obs, "motion", None) is not None
            or getattr(obs, "is_dynamic", False)
        )
        drift = np.asarray(getattr(obs, "drift_mps", np.zeros(3)), dtype=np.float64)
        base_v = obs.vertices_at(0.0)
        if base_v.shape[0] == 0:
            continue
        if not has_motion:
            tree = cKDTree(base_v)
            query_pos = pos - t[:, None] * drift[None, :]
            dists, qis = tree.query(query_pos)
            k = int(np.argmin(dists))
            if float(dists[k]) < best_dist:
                best_dist = float(dists[k])
                q_world = base_v[int(qis[k])] + t[k] * drift
                best_pair = (pos[k].copy(), q_world)
        else:
            # Subsample time steps coarsely, then refine ±step around minimum and hint times
            n_t = len(t)
            step = max(1, n_t // 120)
            cand_idx = list(range(0, n_t, step))
            if cand_idx[-1] != n_t - 1:
                cand_idx.append(n_t - 1)

            obs_best_d = float("inf")
            obs_best_k = 0
            evaluated: set[int] = set()

            def _eval_idx(idx_k: int) -> None:
                nonlocal best_dist, best_pair, obs_best_d, obs_best_k
                if idx_k in evaluated:
                    return
                evaluated.add(idx_k)
                v_k = obs.vertices_at(float(t[idx_k]))
                if v_k.shape[0] == 0:
                    return
                diff = v_k - pos[idx_k]
                d2 = np.einsum("ij,ij->i", diff, diff)
                j = int(np.argmin(d2))
                d = float(np.sqrt(d2[j]))
                if d < obs_best_d:
                    obs_best_d = d
                    obs_best_k = idx_k
                if d < best_dist:
                    best_dist = d
                    best_pair = (pos[idx_k].copy(), v_k[j].copy())

            for k in cand_idx:
                _eval_idx(k)

            # Fine search around coarse minimum ±step
            refine_centers = [obs_best_k]
            if hint_times:
                for ht in hint_times:
                    if np.isfinite(ht):
                        refine_centers.append(int(np.argmin(np.abs(t - float(ht)))))

            for center in refine_centers:
                lo = max(0, center - step)
                hi = min(n_t, center + step + 1)
                for k in range(lo, hi):
                    _eval_idx(k)

    if best_pair is None:
        return None
    return best_pair[0], best_pair[1], best_dist - INTBALL2_RADIUS_M


def _find_closest_wall(
    pos: np.ndarray,
    esdf: JemEsdf | None,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Return ``(robot_pos, wall_pt, surface_clearance_m)`` at minimum wall approach."""
    if esdf is None or pos.shape[0] == 0:
        return None
    grid = esdf.grid
    origin = np.asarray(esdf.origin, dtype=np.float64)
    res = float(esdf.res)

    lo = np.min(pos, axis=0) - 2.0
    hi = np.max(pos, axis=0) + 2.0
    ijk_lo = np.maximum(0, np.floor((lo - origin) / res).astype(int))
    ijk_hi = np.minimum(np.array(grid.shape) - 1, np.ceil((hi - origin) / res).astype(int))
    sub = grid[ijk_lo[0] : ijk_hi[0] + 1, ijk_lo[1] : ijk_hi[1] + 1, ijk_lo[2] : ijk_hi[2] + 1]
    occ = np.argwhere(sub <= 0.0)
    if occ.shape[0] == 0:
        return None
    wall_pts = origin + (occ + ijk_lo[None, :]) * res
    tree = cKDTree(wall_pts)
    dists, qis = tree.query(pos)
    k = int(np.argmin(dists))
    return pos[k].copy(), wall_pts[int(qis[k])].copy(), float(dists[k]) - INTBALL2_RADIUS_M


def _camera_cone_faces(
    pos: np.ndarray,
    cam_axis: np.ndarray,
    hfov_rad: float,
    *,
    offset_m: float = 0.14,
    length_m: float = 3.0,
    n_sides: int = 24,
) -> list[list[np.ndarray]]:
    """Build triangular side faces for the semi-transparent camera FOV cone."""
    apex = pos + cam_axis * offset_m
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(cam_axis @ ref)) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = np.cross(cam_axis, ref)
    e1 /= max(float(np.linalg.norm(e1)), 1e-9)
    e2 = np.cross(cam_axis, e1)
    radius = length_m * float(np.tan(0.5 * hfov_rad))
    theta = np.linspace(0.0, 2.0 * np.pi, n_sides + 1)
    rim = apex + cam_axis * length_m + radius * (
        np.outer(np.cos(theta), e1) + np.outer(np.sin(theta), e2)
    )
    return [[apex, rim[i], rim[i + 1]] for i in range(n_sides)]


def _figure_to_rgb_image(fig: plt.Figure) -> Image.Image:
    """Render matplotlib Figure canvas directly to a PIL RGB Image."""
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(buf[:, :, :3].copy(), mode="RGB")



_DEFAULT_GAZEBO_MESH_CANDIDATES: tuple[Path, ...] = (
    _REPO_ROOT.parent / "intball2_common" / "intball2_programs" / "media" / "meshes" / "human_obstacles",
)

# Matches eval/gazebo/metrics/mesh_distance.py HUMAN_LOCAL_ROT exactly.
_GAZEBO_HUMAN_LOCAL_ROT = Rotation.from_euler("x", np.pi).as_matrix()


def _resolve_gazebo_mesh_dir(mesh_dir: Path | None = None) -> Path | None:
    """Locate human obstacle `.dae` directory.

    When ``mesh_dir`` is explicitly provided, only that directory is used (no
    fallback to environment variables, ROS packages, or workspace defaults).
    """
    if mesh_dir is not None:
        return Path(mesh_dir)
    found = discover_human_mesh_dir(None)
    if found is not None:
        return found
    for cand in _DEFAULT_GAZEBO_MESH_CANDIDATES:
        if cand.is_dir() and any(cand.glob("*.dae")):
            return cand
    return None


def _load_gazebo_dae_vertices(dae_path: Path) -> np.ndarray:
    """Load Collada `.dae` vertices with full `<visual_scene>` transforms.

    Prefers ``trimesh.load(..., force="mesh")`` to match
    ``eval/gazebo/metrics/mesh_distance.py`` exactly, falling back to
    ``load_dae_triangles`` only when ``trimesh`` is unavailable.
    """
    try:
        import trimesh

        mesh = trimesh.load(str(dae_path), force="mesh")
        verts = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3)
        if verts.shape[0] > 0:
            return verts
    except ImportError:
        pass
    raw_verts, _ = load_dae_triangles(dae_path)
    return np.asarray(raw_verts, dtype=np.float64).reshape(-1, 3)


def _normalize_quat_xyzw(q: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(arr))
    if n <= 1e-12 or not np.isfinite(n):
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return arr / n


def _slerp_quat_xyzw(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest-arc SLERP between two unit [x, y, z, w] quaternions."""
    a = _normalize_quat_xyzw(q0)
    b = _normalize_quat_xyzw(q1)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        out = (1.0 - alpha) * a + alpha * b
        return _normalize_quat_xyzw(out)
    theta_0 = float(np.arccos(np.clip(dot, -1.0, 1.0)))
    sin_theta_0 = float(np.sin(theta_0))
    if abs(sin_theta_0) <= 1e-12:
        return a
    s0 = float(np.sin((1.0 - alpha) * theta_0)) / sin_theta_0
    s1 = float(np.sin(alpha * theta_0)) / sin_theta_0
    return _normalize_quat_xyzw(s0 * a + s1 * b)


def _compute_safe_velocity(pos: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Finite-difference velocity resilient to duplicate or non-monotonic timestamps."""
    n = pos.shape[0]
    if n <= 1:
        return np.zeros_like(pos, dtype=np.float64)
    vel = np.zeros_like(pos, dtype=np.float64)
    for i in range(n):
        if i == 0:
            j0, j1 = 0, 1
        elif i == n - 1:
            j0, j1 = n - 2, n - 1
        else:
            j0, j1 = i - 1, i + 1
        dt = float(t[j1] - t[j0])
        if dt > 1e-9:
            vel[i] = (pos[j1] - pos[j0]) / dt
        elif i > 0:
            vel[i] = vel[i - 1]
    return vel


def _read_csv_rows(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = [row for row in reader if row]
    return fieldnames, rows


def _interp_iss_world_poses(
    world_t: np.ndarray,
    iss_pos_w: np.ndarray,
    iss_quat_w: np.ndarray,
    query_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate ISS world position and quaternion [x,y,z,w] at ``query_t``."""
    k = len(query_t)
    if len(world_t) == 0:
        return (
            np.zeros((k, 3), dtype=np.float64),
            np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), (k, 1)),
        )
    order = np.argsort(world_t, kind="mergesort")
    wt = world_t[order]
    wp = iss_pos_w[order]
    wq = iss_quat_w[order]
    if len(wt) == 1:
        q0 = _normalize_quat_xyzw(wq[0])
        return np.tile(wp[0], (k, 1)), np.tile(q0, (k, 1))

    out_p = np.column_stack([np.interp(query_t, wt, wp[:, ax]) for ax in range(3)])
    out_q = np.empty((k, 4), dtype=np.float64)
    idx_hi = np.searchsorted(wt, query_t, side="right")
    for i, tq in enumerate(query_t):
        hi = int(idx_hi[i])
        if hi <= 0:
            out_q[i] = _normalize_quat_xyzw(wq[0])
        elif hi >= len(wt):
            out_q[i] = _normalize_quat_xyzw(wq[-1])
        else:
            lo = hi - 1
            dt = float(wt[hi] - wt[lo])
            if dt <= 1e-12:
                out_q[i] = _normalize_quat_xyzw(wq[lo])
            else:
                alpha = float(np.clip((tq - wt[lo]) / dt, 0.0, 1.0))
                out_q[i] = _slerp_quat_xyzw(wq[lo], wq[hi], alpha)
    return out_p, out_q


def _world_poses_to_iss(
    obs_pos_w: np.ndarray,
    obs_quat_w: np.ndarray,
    iss_pos_w: np.ndarray,
    iss_quat_w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform world-frame obstacle poses into ``iss_body`` frame.

    Computes ``p_iss = R_iss^T (p_world - p_iss_world)`` and ``R_rel = R_iss^T R_obs``.
    """
    n = obs_pos_w.shape[0]
    if n == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 4), dtype=np.float64)
    q_iss_norm = np.array([_normalize_quat_xyzw(q) for q in iss_quat_w], dtype=np.float64)
    q_obs_norm = np.array([_normalize_quat_xyzw(q) for q in obs_quat_w], dtype=np.float64)
    rot_iss_inv = Rotation.from_quat(q_iss_norm).inv()
    rot_obs = Rotation.from_quat(q_obs_norm)
    p_iss = rot_iss_inv.apply(obs_pos_w - iss_pos_w)
    q_rel = (rot_iss_inv * rot_obs).as_quat()
    return np.asarray(p_iss, dtype=np.float64), np.asarray(q_rel, dtype=np.float64)


class RecordedObstacle:
    """Dynamic or static obstacle reconstructed from Gazebo ``humans.csv`` + ``world.csv``.

    Conforms to the ``vertices_at(ti)`` interface and ``_obstacles_are_dynamic()``
    contract used across ``plot_trial_3d``.
    """

    def __init__(
        self,
        name: str,
        times: np.ndarray,
        positions_iss: np.ndarray,
        quats_iss: np.ndarray,
        base_vertices: np.ndarray,
        *,
        source_mode: str = "capsule",
        mesh_path: str | None = None,
    ) -> None:
        self.name = str(name)
        t_arr = np.asarray(times, dtype=np.float64).reshape(-1)
        p_arr = np.asarray(positions_iss, dtype=np.float64).reshape(-1, 3)
        q_arr = np.asarray(quats_iss, dtype=np.float64).reshape(-1, 4)
        if len(t_arr) == 0:
            raise ValueError(f"RecordedObstacle {name!r} requires at least one pose sample")
        order = np.argsort(t_arr, kind="mergesort")
        self.times = t_arr[order]
        self.positions_iss = p_arr[order]
        self.quats_iss = np.array([_normalize_quat_xyzw(q) for q in q_arr[order]], dtype=np.float64)
        self.base_vertices = np.asarray(base_vertices, dtype=np.float64).reshape(-1, 3)
        self.source_mode = source_mode
        self.mesh_path = mesh_path
        self.drift_mps = np.zeros(3, dtype=np.float64)

        if len(self.times) >= 2:
            disp = np.linalg.norm(self.positions_iss - self.positions_iss[0], axis=1)
            dots = np.clip(np.abs(self.quats_iss @ self.quats_iss[0]), 0.0, 1.0)
            ang = 2.0 * np.arccos(dots)
            self.is_dynamic = bool(float(np.max(disp)) > 1e-3 or float(np.max(ang)) > 1e-3)
        else:
            self.is_dynamic = False
        self.motion: str | None = "recorded" if self.is_dynamic else None

    def pose_at(self, ti: float) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(position_iss, R_rel_3x3)`` at relative time ``ti``."""
        t_val = float(ti)
        if len(self.times) == 1 or t_val <= float(self.times[0]):
            pos = self.positions_iss[0]
            quat = self.quats_iss[0]
        elif t_val >= float(self.times[-1]):
            pos = self.positions_iss[-1]
            quat = self.quats_iss[-1]
        else:
            hi = int(np.searchsorted(self.times, t_val, side="right"))
            hi = min(max(hi, 1), len(self.times) - 1)
            lo = hi - 1
            dt = float(self.times[hi] - self.times[lo])
            if dt <= 1e-12:
                pos = self.positions_iss[lo]
                quat = self.quats_iss[lo]
            else:
                alpha = float(np.clip((t_val - float(self.times[lo])) / dt, 0.0, 1.0))
                pos = (1.0 - alpha) * self.positions_iss[lo] + alpha * self.positions_iss[hi]
                quat = _slerp_quat_xyzw(self.quats_iss[lo], self.quats_iss[hi], alpha)
        rot = Rotation.from_quat(quat).as_matrix()
        return np.asarray(pos, dtype=np.float64), np.asarray(rot, dtype=np.float64)

    def vertices_at(self, ti: float = 0.0, robot_pos: np.ndarray | None = None) -> np.ndarray:
        """Return transformed obstacle surface vertices in ``iss_body`` frame at time ``ti``."""
        del robot_pos
        if self.base_vertices.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float64)
        pos, rot = self.pose_at(ti)
        return self.base_vertices @ rot.T + pos[None, :]

    @property
    def trajectory_positions(self) -> np.ndarray:
        """Recorded obstacle center positions in ``iss_body`` frame."""
        return self.positions_iss


def _infer_dae_from_model_name(name: str, mesh_dir: Path | None) -> Path | None:
    """Infer a `.dae` file from a Gazebo model name prefix (e.g. ``float_blue_t004``)."""
    if mesh_dir is None or not mesh_dir.is_dir():
        return None
    dae_files = sorted(mesh_dir.glob("*.dae"), key=lambda p: len(p.stem), reverse=True)
    if not dae_files:
        return None
    low = name.strip().lower()
    stripped = re.sub(r"_t\d+$", "", low)
    for dae in dae_files:
        stem = dae.stem.lower()
        if low == stem or stripped == stem or low.startswith(stem + "_"):
            return dae
    return None


def _collect_pattern_specs(
    pattern_name: str,
    *,
    pattern_file: Path | None,
    summary: dict,
) -> list[dict]:
    """Gather obstacle definitions from ``--pattern-file``, ``summary.json``, or default YAML."""
    specs_out: list[dict] = []
    scenario_dict = summary.get("scenario") if isinstance(summary.get("scenario"), dict) else {}

    candidate_files: list[Path | None] = []
    if pattern_file is not None:
        candidate_files.append(Path(pattern_file))
    elif scenario_dict.get("pattern_file"):
        candidate_files.append(Path(str(scenario_dict["pattern_file"])))
    candidate_files.append(None)

    pat_key = str(pattern_name or "").strip().lower()
    for pfile in candidate_files:
        try:
            if pfile is not None and not pfile.is_file():
                continue
            patterns = load_patterns(pfile)
        except Exception:
            continue
        if pat_key and pat_key in patterns:
            for sp in patterns[pat_key]:
                specs_out.append(
                    {
                        "slot": sp.slot,
                        "type": sp.type,
                        "mesh": sp.mesh,
                        "model": sp.model,
                        "size": sp.size,
                    }
                )
            break

    if not specs_out and isinstance(scenario_dict.get("obstacles"), list):
        for item in scenario_dict["obstacles"]:
            if isinstance(item, dict):
                specs_out.append(item)

    return specs_out


def _build_recorded_obstacle_geometry(
    name: str,
    *,
    spawned_by_name: dict[str, dict],
    name_to_slot: dict[str, str],
    pattern_specs: list[dict],
    mesh_dir: Path | None,
    explicit_mesh_dir: bool,
    dae_cache: dict[Path, np.ndarray],
) -> tuple[np.ndarray, str, str | None]:
    """Resolve local-frame surface vertices for a Gazebo obstacle model."""
    meta: dict | None = spawned_by_name.get(name)
    if meta is None:
        slot = name_to_slot.get(name)
        for sp in pattern_specs:
            sp_slot = str(sp.get("slot") or sp.get("name") or "")
            if not sp_slot:
                continue
            if sp_slot == name or (slot and sp_slot == slot) or name.startswith(sp_slot + "_"):
                meta = sp
                break

    obs_type = str(meta.get("type", "mesh")).strip().lower() if isinstance(meta, dict) else "mesh"
    if obs_type in ("box", "object") and isinstance(meta, dict) and meta.get("size"):
        try:
            sz = tuple(float(v) for v in meta["size"])
            if len(sz) == 3 and all(v > 0.0 for v in sz):
                verts, _ = make_box_mesh(sz)
                return verts, "box", None
        except Exception:
            pass

    dae_path: Path | None = None
    if isinstance(meta, dict):
        mesh_ref = str(meta.get("mesh") or "").strip()
        model_ref = str(meta.get("model") or "").strip()
        for ref in (mesh_ref, f"{model_ref}.dae" if model_ref else ""):
            if not ref:
                continue
            if explicit_mesh_dir:
                if mesh_dir is not None:
                    cand = mesh_dir / Path(ref).name
                    if cand.is_file():
                        dae_path = cand
                        break
            else:
                resolved = resolve_mesh_uri(ref, mesh_dir=mesh_dir)
                if resolved is not None:
                    dae_path = resolved
                    break

    if dae_path is None:
        dae_path = _infer_dae_from_model_name(name, mesh_dir)

    if dae_path is not None and dae_path.is_file():
        try:
            if dae_path not in dae_cache:
                raw_verts = _load_gazebo_dae_vertices(dae_path)
                # Spawned Gazebo human models carry <pose>0 0 0 3.14159 0 0</pose>
                # matching eval/gazebo/metrics/mesh_distance.py HUMAN_LOCAL_ROT.
                dae_cache[dae_path] = raw_verts @ _GAZEBO_HUMAN_LOCAL_ROT.T
            return dae_cache[dae_path], "dae", str(dae_path)
        except Exception:
            pass

    verts, _ = make_capsule_mesh()
    return verts, "capsule", None


def _extract_gazebo_closest_distances(summary: dict) -> tuple[float | None, float | None]:
    """Extract ``(human_min_m, wall_min_m)`` from Gazebo ``summary.json``."""
    closest = summary.get("closest_approach")
    wall_min: float | None = None
    human_vals: list[float] = []
    if isinstance(closest, dict):
        for key, entry in closest.items():
            val: float | None = None
            if isinstance(entry, dict) and entry.get("distance_m") is not None:
                val = float(entry["distance_m"])
            elif isinstance(entry, (int, float)):
                val = float(entry)
            if val is None or not np.isfinite(val):
                continue
            if str(key).lower() == "wall":
                wall_min = val
            else:
                human_vals.append(val)
    human_min = min(human_vals) if human_vals else None
    return human_min, wall_min


def _load_gazebo_trial(
    trial_dir: Path,
    *,
    mesh_dir: Path | None = None,
    pattern_file: Path | None = None,
) -> dict:
    """Load a Gazebo evaluation trial directory (control.csv, world.csv, humans.csv, etc.)."""
    control_path = trial_dir / "control.csv"
    _, ctrl_rows = _read_csv_rows(control_path)
    if not ctrl_rows:
        raise ValueError(f"Empty control.csv in {trial_dir}")

    sim_time = np.array([float(r["sim_time"]) for r in ctrl_rows], dtype=np.float64)
    t0_sim = float(sim_time[0])
    t = sim_time - t0_sim
    pos = np.array(
        [[float(r["x"]), float(r["y"]), float(r["z"])] for r in ctrl_rows],
        dtype=np.float64,
    )
    vel = _compute_safe_velocity(pos, t)

    if all(c in ctrl_rows[0] for c in ("qx", "qy", "qz", "qw")):
        quat: np.ndarray | None = np.array(
            [
                [float(r["qx"]), float(r["qy"]), float(r["qz"]), float(r["qw"])]
                for r in ctrl_rows
            ],
            dtype=np.float64,
        )
    else:
        quat = None

    global_route: np.ndarray | None = None
    route_path = trial_dir / "global_route.csv"
    if route_path.is_file():
        _, route_rows = _read_csv_rows(route_path)
        if route_rows and all(c in route_rows[0] for c in ("x", "y", "z")):
            global_route = np.array(
                [[float(r["x"]), float(r["y"]), float(r["z"])] for r in route_rows],
                dtype=np.float64,
            )

    summary: dict = {}
    summary_path = trial_dir / "summary.json"
    if summary_path.is_file():
        with summary_path.open("r", encoding="utf-8") as f:
            summary = json.load(f)

    trial_meta: dict = {}
    trial_json_path = trial_dir / "trial.json"
    if trial_json_path.is_file():
        with trial_json_path.open("r", encoding="utf-8") as f:
            trial_meta = json.load(f)

    scenario_dict = summary.get("scenario") if isinstance(summary.get("scenario"), dict) else {}
    if not scenario_dict and isinstance(trial_meta.get("scenario"), dict):
        scenario_dict = trial_meta["scenario"]

    method = str(
        scenario_dict.get("method")
        or summary.get("method")
        or trial_meta.get("method")
        or trial_dir.name
    )
    pattern = str(
        scenario_dict.get("pattern")
        or summary.get("pattern")
        or trial_meta.get("pattern")
        or "none"
    )
    speed_mps = (
        scenario_dict.get("speed_mps")
        if scenario_dict.get("speed_mps") is not None
        else summary.get("speed_mps", summary.get("speed"))
    )

    start_raw = trial_meta.get("start_xyz") or summary.get("start_xyz")
    goal_raw = trial_meta.get("goal_xyz") or summary.get("goal_xyz")
    if start_raw is not None and len(start_raw) == 3:
        start = np.asarray(start_raw, dtype=np.float64)
    elif global_route is not None and global_route.shape[0] >= 2:
        start = global_route[0].copy()
    else:
        start = pos[0].copy()

    if goal_raw is not None and len(goal_raw) == 3:
        goal = np.asarray(goal_raw, dtype=np.float64)
    elif global_route is not None and global_route.shape[0] >= 2:
        goal = global_route[-1].copy()
    else:
        goal = pos[-1].copy()

    look_at_target: np.ndarray | None = None
    la_pos = scenario_dict.get("look_at_pos")
    if la_pos is not None and len(la_pos) == 3:
        look_at_target = np.asarray(la_pos, dtype=np.float64)

    world_t = np.zeros(0, dtype=np.float64)
    iss_pos_w = np.zeros((0, 3), dtype=np.float64)
    iss_quat_w = np.zeros((0, 4), dtype=np.float64)
    world_path = trial_dir / "world.csv"
    if world_path.is_file():
        _, world_rows = _read_csv_rows(world_path)
        if world_rows and all(
            c in world_rows[0]
            for c in ("sim_time", "iss_x", "iss_y", "iss_z", "iss_qx", "iss_qy", "iss_qz", "iss_qw")
        ):
            world_t = np.array([float(r["sim_time"]) for r in world_rows], dtype=np.float64)
            iss_pos_w = np.array(
                [[float(r["iss_x"]), float(r["iss_y"]), float(r["iss_z"])] for r in world_rows],
                dtype=np.float64,
            )
            iss_quat_w = np.array(
                [
                    [
                        float(r["iss_qx"]),
                        float(r["iss_qy"]),
                        float(r["iss_qz"]),
                        float(r["iss_qw"]),
                    ]
                    for r in world_rows
                ],
                dtype=np.float64,
            )

    spawned_by_name: dict[str, dict] = {}
    for rec in trial_meta.get("spawned", []):
        if isinstance(rec, dict) and rec.get("name"):
            spawned_by_name[str(rec["name"])] = rec

    name_to_slot: dict[str, str] = {}
    closest_raw = summary.get("closest_approach")
    if isinstance(closest_raw, dict):
        for slot_key, entry in closest_raw.items():
            if isinstance(entry, dict) and entry.get("name"):
                name_to_slot[str(entry["name"])] = str(slot_key)

    pattern_specs = _collect_pattern_specs(
        pattern,
        pattern_file=pattern_file,
        summary=summary,
    )
    explicit_mesh_dir = mesh_dir is not None
    resolved_mesh_dir = _resolve_gazebo_mesh_dir(mesh_dir)
    dae_cache: dict[Path, np.ndarray] = {}

    obstacles: list[RecordedObstacle] = []
    humans_path = trial_dir / "humans.csv"
    if humans_path.is_file():
        _, human_rows = _read_csv_rows(humans_path)
        by_name: dict[str, list[dict[str, str]]] = {}
        for row in human_rows:
            obs_name = str(row.get("name", "")).strip()
            if obs_name:
                by_name.setdefault(obs_name, []).append(row)
        if by_name and len(world_t) == 0:
            warnings.warn(
                f"world.csv is missing or empty in {trial_dir}; "
                "humans.csv obstacle poses are used without world-to-iss_body transform.",
                UserWarning,
                stacklevel=2,
            )
        for obs_name, rows in by_name.items():
            obs_sim_t = np.array([float(r["sim_time"]) for r in rows], dtype=np.float64)
            obs_pos_w = np.array(
                [[float(r["x"]), float(r["y"]), float(r["z"])] for r in rows],
                dtype=np.float64,
            )
            obs_quat_w = np.array(
                [
                    [float(r["qx"]), float(r["qy"]), float(r["qz"]), float(r["qw"])]
                    for r in rows
                ],
                dtype=np.float64,
            )
            iss_p_at_obs, iss_q_at_obs = _interp_iss_world_poses(
                world_t, iss_pos_w, iss_quat_w, obs_sim_t
            )
            obs_pos_iss, obs_quat_iss = _world_poses_to_iss(
                obs_pos_w, obs_quat_w, iss_p_at_obs, iss_q_at_obs
            )
            base_verts, src_mode, m_path = _build_recorded_obstacle_geometry(
                obs_name,
                spawned_by_name=spawned_by_name,
                name_to_slot=name_to_slot,
                pattern_specs=pattern_specs,
                mesh_dir=resolved_mesh_dir,
                explicit_mesh_dir=explicit_mesh_dir,
                dae_cache=dae_cache,
            )
            obstacles.append(
                RecordedObstacle(
                    name=obs_name,
                    times=obs_sim_t - t0_sim,
                    positions_iss=obs_pos_iss,
                    quats_iss=obs_quat_iss,
                    base_vertices=base_verts,
                    source_mode=src_mode,
                    mesh_path=m_path,
                )
            )

    human_min_summary, wall_min_summary = _extract_gazebo_closest_distances(summary)
    closest_hint_times: list[float] = []
    if isinstance(closest_raw, dict):
        for slot_key, entry in closest_raw.items():
            if str(slot_key).lower() == "wall":
                continue
            if isinstance(entry, dict) and entry.get("sim_time") is not None:
                try:
                    closest_hint_times.append(float(entry["sim_time"]) - t0_sim)
                except (TypeError, ValueError):
                    pass

    metrics_compat: dict = {
        "method": method,
        "pattern": pattern,
    }
    if speed_mps is not None:
        metrics_compat["max_vel_mps"] = float(speed_mps)
    if human_min_summary is not None:
        metrics_compat["min_human_clearance_m"] = human_min_summary
    if wall_min_summary is not None:
        metrics_compat["min_wall_clearance_m"] = wall_min_summary

    return {
        "t": t,
        "pos": pos,
        "vel": vel,
        "quat": quat,
        "start": start,
        "goal": goal,
        "global_route": global_route,
        "look_at_target": look_at_target,
        "pattern": pattern,
        "level": "nominal",
        "method": method,
        "plan_times": np.zeros(0, dtype=np.float64),
        "plans": [],
        "metrics": metrics_compat,
        "summary": summary,
        "obstacles": obstacles,
        "closest_hint_times": closest_hint_times,
    }



def plot_trial(
    trial_dir: Path,
    *,
    out_png: Path | None = None,
    out_gif: Path | None = None,
    max_frames: int = 75,
    fps: int | None = None,
    speed_factor: float = 1.0,
    mesh_dir: Path | None = None,
    elev: float = 20.0,
    azim: float = 35.0,
    esdf_dir: Path | None = None,
    png_frame_frac: float = 1.0,
    pattern_file: Path | None = None,
) -> tuple[Path, Path | None]:
    """Generate a rich 3D PNG and optional animated GIF for an eval.headless or Gazebo trial."""
    trial_dir = Path(trial_dir)
    npz_path = trial_dir / "tracked_trajectory.npz"
    control_csv_path = trial_dir / "control.csv"
    ssot = load_defaults()
    hfov_rad = float(ssot.main_camera.horizontal_fov_rad)

    gazebo_summary: dict | None = None
    closest_hint_times: list[float] | None = None
    if npz_path.is_file():
        data = np.load(npz_path, allow_pickle=False)
        t = np.asarray(data["t"], dtype=np.float64)
        pos = np.asarray(data["pos"], dtype=np.float64)
        vel = (
            np.asarray(data["vel"], dtype=np.float64)
            if "vel" in data
            else np.gradient(pos, np.maximum(t, 0.0), axis=0) if len(t) > 1 else np.zeros_like(pos)
        )
        quat = np.asarray(data["quat"], dtype=np.float64) if "quat" in data else None
        start = np.asarray(data["start"], dtype=np.float64) if "start" in data else pos[0]
        goal = np.asarray(data["goal"], dtype=np.float64) if "goal" in data else pos[-1]
        global_route = (
            np.asarray(data["global_route"], dtype=np.float64)
            if "global_route" in data
            else None
        )
        look_at_target = (
            np.asarray(data["look_at_target"], dtype=np.float64)
            if "look_at_target" in data
            else None
        )
        pattern = str(data["pattern"].item()) if "pattern" in data else "none"
        raw_level = str(data["level"].item()) if "level" in data else "nominal"
        level = {"3": "nominal", "4": "realistic"}.get(raw_level, raw_level)
        method = str(data["method"].item()) if "method" in data else trial_dir.name
        plan_times, plans = _extract_local_plans(data)

        metrics: dict = {}
        metrics_path = trial_dir / "metrics.json"
        if metrics_path.is_file():
            with metrics_path.open("r", encoding="utf-8") as f:
                metrics = json.load(f)

        scenario = build_scenario(
            ssot,
            pattern=pattern,
            level=level,
            start=start,
            goal=goal,
            mesh_dir=mesh_dir,
        )
        obstacles = scenario.obstacles
    elif control_csv_path.is_file():
        gz = _load_gazebo_trial(
            trial_dir,
            mesh_dir=mesh_dir,
            pattern_file=pattern_file,
        )
        t = gz["t"]
        pos = gz["pos"]
        vel = gz["vel"]
        quat = gz["quat"]
        start = gz["start"]
        goal = gz["goal"]
        global_route = gz["global_route"]
        look_at_target = gz["look_at_target"]
        pattern = gz["pattern"]
        level = gz["level"]
        method = gz["method"]
        plan_times = gz["plan_times"]
        plans = gz["plans"]
        metrics = gz["metrics"]
        gazebo_summary = gz["summary"]
        obstacles = gz["obstacles"]
        closest_hint_times = gz.get("closest_hint_times")
    else:
        raise FileNotFoundError(
            f"Missing tracked_trajectory.npz or control.csv in {trial_dir}"
        )

    # Load real JEM ESDF safely (skip wireframe gracefully if unavailable)
    esdf: JemEsdf | None = None
    corridor_segments: list[tuple[float, float, float, float, float, float]] = []
    try:
        esdf = JemEsdf(maps_dir=esdf_dir)
        center_x = float(0.5 * (start[0] + goal[0]))
        center_z = float(0.5 * (start[2] + goal[2]))
        corridor_segments = _extract_esdf_corridor_segments(
            esdf,
            center_xz=(center_x, center_z),
        )
    except Exception:
        esdf = None
        corridor_segments = []

    # Closest approaches (trial-wide)
    closest_human = _find_closest_human(pos, t, obstacles, hint_times=closest_hint_times)
    closest_wall = _find_closest_wall(pos, esdf)

    # Build publication-ready title
    method_label = _resolve_method_display_name(method, metrics)
    pat_label = str(metrics.get("pattern") or pattern).upper()
    speed_lim = metrics.get("max_vel_mps")
    speed_str = f"{float(speed_lim):.2f} m/s" if speed_lim is not None else str(level)

    human_min_val = metrics.get("min_human_clearance_m")
    if human_min_val is None and closest_human is not None:
        human_min_val = closest_human[2]
    wall_min_val = metrics.get("min_wall_clearance_m", metrics.get("min_wall_surface_distance_m"))
    if wall_min_val is None and closest_wall is not None:
        wall_min_val = closest_wall[2]

    title_parts = [f"{method_label}  ({pat_label}, {speed_str})"]
    if human_min_val is not None:
        title_parts.append(f"human min {float(human_min_val):.3f} m")
    if wall_min_val is not None:
        title_parts.append(f"wall min {float(wall_min_val):.3f} m")
    if gazebo_summary is not None:
        if gazebo_summary.get("collision") is True:
            title_parts.append("[COLLISION]")
        elif gazebo_summary.get("avoidance_success") is not None:
            title_parts.append("[OK]" if bool(gazebo_summary["avoidance_success"]) else "[FAIL]")
        elif gazebo_summary.get("goal_reached") is not None:
            title_parts.append("[OK]" if bool(gazebo_summary["goal_reached"]) else "[FAIL]")
    elif "success" in metrics or "reached" in metrics:
        ok = bool(metrics.get("success", metrics.get("reached")))
        title_parts.append("[OK]" if ok else "[FAIL]")
    title_str = "  |  ".join(title_parts)

    # Create 720p (1280x720) 3D figure once and reuse across all frames
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], projection="3d")
    ax.set_facecolor("white")

    # 1. Clean CAD-style ISS wireframe from real ESDF (no gray faces, no wall scatter, no rings)
    _draw_iss_wireframe(
        ax,
        corridor_segments,
        color="#111111",
        lw=1.15,
        alpha=0.80,
        step_lw=0.9,
        step_alpha=0.60,
    )

    # 2. High-density human obstacle point cloud
    dynamic_obs = _obstacles_are_dynamic(obstacles)
    human_pts_cur = _sample_obstacle_vertices(obstacles, float(t[0]), max_total_points=45000)
    if human_pts_cur.shape[0] > 0:
        human_scatter = ax.scatter(
            human_pts_cur[:, 0],
            human_pts_cur[:, 1],
            human_pts_cur[:, 2],
            s=7.5,
            c="#8d5524",
            alpha=0.92,
            linewidths=0,
            label="human obstacle",
        )
    else:
        human_scatter = None

    # 2b. Subtle dotted motion trails for dynamic obstacles
    trail_labeled = False
    for obs in obstacles:
        traj_pts = getattr(obs, "trajectory_positions", None)
        if (
            traj_pts is not None
            and getattr(obs, "is_dynamic", False)
            and traj_pts.shape[0] >= 2
        ):
            ax.plot(
                traj_pts[:, 0],
                traj_pts[:, 1],
                traj_pts[:, 2],
                ":",
                color="#b5651d",
                lw=1.4,
                alpha=0.60,
                label="obstacle path" if not trail_labeled else None,
            )
            trail_labeled = True

    # 3. Trajectories & markers
    ax.plot(
        pos[:, 0],
        pos[:, 1],
        pos[:, 2],
        lw=1.8,
        color="black",
        label="actual trajectory",
    )
    if global_route is not None and global_route.shape[0] >= 2:
        ax.plot(
            global_route[:, 0],
            global_route[:, 1],
            global_route[:, 2],
            "--",
            color="#00bcd4",
            lw=2.2,
            alpha=0.95,
            label="global route",
        )
    ax.scatter(
        [start[0]],
        [start[1]],
        [start[2]],
        marker="s",
        c="green",
        s=70,
        edgecolors="white",
        linewidths=1.5,
        label="start",
    )
    ax.scatter(
        [goal[0]],
        [goal[1]],
        [goal[2]],
        marker="*",
        c="blue",
        s=200,
        edgecolors="white",
        linewidths=1.2,
        label="goal",
    )
    if look_at_target is not None:
        ax.scatter(
            [look_at_target[0]],
            [look_at_target[1]],
            [look_at_target[2]],
            marker="^",
            c="#9467bd",
            s=65,
            label="look-at target",
        )

    # 4. Trial-wide closest human & wall markers
    if closest_human is not None:
        rp, hp, d_h = closest_human
        d_label = float(human_min_val) if human_min_val is not None else d_h
        ax.plot([hp[0]], [hp[1]], [hp[2]], "x", color="magenta", ms=11, mew=2.5, label="closest human")
        ax.plot([rp[0]], [rp[1]], [rp[2]], "x", color="magenta", ms=11, mew=2.5)
        ax.plot([rp[0], hp[0]], [rp[1], hp[1]], [rp[2], hp[2]], "--", color="magenta", lw=1.2)
        mid = 0.5 * (rp + hp)
        ax.text(mid[0], mid[1], mid[2], f"human {d_label:.3f} m", color="magenta", fontsize=11, fontweight="bold")

    if closest_wall is not None:
        rp, wp, d_w = closest_wall
        d_label = float(wall_min_val) if wall_min_val is not None else d_w
        ax.plot([wp[0]], [wp[1]], [wp[2]], "x", color="navy", ms=11, mew=2.5, label="closest wall")
        ax.plot([rp[0]], [rp[1]], [rp[2]], "x", color="navy", ms=11, mew=2.5)
        ax.plot([rp[0], wp[0]], [rp[1], wp[1]], [rp[2], wp[2]], "--", color="navy", lw=1.2)
        mid = 0.5 * (rp + wp)
        ax.text(mid[0], mid[1], mid[2], f"wall {d_label:.3f} m", color="navy", fontsize=11, fontweight="bold")

    # 5. Dynamic artists (updated per frame)
    (dot,) = ax.plot([], [], [], "ko", ms=7)
    (plan_line,) = ax.plot([], [], [], "-", color="orange", lw=2.2, label="local plan")
    detected_scatter = ax.scatter(
        [],
        [],
        [],
        s=12,
        c="yellow",
        alpha=0.95,
        linewidths=0,
        label="in-FOV human",
    )

    # Legend proxies for quiver / cone
    ax.plot([], [], [], color="gold", lw=6, alpha=0.5, label="camera FOV cone")
    ax.plot([], [], [], color="purple", lw=2.0, label="camera axis")
    ax.plot([], [], [], color="0.45", lw=2.0, label="velocity")

    # Axis limits & equal-scale box aspect
    all_pts = np.vstack([pos, start.reshape(1, 3), goal.reshape(1, 3)])
    pmin = all_pts.min(axis=0) - 0.5
    pmax = all_pts.max(axis=0) + 0.5
    xlim = (min(float(pmin[0]), 9.8), max(float(pmax[0]), 12.2))
    ylim = (min(float(pmin[1]), -9.0), max(float(pmax[1]), -2.2))
    zlim = (min(float(pmin[2]), 3.8), max(float(pmax[2]), 6.2))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_zlim(*zlim)
    ax.set_box_aspect((xlim[1] - xlim[0], ylim[1] - ylim[0], zlim[1] - zlim[0]))

    ax.set_xlabel("x [m]", fontsize=12)
    ax.set_ylabel("y [m]", fontsize=12)
    ax.set_zlabel("z [m]", fontsize=12)
    ax.tick_params(labelsize=10)
    ax.view_init(elev=float(elev), azim=float(azim))
    ax.legend(fontsize=9.5, loc="lower left", ncol=2, bbox_to_anchor=(0.01, 0.04), framealpha=0.88)

    fig.text(
        0.5,
        0.975,
        title_str,
        ha="center",
        va="top",
        fontsize=15,
        fontweight="bold",
        bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=3),
    )
    status_txt = fig.text(0.5, 0.018, "", ha="center", va="bottom", fontsize=13, fontweight="bold")

    vel_arrow: list = [None]
    cam_arrow: list = [None]
    fov_cone: list = [None]
    cos_half_fov = float(np.cos(0.5 * hfov_rad))

    def _update_frame(n: int) -> Image.Image:
        nonlocal human_pts_cur
        ti = float(t[n])
        p_cur = pos[n]

        dot.set_data([p_cur[0]], [p_cur[1]])
        dot.set_3d_properties([p_cur[2]])

        if dynamic_obs and human_scatter is not None:
            human_pts_cur = _sample_obstacle_vertices(obstacles, ti, max_total_points=45000)
            if human_pts_cur.shape[0] > 0:
                human_scatter._offsets3d = (
                    human_pts_cur[:, 0],
                    human_pts_cur[:, 1],
                    human_pts_cur[:, 2],
                )

        if vel_arrow[0] is not None:
            vel_arrow[0].remove()
            vel_arrow[0] = None
        v_cur = vel[n]
        speed = float(np.linalg.norm(v_cur))
        if speed > 0.01:
            u = v_cur / speed * 0.45
            vel_arrow[0] = ax.quiver(
                p_cur[0], p_cur[1], p_cur[2], u[0], u[1], u[2], color="0.45", lw=1.8
            )

        if len(plan_times) > 0:
            j = int(np.searchsorted(plan_times, ti, side="right")) - 1
            if 0 <= j < len(plans) and plans[j].shape[0] >= 2:
                p_plan = plans[j]
                plan_line.set_data(p_plan[:, 0], p_plan[:, 1])
                plan_line.set_3d_properties(p_plan[:, 2])
            else:
                plan_line.set_data([], [])
                plan_line.set_3d_properties([])

        if quat is not None:
            if cam_arrow[0] is not None:
                cam_arrow[0].remove()
                cam_arrow[0] = None
            if fov_cone[0] is not None:
                fov_cone[0].remove()
                fov_cone[0] = None
            detected_scatter._offsets3d = ([], [], [])

            q_n = quat[n]
            qn_norm = float(np.linalg.norm(q_n)) if np.all(np.isfinite(q_n)) else 0.0
            if qn_norm > 1e-9:
                q_unit = q_n / qn_norm
                cam_axis = quat_rotate(q_unit, np.array([1.0, 0.0, 0.0], dtype=np.float64))
                cam_axis /= max(float(np.linalg.norm(cam_axis)), 1e-9)

                u_cam = cam_axis * 0.55
                cam_arrow[0] = ax.quiver(
                    p_cur[0], p_cur[1], p_cur[2], u_cam[0], u_cam[1], u_cam[2], color="purple", lw=2.0
                )

                faces = _camera_cone_faces(p_cur, cam_axis, hfov_rad, offset_m=0.14, length_m=3.0)
                fov_cone[0] = Poly3DCollection(
                    faces,
                    facecolor="gold",
                    alpha=0.07,
                    edgecolor="gold",
                    linewidths=0.3,
                )
                ax.add_collection3d(fov_cone[0])

                # Lightweight in-FOV human point highlight
                if human_pts_cur.shape[0] > 0:
                    apex = p_cur + cam_axis * 0.14
                    cand = human_pts_cur[::3]
                    rel = cand - apex
                    dist_c = np.linalg.norm(rel, axis=1)
                    cosang = (rel @ cam_axis) / np.maximum(dist_c, 1e-9)
                    sel = (dist_c >= 0.25) & (dist_c <= 3.0) & (cosang >= cos_half_fov)
                    cand = cand[sel]
                    if cand.shape[0] > 0 and esdf is not None:
                        mid_pts = apex + 0.5 * (cand - apex)
                        cand = cand[esdf.query_batch(mid_pts) > 0.05]
                    if cand.shape[0] > 0:
                        detected_scatter._offsets3d = (cand[:, 0], cand[:, 1], cand[:, 2])
                    else:
                        detected_scatter._offsets3d = ([], [], [])
                else:
                    detected_scatter._offsets3d = ([], [], [])

        status_txt.set_text(f"t = {ti:.1f} s   speed {speed:.2f} m/s")
        return _figure_to_rgb_image(fig)

    # Save static PNG (final frame by default, or custom fraction for mid-flight preview)
    png_path = Path(out_png) if out_png is not None else trial_dir / "trajectory_3d.png"
    png_path.parent.mkdir(parents=True, exist_ok=True)
    png_frac = min(1.0, max(0.0, float(png_frame_frac)))
    png_idx = int(round(png_frac * (len(t) - 1)))
    png_img = _update_frame(png_idx)
    png_img.save(png_path)

    # Save optimized animated GIF
    gif_written: Path | None = None
    if out_gif is not None:
        out_gif = Path(out_gif)
        out_gif.parent.mkdir(parents=True, exist_ok=True)
        n_frames = min(max(2, int(max_frames)), len(t))
        indices = np.linspace(0, len(t) - 1, n_frames, dtype=int)
        frames: list[Image.Image] = []
        quantize = getattr(Image, "Quantize", Image)
        dither = getattr(Image, "Dither", Image)
        for idx in indices:
            rgb = _update_frame(int(idx))
            pal = rgb.quantize(
                colors=128,
                method=quantize.MEDIANCUT,
                dither=dither.NONE,
            )
            frames.append(pal)
        if fps is not None and int(fps) > 0:
            duration_ms: int | list[int] = max(40, int(round(1000.0 / int(fps))))
        else:
            total_duration_s = float(t[-1] - t[0]) if len(t) > 1 else 0.0
            eff_speed = max(float(speed_factor), 1e-6)
            if total_duration_s > 1e-6:
                target_cs = max(n_frames * 2, int(round(100.0 * total_duration_s / eff_speed)))
                base_cs, rem_cs = divmod(target_cs, n_frames)
                duration_ms = [(base_cs + (1 if i < rem_cs else 0)) * 10 for i in range(n_frames)]
            else:
                duration_ms = 100
        frames[0].save(
            out_gif,
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
        )
        gif_written = out_gif

    plt.close(fig)
    return png_path, gif_written


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Plot 3D trajectory PNG and GIF for an eval.headless or Gazebo trial."
    )
    p.add_argument(
        "trial_dir",
        type=Path,
        help="Trial directory containing tracked_trajectory.npz or control.csv.",
    )
    p.add_argument("--png", type=Path, default=None, help="Output PNG path.")
    p.add_argument("--gif", type=Path, default=None, help="Output GIF path (default: <trial_dir>/trajectory_3d.gif).")
    p.add_argument("--no-gif", action="store_true", help="Skip GIF generation.")
    p.add_argument("--max-frames", type=int, default=75, help="Maximum GIF frames.")
    p.add_argument(
        "--fps",
        type=int,
        default=None,
        help="Fixed GIF FPS (overrides real-time --speed-factor when specified).",
    )
    p.add_argument(
        "--speed-factor",
        type=float,
        default=1.0,
        help="GIF playback speed relative to real time (default: 1.0 = 1x real time).",
    )
    p.add_argument("--elev", type=float, default=20.0, help="3D camera elevation angle (deg).")
    p.add_argument("--azim", type=float, default=35.0, help="3D camera azimuth angle (deg).")
    p.add_argument("--mesh-dir", type=Path, default=None, help="Optional override human .dae mesh dir.")
    p.add_argument(
        "--pattern-file",
        type=Path,
        default=None,
        help="Optional YAML pattern file for resolving Gazebo obstacle meshes/sizes.",
    )
    p.add_argument(
        "--png-frame-frac",
        type=float,
        default=1.0,
        help="Fraction of trajectory [0.0..1.0] for the static PNG frame (default: 1.0 = final).",
    )
    args = p.parse_args(argv)

    gif_path = None if args.no_gif else (args.gif if args.gif is not None else args.trial_dir / "trajectory_3d.gif")
    png_out, gif_out = plot_trial(
        args.trial_dir,
        out_png=args.png,
        out_gif=gif_path,
        max_frames=args.max_frames,
        fps=args.fps,
        speed_factor=args.speed_factor,
        mesh_dir=args.mesh_dir,
        elev=args.elev,
        azim=args.azim,
        png_frame_frac=args.png_frame_frac,
        pattern_file=args.pattern_file,
    )
    print(f"PNG: {png_out}")
    if gif_out is not None:
        print(f"GIF: {gif_out} ({gif_out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

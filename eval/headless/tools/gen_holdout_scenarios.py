#!/usr/bin/env python3
"""Deterministic physical-validity holdout scenario generator for eval/headless.

Generates an anti-overfitting benchmark suite of unseen static and dynamic
human-obstacle scenarios inside the JEM interior free space, strictly verified
against:
  1. Static wall non-penetration using transformed `.dae` mesh vertices and JemEsdf.
  2. Pairwise human-to-human non-contact (surface-to-surface minimum distance).
  3. Start/goal clearance from all obstacle surfaces.
  4. 3D reachability (collision-free 3D A* path on an inflated coarse grid).
  5. Full trajectory sweep verification for dynamic (patrol / distance-triggered) humans.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import heapq
import math
import os
from pathlib import Path
import sys
import types
from typing import Any, Sequence


def _ensure_ros_stubs() -> None:
    """Install minimal rcl_interfaces stub when invoked outside a sourced ROS 2 env."""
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

import numpy as np
from scipy.ndimage import label as ndimage_label
from scipy.spatial import cKDTree
import yaml

# Allow running directly via `python3 eval/headless/tools/gen_holdout_scenarios.py`
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_GNC_PY_DIR = _REPO_ROOT / "gnc_py"
if _GNC_PY_DIR.is_dir() and str(_GNC_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_GNC_PY_DIR))

from eval.headless.core.defaults import load_defaults
from eval.headless.core.esdf import JemEsdf
from eval.headless.core.human_mesh import (
    HumanObstacle,
    discover_human_mesh_dir,
    load_dae_triangles,
    make_capsule_mesh,
    point_to_mesh_distance,
    rpy_to_matrix,
)
from eval.headless.core.metrics import INTBALL2_RADIUS_M
from eval.headless.core.motion import (
    MotionSpec,
    MotionTriggerSpec,
    sample_motion_positions,
)
from eval.headless.core.scenarios import JAXA_PAPER_START


# JEM interior cabin bounding box (strictly inside octomap walls, avoiding the
# open +Y hatch toward Node 2 in jem_esdf.npy).
JEM_INTERIOR_MIN = np.array([9.80, -9.90, 3.85], dtype=np.float64)
JEM_INTERIOR_MAX = np.array([12.05, -2.65, 6.05], dtype=np.float64)
JEM_INTERIOR_SEED = JAXA_PAPER_START.copy()

# Load human mesh base orientation & scale from SSOT (virtual_camera.yaml via load_defaults).
_SSOT_DEFAULTS = load_defaults()
DEFAULT_HUMAN_MESH_RPY: tuple[float, float, float] = tuple(
    float(v) for v in _SSOT_DEFAULTS.human_mesh_rpy
)
DEFAULT_HUMAN_MESH_SCALE: float = float(_SSOT_DEFAULTS.human_mesh_scale)
DEFAULT_WAYPOINT_STEP_M: float = 0.05
DEFAULT_MAX_TRIANGLE_EDGE_M: float = 0.06
DEFAULT_CAPSULE_NAMES = (
    "float2_blue.dae",
    "float2_green.dae",
    "float2_orange.dae",
    "float2_purple.dae",
    "float_blue.dae",
    "float_orange.dae",
    "float_purple.dae",
)

DEFAULT_PATTERNS_OUT = (
    Path(__file__).resolve().parents[1] / "configs" / "generalization_patterns.yaml"
)
DEFAULT_CONFIG_OUT = (
    Path(__file__).resolve().parents[1] / "configs" / "realistic_generalization.yaml"
)


@dataclass(frozen=True)
class GeneratorConfig:
    """Physical validation thresholds and generation parameters.

    Note on ``wall_margin_m``:
        ``JemEsdf`` queries a 0.05 m voxel grid with nearest-voxel lookup, whose
        worst-case 3D quantization error is ``0.05 * sqrt(3) / 2 ≈ 0.0433 m``.
        Defaulting ``wall_margin_m = 0.05`` strictly exceeds that quantization
        error so verified obstacle surfaces never penetrate static walls.
    """

    seed: int = 42
    require_dae: bool = True
    wall_margin_m: float = 0.05
    human_sep_m: float = 0.25
    endpoint_clearance_m: float = 0.60
    start_goal_wall_clearance_m: float = 0.25
    min_route_dist_m: float = 3.0
    reachability_res_m: float = 0.10
    reachability_clearance_m: float = INTBALL2_RADIUS_M + 0.15  # 0.25 m
    surface_voxel_m: float = 0.04
    waypoint_step_m: float = DEFAULT_WAYPOINT_STEP_M
    base_mesh_rpy: tuple[float, float, float] = DEFAULT_HUMAN_MESH_RPY
    mesh_scale: float = DEFAULT_HUMAN_MESH_SCALE


@dataclass(frozen=True)
class CachedMeshGeometry:
    """Pre-loaded triangle mesh and voxel-downsampled surface points (in base frame)."""

    name: str
    source_mode: str  # "dae" or "capsule"
    mesh_path: str | None
    base_vertices: np.ndarray  # (N, 3) after scale & base_mesh_rpy
    faces: np.ndarray  # (M, 3)
    surface_points: np.ndarray  # (K, 3) dense surface subset for fast distance queries


@dataclass(frozen=True)
class PlacedHuman:
    """Validated human obstacle ready for YAML serialization and reachability checks."""

    slot: str
    mesh: str
    position: tuple[float, float, float]
    rotation_rpy: tuple[float, float, float]
    obstacle: HumanObstacle
    surface_points_local: np.ndarray  # (K, 3) rotated around origin
    motion: MotionSpec | None = None
    motion_dict: dict[str, Any] | None = None

    def swept_surface_points(
        self, *, waypoint_step_m: float = DEFAULT_WAYPOINT_STEP_M
    ) -> list[tuple[float, np.ndarray]]:
        """Return ``[(tau_s, world_surface_pts), ...]`` along the obstacle's motion."""
        if self.motion is None:
            pos = np.asarray(self.position, dtype=np.float64)
            return [(0.0, self.surface_points_local + pos[None, :])]
        samples = sample_motion_positions(
            self.position, self.motion, waypoint_step_m=waypoint_step_m
        )
        return [(tau, self.surface_points_local + pos[None, :]) for tau, pos in samples]


@dataclass(frozen=True)
class ScenarioRecipe:
    """Template specifying route geometry and obstacle mix for one holdout scenario."""

    name: str
    description: str
    route_style: str  # "long", "diagonal", "narrow", "reverse", "zshift"
    min_route_dist_m: float
    n_static_humans: int
    dynamic_kinds: tuple[str, ...] = ()
    corridor_bias_m: float = 0.55


DEFAULT_RECIPES: tuple[ScenarioRecipe, ...] = (
    # 8 static scenarios (1 to 4 humans, diverse start/goal routes)
    ScenarioRecipe(
        name="gen_s01_long_1h",
        description="Long corridor route with 1 randomly oriented static human",
        route_style="long",
        min_route_dist_m=4.5,
        n_static_humans=1,
        corridor_bias_m=0.45,
    ),
    ScenarioRecipe(
        name="gen_s02_diag_2h",
        description="Diagonal X/Z corridor route with 2 static humans",
        route_style="diagonal",
        min_route_dist_m=3.5,
        n_static_humans=2,
        corridor_bias_m=0.55,
    ),
    ScenarioRecipe(
        name="gen_s03_narrow_2h",
        description="Tight corridor passage with 2 humans near route centerline",
        route_style="narrow",
        min_route_dist_m=3.5,
        n_static_humans=2,
        corridor_bias_m=0.35,
    ),
    ScenarioRecipe(
        name="gen_s04_slalom_3h",
        description="Long corridor slalom with 3 staggered static humans",
        route_style="long",
        min_route_dist_m=4.5,
        n_static_humans=3,
        corridor_bias_m=0.50,
    ),
    ScenarioRecipe(
        name="gen_s05_diag_3h",
        description="Diagonal 3D route with 3 static humans",
        route_style="diagonal",
        min_route_dist_m=4.0,
        n_static_humans=3,
        corridor_bias_m=0.55,
    ),
    ScenarioRecipe(
        name="gen_s06_reverse_3h",
        description="Reverse-direction (+Y) corridor route with 3 static humans",
        route_style="reverse",
        min_route_dist_m=4.0,
        n_static_humans=3,
        corridor_bias_m=0.55,
    ),
    ScenarioRecipe(
        name="gen_s07_dense_4h",
        description="Dense long corridor with 4 static humans",
        route_style="long",
        min_route_dist_m=4.5,
        n_static_humans=4,
        corridor_bias_m=0.65,
    ),
    ScenarioRecipe(
        name="gen_s08_zshift_4h",
        description="High-to-low vertical shift route with 4 static humans",
        route_style="zshift",
        min_route_dist_m=4.0,
        n_static_humans=4,
        corridor_bias_m=0.65,
    ),
    # 4 dynamic scenarios (2 patrol + 2 distance-triggered crossing)
    ScenarioRecipe(
        name="gen_d01_patrol_sine",
        description="Long route with 1 sine-oscillating patrolling human and 1 static human",
        route_style="long",
        min_route_dist_m=4.2,
        n_static_humans=1,
        dynamic_kinds=("patrol_sine",),
        corridor_bias_m=0.50,
    ),
    ScenarioRecipe(
        name="gen_d02_patrol_loop",
        description="Reverse-direction route with 1 waypoint-loop patrolling human and 1 static human",
        route_style="reverse",
        min_route_dist_m=3.8,
        n_static_humans=1,
        dynamic_kinds=("patrol_waypoints",),
        corridor_bias_m=0.50,
    ),
    ScenarioRecipe(
        name="gen_d03_cross_trigger",
        description="Long route with 1 distance-triggered crossing human and 1 static human",
        route_style="long",
        min_route_dist_m=4.2,
        n_static_humans=1,
        dynamic_kinds=("cross_trigger",),
        corridor_bias_m=0.45,
    ),
    ScenarioRecipe(
        name="gen_d04_cross_diag",
        description="Diagonal route with 1 distance-triggered crossing human and 1 patrolling human",
        route_style="diagonal",
        min_route_dist_m=3.8,
        n_static_humans=0,
        dynamic_kinds=("cross_trigger", "patrol_sine"),
        corridor_bias_m=0.50,
    ),
)


def densify_mesh_surface_points(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    max_edge_m: float = DEFAULT_MAX_TRIANGLE_EDGE_M,
    max_depth: int = 2,
) -> np.ndarray:
    """Sample mesh vertices plus centroids/edge midpoints on long-edge triangles.

    Prevents face-interior leakage when meshes contain triangles with edge
    lengths exceeding ``max_edge_m`` (default 0.06 m).
    """
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if verts.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    if tris.shape[0] == 0 or max_depth <= 0:
        return verts

    all_pts: list[np.ndarray] = [verts]
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    thresh = max(float(max_edge_m), 1e-3)

    for _ in range(int(max_depth)):
        e01 = np.linalg.norm(v1 - v0, axis=1)
        e12 = np.linalg.norm(v2 - v1, axis=1)
        e20 = np.linalg.norm(v0 - v2, axis=1)
        long_mask = np.maximum(e01, np.maximum(e12, e20)) > thresh
        if not np.any(long_mask):
            break
        a = v0[long_mask]
        b = v1[long_mask]
        c = v2[long_mask]
        m01 = 0.5 * (a + b)
        m12 = 0.5 * (b + c)
        m20 = 0.5 * (c + a)
        cent = (a + b + c) / 3.0
        all_pts.extend([m01, m12, m20, cent])
        # Subdivide each long triangle into 4 sub-triangles for the next round
        v0 = np.vstack([a, m01, m20, m01])
        v1 = np.vstack([m01, b, m12, m12])
        v2 = np.vstack([m20, m12, c, m20])

    return np.vstack(all_pts)


def voxel_downsample_points(points: np.ndarray, voxel_size_m: float = 0.04) -> np.ndarray:
    """Deterministically downsample a 3D point cloud to at most one point per voxel."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    v = max(float(voxel_size_m), 1e-3)
    keys = np.floor(pts / v).astype(np.int64)
    _, first_idx = np.unique(keys, axis=0, return_index=True)
    first_idx.sort()
    return pts[first_idx]


def resolve_holdout_mesh_dir(mesh_dir: Path | str | None = None) -> Path | None:
    """Resolve the human `.dae` mesh directory via explicit arg, env/AMENT, or sibling checkout."""
    if mesh_dir is not None:
        p = Path(mesh_dir)
        return p if (p.is_dir() and any(p.glob("*.dae"))) else None

    discovered = discover_human_mesh_dir()
    if discovered is not None:
        return discovered

    if not os.environ.get("INTBALL2_HUMAN_MESH_DIR"):
        # Check sibling intball2_common checkout when running outside a sourced ROS workspace
        for parent in _REPO_ROOT.parents:
            cand = (
                parent
                / "intball2_common"
                / "intball2_programs"
                / "media"
                / "meshes"
                / "human_obstacles"
            )
            if cand.is_dir() and any(cand.glob("*.dae")):
                return cand
    return None


def load_mesh_library(
    mesh_dir: Path | str | None = None,
    *,
    require_dae: bool = True,
    base_mesh_rpy: tuple[float, float, float] = DEFAULT_HUMAN_MESH_RPY,
    mesh_scale: float = DEFAULT_HUMAN_MESH_SCALE,
    surface_voxel_m: float = 0.04,
) -> list[CachedMeshGeometry]:
    """Load real `.dae` human meshes (or procedural capsules if ``require_dae=False``)."""
    resolved_dir = resolve_holdout_mesh_dir(mesh_dir)
    base_rot = rpy_to_matrix(*base_mesh_rpy)

    if resolved_dir is not None:
        dae_files = sorted(resolved_dir.glob("*.dae"))
        if dae_files:
            lib: list[CachedMeshGeometry] = []
            for dae_path in dae_files:
                verts, faces = load_dae_triangles(dae_path)
                tf_verts = (verts * float(mesh_scale)) @ base_rot.T
                dense_pts = densify_mesh_surface_points(
                    tf_verts, faces, max_edge_m=DEFAULT_MAX_TRIANGLE_EDGE_M, max_depth=2
                )
                surf_pts = voxel_downsample_points(dense_pts, voxel_size_m=surface_voxel_m)
                lib.append(
                    CachedMeshGeometry(
                        name=dae_path.name,
                        source_mode="dae",
                        mesh_path=str(dae_path),
                        base_vertices=tf_verts,
                        faces=faces,
                        surface_points=surf_pts,
                    )
                )
            return lib

    if require_dae:
        raise FileNotFoundError(
            "Real human .dae meshes not found. Set INTBALL2_HUMAN_MESH_DIR, pass --mesh-dir, "
            "or pass --allow-capsule-fallback for lightweight testing without .dae files."
        )

    verts, faces = make_capsule_mesh()
    dense_pts = densify_mesh_surface_points(
        verts, faces, max_edge_m=DEFAULT_MAX_TRIANGLE_EDGE_M, max_depth=2
    )
    surf_pts = voxel_downsample_points(dense_pts, voxel_size_m=surface_voxel_m)
    return [
        CachedMeshGeometry(
            name=name,
            source_mode="capsule",
            mesh_path=None,
            base_vertices=verts.copy(),
            faces=faces.copy(),
            surface_points=surf_pts.copy(),
        )
        for name in DEFAULT_CAPSULE_NAMES
    ]


def extract_jem_interior_mask(
    esdf: JemEsdf,
    *,
    min_wall_clearance_m: float = 0.25,
    interior_min: np.ndarray = JEM_INTERIOR_MIN,
    interior_max: np.ndarray = JEM_INTERIOR_MAX,
    seed_point: np.ndarray = JEM_INTERIOR_SEED,
) -> np.ndarray:
    """Return a 3D boolean mask of connected JEM interior free voxels on ``esdf.grid``."""
    xs = esdf.origin[0] + np.arange(esdf.shape[0], dtype=np.float64) * esdf.res
    ys = esdf.origin[1] + np.arange(esdf.shape[1], dtype=np.float64) * esdf.res
    zs = esdf.origin[2] + np.arange(esdf.shape[2], dtype=np.float64) * esdf.res
    box_x = (xs >= float(interior_min[0])) & (xs <= float(interior_max[0]))
    box_y = (ys >= float(interior_min[1])) & (ys <= float(interior_max[1]))
    box_z = (zs >= float(interior_min[2])) & (zs <= float(interior_max[2]))
    box_mask = box_x[:, None, None] & box_y[None, :, None] & box_z[None, None, :]

    free = box_mask & (esdf.grid >= float(min_wall_clearance_m))
    labeled, _ = ndimage_label(free)
    sidx = np.round((np.asarray(seed_point, dtype=np.float64) - esdf.origin) / esdf.res).astype(int)
    if np.any(sidx < 0) or np.any(sidx >= esdf.shape):
        raise ValueError(f"Interior seed point {seed_point!r} is outside ESDF grid bounds")
    seed_lbl = int(labeled[sidx[0], sidx[1], sidx[2]])
    if seed_lbl == 0:
        raise ValueError(
            f"Interior seed point {seed_point!r} does not satisfy clearance >= {min_wall_clearance_m} m"
        )
    return labeled == seed_lbl


def check_wall_clearance(
    points: np.ndarray,
    esdf: JemEsdf,
    *,
    wall_margin_m: float = 0.05,
    interior_min: np.ndarray | None = JEM_INTERIOR_MIN,
    interior_max: np.ndarray | None = JEM_INTERIOR_MAX,
) -> tuple[bool, float]:
    """Check that all 3D points lie inside JEM interior with ESDF distance >= ``wall_margin_m``.

    The default ``wall_margin_m = 0.05`` exceeds the 0.05 m ESDF voxel grid's
    worst-case nearest-neighbor quantization error (``0.05 * sqrt(3) / 2 ≈ 0.0433 m``).
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        return True, float("inf")
    if interior_min is not None and interior_max is not None:
        if np.any(pts < interior_min[None, :]) or np.any(pts > interior_max[None, :]):
            return False, -1.0
    dists = esdf.query_batch(pts)
    min_d = float(np.min(dists))
    return bool(min_d >= float(wall_margin_m)), min_d


def check_human_separation(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    *,
    min_sep_m: float = 0.25,
) -> tuple[bool, float]:
    """Check exact minimum Euclidean distance between two obstacle surface point sets."""
    a = np.asarray(pts_a, dtype=np.float64).reshape(-1, 3)
    b = np.asarray(pts_b, dtype=np.float64).reshape(-1, 3)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return True, float("inf")
    # Fast AABB reject when meshes are clearly far apart
    a_min, a_max = a.min(axis=0), a.max(axis=0)
    b_min, b_max = b.min(axis=0), b.max(axis=0)
    gap = np.maximum(0.0, np.maximum(a_min - b_max, b_min - a_max))
    aabb_dist = float(np.linalg.norm(gap))
    if aabb_dist >= float(min_sep_m):
        return True, aabb_dist
    tree = cKDTree(b)
    dists, _ = tree.query(a, k=1)
    min_d = float(np.min(dists))
    return bool(min_d >= float(min_sep_m)), min_d


def check_endpoint_clearance(
    obstacle_points: np.ndarray,
    start: np.ndarray,
    goal: np.ndarray,
    *,
    min_clearance_m: float = 0.60,
    vertices: np.ndarray | None = None,
    faces: np.ndarray | None = None,
) -> tuple[bool, float]:
    """Check that both ``start`` and ``goal`` are at least ``min_clearance_m`` from the mesh.

    When ``vertices`` and ``faces`` are provided, computes exact point-to-triangle
    mesh distances via ``point_to_mesh_distance()`` to eliminate any face-interior gap.
    """
    s_vec = np.asarray(start, dtype=np.float64).reshape(3)
    g_vec = np.asarray(goal, dtype=np.float64).reshape(3)
    if vertices is not None and faces is not None and vertices.size > 0 and faces.size > 0:
        d_start = float(point_to_mesh_distance(s_vec, vertices, faces))
        d_goal = float(point_to_mesh_distance(g_vec, vertices, faces))
        min_d = min(d_start, d_goal)
        return bool(min_d >= float(min_clearance_m)), min_d

    pts = np.asarray(obstacle_points, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        return True, float("inf")
    d_start = float(np.min(np.linalg.norm(pts - s_vec[None, :], axis=1)))
    d_goal = float(np.min(np.linalg.norm(pts - g_vec[None, :], axis=1)))
    min_d = min(d_start, d_goal)
    return bool(min_d >= float(min_clearance_m)), min_d


@dataclass
class CoarseReachabilityGrid:
    """Reusable static-wall coarse 3D grid for fast A* reachability verification."""

    origin: np.ndarray
    res: float
    shape: tuple[int, int, int]
    static_free: np.ndarray  # bool (nx, ny, nz)
    centers_x: np.ndarray
    centers_y: np.ndarray
    centers_z: np.ndarray

    @classmethod
    def from_esdf(
        cls,
        esdf: JemEsdf,
        *,
        clearance_m: float = 0.25,
        grid_res_m: float = 0.10,
        interior_min: np.ndarray = JEM_INTERIOR_MIN,
        interior_max: np.ndarray = JEM_INTERIOR_MAX,
        seed_point: np.ndarray = JEM_INTERIOR_SEED,
    ) -> CoarseReachabilityGrid:
        res = max(float(grid_res_m), 0.02)
        origin = np.asarray(interior_min, dtype=np.float64).copy()
        span = np.asarray(interior_max, dtype=np.float64) - origin
        shape = tuple(int(math.floor(span[i] / res)) + 1 for i in range(3))
        cx = origin[0] + np.arange(shape[0], dtype=np.float64) * res
        cy = origin[1] + np.arange(shape[1], dtype=np.float64) * res
        cz = origin[2] + np.arange(shape[2], dtype=np.float64) * res

        gx, gy, gz = np.meshgrid(cx, cy, cz, indexing="ij")
        pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        dists = esdf.query_batch(pts).reshape(shape)
        free = dists >= float(clearance_m)

        # Restrict to connected interior component containing seed_point
        labeled, _ = ndimage_label(free)
        sidx = np.round((np.asarray(seed_point, dtype=np.float64) - origin) / res).astype(int)
        if np.all(sidx >= 0) and np.all(sidx < shape):
            slbl = int(labeled[sidx[0], sidx[1], sidx[2]])
            if slbl > 0:
                free = labeled == slbl
        return cls(
            origin=origin,
            res=res,
            shape=shape,
            static_free=free,
            centers_x=cx,
            centers_y=cy,
            centers_z=cz,
        )

    def world_to_idx(self, pos: np.ndarray) -> tuple[int, int, int]:
        idx = np.round((np.asarray(pos, dtype=np.float64).reshape(3) - self.origin) / self.res).astype(int)
        return (int(idx[0]), int(idx[1]), int(idx[2]))

    def is_in_bounds(self, idx: tuple[int, int, int]) -> bool:
        return (
            0 <= idx[0] < self.shape[0]
            and 0 <= idx[1] < self.shape[1]
            and 0 <= idx[2] < self.shape[2]
        )

    def mark_obstacle_points(
        self,
        free_grid: np.ndarray,
        obstacle_point_sets: Sequence[np.ndarray],
        *,
        clearance_m: float,
    ) -> np.ndarray:
        """Return a copy of ``free_grid`` with all cells within ``clearance_m`` of obstacles blocked."""
        out = free_grid.copy()
        c = float(clearance_m)
        nx, ny, nz = self.shape
        for pts in obstacle_point_sets:
            arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
            if arr.shape[0] == 0:
                continue
            pmin = arr.min(axis=0) - c
            pmax = arr.max(axis=0) + c
            i0 = max(0, int(math.floor((pmin[0] - self.origin[0]) / self.res)))
            i1 = min(nx - 1, int(math.ceil((pmax[0] - self.origin[0]) / self.res)))
            j0 = max(0, int(math.floor((pmin[1] - self.origin[1]) / self.res)))
            j1 = min(ny - 1, int(math.ceil((pmax[1] - self.origin[1]) / self.res)))
            k0 = max(0, int(math.floor((pmin[2] - self.origin[2]) / self.res)))
            k1 = min(nz - 1, int(math.ceil((pmax[2] - self.origin[2]) / self.res)))
            if i0 > i1 or j0 > j1 or k0 > k1:
                continue

            sub = out[i0 : i1 + 1, j0 : j1 + 1, k0 : k1 + 1]
            if not np.any(sub):
                continue
            gx, gy, gz = np.meshgrid(
                self.centers_x[i0 : i1 + 1],
                self.centers_y[j0 : j1 + 1],
                self.centers_z[k0 : k1 + 1],
                indexing="ij",
            )
            sub_pts = np.stack([gx[sub], gy[sub], gz[sub]], axis=1)
            tree = cKDTree(arr)
            dists, _ = tree.query(sub_pts, k=1)
            blocked = dists < c
            if np.any(blocked):
                si, sj, sk = np.nonzero(sub)
                out[i0 + si[blocked], j0 + sj[blocked], k0 + sk[blocked]] = False
        return out

    def astar_reachable(
        self,
        free_grid: np.ndarray,
        start: np.ndarray,
        goal: np.ndarray,
    ) -> bool:
        """6-connected 3D A* reachability check on ``free_grid``."""
        s_idx = self.world_to_idx(start)
        g_idx = self.world_to_idx(goal)
        if not self.is_in_bounds(s_idx) or not self.is_in_bounds(g_idx):
            return False
        if not bool(free_grid[s_idx]) or not bool(free_grid[g_idx]):
            return False
        if s_idx == g_idx:
            return True

        nx, ny, nz = self.shape
        gx, gy, gz = g_idx
        visited = np.zeros(self.shape, dtype=bool)
        g_score: dict[tuple[int, int, int], int] = {s_idx: 0}
        h0 = abs(s_idx[0] - gx) + abs(s_idx[1] - gy) + abs(s_idx[2] - gz)
        heap: list[tuple[int, int, tuple[int, int, int]]] = [(h0, 0, s_idx)]
        neighbors = (
            (1, 0, 0),
            (-1, 0, 0),
            (0, 1, 0),
            (0, -1, 0),
            (0, 0, 1),
            (0, 0, -1),
        )

        while heap:
            _, cost, cur = heapq.heappop(heap)
            if visited[cur]:
                continue
            if cur == g_idx:
                return True
            visited[cur] = True
            cx, cy, cz = cur
            ncost = cost + 1
            for dx, dy, dz in neighbors:
                nx_i, ny_i, nz_i = cx + dx, cy + dy, cz + dz
                if (
                    0 <= nx_i < nx
                    and 0 <= ny_i < ny
                    and 0 <= nz_i < nz
                    and not visited[nx_i, ny_i, nz_i]
                    and bool(free_grid[nx_i, ny_i, nz_i])
                ):
                    nxt = (nx_i, ny_i, nz_i)
                    if ncost < g_score.get(nxt, 1_000_000_000):
                        g_score[nxt] = ncost
                        h = abs(nx_i - gx) + abs(ny_i - gy) + abs(nz_i - gz)
                        heapq.heappush(heap, (ncost + h, ncost, nxt))
        return False


def check_3d_reachability(
    esdf: JemEsdf,
    obstacle_point_sets: Sequence[np.ndarray],
    start: np.ndarray,
    goal: np.ndarray,
    *,
    clearance_m: float = INTBALL2_RADIUS_M + 0.15,
    grid_res_m: float = 0.10,
    coarse_grid: CoarseReachabilityGrid | None = None,
) -> bool:
    """Verify that a 3D collision-free path exists from ``start`` to ``goal``."""
    grid = (
        coarse_grid
        if coarse_grid is not None
        else CoarseReachabilityGrid.from_esdf(
            esdf, clearance_m=clearance_m, grid_res_m=grid_res_m
        )
    )
    free = grid.mark_obstacle_points(
        grid.static_free, obstacle_point_sets, clearance_m=clearance_m
    )
    return grid.astar_reachable(free, start, goal)


def _sample_start_goal_pair(
    interior_pts: np.ndarray,
    recipe: ScenarioRecipe,
    rng: np.random.Generator,
    *,
    global_min_dist_m: float = 3.0,
    max_attempts: int = 4000,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a diverse ``(start, goal)`` pair from JEM interior free-space points."""
    min_dist = max(float(global_min_dist_m), float(recipe.min_route_dist_m))
    n = interior_pts.shape[0]
    if n < 2:
        raise RuntimeError("Insufficient JEM interior free-space voxels for endpoint sampling")

    for _ in range(max_attempts):
        i_s = int(rng.integers(0, n))
        i_g = int(rng.integers(0, n))
        if i_s == i_g:
            continue
        p_s = interior_pts[i_s]
        p_g = interior_pts[i_g]
        diff = p_g - p_s
        dist = float(np.linalg.norm(diff))
        if dist < min_dist:
            continue

        dx, dy, dz = abs(float(diff[0])), float(diff[1]), abs(float(diff[2]))
        if recipe.route_style == "long":
            if dy > -3.5:
                continue
        elif recipe.route_style == "reverse":
            if dy < 3.5:
                continue
        elif recipe.route_style == "diagonal":
            if dx < 0.55 or dz < 0.35:
                continue
        elif recipe.route_style == "zshift":
            if dz < 0.50:
                continue
        elif recipe.route_style == "narrow":
            if abs(dy) < 3.0:
                continue

        return np.round(p_s, 3), np.round(p_g, 3)

    raise RuntimeError(
        f"Failed to sample (start, goal) pair for {recipe.name!r} after {max_attempts} attempts"
    )


def _build_placed_human(
    slot: str,
    geom: CachedMeshGeometry,
    position: np.ndarray,
    yaw_rad: float,
    *,
    motion: MotionSpec | None = None,
    motion_dict: dict[str, Any] | None = None,
) -> PlacedHuman:
    # Round pose to YAML serialization precision BEFORE geometric verification
    # so verified geometry matches saved YAML values bit-for-bit.
    pos_rounded = tuple(round(float(v), 3) for v in position)
    yaw_rounded = round(float(yaw_rad), 3)
    rpy_rounded = (0.0, 0.0, yaw_rounded)
    yaw_rot = rpy_to_matrix(0.0, 0.0, yaw_rounded)
    rot_verts = geom.base_vertices @ yaw_rot.T
    rot_surf = geom.surface_points @ yaw_rot.T
    obs = HumanObstacle(
        name=slot,
        position=np.asarray(pos_rounded, dtype=np.float64),
        base_vertices=rot_verts,
        faces=geom.faces,
        drift_mps=np.zeros(3, dtype=np.float64),
        source_mode=geom.source_mode,
        mesh_path=geom.mesh_path,
        motion=motion,
    )
    return PlacedHuman(
        slot=slot,
        mesh=geom.name,
        position=pos_rounded,
        rotation_rpy=rpy_rounded,
        obstacle=obs,
        surface_points_local=rot_surf,
        motion=motion,
        motion_dict=motion_dict,
    )


def _validate_candidate_human(
    cand: PlacedHuman,
    existing: Sequence[PlacedHuman],
    start: np.ndarray,
    goal: np.ndarray,
    esdf: JemEsdf,
    coarse_grid: CoarseReachabilityGrid,
    cfg: GeneratorConfig,
) -> bool:
    """Run all physical validity checks on ``cand`` (static or dynamic) against ``existing``."""
    # 0. Distance-triggered crossing must not trigger immediately at start
    if (
        cand.motion is not None
        and cand.motion.trigger.type == "distance"
        and cand.motion.trigger.within_m is not None
    ):
        start_dist = float(
            np.linalg.norm(
                np.asarray(start, dtype=np.float64) - np.asarray(cand.position, dtype=np.float64)
            )
        )
        if start_dist <= float(cand.motion.trigger.within_m):
            return False

    step_m = float(cfg.waypoint_step_m)
    cand_sweeps = cand.swept_surface_points(waypoint_step_m=step_m)
    existing_sweeps = [h.swept_surface_points(waypoint_step_m=step_m) for h in existing]

    # 1. Fast surface check across all motion samples: wall, endpoints, human-human
    for _, surf_pts in cand_sweeps:
        ok_wall, _ = check_wall_clearance(surf_pts, esdf, wall_margin_m=cfg.wall_margin_m)
        if not ok_wall:
            return False
        ok_ep, _ = check_endpoint_clearance(
            surf_pts, start, goal, min_clearance_m=cfg.endpoint_clearance_m
        )
        if not ok_ep:
            return False
        for other_sweeps in existing_sweeps:
            for _, other_pts in other_sweeps:
                ok_sep, _ = check_human_separation(
                    surf_pts, other_pts, min_sep_m=cfg.human_sep_m
                )
                if not ok_sep:
                    return False

    # 2. Exact full-vertex wall clearance & exact triangle-mesh endpoint clearance
    if cand.motion is None:
        sample_positions = [np.asarray(cand.position, dtype=np.float64)]
    else:
        sample_positions = [
            pos
            for _, pos in sample_motion_positions(
                cand.position, cand.motion, waypoint_step_m=step_m
            )
        ]
    for pos in sample_positions:
        full_verts = cand.obstacle.base_vertices + pos[None, :]
        ok_wall_full, _ = check_wall_clearance(
            full_verts, esdf, wall_margin_m=cfg.wall_margin_m
        )
        if not ok_wall_full:
            return False
        ok_ep_exact, _ = check_endpoint_clearance(
            full_verts,
            start,
            goal,
            min_clearance_m=cfg.endpoint_clearance_m,
            vertices=full_verts,
            faces=cand.obstacle.faces,
        )
        if not ok_ep_exact:
            return False

    # 3. Full-sweep 3D reachability check incorporating both static and dynamic existing obstacles
    existing_static_pts = [
        h.surface_points_local + np.asarray(h.position, dtype=np.float64)[None, :]
        for h in existing
        if h.motion is None
    ]
    existing_dyn_sweeps = [
        sweeps for h, sweeps in zip(existing, existing_sweeps) if h.motion is not None
    ]
    base_free_static = coarse_grid.mark_obstacle_points(
        coarse_grid.static_free,
        existing_static_pts,
        clearance_m=cfg.reachability_clearance_m,
    )
    all_existing_dyn_pts = [
        pts for sweeps in existing_dyn_sweeps for _, pts in sweeps
    ]

    for _, cand_pts in cand_sweeps:
        grid_cand = coarse_grid.mark_obstacle_points(
            base_free_static,
            [cand_pts],
            clearance_m=cfg.reachability_clearance_m,
        )
        if not existing_dyn_sweeps:
            if not coarse_grid.astar_reachable(grid_cand, start, goal):
                return False
            continue

        # Fast sufficient check: if reachable even against the union of all existing
        # dynamic swept poses, every simultaneous pose combination is guaranteed reachable.
        grid_union = coarse_grid.mark_obstacle_points(
            grid_cand,
            all_existing_dyn_pts,
            clearance_m=cfg.reachability_clearance_m,
        )
        if coarse_grid.astar_reachable(grid_union, start, goal):
            continue

        # Exact per-pose check against each existing dynamic obstacle's swept positions.
        for other_sweeps in existing_dyn_sweeps:
            for _, other_pts in other_sweeps:
                grid_pair = coarse_grid.mark_obstacle_points(
                    grid_cand,
                    [other_pts],
                    clearance_m=cfg.reachability_clearance_m,
                )
                if not coarse_grid.astar_reachable(grid_pair, start, goal):
                    return False

    return True


def _sample_corridor_point(
    start: np.ndarray,
    goal: np.ndarray,
    rng: np.random.Generator,
    *,
    corridor_bias_m: float,
    frac_range: tuple[float, float] = (0.18, 0.82),
) -> np.ndarray:
    """Sample a candidate obstacle anchor near the ``start -> goal`` corridor."""
    t = float(rng.uniform(frac_range[0], frac_range[1]))
    base = start + t * (goal - start)
    offset = rng.uniform(-corridor_bias_m, corridor_bias_m, size=3)
    cand = base + offset
    cand = np.clip(cand, JEM_INTERIOR_MIN + 0.20, JEM_INTERIOR_MAX - 0.20)
    return cand


def _build_dynamic_motion(
    kind: str,
    base_pos: np.ndarray,
    start: np.ndarray,
    goal: np.ndarray,
    rng: np.random.Generator,
) -> tuple[MotionSpec, dict[str, Any]]:
    """Construct a MotionSpec and its YAML dict for patrol or distance-triggered crossing."""
    route_vec = goal - start
    route_dir = route_vec / max(float(np.linalg.norm(route_vec)), 1e-6)
    # Lateral direction roughly perpendicular to corridor axis in XY/XZ
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    lat = np.cross(route_dir, up)
    lat_norm = float(np.linalg.norm(lat))
    lat_dir = lat / lat_norm if lat_norm > 1e-3 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    sign = 1.0 if float(rng.random()) < 0.5 else -1.0

    if kind == "patrol_sine":
        # Smooth lateral/vertical oscillation across the corridor
        amp_lat = float(rng.uniform(0.28, 0.48)) * sign
        amp_z = float(rng.uniform(-0.18, 0.18))
        amp_vec = lat_dir * amp_lat + np.array([0.0, 0.0, amp_z], dtype=np.float64)
        amp_tuple = tuple(round(float(v), 3) for v in amp_vec)
        period_s = round(float(rng.uniform(14.0, 22.0)), 1)
        spec = MotionSpec(
            mode="kinematic",
            trigger=MotionTriggerSpec(type="immediate"),
            profile="sine",
            amplitude=amp_tuple,
            period_s=period_s,
        )
        mdict: dict[str, Any] = {
            "mode": "kinematic",
            "trigger": {"type": "immediate"},
            "profile": "sine",
            "amplitude": list(amp_tuple),
            "period_s": period_s,
        }
        return spec, mdict

    if kind == "patrol_waypoints":
        # Back-and-forth looping patrol between base_pos and a displaced waypoint
        disp_lat = float(rng.uniform(0.35, 0.65)) * sign
        disp_y = float(rng.uniform(-0.35, 0.35))
        disp_z = float(rng.uniform(-0.20, 0.20))
        wp = base_pos + lat_dir * disp_lat + np.array([0.0, disp_y, disp_z], dtype=np.float64)
        wp_tuple = tuple(round(float(v), 3) for v in wp)
        speed_mps = round(float(rng.uniform(0.08, 0.14)), 3)
        spec = MotionSpec(
            mode="kinematic",
            trigger=MotionTriggerSpec(type="immediate"),
            profile="waypoints",
            points=(wp_tuple,),
            speed_mps=speed_mps,
            loop=True,
        )
        mdict = {
            "mode": "kinematic",
            "trigger": {"type": "immediate"},
            "profile": "waypoints",
            "points": [list(wp_tuple)],
            "speed_mps": speed_mps,
            "loop": True,
        }
        return spec, mdict

    if kind == "cross_trigger":
        # Distance-triggered crossing across the corridor, stopping safely inside JEM
        cross_dist = float(rng.uniform(0.45, 0.75)) * sign
        dz = float(rng.uniform(-0.18, 0.18))
        target = base_pos + lat_dir * cross_dist + np.array([0.0, 0.0, dz], dtype=np.float64)
        target_tuple = tuple(round(float(v), 3) for v in target)
        within_m = round(float(rng.uniform(1.8, 2.8)), 2)
        speed_mps = round(float(rng.uniform(0.10, 0.16)), 3)
        spec = MotionSpec(
            mode="kinematic",
            trigger=MotionTriggerSpec(type="distance", within_m=within_m),
            profile="waypoints",
            points=(target_tuple,),
            speed_mps=speed_mps,
            loop=False,
        )
        mdict = {
            "mode": "kinematic",
            "trigger": {"type": "distance", "within_m": within_m},
            "profile": "waypoints",
            "points": [list(target_tuple)],
            "speed_mps": speed_mps,
            "loop": False,
        }
        return spec, mdict

    raise ValueError(f"Unsupported dynamic kind: {kind!r}")


def generate_single_scenario(
    recipe: ScenarioRecipe,
    esdf: JemEsdf,
    interior_pts: np.ndarray,
    coarse_grid: CoarseReachabilityGrid,
    mesh_lib: Sequence[CachedMeshGeometry],
    rng: np.random.Generator,
    cfg: GeneratorConfig,
    *,
    max_route_retries: int = 25,
    max_human_attempts: int = 250,
) -> dict[str, Any]:
    """Generate and physically verify one holdout scenario matching ``recipe``."""
    for _ in range(max_route_retries):
        start, goal = _sample_start_goal_pair(
            interior_pts,
            recipe,
            rng,
            global_min_dist_m=cfg.min_route_dist_m,
        )
        placed: list[PlacedHuman] = []
        ok_all = True

        # Place static humans first so subsequent dynamic humans verify their full
        # trajectory sweeps against all static obstacles in 3D A* reachability.
        for s_idx in range(1, recipe.n_static_humans + 1):
            found = False
            # Spread staggered fractions along the route for multi-human scenarios
            if recipe.n_static_humans >= 2:
                lo = 0.16 + 0.64 * (s_idx - 1) / recipe.n_static_humans
                hi = 0.16 + 0.64 * s_idx / recipe.n_static_humans
                frac_range = (max(0.15, lo - 0.08), min(0.85, hi + 0.08))
            else:
                frac_range = (0.25, 0.75)

            for attempt in range(max_human_attempts):
                geom = mesh_lib[int(rng.integers(0, len(mesh_lib)))]
                yaw = round(float(rng.uniform(0.0, 2.0 * math.pi)), 3)
                # Gradually relax corridor bias if tight placement fails
                bias = recipe.corridor_bias_m + (0.25 if attempt > max_human_attempts // 2 else 0.0)
                pos = np.round(
                    _sample_corridor_point(
                        start, goal, rng, corridor_bias_m=bias, frac_range=frac_range
                    ),
                    3,
                )
                cand = _build_placed_human(
                    slot=f"human_{s_idx}",
                    geom=geom,
                    position=pos,
                    yaw_rad=yaw,
                )
                if _validate_candidate_human(
                    cand, placed, start, goal, esdf, coarse_grid, cfg
                ):
                    placed.append(cand)
                    found = True
                    break
            if not found:
                ok_all = False
                break

        if not ok_all:
            continue

        # Place dynamic humans after static humans, checking all swept positions
        # against both static and previously placed dynamic obstacles.
        for d_idx, kind in enumerate(recipe.dynamic_kinds, start=1):
            found = False
            for _ in range(max_human_attempts):
                geom = mesh_lib[int(rng.integers(0, len(mesh_lib)))]
                yaw = round(float(rng.uniform(0.0, 2.0 * math.pi)), 3)
                pos = np.round(
                    _sample_corridor_point(
                        start, goal, rng, corridor_bias_m=recipe.corridor_bias_m
                    ),
                    3,
                )
                motion_spec, motion_dict = _build_dynamic_motion(kind, pos, start, goal, rng)
                cand = _build_placed_human(
                    slot=f"dyn_human_{d_idx}",
                    geom=geom,
                    position=pos,
                    yaw_rad=yaw,
                    motion=motion_spec,
                    motion_dict=motion_dict,
                )
                if _validate_candidate_human(
                    cand, placed, start, goal, esdf, coarse_grid, cfg
                ):
                    placed.append(cand)
                    found = True
                    break
            if not found:
                ok_all = False
                break

        if ok_all:
            obs_entries: list[dict[str, Any]] = []
            for h in placed:
                entry: dict[str, Any] = {
                    "slot": h.slot,
                    "type": "mesh",
                    "mesh": h.mesh,
                    "position": list(h.position),
                    "rotation_rpy": list(h.rotation_rpy),
                }
                if h.motion_dict is not None:
                    entry["motion"] = h.motion_dict
                obs_entries.append(entry)
            return {
                "start": [round(float(v), 3) for v in start],
                "goal": [round(float(v), 3) for v in goal],
                "obstacles": obs_entries,
            }

    raise RuntimeError(
        f"Failed to generate physically valid scenario {recipe.name!r} "
        f"after {max_route_retries} route retries"
    )


def generate_holdout_suite(
    esdf: JemEsdf,
    *,
    cfg: GeneratorConfig | None = None,
    mesh_dir: Path | str | None = None,
    recipes: Sequence[ScenarioRecipe] = DEFAULT_RECIPES,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate the full holdout pattern YAML payload and realistic benchmark config payload."""
    eff_cfg = cfg if cfg is not None else GeneratorConfig()
    rng = np.random.default_rng(int(eff_cfg.seed))

    mesh_lib = load_mesh_library(
        mesh_dir=mesh_dir,
        require_dae=eff_cfg.require_dae,
        base_mesh_rpy=eff_cfg.base_mesh_rpy,
        mesh_scale=eff_cfg.mesh_scale,
        surface_voxel_m=eff_cfg.surface_voxel_m,
    )
    interior_mask = extract_jem_interior_mask(
        esdf, min_wall_clearance_m=eff_cfg.start_goal_wall_clearance_m
    )
    ix, iy, iz = np.nonzero(interior_mask)
    interior_pts = esdf.origin[None, :] + np.stack([ix, iy, iz], axis=1) * esdf.res

    coarse_grid = CoarseReachabilityGrid.from_esdf(
        esdf,
        clearance_m=eff_cfg.reachability_clearance_m,
        grid_res_m=eff_cfg.reachability_res_m,
    )

    patterns_map: dict[str, Any] = {}
    for recipe in recipes:
        patterns_map[recipe.name] = generate_single_scenario(
            recipe,
            esdf,
            interior_pts,
            coarse_grid,
            mesh_lib,
            rng,
            eff_cfg,
        )

    patterns_payload: dict[str, Any] = {"patterns": patterns_map}
    benchmark_cfg: dict[str, Any] = {
        "patterns_file": "generalization_patterns.yaml",
        "levels": ["realistic"],
        "patterns": [r.name for r in recipes],
        "seeds": [0],
        "latency_override_ms": 50.0,
        "max_time_s": 140.0,
        "attitude_mode": "face_travel",
        "save_trajectory": True,
        "methods": ["replan_gcopter", "replan_space_gcopter", "replan_space_gcopter_wls"],
    }
    return patterns_payload, benchmark_cfg


def write_holdout_outputs(
    patterns_payload: dict[str, Any],
    benchmark_cfg: dict[str, Any],
    *,
    patterns_out: Path,
    config_out: Path,
    seed: int,
    source_mode: str,
) -> None:
    """Serialize patterns YAML and benchmark config YAML with clean header comments."""
    patterns_out.parent.mkdir(parents=True, exist_ok=True)
    config_out.parent.mkdir(parents=True, exist_ok=True)

    # Link config_out -> patterns_out using relative name if in the same directory
    cfg_to_write = dict(benchmark_cfg)
    if patterns_out.resolve().parent == config_out.resolve().parent:
        cfg_to_write["patterns_file"] = patterns_out.name
    else:
        cfg_to_write["patterns_file"] = str(patterns_out)

    pat_header = (
        "# Auto-generated unseen holdout obstacle patterns for generalization evaluation.\n"
        f"# Generator: eval/headless/tools/gen_holdout_scenarios.py (seed={seed}, mesh_source={source_mode})\n"
        "# Verified against static JEM ESDF wall clearance, pairwise human separation,\n"
        "# endpoint clearance, 3D A* reachability, and dynamic trajectory sweeps.\n"
    )
    with patterns_out.open("w", encoding="utf-8") as f:
        f.write(pat_header)
        yaml.safe_dump(patterns_payload, f, sort_keys=False, default_flow_style=None)

    cfg_header = (
        "# Fixed realistic unseen-configuration generalization benchmark suite.\n"
        f"# Generated deterministically with seed={seed} (mesh_source={source_mode}).\n"
    )
    with config_out.open("w", encoding="utf-8") as f:
        f.write(cfg_header)
        yaml.safe_dump(cfg_to_write, f, sort_keys=False, default_flow_style=None)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate physically verified unseen holdout scenarios for eval/headless."
    )
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    p.add_argument(
        "--patterns-out",
        type=Path,
        default=DEFAULT_PATTERNS_OUT,
        help="Output path for generated pattern YAML.",
    )
    p.add_argument(
        "--config-out",
        type=Path,
        default=DEFAULT_CONFIG_OUT,
        help="Output path for realistic generalization benchmark config YAML.",
    )
    p.add_argument(
        "--mesh-dir",
        type=Path,
        default=None,
        help="Directory containing human .dae meshes (overrides auto-discovery).",
    )
    p.add_argument(
        "--maps-dir",
        type=Path,
        default=None,
        help="Directory containing jem_esdf.{npy,json} (defaults to gnc_py/maps).",
    )
    p.add_argument(
        "--require-dae",
        action="store_true",
        default=True,
        help="Fail explicitly if real .dae meshes are unavailable (default: True).",
    )
    p.add_argument(
        "--allow-capsule-fallback",
        action="store_true",
        default=False,
        help="Allow procedural capsule fallback when .dae meshes are unavailable (for lightweight tests).",
    )
    p.add_argument(
        "--wall-margin",
        type=float,
        default=0.05,
        help="Min human-to-wall ESDF margin [m] (default 0.05 > 0.043 m ESDF quantization error).",
    )
    p.add_argument("--human-sep", type=float, default=0.25, help="Min human-to-human separation [m].")
    p.add_argument(
        "--endpoint-clearance",
        type=float,
        default=0.60,
        help="Min start/goal-to-human clearance [m].",
    )
    p.add_argument(
        "--start-goal-wall-clearance",
        type=float,
        default=0.25,
        help="Min start/goal-to-wall ESDF clearance [m].",
    )
    p.add_argument("--min-route-dist", type=float, default=3.0, help="Min start-to-goal distance [m].")
    p.add_argument(
        "--reachability-res",
        type=float,
        default=0.10,
        help="Coarse 3D A* grid resolution [m].",
    )
    p.add_argument(
        "--reachability-clearance",
        type=float,
        default=INTBALL2_RADIUS_M + 0.15,
        help="Inflated obstacle clearance for 3D reachability check [m].",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    require_dae = bool(args.require_dae) and not bool(args.allow_capsule_fallback)
    cfg = GeneratorConfig(
        seed=int(args.seed),
        require_dae=require_dae,
        wall_margin_m=float(args.wall_margin),
        human_sep_m=float(args.human_sep),
        endpoint_clearance_m=float(args.endpoint_clearance),
        start_goal_wall_clearance_m=float(args.start_goal_wall_clearance),
        min_route_dist_m=float(args.min_route_dist),
        reachability_res_m=float(args.reachability_res),
        reachability_clearance_m=float(args.reachability_clearance),
    )

    esdf = JemEsdf(maps_dir=args.maps_dir)
    patterns_payload, benchmark_cfg = generate_holdout_suite(
        esdf,
        cfg=cfg,
        mesh_dir=args.mesh_dir,
    )
    resolved_dir = resolve_holdout_mesh_dir(args.mesh_dir)
    source_mode = "dae" if resolved_dir is not None else "capsule"

    write_holdout_outputs(
        patterns_payload,
        benchmark_cfg,
        patterns_out=args.patterns_out,
        config_out=args.config_out,
        seed=cfg.seed,
        source_mode=source_mode,
    )
    n_pat = len(patterns_payload["patterns"])
    print(
        f"Generated {n_pat} verified holdout scenarios (seed={cfg.seed}, mesh_source={source_mode}):\n"
        f"  patterns: {args.patterns_out}\n"
        f"  config:   {args.config_out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

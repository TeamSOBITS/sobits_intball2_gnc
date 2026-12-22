"""Human obstacle geometry with ROS package `.dae` auto-discovery and capsule fallback.

Primary mode: discovers Collada (`.dae`) human obstacle meshes from the
``intball2_programs`` ROS 2 package share directory (matching the URIs in
``gnc_py/config/virtual_camera.yaml``).
Fallback mode: generates a procedural capsule triangle mesh when
``intball2_programs`` is not installed, avoiding vendored binary meshes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import os
import warnings
import xml.etree.ElementTree as ET

import numpy as np


DEFAULT_DRIFT_MPS = np.array([0.00063, 0.0, 0.0], dtype=np.float64)


def _rot_x(rad: float) -> np.ndarray:
    c, s = float(np.cos(rad)), float(np.sin(rad))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(rad: float) -> np.ndarray:
    c, s = float(np.cos(rad)), float(np.sin(rad))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(rad: float) -> np.ndarray:
    c, s = float(np.cos(rad)), float(np.sin(rad))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    return _rot_z(yaw) @ _rot_y(pitch) @ _rot_x(roll)


PLACEMENT_ROT = rpy_to_matrix(3.14159, 0.0, 0.0)


def discover_human_mesh_dir(override_dir: str | Path | None = None) -> Path | None:
    """Locate ``intball2_programs/media/meshes/human_obstacles`` if available."""
    candidates: list[Path] = []
    if override_dir is not None:
        candidates.append(Path(override_dir))
    env_dir = os.environ.get("INTBALL2_HUMAN_MESH_DIR")
    if env_dir:
        candidates.append(Path(env_dir))

    try:
        from ament_index_python.packages import get_package_share_directory

        share = Path(get_package_share_directory("intball2_programs"))
        candidates.append(share / "media" / "meshes" / "human_obstacles")
    except Exception:
        pass

    for prefix in os.environ.get("AMENT_PREFIX_PATH", "").split(":"):
        if prefix:
            candidates.append(
                Path(prefix)
                / "share"
                / "intball2_programs"
                / "media"
                / "meshes"
                / "human_obstacles"
            )

    # Search sibling source trees relative to repo/workspace parents so `.dae`
    # meshes are found reliably even when AMENT_PREFIX_PATH is unset.
    mesh_rel = Path("intball2_programs") / "media" / "meshes" / "human_obstacles"
    repo_root = Path(__file__).resolve().parents[3]
    seen_parents: set[Path] = set()
    for parent in repo_root.parents[:4]:
        if parent in seen_parents:
            continue
        seen_parents.add(parent)
        candidates.append(parent / mesh_rel)
        candidates.append(parent / "intball2_common" / mesh_rel)
        candidates.append(parent / "src" / mesh_rel)

    for cand in candidates:
        if cand.is_dir() and any(cand.glob("*.dae")):
            return cand
    return None


def resolve_mesh_uri(
    uri: str,
    mesh_dir: Path | None = None,
) -> Path | None:
    """Resolve a ``package://intball2_programs/...`` URI or bare filename to a local `.dae`."""
    if not uri:
        return None
    base_dir = mesh_dir if mesh_dir is not None else discover_human_mesh_dir()
    if uri.startswith("package://"):
        rel = uri[len("package://") :]
        parts = rel.split("/", 1)
        if len(parts) == 2:
            pkg, subpath = parts
            if base_dir is not None:
                cand = base_dir / Path(subpath).name
                if cand.is_file():
                    return cand
            try:
                from ament_index_python.packages import get_package_share_directory

                p = Path(get_package_share_directory(pkg)) / subpath
                if p.is_file():
                    return p
            except Exception:
                pass
    else:
        p = Path(uri)
        if p.is_file():
            return p
        if base_dir is not None:
            cand = base_dir / p.name
            if cand.is_file():
                return cand
    return None


def _dae_node_local_matrix(node: ET.Element, strip_fn) -> np.ndarray:
    """Compute the 4x4 local transform matrix of a Collada <node>."""
    mat = np.eye(4, dtype=np.float64)
    for child in node:
        tag = strip_fn(child.tag)
        if not child.text:
            continue
        vals = np.fromstring(child.text.strip(), sep=" ", dtype=np.float64)
        if tag == "matrix" and vals.size == 16:
            mat = mat @ vals.reshape(4, 4)
        elif tag == "translate" and vals.size == 3:
            t = np.eye(4, dtype=np.float64)
            t[:3, 3] = vals
            mat = mat @ t
        elif tag == "scale" and vals.size == 3:
            s = np.diag([vals[0], vals[1], vals[2], 1.0])
            mat = mat @ s
        elif tag == "rotate" and vals.size == 4:
            axis = vals[:3]
            norm = float(np.linalg.norm(axis))
            if norm > 1e-12:
                ux, uy, uz = axis / norm
                ang = np.deg2rad(vals[3])
                c, s = float(np.cos(ang)), float(np.sin(ang))
                omc = 1.0 - c
                r = np.eye(4, dtype=np.float64)
                r[:3, :3] = np.array(
                    [
                        [c + ux * ux * omc, ux * uy * omc - uz * s, ux * uz * omc + uy * s],
                        [uy * ux * omc + uz * s, c + uy * uy * omc, uy * uz * omc - ux * s],
                        [uz * ux * omc - uy * s, uz * uy * omc + ux * s, c + uz * uz * omc],
                    ],
                    dtype=np.float64,
                )
                mat = mat @ r
    return mat


def load_dae_triangles(dae_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse triangle vertices (N, 3) and face indices (M, 3) from a Collada `.dae` file."""
    tree = ET.parse(str(dae_path))
    root = tree.getroot()

    def _strip(tag: str) -> str:
        return tag.split("}", 1)[-1] if "}" in tag else tag

    # Parse asset unit scale and up_axis
    unit_scale = 1.0
    up_axis = "Z_UP"
    for child in root:
        if _strip(child.tag) == "asset":
            for sub in child:
                stag = _strip(sub.tag)
                if stag == "unit" and "meter" in sub.attrib:
                    try:
                        unit_scale = float(sub.attrib["meter"])
                    except ValueError:
                        pass
                elif stag == "up_axis" and sub.text:
                    up_axis = sub.text.strip().upper()

    root_tf = np.eye(4, dtype=np.float64)
    if unit_scale != 1.0:
        root_tf[:3, :3] *= unit_scale
    if up_axis == "Y_UP":
        rot_x = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
        root_tf = rot_x @ root_tf
    elif up_axis == "X_UP":
        rot_y = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
        root_tf = rot_y @ root_tf

    # Collect world transforms for <instance_geometry> nodes in <library_visual_scenes>
    geom_transforms: dict[str, list[np.ndarray]] = {}

    def _walk_scene_node(node: ET.Element, parent_mat: np.ndarray) -> None:
        cur_mat = parent_mat @ _dae_node_local_matrix(node, _strip)
        for child in node:
            ctag = _strip(child.tag)
            if ctag == "instance_geometry":
                gid = child.attrib.get("url", "").lstrip("#")
                if gid:
                    geom_transforms.setdefault(gid, []).append(cur_mat)
            elif ctag == "node":
                _walk_scene_node(child, cur_mat)

    for child in root:
        if _strip(child.tag) == "library_visual_scenes":
            for vs in child:
                if _strip(vs.tag) == "visual_scene":
                    for n in vs:
                        if _strip(n.tag) == "node":
                            _walk_scene_node(n, root_tf)

    all_verts: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    vert_offset = 0

    for geom in root.iter():
        if _strip(geom.tag) != "geometry":
            continue
        geom_id = geom.attrib.get("id", "")
        mesh = None
        for child in geom:
            if _strip(child.tag) == "mesh":
                mesh = child
                break
        if mesh is None:
            continue

        # Map source id -> float array
        sources: dict[str, np.ndarray] = {}
        for src in mesh:
            if _strip(src.tag) != "source":
                continue
            sid = src.attrib.get("id", "")
            for sub in src:
                if _strip(sub.tag) == "float_array" and sub.text:
                    vals = np.fromstring(sub.text.strip(), sep=" ", dtype=np.float64)
                    sources[sid] = vals

        # Map vertices id -> position source id
        vertices_map: dict[str, str] = {}
        for vnode in mesh:
            if _strip(vnode.tag) != "vertices":
                continue
            vid = vnode.attrib.get("id", "")
            for inp in vnode:
                if _strip(inp.tag) == "input" and inp.attrib.get("semantic") == "POSITION":
                    vertices_map[vid] = inp.attrib.get("source", "").lstrip("#")

        # Parse triangles / polylist
        for prim in mesh:
            ptag = _strip(prim.tag)
            if ptag not in ("triangles", "polylist"):
                continue
            inputs: list[tuple[str, str, int]] = []
            p_text = ""
            vcount_text = ""
            for child in prim:
                ctag = _strip(child.tag)
                if ctag == "input":
                    inputs.append(
                        (
                            child.attrib.get("semantic", ""),
                            child.attrib.get("source", "").lstrip("#"),
                            int(child.attrib.get("offset", "0")),
                        )
                    )
                elif ctag == "p" and child.text:
                    p_text = child.text.strip()
                elif ctag == "vcount" and child.text:
                    vcount_text = child.text.strip()
            if not p_text or not inputs:
                continue

            stride = max(off for _, _, off in inputs) + 1
            vert_input = next((x for x in inputs if x[0] == "VERTEX"), None)
            if vert_input is None:
                continue
            pos_src_id = vertices_map.get(vert_input[1], vert_input[1])
            raw_pos = sources.get(pos_src_id)
            if raw_pos is None or raw_pos.size < 9:
                continue
            verts = raw_pos.reshape(-1, 3)
            raw_idx = np.fromstring(p_text, sep=" ", dtype=np.int64)
            v_off = vert_input[2]

            faces_list: list[tuple[int, int, int]] = []
            if ptag == "triangles":
                v_indices = raw_idx[v_off::stride]
                n_tri = v_indices.size // 3
                tri = v_indices[: n_tri * 3].reshape(n_tri, 3)
                faces_arr = tri + vert_offset
            else:
                vcounts = np.fromstring(vcount_text, sep=" ", dtype=np.int64)
                cursor = 0
                for vc in vcounts:
                    poly = [
                        int(raw_idx[(cursor + k) * stride + v_off]) + vert_offset
                        for k in range(int(vc))
                    ]
                    cursor += int(vc)
                    for k in range(1, len(poly) - 1):
                        faces_list.append((poly[0], poly[k], poly[k + 1]))
                faces_arr = (
                    np.asarray(faces_list, dtype=np.int64)
                    if faces_list
                    else np.zeros((0, 3), dtype=np.int64)
                )

            tfs = geom_transforms.get(geom_id) or [root_tf]
            raw_faces = faces_arr - vert_offset
            for tf in tfs:
                tf_verts = verts @ tf[:3, :3].T + tf[:3, 3]
                all_verts.append(tf_verts)
                all_faces.append(raw_faces + vert_offset)
                vert_offset += tf_verts.shape[0]

    if not all_verts or not all_faces:
        raise ValueError(f"No triangle geometry found in Collada file: {dae_path}")
    return np.vstack(all_verts), np.vstack(all_faces)


def make_capsule_mesh(
    radius: float = 0.24,
    half_length: float = 0.58,
    n_radial: int = 24,
    n_rings: int = 6,
    n_cyl_rings: int = 18,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a dense procedural capsule triangle mesh centered at the origin along Z."""
    rings: list[tuple[float, float]] = []
    # Bottom hemisphere (excluding south pole)
    for i in range(1, n_rings + 1):
        phi = -0.5 * np.pi + (0.5 * np.pi) * (i / n_rings)
        rings.append((radius * np.cos(phi), -half_length + radius * np.sin(phi)))
    # Cylinder body rings for watertight depth rendering
    for i in range(1, n_cyl_rings):
        z = -half_length + (2.0 * half_length) * (i / n_cyl_rings)
        rings.append((radius, z))
    # Top hemisphere (excluding north pole)
    for i in range(n_rings):
        phi = (0.5 * np.pi) * (i / n_rings)
        rings.append((radius * np.cos(phi), half_length + radius * np.sin(phi)))

    angles = np.linspace(0.0, 2.0 * np.pi, n_radial, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    verts: list[np.ndarray] = [
        np.array([0.0, 0.0, -(half_length + radius)], dtype=np.float64)
    ]
    for r, z in rings:
        for c, s in zip(cos_a, sin_a):
            verts.append(np.array([r * c, r * s, z], dtype=np.float64))
    verts.append(np.array([0.0, 0.0, half_length + radius], dtype=np.float64))

    verts_arr = np.vstack(verts)
    south_idx = 0
    north_idx = verts_arr.shape[0] - 1
    n_ring_total = len(rings)

    faces: list[tuple[int, int, int]] = []
    # South cap
    for j in range(n_radial):
        jn = (j + 1) % n_radial
        faces.append((south_idx, 1 + jn, 1 + j))
    # Side quads
    for r_idx in range(n_ring_total - 1):
        b0 = 1 + r_idx * n_radial
        b1 = 1 + (r_idx + 1) * n_radial
        for j in range(n_radial):
            jn = (j + 1) % n_radial
            faces.append((b0 + j, b0 + jn, b1 + jn))
            faces.append((b0 + j, b1 + jn, b1 + j))
    # North cap
    top_base = 1 + (n_ring_total - 1) * n_radial
    for j in range(n_radial):
        jn = (j + 1) % n_radial
        faces.append((top_base + j, top_base + jn, north_idx))

    return verts_arr, np.asarray(faces, dtype=np.int64)


@dataclass
class HumanObstacle:
    """Floating obstacle with exact triangle surface, optional drift, and optional motion spec."""

    name: str
    position: np.ndarray
    base_vertices: np.ndarray
    faces: np.ndarray
    drift_mps: np.ndarray
    source_mode: str  # "dae", "capsule", or "box"
    mesh_path: str | None = None
    motion: object | None = None
    tf_frame: str | None = None
    _motion_ctrl: object | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.motion is not None:
            from eval.headless.core.motion import MotionController

            self._motion_ctrl = MotionController(self.position, self.motion)

    def reset_motion(self) -> None:
        """Reset any latched motion trigger state for trial repeatability."""
        if self._motion_ctrl is not None:
            self._motion_ctrl.reset()

    def center_at(self, t: float = 0.0, robot_pos: np.ndarray | None = None) -> np.ndarray:
        if self._motion_ctrl is not None:
            pos, _, _ = self._motion_ctrl.evaluate(float(t), robot_pos_iss=robot_pos)
            return pos
        return self.position + self.drift_mps * float(t)

    def vertices_at(self, t: float = 0.0, robot_pos: np.ndarray | None = None) -> np.ndarray:
        center = self.center_at(t, robot_pos=robot_pos)
        return self.base_vertices + center[None, :]

    def sample_points(
        self,
        max_points: int = 800,
        t: float = 0.0,
        robot_pos: np.ndarray | None = None,
    ) -> np.ndarray:
        verts = self.vertices_at(t, robot_pos=robot_pos)
        if max_points > 0 and verts.shape[0] > max_points:
            stride = max(1, verts.shape[0] // max_points)
            verts = verts[::stride]
        return verts

    def min_distance(
        self, point: np.ndarray, t: float = 0.0, robot_pos: np.ndarray | None = None
    ) -> float:
        verts = self.vertices_at(t, robot_pos=robot_pos)
        return float(point_to_mesh_distance(np.asarray(point, dtype=np.float64), verts, self.faces))

    def segment_intersects(
        self, p0: np.ndarray, p1: np.ndarray, t: float = 0.0, robot_pos: np.ndarray | None = None
    ) -> bool:
        verts = self.vertices_at(t, robot_pos=robot_pos)
        return segment_intersects_mesh(
            np.asarray(p0, dtype=np.float64),
            np.asarray(p1, dtype=np.float64),
            verts,
            self.faces,
        )


def make_box_mesh(
    size: tuple[float, float, float] | np.ndarray,
    step: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a subdivided watertight box triangle mesh centered at the origin.

    Subdividing each face ensures dense surface vertices for depth-camera
    rendering and oracle point sampling while keeping exact triangle distance
    and ray-intersection queries.
    """
    sx, sy, sz = (float(v) for v in np.asarray(size, dtype=np.float64).reshape(3))
    if sx <= 0.0 or sy <= 0.0 or sz <= 0.0:
        raise ValueError(f"Box size dimensions must be positive, got {(sx, sy, sz)}")
    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
    step = max(float(step), 1e-3)

    nx = max(2, int(np.ceil(sx / step)) + 1)
    ny = max(2, int(np.ceil(sy / step)) + 1)
    nz = max(2, int(np.ceil(sz / step)) + 1)

    all_verts: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    offset = 0

    def _add_face(u_vals: np.ndarray, v_vals: np.ndarray, to_xyz, flip: bool = False) -> None:
        nonlocal offset
        nu, nv = len(u_vals), len(v_vals)
        uu, vv = np.meshgrid(u_vals, v_vals, indexing="ij")
        pts = np.stack(to_xyz(uu, vv), axis=-1).reshape(-1, 3)
        faces: list[tuple[int, int, int]] = []
        for i in range(nu - 1):
            for j in range(nv - 1):
                i00 = offset + i * nv + j
                i10 = offset + (i + 1) * nv + j
                i11 = offset + (i + 1) * nv + (j + 1)
                i01 = offset + i * nv + (j + 1)
                if flip:
                    faces.append((i00, i11, i10))
                    faces.append((i00, i01, i11))
                else:
                    faces.append((i00, i10, i11))
                    faces.append((i00, i11, i01))
        all_verts.append(pts)
        all_faces.append(np.asarray(faces, dtype=np.int64))
        offset += pts.shape[0]

    xs = np.linspace(-hx, hx, nx)
    ys = np.linspace(-hy, hy, ny)
    zs = np.linspace(-hz, hz, nz)

    _add_face(xs, ys, lambda u, v: (u, v, np.full_like(u, hz)), flip=False)
    _add_face(xs, ys, lambda u, v: (u, v, np.full_like(u, -hz)), flip=True)
    _add_face(xs, zs, lambda u, v: (u, np.full_like(u, hy), v), flip=True)
    _add_face(xs, zs, lambda u, v: (u, np.full_like(u, -hy), v), flip=False)
    _add_face(ys, zs, lambda u, v: (np.full_like(u, hx), u, v), flip=False)
    _add_face(ys, zs, lambda u, v: (np.full_like(u, -hx), u, v), flip=True)

    return np.vstack(all_verts), np.vstack(all_faces)


def build_box_obstacle(
    name: str,
    position: np.ndarray,
    size: tuple[float, float, float] | np.ndarray,
    *,
    rotation_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
    drift_mps: np.ndarray | None = None,
    step: float = 0.05,
    motion: object | None = None,
    tf_frame: str | None = None,
) -> HumanObstacle:
    """Create a box obstacle compatible with offline collision and depth rendering."""
    pos = np.asarray(position, dtype=np.float64).reshape(3)
    drift = (
        np.asarray(drift_mps, dtype=np.float64).reshape(3)
        if drift_mps is not None
        else np.zeros(3, dtype=np.float64)
    )
    verts, faces = make_box_mesh(size, step=step)
    rot = rpy_to_matrix(*(float(v) for v in rotation_rpy))
    verts = verts @ rot.T
    return HumanObstacle(
        name=name,
        position=pos,
        base_vertices=verts,
        faces=faces,
        drift_mps=drift,
        source_mode="box",
        mesh_path=None,
        motion=motion,
        tf_frame=tf_frame,
    )


def build_human_obstacle(
    name: str,
    position: np.ndarray,
    *,
    mesh_uri: str = "",
    mesh_dir: Path | None = None,
    drift_mps: np.ndarray | None = None,
    placement_rot: np.ndarray | None = None,
    scale: float = 1.0,
    capsule_radius: float = 0.24,
    capsule_half_length: float = 0.58,
    motion: object | None = None,
    tf_frame: str | None = None,
    require_dae: bool = False,
) -> HumanObstacle:
    """Create a HumanObstacle from a discovered `.dae` mesh or procedural capsule fallback.

    When ``require_dae=True``, missing mesh directories/files raise
    ``FileNotFoundError`` and Collada parse failures raise ``RuntimeError``
    instead of falling back to a procedural capsule.
    """
    pos = np.asarray(position, dtype=np.float64).reshape(3)
    drift = (
        np.asarray(drift_mps, dtype=np.float64).reshape(3)
        if drift_mps is not None
        else DEFAULT_DRIFT_MPS.copy()
    )
    rot = PLACEMENT_ROT if placement_rot is None else np.asarray(placement_rot, dtype=np.float64)

    if require_dae and mesh_dir is not None and not Path(mesh_dir).is_dir():
        raise FileNotFoundError(
            f"Human mesh directory does not exist for obstacle {name!r}: {mesh_dir}"
        )

    resolved = resolve_mesh_uri(mesh_uri, mesh_dir=mesh_dir)
    if resolved is not None:
        try:
            verts, faces = load_dae_triangles(resolved)
            verts = (verts * float(scale)) @ rot.T
            return HumanObstacle(
                name=name,
                position=pos,
                base_vertices=verts,
                faces=faces,
                drift_mps=drift,
                source_mode="dae",
                mesh_path=str(resolved),
                motion=motion,
                tf_frame=tf_frame,
            )
        except (ET.ParseError, ValueError, IndexError, OSError) as exc:
            if require_dae:
                raise RuntimeError(
                    f"Failed to parse Collada mesh {resolved} for obstacle {name!r}: {exc}"
                ) from exc
            warnings.warn(
                f"Failed to parse Collada mesh {resolved} ({exc}); falling back to procedural capsule.",
                RuntimeWarning,
                stacklevel=2,
            )
    elif require_dae:
        raise FileNotFoundError(
            f"Could not resolve Collada .dae mesh for human obstacle {name!r} "
            f"(mesh_uri={mesh_uri!r}, mesh_dir={mesh_dir!r})"
        )

    verts, faces = make_capsule_mesh(
        radius=capsule_radius, half_length=capsule_half_length
    )
    return HumanObstacle(
        name=name,
        position=pos,
        base_vertices=verts,
        faces=faces,
        drift_mps=drift,
        source_mode="capsule",
        mesh_path=None,
        motion=motion,
        tf_frame=tf_frame,
    )


def point_to_mesh_distance(
    point: np.ndarray, vertices: np.ndarray, faces: np.ndarray
) -> float:
    """Exact minimum Euclidean distance from a 3D point to a triangle mesh."""
    if faces.size == 0 or vertices.size == 0:
        return float("inf")
    a = vertices[faces[:, 0]]
    b = vertices[faces[:, 1]]
    c = vertices[faces[:, 2]]

    ab = b - a
    ac = c - a
    ap = point[None, :] - a

    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    bp = point[None, :] - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)

    cp = point[None, :] - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default to face interior projection
    denom = va + vb + vc
    safe_denom = np.where(np.abs(denom) > 1e-12, denom, 1.0)
    v = vb / safe_denom
    w = vc / safe_denom
    closest = a + v[:, None] * ab + w[:, None] * ac

    # Edge BC
    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(m_bc):
        t_bc = (d4[m_bc] - d3[m_bc]) / np.maximum((d4[m_bc] - d3[m_bc]) + (d5[m_bc] - d6[m_bc]), 1e-12)
        closest[m_bc] = b[m_bc] + t_bc[:, None] * (c[m_bc] - b[m_bc])

    # Edge AC
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(m_ac):
        t_ac = d2[m_ac] / np.maximum(d2[m_ac] - d6[m_ac], 1e-12)
        closest[m_ac] = a[m_ac] + t_ac[:, None] * ac[m_ac]

    # Edge AB
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(m_ab):
        t_ab = d1[m_ab] / np.maximum(d1[m_ab] - d3[m_ab], 1e-12)
        closest[m_ab] = a[m_ab] + t_ab[:, None] * ab[m_ab]

    # Vertices A, B, C
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    closest[m_a] = a[m_a]
    m_b = (d3 >= 0.0) & (d4 <= d3)
    closest[m_b] = b[m_b]
    m_c = (d6 >= 0.0) & (d5 <= d6)
    closest[m_c] = c[m_c]

    diff = closest - point[None, :]
    d2_min = float(np.min(np.einsum("ij,ij->i", diff, diff)))
    return float(np.sqrt(max(d2_min, 0.0)))


def segment_intersects_mesh(
    p0: np.ndarray,
    p1: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
) -> bool:
    """Vectorized Moller-Trumbore ray-segment intersection test against triangle mesh."""
    if faces.size == 0 or vertices.size == 0:
        return False
    d = p1 - p0
    seg_len = float(np.linalg.norm(d))
    if seg_len < 1e-9:
        return False

    # Fast AABB reject
    vmin = vertices.min(axis=0)
    vmax = vertices.max(axis=0)
    smin = np.minimum(p0, p1)
    smax = np.maximum(p0, p1)
    if np.any(smax < vmin) or np.any(smin > vmax):
        return False

    v0 = vertices[faces[:, 0]]
    e1 = vertices[faces[:, 1]] - v0
    e2 = vertices[faces[:, 2]] - v0

    h = np.cross(d[None, :], e2)
    a = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(a) > 1e-9
    if not np.any(valid):
        return False

    f = 1.0 / a[valid]
    s = p0[None, :] - v0[valid]
    u = f * np.einsum("ij,ij->i", s, h[valid])
    m = (u >= 0.0) & (u <= 1.0)
    if not np.any(m):
        return False

    q = np.cross(s[m], e1[valid][m])
    v = f[m] * np.einsum("ij,j->i", q, d)
    m2 = (v >= 0.0) & (u[m] + v <= 1.0)
    if not np.any(m2):
        return False

    t = f[m][m2] * np.einsum("ij,ij->i", e2[valid][m][m2], q[m2])
    return bool(np.any((t > 1e-4) & (t < 1.0 - 1e-4)))

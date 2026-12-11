"""Obstacle map for local planners: static OctoMap points plus keyed boxes or depth.

Boxes (``/guidance/virtual_obstacles``) are keyed so they can be updated or
removed; every box change builds a fresh ``sobits_intball2_gnc_cpp.OccupancyGrid``
instead of mutating the current one, since a local solve may be reading it on
another thread with the GIL released (``plan_minco`` drops the GIL).

In depth mode the grid is built once with a log-odds depth layer over the static
map's extent and depth frames are integrated into it in place; the grid's own
reader/writer lock keeps that safe against concurrent solves.

For direct-force and corridor planners that consume static ESDF and separated
static/depth point clouds from worker threads, :class:`StaticEsdfMap` and
:class:`ObstacleSnapshot` provide immutable, read-only views with disk caching
under ``~/.cache/sobits_intball2_gnc/``.
"""
from dataclasses import dataclass
import hashlib
import json
import os
import tempfile
import threading
from typing import Optional, Tuple

import numpy as np

DEFAULT_ESDF_CACHE_DIR = os.path.join(
    os.path.expanduser("~"), ".cache", "sobits_intball2_gnc"
)
DEFAULT_PRECOMPUTED_ESDF_NAME = "jem_esdf"


def _as_readonly_array(arr, dtype=float, shape=None) -> np.ndarray:
    """Return a contiguous read-only copy (or view if already immutable & matching)."""
    out = np.asarray(arr, dtype=dtype)
    if shape is not None:
        out = out.reshape(shape)
    if out.flags.writeable or not out.flags.c_contiguous or out.base is not None:
        out = np.array(out, dtype=dtype, copy=True, order="C")
        out.setflags(write=False)
    return out


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _geometry_cache_key(points: np.ndarray, resolution: float, padding_voxels: int) -> str:
    """Deterministic sha256 key from quantized static map geometry and grid parameters."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    res = float(resolution)
    # Quantize to grid cells and sort uniquely so point order never changes the key.
    ijk = np.floor(pts / res + 0.5).astype(np.int64)
    if len(ijk) > 0:
        ijk = np.unique(ijk, axis=0)
    h = hashlib.sha256()
    h.update(f"esdf_v1|res={res:.9f}|pad={int(padding_voxels)}|n={len(ijk)}|".encode("ascii"))
    h.update(np.ascontiguousarray(ijk, dtype=np.int64).tobytes())
    return h.hexdigest()


class StaticEsdfMap:
    """Immutable 3D Euclidean Signed Distance Field (ESDF) over static obstacles.

    Conventions match ``gnc_py/maps/jem_esdf.json``:
    - ``values`` has shape ``(nx, ny, nz)``, C-contiguous ``float32``, read-only.
    - ``origin`` is the world coordinate ``[x, y, z]`` of the center of voxel ``[0, 0, 0]``.
    - Voxel ``(ix, iy, iz)`` center sits at ``origin + resolution * (ix, iy, iz)``.
    """

    def __init__(
        self,
        values: np.ndarray,
        origin,
        resolution: float,
        source: str = "computed",
        cache_key: Optional[str] = None,
    ) -> None:
        arr = np.asarray(values, dtype=np.float32)
        if arr.ndim != 3 or arr.size == 0:
            raise ValueError("StaticEsdfMap values must be a non-empty 3D float32 array")
        if not np.all(np.isfinite(arr)):
            raise ValueError("StaticEsdfMap values must be finite")
        res = float(resolution)
        if not np.isfinite(res) or res <= 0.0:
            raise ValueError("StaticEsdfMap resolution must be finite > 0")
        orig = np.asarray(origin, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(orig)):
            raise ValueError("StaticEsdfMap origin must be 3 finite values")

        self._values = _as_readonly_array(arr, dtype=np.float32)
        self._origin = _as_readonly_array(orig, dtype=np.float64, shape=(3,))
        self._resolution = res
        self._source = str(source)
        self._cache_key = cache_key

    @property
    def values(self) -> np.ndarray:
        return self._values

    @property
    def origin(self) -> np.ndarray:
        return self._origin

    @property
    def resolution(self) -> float:
        return self._resolution

    @property
    def shape(self) -> Tuple[int, int, int]:
        return tuple(int(v) for v in self._values.shape)

    @property
    def source(self) -> str:
        return self._source

    @property
    def cache_key(self) -> Optional[str]:
        return self._cache_key

    def inside_grid(self, points) -> np.ndarray:
        """Return bool (or bool array) indicating whether world point(s) lie inside the grid."""
        pts = np.asarray(points, dtype=np.float64)
        single = pts.ndim == 1
        pts_2d = np.atleast_2d(pts)
        u = (pts_2d - self._origin[None, :]) / self._resolution
        hi = np.asarray(self._values.shape, dtype=np.float64) - 1.0
        inside = np.all((u >= 0.0) & (u <= hi[None, :]), axis=1)
        return bool(inside[0]) if single else inside

    def query_nearest(self, point) -> float:
        """Nearest-voxel ESDF distance [m] at world coordinate ``point``."""
        pt = np.asarray(point, dtype=np.float64).reshape(3)
        inv_res = 1.0 / self._resolution
        ix = int(np.clip(round((pt[0] - self._origin[0]) * inv_res), 0, self._values.shape[0] - 1))
        iy = int(np.clip(round((pt[1] - self._origin[1]) * inv_res), 0, self._values.shape[1] - 1))
        iz = int(np.clip(round((pt[2] - self._origin[2]) * inv_res), 0, self._values.shape[2] - 1))
        return float(self._values[ix, iy, iz])

    @classmethod
    def from_precomputed(
        cls,
        esdf_dir_or_json: str,
        expected_bt: Optional[str] = None,
        name: str = DEFAULT_PRECOMPUTED_ESDF_NAME,
        expected_resolution: Optional[float] = None,
    ) -> "StaticEsdfMap":
        """Load a precomputed ``<name>.npy`` + ``<name>.json`` ESDF pair."""
        if os.path.isdir(esdf_dir_or_json):
            base = os.path.join(esdf_dir_or_json, name)
        elif esdf_dir_or_json.endswith(".json"):
            base = esdf_dir_or_json[:-5]
        elif esdf_dir_or_json.endswith(".npy"):
            base = esdf_dir_or_json[:-4]
        else:
            base = esdf_dir_or_json

        json_path = base + ".json"
        npy_path = base + ".npy"
        if not (os.path.isfile(json_path) and os.path.isfile(npy_path)):
            raise FileNotFoundError(f"Precomputed ESDF pair not found at {base}.{{json,npy}}")

        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        res = float(meta["resolution_m"])
        if expected_resolution is not None and abs(res - float(expected_resolution)) > 1e-6:
            raise ValueError(
                f"Precomputed ESDF resolution {res} != requested {expected_resolution}"
            )

        if expected_bt is not None and os.path.isfile(expected_bt):
            src = meta.get("source_bt") or {}
            if "size_bytes" in src and os.path.getsize(expected_bt) != int(src["size_bytes"]):
                raise ValueError(f"Precomputed ESDF size mismatch for {expected_bt}")
            if "sha256" in src and _sha256_file(expected_bt) != str(src["sha256"]):
                raise ValueError(f"Precomputed ESDF sha256 mismatch for {expected_bt}")

        values = np.load(npy_path)
        shape = tuple(int(v) for v in meta["shape_xyz"])
        if values.shape != shape or values.dtype != np.float32:
            raise ValueError(
                f"Precomputed ESDF array ({values.shape}, {values.dtype}) != metadata ({shape}, float32)"
            )
        origin = meta["origin_voxel0_center_xyz_m"]
        return cls(values=values, origin=origin, resolution=res, source="precomputed")

    @classmethod
    def from_points(
        cls,
        points: np.ndarray,
        resolution: float = 0.05,
        padding_voxels: int = 10,
        cache_dir: Optional[str] = DEFAULT_ESDF_CACHE_DIR,
    ) -> "StaticEsdfMap":
        """Build an ESDF from static 3D obstacle points, caching by geometry sha256."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if len(pts) == 0:
            raise ValueError("Cannot build StaticEsdfMap from empty point set")
        res = float(resolution)
        if not np.isfinite(res) or res <= 0.0:
            raise ValueError("resolution must be finite > 0")
        pad = max(1, int(padding_voxels))

        key = _geometry_cache_key(pts, res, pad)
        cache_path = None
        if cache_dir:
            try:
                os.makedirs(cache_dir, exist_ok=True)
                cache_path = os.path.join(cache_dir, f"esdf_{key}.npz")
            except OSError:
                cache_path = None
            if cache_path is not None and os.path.isfile(cache_path):
                try:
                    with np.load(cache_path) as data:
                        return cls(
                            values=data["values"],
                            origin=data["origin"],
                            resolution=float(data["resolution"]),
                            source="cache",
                            cache_key=key,
                        )
                except Exception:
                    # Corrupted or stale cache entry: recompute cleanly below.
                    pass

        from scipy import ndimage

        ijk = np.floor(pts / res + 0.5).astype(np.int64)
        lo = ijk.min(axis=0) - pad
        hi = ijk.max(axis=0) + pad  # inclusive
        shape = tuple(int(v) for v in (hi - lo + 1))
        occ = np.zeros(shape, dtype=bool)
        rel = ijk - lo[None, :]
        occ[rel[:, 0], rel[:, 1], rel[:, 2]] = True
        values = ndimage.distance_transform_edt(~occ, sampling=res).astype(np.float32)
        origin = lo.astype(np.float64) * res

        if cache_path is not None:
            try:
                fd, tmp_path = tempfile.mkstemp(
                    prefix=f".esdf_{key[:12]}_", suffix=".npz", dir=cache_dir
                )
                os.close(fd)
                try:
                    np.savez(
                        tmp_path,
                        values=np.ascontiguousarray(values, dtype=np.float32),
                        origin=np.ascontiguousarray(origin, dtype=np.float64),
                        resolution=np.asarray(res, dtype=np.float64),
                    )
                    os.replace(tmp_path, cache_path)
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
            except OSError:
                pass

        return cls(values=values, origin=origin, resolution=res, source="computed", cache_key=key)

    @classmethod
    def load_or_build(
        cls,
        map_file: Optional[str] = None,
        static_points: Optional[np.ndarray] = None,
        resolution: float = 0.05,
        padding_voxels: int = 10,
        cache_dir: Optional[str] = DEFAULT_ESDF_CACHE_DIR,
    ) -> Optional["StaticEsdfMap"]:
        """Prefer precomputed sibling ``jem_esdf.npy``; fall back to cached EDT build."""
        if map_file and os.path.isfile(map_file):
            map_dir = os.path.dirname(os.path.abspath(map_file))
            candidates = [DEFAULT_PRECOMPUTED_ESDF_NAME]
            stem = os.path.splitext(os.path.basename(map_file))[0]
            if stem.endswith("_octomap"):
                prefix_name = stem[: -len("_octomap")] + "_esdf"
                if prefix_name not in candidates:
                    candidates.insert(0, prefix_name)
            for name in candidates:
                try:
                    return cls.from_precomputed(
                        map_dir,
                        expected_bt=map_file,
                        name=name,
                        expected_resolution=resolution,
                    )
                except (FileNotFoundError, ValueError, KeyError, OSError):
                    continue

        if static_points is None:
            return None
        pts = np.asarray(static_points, dtype=np.float64).reshape(-1, 3)
        if len(pts) == 0:
            return None
        return cls.from_points(
            pts,
            resolution=resolution,
            padding_voxels=padding_voxels,
            cache_dir=cache_dir,
        )


@dataclass(frozen=True)
class ObstacleSnapshot:
    """Immutable, thread-safe snapshot of static + depth obstacle state.

    Keeps ``static_points`` and ``depth_points`` cleanly separated and read-only
    so worker threads (e.g., 10 Hz sampling MPC or corridor-based MPC) can read
    consistent geometry without locking against depth callbacks.
    """

    version: int
    static_points: np.ndarray
    depth_points: np.ndarray
    static_esdf: Optional[StaticEsdfMap]
    depth_stamp: Optional[float]
    depth_point_count: int
    static_point_count: int
    inflation: float
    bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None

    def __post_init__(self) -> None:
        static_ro = _as_readonly_array(self.static_points, dtype=np.float64, shape=(-1, 3))
        depth_ro = _as_readonly_array(self.depth_points, dtype=np.float64, shape=(-1, 3))
        object.__setattr__(self, "static_points", static_ro)
        object.__setattr__(self, "depth_points", depth_ro)
        object.__setattr__(self, "static_point_count", int(len(static_ro)))
        object.__setattr__(self, "depth_point_count", int(len(depth_ro)))
        object.__setattr__(self, "version", int(self.version))
        object.__setattr__(self, "inflation", float(self.inflation))
        if self.bounds is not None:
            lo = _as_readonly_array(self.bounds[0], dtype=np.float64, shape=(3,))
            hi = _as_readonly_array(self.bounds[1], dtype=np.float64, shape=(3,))
            object.__setattr__(self, "bounds", (lo, hi))

    def depth_occupied_cells(self) -> np.ndarray:
        """Return read-only ``(M, 3)`` depth-occupied cell centers."""
        return self.depth_points


class ObstacleMap:
    def __init__(
        self,
        resolution,
        inflation,
        map_file=None,
        depth_params=None,
        depth_margin=0.3,
        esdf_cache_dir=DEFAULT_ESDF_CACHE_DIR,
    ):
        import sobits_intball2_gnc_cpp  # 遅延import: minco_trajectory.pyと同じ理由
        self._gnc_cpp = sobits_intball2_gnc_cpp
        self._resolution = float(resolution)
        self._inflation = float(inflation)
        self._map_file = map_file
        self._esdf_cache_dir = esdf_cache_dir
        self._points = (sobits_intball2_gnc_cpp.load_octomap_points(map_file)[1] if map_file else [])
        self._static_array = None
        self._static_esdf = None
        self._esdf_loaded = False
        self._boxes = {}
        self._lock = threading.RLock()
        self._snapshot_version = 0
        self._listeners = []
        self._depth_params = depth_params
        self.last_depth_stamp = None
        # ``() -> bool`` set by the owner in depth mode; trackers stop while it is False.
        self.sensor_fresh_fn = None
        self.grid = self._build({})
        # Also the reference-route A* search box, so boxes mode needs it too.
        self.depth_bounds = None
        if self._points:
            pts = np.asarray(self._points).reshape(-1, 3)
            self.depth_bounds = (pts.min(axis=0) - depth_margin, pts.max(axis=0) + depth_margin)
        if depth_params is not None:
            if self.depth_bounds is None:
                raise ValueError("depth mode needs a static map to size the depth layer")
            self.grid.enable_depth_layer(list(self.depth_bounds[0]), list(self.depth_bounds[1]),
                                         **depth_params)

    @property
    def uses_depth(self):
        return self._depth_params is not None

    @property
    def resolution(self):
        return self._resolution

    @property
    def static_point_count(self):
        return len(self._points) // 3

    @property
    def static_points(self):
        """Static map points as a read-only ``(N, 3)`` array, built once."""
        if self._static_array is None:
            with self._lock:
                if self._static_array is None:
                    arr = np.array(self._points, dtype=float, copy=True, order="C").reshape(-1, 3)
                    arr.setflags(write=False)
                    self._static_array = arr
        return self._static_array

    @property
    def static_esdf(self) -> Optional[StaticEsdfMap]:
        """Static ESDF loaded lazily (prefers precomputed ``jem_esdf.npy``, else cached EDT)."""
        if not self._esdf_loaded:
            with self._lock:
                if not self._esdf_loaded:
                    self._static_esdf = StaticEsdfMap.load_or_build(
                        map_file=self._map_file,
                        static_points=self.static_points if self.static_point_count > 0 else None,
                        resolution=self._resolution,
                        cache_dir=self._esdf_cache_dir,
                    )
                    self._esdf_loaded = True
        return self._static_esdf

    @property
    def inflation(self):
        """Configured robot-plus-margin inflation in metres."""
        return self._inflation

    def snapshot(self, include_esdf: bool = True) -> ObstacleSnapshot:
        """Capture an immutable, thread-safe snapshot of static and depth obstacles."""
        esdf = self.static_esdf if include_esdf else None
        static_pts = self.static_points
        with self._lock:
            version = self._snapshot_version
            depth_stamp = self.last_depth_stamp
            grid = self.grid
            depth_raw = grid.depth_occupied_cells() if self.uses_depth else None
        if depth_raw is not None:
            depth_pts = np.ascontiguousarray(
                np.asarray(depth_raw, dtype=np.float64).reshape(-1, 3)
            )
        else:
            depth_pts = np.zeros((0, 3), dtype=np.float64)
        depth_pts.setflags(write=False)
        return ObstacleSnapshot(
            version=version,
            static_points=static_pts,
            depth_points=depth_pts,
            static_esdf=esdf,
            depth_stamp=depth_stamp,
            depth_point_count=len(depth_pts),
            static_point_count=len(static_pts),
            inflation=self._inflation,
            bounds=self.depth_bounds,
        )

    def corridor_points_snapshot(self):
        """Static and currently occupied depth points for one FIRI snapshot.

        The returned array is a copy: a corridor solve must not retain mutable
        depth-layer storage while the depth subscriber integrates its next
        frame.  Box-mode support is intentionally deferred; boxes have their
        own replacement-grid transaction semantics and need voxel expansion.
        """
        if not self.uses_depth:
            raise RuntimeError("FIRI corridor snapshots currently require depth obstacles")
        static = np.asarray(self._points, dtype=float).reshape(-1, 3)
        depth = np.asarray(self.grid.depth_occupied_cells(), dtype=float).reshape(-1, 3)
        return np.concatenate((static, depth), axis=0)

    def boxes(self):
        """``{key: (center, half_extents)}`` currently in the map."""
        with self._lock:
            return dict(self._boxes)

    def add_listener(self, fn):
        """``fn(grid)`` is called with each newly built grid."""
        self._listeners.append(fn)

    def apply(self, clear=False, set_boxes=None, remove=()):
        """Clear (optionally), then set ``{key: (center, half_extents)}`` and
        drop ``remove`` keys, rebuilding the grid once."""
        if self.uses_depth:
            raise RuntimeError("boxes are not applied in depth mode")
        with self._lock:
            if clear:
                self._boxes.clear()
            for key, (center, half) in (set_boxes or {}).items():
                self._boxes[key] = (np.asarray(center, dtype=float),
                                    np.abs(np.asarray(half, dtype=float)))
            for key in remove:
                self._boxes.pop(key, None)
            grid = self._build(self._boxes)
            self.grid = grid
            self._snapshot_version += 1
        for fn in self._listeners:
            fn(grid)

    def integrate_depth(self, depth, fx, fy, cx, cy, rotation, origin, stamp):
        """Integrate one depth frame (optical frame pose in the map frame) taken at ``stamp``."""
        stats = self.grid.integrate_depth(depth, fx, fy, cx, cy,
                                          np.asarray(rotation, dtype=float).ravel().tolist(),
                                          list(np.asarray(origin, dtype=float)))
        with self._lock:
            self.last_depth_stamp = stamp
            self._snapshot_version += 1
        return stats

    def depth_fresh(self, now_stamp, timeout):
        """True if a depth frame was integrated within ``timeout`` of ``now_stamp``
        (both on the TF stamps' clock)."""
        return self.last_depth_stamp is not None and now_stamp - self.last_depth_stamp <= timeout

    def depth_occupied_cells(self):
        return self.grid.depth_occupied_cells()

    def _build(self, boxes):
        grid = self._gnc_cpp.OccupancyGrid(self._resolution, self._inflation)
        if self._points:
            grid.add_points(self._points)
        for center, half in boxes.values():
            grid.add_box(list(center), list(half))
        return grid

"""Immutable 3D static Euclidean Signed Distance Field (ESDF) with disk caching."""
import hashlib
import json
import logging
import os
import tempfile
from typing import Optional, Sequence, Tuple

import numpy as np

DEFAULT_ESDF_CACHE_DIR = os.path.join(
    os.path.expanduser("~"), ".cache", "sobits_intball2_gnc"
)
DEFAULT_PRECOMPUTED_ESDF_NAME = "jem_esdf"
# Official JEM nav_entry interior point (0.90 m from nearest wall).
DEFAULT_JEM_INTERIOR_SEED = (11.0, -4.3, 5.0)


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


def _build_interior_mask_python(
    values: np.ndarray,
    origin: np.ndarray,
    resolution: float,
    seed_world: Sequence[float],
    clamp_to_occupied_aabb: bool = True,
    wall_shell_voxels: int = 2,
    wall_eps: float = 1e-6,
) -> np.ndarray:
    """Pure-Python/SciPy equivalent of C++ ``mapping::buildInteriorMask``."""
    from scipy import ndimage

    nx, ny, nz = values.shape
    mask = np.zeros((nx, ny, nz), dtype=np.uint8)
    seed = np.asarray(seed_world, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(seed)):
        return mask

    occ = values <= float(wall_eps)
    lo = np.array([0, 0, 0], dtype=np.int64)
    hi = np.array([nx - 1, ny - 1, nz - 1], dtype=np.int64)
    if clamp_to_occupied_aabb and np.any(occ):
        occ_idx = np.argwhere(occ)
        lo = occ_idx.min(axis=0)
        hi = occ_idx.max(axis=0)

    si = np.rint((seed - origin) / float(resolution)).astype(np.int64)
    if np.any(si < lo) or np.any(si > hi):
        return mask
    if occ[int(si[0]), int(si[1]), int(si[2])]:
        return mask

    sl = (slice(int(lo[0]), int(hi[0]) + 1),
          slice(int(lo[1]), int(hi[1]) + 1),
          slice(int(lo[2]), int(hi[2]) + 1))
    sub_free = ~occ[sl]
    # 6-connected structuring element
    struct6 = ndimage.generate_binary_structure(3, 1)
    labeled, _ = ndimage.label(sub_free, structure=struct6)
    seed_lbl = labeled[int(si[0] - lo[0]), int(si[1] - lo[1]), int(si[2] - lo[2])]
    if seed_lbl == 0:
        return mask
    sub_mask = labeled == seed_lbl

    if int(wall_shell_voxels) > 0:
        sub_occ = occ[sl]
        for _ in range(int(wall_shell_voxels)):
            dilated = ndimage.binary_dilation(sub_mask, structure=struct6)
            sub_mask = sub_mask | (dilated & sub_occ)

    mask[sl] = sub_mask.astype(np.uint8)
    return mask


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
        interior_mask: Optional[np.ndarray] = None,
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
        if interior_mask is not None:
            m = np.asarray(interior_mask, dtype=np.uint8)
            if m.shape != self._values.shape:
                raise ValueError(
                    f"interior_mask shape {m.shape} != ESDF shape {self._values.shape}"
                )
            self._interior_mask: Optional[np.ndarray] = _as_readonly_array(m, dtype=np.uint8)
        else:
            self._interior_mask = None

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

    @property
    def interior_mask(self) -> Optional[np.ndarray]:
        return self._interior_mask

    def cpp_esdf_view(self):
        """Return a cached ``sobits_intball2_gnc_cpp.EsdfView`` instance (or None)."""
        has_mask = self._interior_mask is not None
        cached = getattr(self, "_cpp_esdf_view_cache", None)
        cached_mask = getattr(self, "_cpp_esdf_view_has_mask", None)
        if cached is not None and cached_mask == has_mask:
            return cached
        try:
            import sobits_intball2_gnc_cpp as _cpp

            esdf_cls = getattr(_cpp, "EsdfView", None)
            if not callable(esdf_cls):
                return None
            view = esdf_cls(
                self._values,
                self._origin.tolist(),
                float(self._resolution),
                self._interior_mask,
            )
            self._cpp_esdf_view_cache = view
            self._cpp_esdf_view_has_mask = has_mask
            return view
        except Exception:
            return None

    def compute_interior_mask(
        self,
        seed_world: Sequence[float] = DEFAULT_JEM_INTERIOR_SEED,
        clamp_to_occupied_aabb: bool = True,
        wall_shell_voxels: int = 2,
        wall_eps: float = 1e-6,
    ) -> np.ndarray:
        """Compute and cache the interior connected free-space flood-fill mask (uint8)."""
        seed_list = [float(v) for v in np.asarray(seed_world, dtype=np.float64).reshape(3)]
        mask = None
        try:
            import sobits_intball2_gnc_cpp  # 遅延import

            if hasattr(sobits_intball2_gnc_cpp, "build_interior_mask"):
                mask = sobits_intball2_gnc_cpp.build_interior_mask(
                    self._values,
                    self._origin.tolist(),
                    self._resolution,
                    seed_list,
                    bool(clamp_to_occupied_aabb),
                    int(wall_shell_voxels),
                    float(wall_eps),
                )
        except ImportError:
            mask = None
        if mask is None:
            mask = _build_interior_mask_python(
                self._values,
                self._origin,
                self._resolution,
                seed_list,
                clamp_to_occupied_aabb=clamp_to_occupied_aabb,
                wall_shell_voxels=wall_shell_voxels,
                wall_eps=wall_eps,
            )
        self._interior_mask = _as_readonly_array(mask, dtype=np.uint8)
        return self._interior_mask

    def inside_grid(self, points) -> np.ndarray:
        """Return bool (or bool array) indicating whether world point(s) lie inside the grid."""
        pts = np.asarray(points, dtype=np.float64)
        single = pts.ndim == 1
        pts_2d = np.atleast_2d(pts)
        u = (pts_2d - self._origin[None, :]) / self._resolution
        hi = np.asarray(self._values.shape, dtype=np.float64) - 1.0
        inside = np.all((u >= 0.0) & (u <= hi[None, :]), axis=1)
        return bool(inside[0]) if single else inside

    def is_interior(self, point) -> bool:
        """True iff ``point`` lies inside the grid and (if computed) inside ``interior_mask``."""
        pt = np.asarray(point, dtype=np.float64).reshape(3)
        if not self.inside_grid(pt):
            return False
        if self._interior_mask is None:
            return True
        inv_res = 1.0 / self._resolution
        ix = int(np.clip(round((pt[0] - self._origin[0]) * inv_res), 0, self._values.shape[0] - 1))
        iy = int(np.clip(round((pt[1] - self._origin[1]) * inv_res), 0, self._values.shape[1] - 1))
        iz = int(np.clip(round((pt[2] - self._origin[2]) * inv_res), 0, self._values.shape[2] - 1))
        return bool(self._interior_mask[ix, iy, iz] != 0)

    def query_nearest(self, point) -> float:
        """Nearest-voxel ESDF distance [m] at world coordinate ``point``."""
        pt = np.asarray(point, dtype=np.float64).reshape(3)
        inv_res = 1.0 / self._resolution
        ix = int(np.clip(round((pt[0] - self._origin[0]) * inv_res), 0, self._values.shape[0] - 1))
        iy = int(np.clip(round((pt[1] - self._origin[1]) * inv_res), 0, self._values.shape[1] - 1))
        iz = int(np.clip(round((pt[2] - self._origin[2]) * inv_res), 0, self._values.shape[2] - 1))
        return float(self._values[ix, iy, iz])

    def query_trilinear(self, point) -> float:
        """Trilinear ESDF distance [m] with boundary clamping matching C++ ``EsdfView``."""
        pt = np.asarray(point, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(pt)):
            return float("inf")
        nx, ny, nz = self._values.shape
        inv_res = 1.0 / self._resolution
        gx = float(np.clip((pt[0] - self._origin[0]) * inv_res, 0.0, float(nx - 1)))
        gy = float(np.clip((pt[1] - self._origin[1]) * inv_res, 0.0, float(ny - 1)))
        gz = float(np.clip((pt[2] - self._origin[2]) * inv_res, 0.0, float(nz - 1)))

        ix0 = int(np.clip(np.floor(gx), 0, max(nx - 2, 0))) if nx > 1 else 0
        iy0 = int(np.clip(np.floor(gy), 0, max(ny - 2, 0))) if ny > 1 else 0
        iz0 = int(np.clip(np.floor(gz), 0, max(nz - 2, 0))) if nz > 1 else 0
        ix1 = ix0 + 1 if nx > 1 else 0
        iy1 = iy0 + 1 if ny > 1 else 0
        iz1 = iz0 + 1 if nz > 1 else 0
        fx = float(np.clip(gx - ix0, 0.0, 1.0)) if nx > 1 else 0.0
        fy = float(np.clip(gy - iy0, 0.0, 1.0)) if ny > 1 else 0.0
        fz = float(np.clip(gz - iz0, 0.0, 1.0)) if nz > 1 else 0.0

        v = self._values
        omx, omy, omz = 1.0 - fx, 1.0 - fy, 1.0 - fz
        return float(
            v[ix0, iy0, iz0] * omx * omy * omz
            + v[ix1, iy0, iz0] * fx * omy * omz
            + v[ix0, iy1, iz0] * omx * fy * omz
            + v[ix1, iy1, iz0] * fx * fy * omz
            + v[ix0, iy0, iz1] * omx * omy * fz
            + v[ix1, iy0, iz1] * fx * omy * fz
            + v[ix0, iy1, iz1] * omx * fy * fz
            + v[ix1, iy1, iz1] * fx * fy * fz
        )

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
        strict_precomputed: bool = False,
        esdf_file: Optional[str] = None,
    ) -> Optional["StaticEsdfMap"]:
        """Prefer explicit ``esdf_file`` or sibling ``jem_esdf.npy``; fall back to cached EDT build.

        When ``strict_precomputed`` is True, a hash/size/metadata mismatch on an existing
        precomputed ESDF pair fails fast with ``ValueError`` instead of silently falling back.
        """
        esdf_path = str(esdf_file).strip() if esdf_file else ""
        if esdf_path:
            if not os.path.isabs(esdf_path) and map_file:
                esdf_path = os.path.join(
                    os.path.dirname(os.path.abspath(map_file)), esdf_path
                )
            try:
                return cls.from_precomputed(
                    esdf_path,
                    expected_bt=map_file if (map_file and os.path.isfile(map_file)) else None,
                    expected_resolution=resolution,
                )
            except FileNotFoundError as exc:
                logging.getLogger(__name__).warning(
                    "Explicit esdf_file %r not found (%s); falling back to default ESDF lookup.",
                    esdf_path,
                    exc,
                )
            except (ValueError, KeyError, OSError) as exc:
                if strict_precomputed:
                    raise
                logging.getLogger(__name__).warning(
                    "Failed to load explicit esdf_file %r (%s); falling back to default ESDF lookup.",
                    esdf_path,
                    exc,
                )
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
                except FileNotFoundError:
                    continue
                except (ValueError, KeyError, OSError):
                    if strict_precomputed:
                        raise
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


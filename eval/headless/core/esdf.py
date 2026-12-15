"""JEM static ESDF map loader reading directly from gnc_py/maps/jem_esdf.{npy,json}."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from eval.headless.core.defaults import resolve_maps_dir


class JemEsdf:
    """Euclidean Signed Distance Field for the JEM interior.

    Also implements the ``static_esdf`` interface expected by upstream
    ``DialMpcLocalPlanner`` (``grid``, ``origin``, ``res``, ``shape``).
    """

    def __init__(self, maps_dir: Path | None = None) -> None:
        base = (
            Path(maps_dir)
            if maps_dir is not None
            else Path(os.environ.get("JEM_ESDF_DIR", str(resolve_maps_dir())))
        )
        npy_path = base / "jem_esdf.npy"
        meta_path = base / "jem_esdf.json"
        if not npy_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(
                f"JEM ESDF files not found under {base} "
                "(expected jem_esdf.npy and jem_esdf.json)"
            )
        self.grid: np.ndarray = np.load(npy_path).astype(np.float32, copy=False)
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        self.origin = np.asarray(
            meta.get("origin_voxel0_center_xyz_m", meta.get("origin")), dtype=np.float64
        )
        self.res = float(meta.get("resolution_m", meta.get("resolution")))
        self.shape = tuple(int(s) for s in self.grid.shape)
        self.bounds_min = self.origin.copy()
        self.bounds_max = self.origin + np.asarray(self.shape, dtype=np.float64) * self.res

    def query(self, pos: np.ndarray) -> float:
        """Return signed distance (m) to nearest static wall at 3D world point."""
        idx = np.round((np.asarray(pos, dtype=np.float64) - self.origin) / self.res).astype(int)
        if np.any(idx < 0) or np.any(idx >= self.shape):
            return -1.0
        return float(self.grid[idx[0], idx[1], idx[2]])

    def query_batch(self, pts: np.ndarray) -> np.ndarray:
        """Vectorized signed distance lookup for an (N, 3) array of points."""
        arr = np.asarray(pts, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, 3)
        idx = np.round((arr - self.origin) / self.res).astype(int)
        valid = np.all((idx >= 0) & (idx < self.shape), axis=1)
        out = np.full(arr.shape[0], -1.0, dtype=np.float64)
        if np.any(valid):
            vi = idx[valid]
            out[valid] = self.grid[vi[:, 0], vi[:, 1], vi[:, 2]]
        return out

    def is_segment_occluded(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        *,
        step_m: float = 0.05,
        margin_m: float = 0.02,
    ) -> bool:
        """Return True if the line segment p0->p1 intersects a static wall."""
        a = np.asarray(p0, dtype=np.float64)
        b = np.asarray(p1, dtype=np.float64)
        dist = float(np.linalg.norm(b - a))
        if dist < 1e-6:
            return False
        n = max(2, int(np.ceil(dist / max(step_m, 1e-3))))
        ts = np.linspace(0.05, 0.95, n)
        pts = a[None, :] + ts[:, None] * (b - a)[None, :]
        return bool(np.any(self.query_batch(pts) <= margin_m))

    def surface_points(self, max_dist_m: float = 0.05, stride: int = 2) -> np.ndarray:
        """Return approximate wall surface points (N, 3) for visualization or planners."""
        sub = self.grid[::stride, ::stride, ::stride]
        mask = (sub >= -0.02) & (sub <= max_dist_m)
        ix, iy, iz = np.nonzero(mask)
        if ix.size == 0:
            return np.zeros((0, 3), dtype=np.float64)
        coords = np.stack([ix, iy, iz], axis=1).astype(np.float64) * (self.res * stride)
        return self.origin[None, :] + coords

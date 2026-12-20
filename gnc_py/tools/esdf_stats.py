#!/usr/bin/env python3
"""Statistics of the generated ESDF -> gnc_py/maps/jem_esdf_stats.txt (and stdout).

  python3 gnc_py/tools/esdf_stats.py [--dir gnc_py/maps] [--locations <iss_location.yaml>]
(run from the repo root; it overwrites <dir>/jem_esdf_stats.txt)
"""
import argparse
import json
import os
import sys

import numpy as np

_GNC_PY_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _GNC_PY_ROOT not in sys.path:
    sys.path.insert(0, _GNC_PY_ROOT)

from sobits_intball2_gnc.guidance.search.static_esdf_map import (  # noqa: E402
    DEFAULT_PRECOMPUTED_ESDF_NAME,
    StaticEsdfMap,
)


def _trilinear_dist_and_grad(esdf: StaticEsdfMap, pts: np.ndarray):
    """Analytic trilinear interpolation value and gradient for points inside the grid."""
    vals = esdf.values
    res = esdf.resolution
    u = (pts - esdf.origin[None, :]) / res
    hi = np.asarray(vals.shape, dtype=np.float64) - 1.0
    uc = np.clip(u, 0.0, hi[None, :])
    i0 = np.minimum(np.floor(uc).astype(np.int64), np.asarray(vals.shape) - 2)
    f = uc - i0
    fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
    ix, iy, iz = i0[:, 0], i0[:, 1], i0[:, 2]

    c000 = vals[ix, iy, iz].astype(np.float64)
    c100 = vals[ix + 1, iy, iz].astype(np.float64)
    c010 = vals[ix, iy + 1, iz].astype(np.float64)
    c110 = vals[ix + 1, iy + 1, iz].astype(np.float64)
    c001 = vals[ix, iy, iz + 1].astype(np.float64)
    c101 = vals[ix + 1, iy, iz + 1].astype(np.float64)
    c011 = vals[ix, iy + 1, iz + 1].astype(np.float64)
    c111 = vals[ix + 1, iy + 1, iz + 1].astype(np.float64)

    c00 = c000 * (1.0 - fx) + c100 * fx
    c10 = c010 * (1.0 - fx) + c110 * fx
    c01 = c001 * (1.0 - fx) + c101 * fx
    c11 = c011 * (1.0 - fx) + c111 * fx
    c0 = c00 * (1.0 - fy) + c10 * fy
    c1 = c01 * (1.0 - fy) + c11 * fy
    d = c0 * (1.0 - fz) + c1 * fz

    gx = (
        ((c100 - c000) * (1.0 - fy) + (c110 - c010) * fy) * (1.0 - fz)
        + ((c101 - c001) * (1.0 - fy) + (c111 - c011) * fy) * fz
    ) / res
    gy = ((c10 - c00) * (1.0 - fz) + (c11 - c01) * fz) / res
    gz = (c1 - c0) / res
    return d, np.column_stack([gx, gy, gz])


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(here, "..", "maps"))
    ap.add_argument("--locations", default="", help="iss_location.yaml (optional check)")
    a = ap.parse_args()
    m = StaticEsdfMap.from_precomputed(a.dir, name=DEFAULT_PRECOMPUTED_ESDF_NAME)
    with open(os.path.join(a.dir, f"{DEFAULT_PRECOMPUTED_ESDF_NAME}.json"), encoding="utf-8") as f:
        meta = json.load(f)
    res = m.resolution
    e = m.values
    shape = np.asarray(m.shape, dtype=np.int64)
    L = []
    L.append(
        "shape (x,y,z) = %s, cells = %d, float32 = %.2f MB"
        % (tuple(e.shape), e.size, e.nbytes / 1e6)
    )
    L.append(
        "grid bounds min %s max %s [m]"
        % (meta["bounds_grid_min_xyz_m"], meta["bounds_grid_max_xyz_m"])
    )
    L.append(
        "bt content bounds min %s max %s [m]"
        % (meta["bounds_bt_content_min_xyz_m"], meta["bounds_bt_content_max_xyz_m"])
    )
    L.append("counts %s" % meta["counts"])
    L.append(
        "max distance = %.3f m (at %s)"
        % (e.max(), m.origin + res * np.array(np.unravel_index(np.argmax(e), e.shape)))
    )
    edges = [0, 1e-9, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 100]
    h, _ = np.histogram(e, bins=edges)
    L.append("distance histogram over all grid nodes (unknown treated as free):")
    for lo_e, hi_e, c in zip(edges[:-1], edges[1:], h):
        L.append("  [%5.2f, %6.2f) m : %8d  (%5.1f %%)" % (lo_e, hi_e, c, 100.0 * c / e.size))
    rng = np.random.default_rng(0)
    lo = m.origin
    hi = m.origin + (shape - 1) * res
    p = rng.uniform(lo, hi, size=(300000, 3))
    d, grad = _trilinear_dist_and_grad(m, p)
    g = np.linalg.norm(grad, axis=1)
    L.append("gradient |g|-1 on 300000 random points (analytic trilinear gradient):")
    for dmin in (0.15, 0.3, 0.5):
        s = d > dmin
        bad = np.abs(g[s] - 1) > 0.1
        L.append(
            "  d > %.2f m: %d points, fraction with ||g|-1| > 0.1 = %.3f, median |g| = %.3f"
            % (dmin, s.sum(), bad.mean(), np.median(g[s]))
        )
    if a.locations:
        import yaml

        poses = yaml.safe_load(open(a.locations, encoding="utf-8"))["location_pose"]
        q = np.array([[v["translation"][k] for k in "xyz"] for v in poses.values()])
        dq, _ = _trilinear_dist_and_grad(m, q)
        L.append(
            "iss_location.yaml poses (%d): inside grid = %d, min distance to wall "
            "voxel centre = %.3f m, max = %.3f m"
            % (len(q), int(np.all((q >= lo) & (q <= hi), axis=1).sum()), dq.min(), dq.max())
        )
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(a.dir, "jem_esdf_stats.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()

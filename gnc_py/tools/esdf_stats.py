#!/usr/bin/env python3
"""Statistics of the generated ESDF -> gnc_py/maps/jem_esdf_stats.txt (and stdout).

  python3 gnc_py/tools/esdf_stats.py [--dir gnc_py/maps] [--locations <iss_location.yaml>]
(run from the repo root; it overwrites <dir>/jem_esdf_stats.txt)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import esdf_map  # noqa: E402


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(here, "..", "maps"))
    ap.add_argument("--locations", default="", help="iss_location.yaml (optional check)")
    a = ap.parse_args()
    m = esdf_map.load(a.dir)
    meta, res = m.meta, m.res
    e = m.esdf
    L = []
    L.append("shape (x,y,z) = %s, cells = %d, float32 = %.2f MB" %
             (tuple(e.shape), e.size, e.nbytes / 1e6))
    L.append("grid bounds min %s max %s [m]" % (meta["bounds_grid_min_xyz_m"],
                                                meta["bounds_grid_max_xyz_m"]))
    L.append("bt content bounds min %s max %s [m]" % (meta["bounds_bt_content_min_xyz_m"],
                                                      meta["bounds_bt_content_max_xyz_m"]))
    L.append("counts %s" % meta["counts"])
    L.append("max distance = %.3f m (at %s)" % (e.max(), m.origin + res * np.array(
        np.unravel_index(np.argmax(e), e.shape))))
    edges = [0, 1e-9, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 100]
    h, _ = np.histogram(e, bins=edges)
    L.append("distance histogram over all grid nodes (unknown treated as free):")
    for lo, hi, c in zip(edges[:-1], edges[1:], h):
        L.append("  [%5.2f, %6.2f) m : %8d  (%5.1f %%)" % (lo, hi, c, 100.0 * c / e.size))
    # gradient smoothness: random points inside the grid, away from obstacles
    rng = np.random.default_rng(0)
    lo = m.origin
    hi = m.origin + (m.shape - 1) * res
    p = rng.uniform(lo, hi, size=(300000, 3))
    d = m.distance(p)
    g = np.linalg.norm(m.gradient(p), axis=1)
    L.append("gradient |g|-1 on 300000 random points (analytic trilinear gradient):")
    for dmin in (0.15, 0.3, 0.5):
        s = d > dmin
        bad = np.abs(g[s] - 1) > 0.1
        L.append("  d > %.2f m: %d points, fraction with ||g|-1| > 0.1 = %.3f, median |g| = %.3f"
                 % (dmin, s.sum(), bad.mean(), np.median(g[s])))
    if a.locations:
        import yaml
        poses = yaml.safe_load(open(a.locations))["location_pose"]
        q = np.array([[v["translation"][k] for k in "xyz"] for v in poses.values()])
        dq = m.distance(q)
        L.append("iss_location.yaml poses (%d): inside grid = %d, min distance to wall "
                 "voxel centre = %.3f m, max = %.3f m" %
                 (len(q), int(np.all((q >= lo) & (q <= hi), axis=1).sum()), dq.min(), dq.max()))
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(a.dir, "jem_esdf_stats.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()

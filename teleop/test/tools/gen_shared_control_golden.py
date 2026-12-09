#!/usr/bin/env python3
"""Golden data for the C++ shared control (test/shared_control/), from the Python version.

  python3 test/tools/gen_shared_control_golden.py <dir with sobits_intball2_shared_control> <maps dir>

Writes test/data/shared_control_esdf_golden.csv (distance / gradient on the real JEM map) and
test/data/shared_control_cbf_golden.csv (filter_linear on the same map).  The Python version
(shared_control/sobits_intball2_shared_control) is the reference.  It was removed from the working tree
on 2026-12-09 and cannot be re-run from it; it is still in git history (commit 68936d5, branch
feature/teleop-shared-control), so check that out to re-run.  Otherwise keep these files as they are.
"""
import csv
import math
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data")
G = "%.17g"


def fmt(x):
    if isinstance(x, (bool, np.bool_)):
        return str(int(x))
    if isinstance(x, str):
        return x
    return "nan" if not math.isfinite(x) else G % x


def main():
    sys.path.insert(0, sys.argv[1])
    from sobits_intball2_shared_control.esdf import esdf_map as E
    from sobits_intball2_shared_control.cbf_filter.velocity_filter import CbfParams, filter_linear

    m = E.load(sys.argv[2])
    rng = np.random.default_rng(20261209)
    hi = m.origin + (m.shape - 1) * m.res

    # ---------------------------------------------------------------- ESDF queries
    pts = [rng.uniform(m.origin, hi) for _ in range(1200)]
    occ = np.argwhere(m.esdf == 0)
    for idx in occ[rng.choice(len(occ), 300)]:             # close to walls
        pts.append(m.origin + idx * m.res + rng.uniform(-0.3, 0.3, 3))
    for _ in range(100):                                    # outside the grid
        pts.append(rng.uniform(m.origin - 0.5, hi + 0.5))
    for _ in range(50):                                     # exactly on nodes and on the upper faces
        idx = np.array([rng.integers(0, s) for s in m.shape])
        pts.append(m.origin + idx * m.res)
        p = rng.uniform(m.origin, hi)
        a = rng.integers(0, 3)
        p[a] = hi[a]
        pts.append(p)
    with open(os.path.join(OUT, "shared_control_esdf_golden.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["px", "py", "pz", "inside", "d", "gx", "gy", "gz"])
        for p in pts:
            p = np.asarray(p, float)
            w.writerow([fmt(v) for v in (*p, E.inside_grid(m, p), m.distance(p), *m.gradient(p))])

    # ---------------------------------------------------------------- filter
    param_sets = [CbfParams(0.5, 0.15, 0.05, 0.0), CbfParams(0.2, 0.15, 0.05, 0.0),
                  CbfParams(1.0, 0.15, 0.05, 0.5), CbfParams(0.5, 0.10, 0.0, 0.2)]
    caps = [0.03, 0.05, 0.075, 0.10, 0.15]
    near = np.argwhere((m.esdf > 0.1) & (m.esdf < 0.8))
    rows = []
    for i in range(3000):
        prm = param_sets[i % len(param_sets)]
        if i % 50 == 0:
            p = rng.uniform(m.origin - 0.3, hi + 0.3)       # sometimes outside the map
        else:
            p = m.origin + near[rng.integers(len(near))] * m.res + rng.uniform(-0.05, 0.05, 3)
        q = Rotation.random(random_state=int(rng.integers(1 << 31))).as_quat()   # x, y, z, w
        kind = i % 5
        if kind == 0:
            u = rng.uniform(-1, 1, 3)
        elif kind == 1:
            u = np.zeros(3)
            u[rng.integers(0, 3)] = rng.choice([-1.0, 1.0])
        elif kind == 2:
            u = np.zeros(3) if i % 20 == 2 else rng.choice([-1.0, 0.0, 1.0], 3)
        elif kind == 3:
            u = rng.uniform(-0.2, 0.2, 3)
        else:
            u = rng.uniform(-1, 1, 3)
        cap = caps[rng.integers(len(caps))]
        a = float(rng.choice([0.3, 0.4, 0.5, 0.6, 0.7])) * 0.0310
        # axis_accel_max = (1, 1, 1): accel_frac then IS the braking acceleration
        prm1 = CbfParams(prm.alpha, prm.robot_radius, prm.margin, prm.lag_time, (1.0, 1.0, 1.0))
        r = filter_linear(m, p, Rotation.from_quat(q).as_matrix(), u, cap, a, prm1)
        rows.append([prm.alpha, prm.robot_radius, prm.margin, prm.lag_time, *p, *q, *u, cap, a,
                     *r.linear, r.assist, r.intervened, r.reason, r.distance, r.h, r.approach_speed,
                     r.allowed_speed])
    with open(os.path.join(OUT, "shared_control_cbf_golden.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["alpha", "radius", "margin", "lag", "px", "py", "pz", "qx", "qy", "qz", "qw",
                    "ux", "uy", "uz", "cap", "a", "out_x", "out_y", "out_z", "assist", "intervened",
                    "reason", "d", "h", "s_op", "s_max"])
        for row in rows:
            w.writerow([fmt(v) for v in row])
    n_int = sum(1 for r in rows if r[20])
    print(f"esdf {len(pts)} points, cbf {len(rows)} cases ({n_int} intervened)")


if __name__ == "__main__":
    main()

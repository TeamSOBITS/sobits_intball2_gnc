#!/usr/bin/env python3
"""Build jem_esdf.{npy,json} (+ _known.npy with --with-known) from an OctoMap .bt.

  python3 gnc_py/tools/make_esdf.py --bt gnc_py/maps/jem_octomap.bt --out gnc_py/maps [--padding 10] [--name jem_esdf]
(run from the repo root; this folder is not a ROS package, nothing here is built or installed)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import esdf_map  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--padding", type=int, default=10, help="voxels added on every side")
    ap.add_argument("--name", default=esdf_map.DEFAULT_NAME)
    ap.add_argument("--with-known", action="store_true",
                    help="also write <name>_known.npy (default: only when the map has free leaves)")
    a = ap.parse_args()
    esdf, known, meta = esdf_map.build_esdf(a.bt, padding=a.padding)
    esdf_map.save(a.out, esdf, known, meta, name=a.name,
                  write_known=a.with_known or meta["counts"]["free_known"] != 0)
    print("shape", meta["shape_xyz"], "counts", meta["counts"])
    print("grid bounds", meta["bounds_grid_min_xyz_m"], meta["bounds_grid_max_xyz_m"])


if __name__ == "__main__":
    main()

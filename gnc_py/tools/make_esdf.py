#!/usr/bin/env python3
"""Build jem_esdf.{npy,json} (+ _known.npy with --with-known) from an OctoMap .bt.

  python3 gnc_py/tools/make_esdf.py --bt gnc_py/maps/jem_octomap.bt --out gnc_py/maps [--padding 10] [--name jem_esdf]
(run from the repo root; this folder is not a ROS package, nothing here is built or installed)
"""
import argparse
import hashlib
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

_ROOT_KEY = 32768
_DEPTH = 16
FORMAT_VERSION = 1


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_bt_header(path: str):
    with open(path, "rb") as f:
        blob = f.read()
    pos = 0
    hdr = {}
    while True:
        nl = blob.index(b"\n", pos)
        line = blob[pos:nl].decode("ascii", "replace").strip()
        pos = nl + 1
        if line == "data":
            break
        if line.startswith("#") or not line:
            continue
        k, _, v = line.partition(" ")
        hdr[k] = v
        if pos > 4096:
            raise ValueError("no 'data' line in .bt header")
    if hdr.get("id") != "OcTree":
        raise ValueError("unsupported .bt id %r (only OcTree)" % hdr.get("id"))
    return hdr, blob, pos


def _read_bt_leaves(path: str):
    hdr, blob, pos = _read_bt_header(path)
    res = float(hdr["res"])
    data = np.frombuffer(blob, dtype=np.uint8, offset=pos)
    kmin, size, occ = [], [], []
    p = 0
    stack = []

    def push(depth, key):
        nonlocal p
        if p + 2 > len(data):
            raise ValueError("truncated .bt data")
        word = int(data[p]) | (int(data[p + 1]) << 8)
        p += 2
        stack.append([depth, key, 0, word])

    push(0, (0, 0, 0))
    while stack:
        top = stack[-1]
        depth, key, i, word = top
        if i == 8:
            stack.pop()
            continue
        top[2] = i + 1
        code = (word >> (2 * i)) & 3
        half = 1 << (_DEPTH - 1 - depth)
        ck = (
            key[0] + (half if i & 1 else 0),
            key[1] + (half if i & 2 else 0),
            key[2] + (half if i & 4 else 0),
        )
        if code == 0:
            continue
        if code == 3:
            if depth + 1 >= _DEPTH:
                raise ValueError("corrupt .bt: inner node at max depth")
            push(depth + 1, ck)
        else:
            kmin.append(ck)
            size.append(half)
            occ.append(code == 2)
    if p != len(data):
        raise ValueError("trailing bytes in .bt data (%d of %d used)" % (p, len(data)))
    return (
        res,
        np.array(kmin, dtype=np.int64).reshape(-1, 3),
        np.array(size, dtype=np.int64),
        np.array(occ, dtype=bool),
    )


def build_esdf(bt_path: str, padding: int = 10):
    from scipy import ndimage
    import scipy

    res, kmin, n, occ = _read_bt_leaves(bt_path)
    if len(kmin) == 0:
        raise ValueError("empty octomap")
    lo = kmin.min(axis=0)
    hi = (kmin + n[:, None]).max(axis=0)
    shape = tuple(int(v) for v in (hi - lo + 2 * padding))
    off = lo - padding
    occ_g = np.zeros(shape, dtype=bool)
    known = np.zeros(shape, dtype=np.uint8)
    for k, s, o in zip(kmin, n, occ):
        a = k - off
        sl = (slice(a[0], a[0] + s), slice(a[1], a[1] + s), slice(a[2], a[2] + s))
        known[sl] = 1
        if o:
            occ_g[sl] = True
    esdf = ndimage.distance_transform_edt(~occ_g, sampling=res).astype(np.float32)
    origin = np.round((off - _ROOT_KEY + 0.5) * res, 9)
    content_lo = (lo - _ROOT_KEY) * res
    content_hi = (hi - _ROOT_KEY) * res
    total = int(np.prod(shape))
    n_occ = int(occ_g.sum())
    n_known = int(known.sum())
    meta = {
        "format_version": FORMAT_VERSION,
        "source_bt": {
            "file": os.path.basename(bt_path),
            "sha256": _sha256_file(bt_path),
            "size_bytes": os.path.getsize(bt_path),
        },
        "resolution_m": res,
        "origin_voxel0_center_xyz_m": [float(v) for v in origin],
        "origin_note": "world position of the CENTRE of voxel [0,0,0]; node (i,j,k) = "
        "origin + resolution*(i,j,k)",
        "shape_xyz": list(shape),
        "axis_order": "array[ix, iy, iz] = (x, y, z), C order, dtype float32 / uint8",
        "bounds_grid_min_xyz_m": [round(float(v), 9) for v in (origin - res / 2)],
        "bounds_grid_max_xyz_m": [
            round(float(v), 9) for v in (origin + (np.array(shape) - 0.5) * res)
        ],
        "bounds_bt_content_min_xyz_m": [round(float(v), 9) for v in content_lo],
        "bounds_bt_content_max_xyz_m": [round(float(v), 9) for v in content_hi],
        "value_semantics": "esdf = distance [m] between voxel centres to the nearest OCCUPIED "
        "voxel centre, from the UN-inflated map; occupied voxel = 0; unknown "
        "space treated as free. known: 1 = known (free or occupied) in the "
        "OctoMap, 0 = unknown.",
        "creation": {
            "padding_voxels": int(padding),
            "unknown_as_free": True,
            "edt": "scipy.ndimage.distance_transform_edt(~occupied, sampling=res)",
            "bt_parser": "pure python (make_esdf._read_bt_leaves)",
        },
        "counts": {
            "total": total,
            "occupied": n_occ,
            "free_known": n_known - n_occ,
            "unknown": total - n_known,
            "bt_leaves": int(len(kmin)),
            "bt_free_leaves": int((~occ).sum()),
        },
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
    }
    return esdf, known, meta


def save_esdf(out_dir: str, esdf, known, meta, name: str, write_known: bool = True) -> None:
    if not write_known and meta["counts"]["free_known"] != 0:
        raise ValueError("the known mask is not derivable: the map has free leaves")
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, name + ".npy"), np.ascontiguousarray(esdf, np.float32))
    if write_known:
        np.save(os.path.join(out_dir, name + "_known.npy"), np.ascontiguousarray(known, np.uint8))
    with open(os.path.join(out_dir, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
        f.write("\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--padding", type=int, default=10, help="voxels added on every side")
    ap.add_argument("--name", default=DEFAULT_PRECOMPUTED_ESDF_NAME)
    ap.add_argument(
        "--with-known",
        action="store_true",
        help="also write <name>_known.npy (default: only when the map has free leaves)",
    )
    a = ap.parse_args()
    esdf, known, meta = build_esdf(a.bt, padding=a.padding)
    save_esdf(
        a.out,
        esdf,
        known,
        meta,
        name=a.name,
        write_known=a.with_known or meta["counts"]["free_known"] != 0,
    )
    # Round-trip verify with upstream StaticEsdfMap
    StaticEsdfMap.from_precomputed(a.out, expected_bt=a.bt, name=a.name)
    print("shape", meta["shape_xyz"], "counts", meta["counts"])
    print("grid bounds", meta["bounds_grid_min_xyz_m"], meta["bounds_grid_max_xyz_m"])


if __name__ == "__main__":
    main()

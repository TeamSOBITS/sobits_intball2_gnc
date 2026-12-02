"""ESDF (distance to the nearest occupied voxel) built from an OctoMap .bt.  ROS-free.

Conventions (also in README.md)
  * world frame = the frame of the .bt (same numbers as the OctoMap keys; z up).
  * array axis order = (x, y, z):  esdf[ix, iy, iz].
  * node (ix,iy,iz) sits at   origin + res * (ix,iy,iz),  where `origin` is the world
    position of the CENTRE of voxel [0,0,0] (every .bt voxel centre is a grid node).
  * value = Euclidean distance [m] between voxel CENTRES to the nearest occupied voxel
    centre (scipy EDT).  Occupied voxel -> 0.  Unknown space is treated as FREE.
    The distance to the obstacle SURFACE is about res/2 smaller than the value.
"""
import hashlib
import json
import os

import numpy as np

DEFAULT_NAME = "jem_esdf"
_ROOT_KEY = 32768          # OctoMap: key 32768 (depth 16) = coordinate 0
_DEPTH = 16
FORMAT_VERSION = 1


class EsdfMismatchError(RuntimeError):
    """The ESDF files do not belong to the given .bt (or are inconsistent)."""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- .bt reader
def read_bt_header(path):
    """Return (header dict, byte offset of the data)."""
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


def read_bt_leaves(path):
    """Parse an OctoMap binary tree (.bt, id OcTree, depth 16).

    Returns (res, kmin, n, occ): int arrays of leaf min keys (L,3), leaf edge in voxels
    (L,) and bool (L,) True = occupied, False = free.  Unknown space is simply absent.
    Format: ASCII header, then for each inner node (depth first, root first) 2 bytes =
    8 children x 2 bits; bit (2i) set & bit (2i+1) clear = FREE, (0,1) = OCCUPIED,
    (1,1) = inner node (recursed after the 2 bytes, in child order), (0,0) = unknown.
    Child index bits: 1 = +x, 2 = +y, 4 = +z.
    """
    hdr, blob, pos = read_bt_header(path)
    res = float(hdr["res"])
    data = np.frombuffer(blob, dtype=np.uint8, offset=pos)
    kmin, size, occ = [], [], []
    p = 0
    # stack of (depth, min key xyz, child index to handle next, 16 bit word)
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
        code = (word >> (2 * i)) & 3          # bit 2i = low bit
        half = 1 << (_DEPTH - 1 - depth)       # child edge in voxels
        ck = (key[0] + (half if i & 1 else 0), key[1] + (half if i & 2 else 0),
              key[2] + (half if i & 4 else 0))
        if code == 0:
            continue
        if code == 3:
            if depth + 1 >= _DEPTH:
                raise ValueError("corrupt .bt: inner node at max depth")
            push(depth + 1, ck)
        else:
            kmin.append(ck)
            size.append(half)
            occ.append(code == 2)             # 01 (value 2: bit1 set) = occupied
    if p != len(data):
        raise ValueError("trailing bytes in .bt data (%d of %d used)" % (p, len(data)))
    # code semantics: bit(2i)=1,bit(2i+1)=0 -> value 1 = free ; value 2 = occupied
    return res, np.array(kmin, dtype=np.int64).reshape(-1, 3), np.array(size, np.int64), \
        np.array(occ, bool)


# --------------------------------------------------------------------------- build
def build_esdf(bt_path, padding=10):
    """Build (esdf float32, known uint8, meta dict) from a .bt.  `padding` in voxels."""
    from scipy import ndimage
    import scipy

    res, kmin, n, occ = read_bt_leaves(bt_path)
    if len(kmin) == 0:
        raise ValueError("empty octomap")
    lo = kmin.min(axis=0)
    hi = (kmin + n[:, None]).max(axis=0)            # exclusive
    shape = tuple(int(v) for v in (hi - lo + 2 * padding))
    off = lo - padding                               # key of grid index 0
    occ_g = np.zeros(shape, bool)
    known = np.zeros(shape, np.uint8)
    for k, s, o in zip(kmin, n, occ):
        a = k - off
        sl = (slice(a[0], a[0] + s), slice(a[1], a[1] + s), slice(a[2], a[2] + s))
        known[sl] = 1
        if o:
            occ_g[sl] = True
    esdf = ndimage.distance_transform_edt(~occ_g, sampling=res).astype(np.float32)
    origin = np.round((off - _ROOT_KEY + 0.5) * res, 9)   # world centre of voxel [0,0,0]
    content_lo = (lo - _ROOT_KEY) * res
    content_hi = (hi - _ROOT_KEY) * res
    total = int(np.prod(shape))
    n_occ = int(occ_g.sum())
    n_known = int(known.sum())
    meta = {
        "format_version": FORMAT_VERSION,
        "source_bt": {"file": os.path.basename(bt_path), "sha256": sha256_file(bt_path),
                      "size_bytes": os.path.getsize(bt_path)},
        "resolution_m": res,
        "origin_voxel0_center_xyz_m": [float(v) for v in origin],
        "origin_note": "world position of the CENTRE of voxel [0,0,0]; node (i,j,k) = "
                       "origin + resolution*(i,j,k)",
        "shape_xyz": list(shape),
        "axis_order": "array[ix, iy, iz] = (x, y, z), C order, dtype float32 / uint8",
        "bounds_grid_min_xyz_m": [round(float(v), 9) for v in (origin - res / 2)],
        "bounds_grid_max_xyz_m": [round(float(v), 9) for v in (origin + (np.array(shape) - 0.5) * res)],
        "bounds_bt_content_min_xyz_m": [round(float(v), 9) for v in content_lo],
        "bounds_bt_content_max_xyz_m": [round(float(v), 9) for v in content_hi],
        "value_semantics": "esdf = distance [m] between voxel centres to the nearest OCCUPIED "
                           "voxel centre, from the UN-inflated map; occupied voxel = 0; unknown "
                           "space treated as free. known: 1 = known (free or occupied) in the "
                           "OctoMap, 0 = unknown.",
        "creation": {"padding_voxels": int(padding), "unknown_as_free": True,
                     "edt": "scipy.ndimage.distance_transform_edt(~occupied, sampling=res)",
                     "bt_parser": "pure python (esdf_map.read_bt_leaves)"},
        "counts": {"total": total, "occupied": n_occ, "free_known": n_known - n_occ,
                   "unknown": total - n_known, "bt_leaves": int(len(kmin)),
                   "bt_free_leaves": int((~occ).sum())},
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
    }
    return esdf, known, meta


def save(out_dir, esdf, known, meta, name=DEFAULT_NAME, write_known=True):
    """Write <name>.npy and <name>.json (and <name>_known.npy when write_known).

    The known mask can be left out when the map has no free leaves (free_known == 0, as in
    jem_octomap.bt): then known == occupied == (esdf == 0) and load() rebuilds it.
    """
    if not write_known and meta["counts"]["free_known"] != 0:
        raise ValueError("the known mask is not derivable: the map has free leaves")
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, name + ".npy"), np.ascontiguousarray(esdf, np.float32))
    if write_known:
        np.save(os.path.join(out_dir, name + "_known.npy"), np.ascontiguousarray(known, np.uint8))
    with open(os.path.join(out_dir, name + ".json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
        f.write("\n")


def load(path, expected_bt=None, name=DEFAULT_NAME):
    """Load from a directory (files <name>.npy/.json and optionally _known.npy) or a path to the .json.

    expected_bt: path of the .bt in use; raises EsdfMismatchError if its sha256, size or
    resolution differ from what the ESDF was built from.
    """
    if os.path.isdir(path):
        base = os.path.join(path, name)
    else:
        base = path[:-5] if path.endswith(".json") else path
    with open(base + ".json") as f:
        meta = json.load(f)
    esdf = np.load(base + ".npy")
    if os.path.exists(base + "_known.npy"):
        known = np.load(base + "_known.npy")
    else:
        # No mask file: only valid when the map has no free leaves (known == occupied == d 0).
        if meta["counts"]["free_known"] != 0:
            raise EsdfMismatchError("%s_known.npy is missing but the map has free leaves" % base)
        known = (esdf == 0).astype(np.uint8)
    shape = tuple(meta["shape_xyz"])
    if esdf.shape != shape or known.shape != shape:
        raise EsdfMismatchError("array shape %s / %s != metadata %s"
                                % (esdf.shape, known.shape, shape))
    if esdf.dtype != np.float32 or known.dtype != np.uint8:
        raise EsdfMismatchError("unexpected dtype %s / %s" % (esdf.dtype, known.dtype))
    if expected_bt is not None:
        src = meta["source_bt"]
        if os.path.getsize(expected_bt) != src["size_bytes"] or \
                sha256_file(expected_bt) != src["sha256"]:
            raise EsdfMismatchError("%s differs from the .bt this ESDF was built from (%s)"
                                    % (expected_bt, src["file"]))
        hdr, _, _ = read_bt_header(expected_bt)
        if abs(float(hdr["res"]) - meta["resolution_m"]) > 1e-9:
            raise EsdfMismatchError("resolution mismatch")
    return EsdfMap(esdf, known, meta)


# --------------------------------------------------------------------------- query
def inside_grid(esdf, p):
    """True if p lies inside the ESDF grid (outside, the stored distance is only a bound)."""
    u = (np.asarray(p, float) - esdf.origin) / esdf.res
    return bool(np.all(u >= 0.0) and np.all(u <= (esdf.shape - 1)))


class EsdfMap:
    """Distance queries.  p: (3,) or (N,3) world coordinates [m]."""

    def __init__(self, esdf, known, meta):
        self.esdf = esdf
        self.known = known
        self.meta = meta
        self.res = float(meta["resolution_m"])
        self.origin = np.asarray(meta["origin_voxel0_center_xyz_m"], float)
        self.shape = np.asarray(esdf.shape, int)
        self._hi = (self.shape - 1).astype(float)    # largest node index per axis

    def _split(self, p):
        p = np.asarray(p, float)
        single = p.ndim == 1
        return np.atleast_2d(p), single

    def _cell(self, u):
        """u: clamped node coords (N,3) -> base index (N,3) int, fraction (N,3)."""
        i0 = np.minimum(np.floor(u).astype(int), self.shape - 2)
        i0 = np.maximum(i0, 0)
        return i0, u - i0

    def _corners(self, i0):
        e = self.esdf
        x, y, z = i0[:, 0], i0[:, 1], i0[:, 2]
        return [e[x + dx, y + dy, z + dz].astype(float)
                for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)]

    def distance(self, p):
        """Trilinear interpolation of the node values.

        Outside the grid: d = d(clamp(p)) + |p - clamp(p)|, i.e. the distance to the grid
        box plus the (interpolated) value at the nearest boundary point.  This is a lower
        bound of the Euclidean distance to the stored obstacles (never larger)."""
        p, single = self._split(p)
        u = (p - self.origin) / self.res
        uc = np.clip(u, 0.0, self._hi)
        i0, f = self._cell(uc)
        c = self._corners(i0)
        fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
        d = 0.0
        k = 0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = (fx if dx else 1 - fx) * (fy if dy else 1 - fy) * (fz if dz else 1 - fz)
                    d = d + w * c[k]
                    k += 1
        out = np.linalg.norm((u - uc) * self.res, axis=1)
        d = d + out
        return float(d[0]) if single else d

    def gradient(self, p):
        """Analytic gradient of the trilinear interpolant (piecewise linear per axis,
        discontinuous across cell faces) for points inside the grid.  Outside the grid
        the central difference (eps = 1e-3 m) of distance() is used, which points away from
        the grid box.  Unit: m/m.  Inside obstacles / on the medial axis it is not unit
        length."""
        p, single = self._split(p)
        u = (p - self.origin) / self.res
        inside = np.all((u >= 0) & (u <= self._hi), axis=1)
        g = np.zeros_like(p)
        if inside.any():
            i0, f = self._cell(np.clip(u[inside], 0.0, self._hi))
            c = self._corners(i0)
            fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
            grad = np.zeros((len(f), 3))
            k = 0
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        sx, sy, sz = (1 if dx else -1), (1 if dy else -1), (1 if dz else -1)
                        wx = fx if dx else 1 - fx
                        wy = fy if dy else 1 - fy
                        wz = fz if dz else 1 - fz
                        grad[:, 0] += sx * wy * wz * c[k]
                        grad[:, 1] += sy * wx * wz * c[k]
                        grad[:, 2] += sz * wx * wy * c[k]
                        k += 1
            g[inside] = grad / self.res
        if (~inside).any():
            q = p[~inside]
            e = 1e-3
            gg = np.empty_like(q)
            for a in range(3):
                dp = np.zeros(3)
                dp[a] = e
                gg[:, a] = (self.distance(q + dp) - self.distance(q - dp)) / (2 * e)
            g[~inside] = gg
        return g[0] if single else g

    def is_known(self, p):
        """True if the voxel containing p is known (free or occupied) in the OctoMap.
        Outside the grid -> False."""
        p, single = self._split(p)
        idx = np.floor((p - self.origin) / self.res + 0.5).astype(int)
        ok = np.all((idx >= 0) & (idx < self.shape), axis=1)
        r = np.zeros(len(p), bool)
        ii = idx[ok]
        r[ok] = self.known[ii[:, 0], ii[:, 1], ii[:, 2]] > 0
        return bool(r[0]) if single else r

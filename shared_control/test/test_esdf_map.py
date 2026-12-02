import json
import os
import struct

import numpy as np
import pytest

from sobits_intball2_shared_control.esdf import esdf_map as E

HERE = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.dirname(os.path.abspath(__file__))
MAPS = os.path.join(HERE, "..", "maps")                     # jem_esdf.* (shared_control/maps)
REAL_BT = os.path.join(HERE, "..", "..", "gnc_py", "maps", "jem_octomap.bt")   # source map (gnc_py/maps)
RES = 0.05


# ----------------------------------------------------------- synthetic .bt writer
def write_bt(path, voxels, res=RES, free=()):
    """Write a minimal OcTree .bt (depth 16) from integer keys (relative to key 32768).

    voxels / free: iterables of (ix,iy,iz) with key = 32768 + i.  No pruning."""
    leaves = {}
    for v in voxels:
        leaves[tuple(32768 + np.array(v))] = 2          # occupied
    for v in free:
        leaves[tuple(32768 + np.array(v))] = 1          # free
    nodes = 0
    out = bytearray()

    def node(depth, key):
        nonlocal nodes
        nodes += 1
        half = 1 << (15 - depth)
        word = 0
        kids = []
        for i in range(8):
            ck = (key[0] + (half if i & 1 else 0), key[1] + (half if i & 2 else 0),
                  key[2] + (half if i & 4 else 0))
            if depth == 15:
                code = leaves.get(ck, 0)
            else:
                has = any(ck[0] <= k[0] < ck[0] + half and ck[1] <= k[1] < ck[1] + half
                          and ck[2] <= k[2] < ck[2] + half for k in leaves)
                code = 3 if has else 0
                if has:
                    kids.append((ck))
            word |= code << (2 * i)
        out.extend(struct.pack("<H", word))
        for ck in kids:
            node(depth + 1, ck)

    node(0, (0, 0, 0))
    hdr = ("# Octomap OcTree binary file\nid OcTree\nsize %d\nres %g\ndata\n"
           % (nodes, res)).encode()
    with open(path, "wb") as f:
        f.write(hdr + bytes(out))


def brute(occ_pts, q):
    d = np.linalg.norm(q[:, None, :] - occ_pts[None, :, :], axis=2)
    return d.min(axis=1)


def build(tmp_path, voxels, free=(), padding=8, name="m.bt"):
    bt = str(tmp_path / name)
    write_bt(bt, voxels, free=free)
    return bt, E.build_esdf(bt, padding=padding)


def centres(voxels):
    return (np.array(voxels) + 0.5) * RES      # key 32768 + i -> coordinate (i+0.5)*res


# ----------------------------------------------------------- parser
def test_parser_roundtrip(tmp_path):
    vox = [(0, 0, 0), (3, -2, 5), (-7, 1, 1)]
    bt = str(tmp_path / "a.bt")
    write_bt(bt, vox, free=[(1, 1, 1)])
    res, kmin, n, occ = E.read_bt_leaves(bt)
    assert res == RES and len(kmin) == 4 and (n == 1).all()
    assert occ.sum() == 3
    got = sorted(map(tuple, (kmin[occ] - 32768).tolist()))
    assert got == sorted(vox)


# ----------------------------------------------------------- analytic distances
def test_single_voxel(tmp_path):
    bt, (esdf, known, meta) = build(tmp_path, [(0, 0, 0)])
    m = E.EsdfMap(esdf, known, meta)
    c = centres([(0, 0, 0)])[0]
    assert meta["counts"]["occupied"] == 1 and meta["counts"]["unknown"] == esdf.size - 1
    assert m.distance(c) == pytest.approx(0.0, abs=1e-9)
    # along an axis, on grid nodes: exact; elsewhere nodes are exact euclid distances
    for k in (1, 3, 6):
        assert m.distance(c + [k * RES, 0, 0]) == pytest.approx(k * RES, abs=1e-6)
        assert m.distance(c + [k * RES, k * RES, 0]) == pytest.approx(k * RES * 2 ** 0.5,
                                                                      abs=1e-6)
    # off-node points: trilinear interpolation stays within one cell of the true value
    rng = np.random.default_rng(1)
    q = c + rng.uniform(-0.3, 0.3, (200, 3))
    assert np.abs(m.distance(q) - np.linalg.norm(q - c, axis=1)).max() < RES * 0.5


def test_plane_wall(tmp_path):
    wall = [(0, y, z) for y in range(-6, 7) for z in range(-6, 7)]
    bt, (esdf, known, meta) = build(tmp_path, wall)
    m = E.EsdfMap(esdf, known, meta)
    x0 = 0.5 * RES
    for k in range(1, 8):          # in front of the middle of the wall
        assert m.distance([x0 + k * RES, 0.5 * RES, 0.5 * RES]) == pytest.approx(k * RES,
                                                                                 abs=1e-6)
    q = np.array([x0 + 0.2, 0.025, 0.025])
    g = m.gradient(q)
    assert g[0] == pytest.approx(1.0, abs=1e-6) and abs(g[1]) < 1e-6 and abs(g[2]) < 1e-6
    q2 = np.array([x0 - 0.2, 0.025, 0.025])        # the other side -> pointing to -x
    assert m.gradient(q2)[0] == pytest.approx(-1.0, abs=1e-6)


def test_box_bruteforce(tmp_path):
    vox = [(x, y, z) for x in range(0, 5) for y in range(-3, 3) for z in range(2, 6)]
    bt, (esdf, known, meta) = build(tmp_path, vox, padding=10)
    m = E.EsdfMap(esdf, known, meta)
    pts = centres(vox)
    # node values equal brute force exactly
    org = m.origin
    rng = np.random.default_rng(2)
    idx = np.column_stack([rng.integers(0, s, 400) for s in esdf.shape])
    q = org + idx * RES
    assert np.allclose(esdf[tuple(idx.T)], brute(pts, q), atol=1e-5)
    # random continuous points: interpolation error small (< res/2)
    lo, hi = org, org + (np.array(esdf.shape) - 1) * RES
    q = rng.uniform(lo, hi, (500, 3))
    err = np.abs(m.distance(q) - brute(pts, q))
    assert err.max() < RES, err.max()   # trilinear error: ~0.6 res worst case near corners


# ----------------------------------------------------------- interpolation / gradient
@pytest.fixture
def box_map(tmp_path):
    vox = [(x, y, z) for x in range(0, 4) for y in range(0, 4) for z in range(0, 4)]
    bt, (esdf, known, meta) = build(tmp_path, vox, padding=12)
    return E.EsdfMap(esdf, known, meta)


def test_continuity(box_map):
    m = box_map
    rng = np.random.default_rng(3)
    lo = m.origin + 0.1
    hi = m.origin + (m.shape - 1) * RES - 0.1
    p = rng.uniform(lo, hi, (300, 3))
    for _ in range(3):
        dirs = rng.normal(size=(300, 3))
        dirs /= np.linalg.norm(dirs, axis=1)[:, None]
        eps = 1e-6
        # 1-Lipschitz-ish: |d(p+e) - d(p)| <= (1+tol)*|e|*sqrt(3)  and tiny for tiny steps
        diff = np.abs(m.distance(p + eps * dirs) - m.distance(p))
        assert diff.max() < 1e-4
    # nodes: interpolation reproduces node values
    idx = np.array([[5, 7, 9], [14, 14, 14], [20, 12, 4]])
    assert np.allclose(m.distance(m.origin + idx * RES), m.esdf[tuple(idx.T)], atol=1e-6)


def test_gradient_unit_away_from_obstacles(box_map):
    m = box_map
    rng = np.random.default_rng(4)
    lo = m.origin + 0.1
    hi = m.origin + (m.shape - 1) * RES - 0.1
    p = rng.uniform(lo, hi, (4000, 3))
    d = m.distance(p)
    g = m.gradient(p)
    far = d > 0.25
    # direction check: points away from the box centre
    centre = np.array([2.0, 2.0, 2.0]) * RES
    rad = p - centre
    rad /= np.linalg.norm(rad, axis=1)[:, None]
    gn = np.linalg.norm(g, axis=1)
    assert np.median(gn[far]) == pytest.approx(1.0, abs=0.05)
    assert (np.abs(gn[far] - 1) < 0.2).mean() > 0.9
    cosang = np.sum(g[far] * rad[far], axis=1) / gn[far]
    assert np.median(cosang) > 0.95


def test_gradient_matches_finite_difference(box_map):
    m = box_map
    rng = np.random.default_rng(5)
    p = m.origin + rng.uniform(0.3, 1.0, (50, 3)) + 0.0123   # generic points, not on faces
    e = 1e-6
    fd = np.stack([(m.distance(p + e * np.eye(3)[a]) - m.distance(p - e * np.eye(3)[a]))
                   / (2 * e) for a in range(3)], axis=1)
    assert np.allclose(m.gradient(p), fd, atol=1e-3)


def test_outside_grid(box_map):
    m = box_map
    inside = m.origin + (m.shape - 1) * RES / 2
    far = inside.copy()
    far[0] = m.origin[0] - 1.0
    edge = far.copy()
    edge[0] = m.origin[0]
    assert m.distance(far) == pytest.approx(m.distance(edge) + 1.0, abs=1e-9)
    g = m.gradient(far)
    assert g[0] < -0.9           # grows moving away from the grid (-x direction => d up)
    assert not m.is_known(far)


def test_vectorized_shapes(box_map):
    m = box_map
    p = np.tile(m.origin + 0.5, (7, 1))
    assert m.distance(p).shape == (7,) and m.gradient(p).shape == (7, 3)
    assert m.is_known(p).shape == (7,)
    assert isinstance(m.distance(p[0]), float) and m.gradient(p[0]).shape == (3,)


def test_is_known(tmp_path):
    bt, (esdf, known, meta) = build(tmp_path, [(0, 0, 0)], free=[(1, 0, 0)])
    m = E.EsdfMap(esdf, known, meta)
    assert m.is_known(centres([(0, 0, 0)])[0]) and m.is_known(centres([(1, 0, 0)])[0])
    assert not m.is_known(centres([(2, 0, 0)])[0])
    assert meta["counts"]["free_known"] == 1


# ----------------------------------------------------------- save / load / mismatch
def test_roundtrip_and_mismatch(tmp_path):
    bt, (esdf, known, meta) = build(tmp_path, [(0, 0, 0), (4, 4, 4)])
    out = str(tmp_path / "out")
    E.save(out, esdf, known, meta)
    m = E.load(out, expected_bt=bt)
    assert np.array_equal(m.esdf, esdf) and np.array_equal(m.known, known)
    assert m.meta["shape_xyz"] == list(esdf.shape)
    m2 = E.load(os.path.join(out, "jem_esdf.json"))
    assert np.array_equal(m2.esdf, esdf)
    # a different .bt
    bt2 = str(tmp_path / "other.bt")
    write_bt(bt2, [(0, 0, 0), (5, 5, 5)])
    with pytest.raises(E.EsdfMismatchError):
        E.load(out, expected_bt=bt2)
    # same content but different resolution header, different sha
    bt3 = str(tmp_path / "res.bt")
    write_bt(bt3, [(0, 0, 0), (4, 4, 4)], res=0.1)
    with pytest.raises(E.EsdfMismatchError):
        E.load(out, expected_bt=bt3)
    # tampered shape in the metadata
    meta_bad = dict(meta, shape_xyz=[1, 2, 3])
    with open(os.path.join(out, "jem_esdf.json"), "w") as f:
        json.dump(meta_bad, f)
    with pytest.raises(E.EsdfMismatchError):
        E.load(out)


def test_known_mask_can_be_left_out_when_there_are_no_free_leaves(tmp_path):
    bt, (esdf, known, meta) = build(tmp_path, [(0, 0, 0), (4, 4, 4)])
    out = str(tmp_path / "nk")
    E.save(out, esdf, known, meta, write_known=False)
    assert not os.path.exists(os.path.join(out, "jem_esdf_known.npy"))
    m = E.load(out)
    assert np.array_equal(m.known, known)          # rebuilt from esdf == 0
    # a map that has free leaves cannot drop the mask
    bt2, (e2, k2, meta2) = build(tmp_path, [(0, 0, 0)], free=[(1, 0, 0)])
    with pytest.raises(ValueError):
        E.save(str(tmp_path / "bad"), e2, k2, meta2, write_known=False)


# ----------------------------------------------------------- real generated files
real = pytest.mark.skipif(not os.path.exists(os.path.join(MAPS, "jem_esdf.json")),
                          reason="maps/jem_esdf.* not generated")


@real
def test_real_files_consistent():
    m = E.load(MAPS)
    meta = m.meta
    c = meta["counts"]
    assert tuple(meta["shape_xyz"]) == m.esdf.shape == m.known.shape
    assert c["occupied"] + c["free_known"] + c["unknown"] == c["total"] == m.esdf.size
    assert int((m.esdf == 0).sum()) == c["occupied"]
    assert int(m.known.sum()) == c["occupied"] + c["free_known"]
    assert meta["resolution_m"] == RES
    assert np.isfinite(m.esdf).all() and m.esdf.min() == 0
    if os.path.exists(REAL_BT):
        E.load(MAPS, expected_bt=REAL_BT)       # sha256 / res check passes


@real
def test_real_points():
    m = E.load(MAPS)
    res, kmin, n, occ = E.read_bt_leaves(REAL_BT) if os.path.exists(REAL_BT) else (None,) * 4
    if res is None:
        pytest.skip("real .bt not available")
    centre = (kmin[occ][0] + n[occ][0] / 2.0 - 32768) * res
    assert m.is_known(centre) and m.distance(centre) < 0.03
    # a free-flying point inside the module (middle of the content box) is clear of walls
    lo = np.array(m.meta["bounds_bt_content_min_xyz_m"])
    hi = np.array(m.meta["bounds_bt_content_max_xyz_m"])
    mid = (lo + hi) / 2
    # pick the node with the largest distance within the content box: must be > 0.3 m
    sl = tuple(slice(int(np.ceil((a - m.origin[i]) / RES)), int((b - m.origin[i]) / RES))
               for i, (a, b) in enumerate(zip(lo, hi)))
    sub = m.esdf[sl]
    assert sub.max() > 0.3
    far = m.origin + (np.array(np.unravel_index(sub.argmax(), sub.shape))
                      + [s.start for s in sl]) * RES
    assert m.distance(far) > 0.3
    assert np.linalg.norm(m.gradient(far)) > 0.0


def test_inside_grid():
    class G:
        origin = np.zeros(3)
        res = 0.05
        shape = np.array([10, 10, 10])
    assert E.inside_grid(G, [0.1, 0.1, 0.1])
    assert not E.inside_grid(G, [-0.01, 0.1, 0.1])
    assert not E.inside_grid(G, [0, 99, 0])

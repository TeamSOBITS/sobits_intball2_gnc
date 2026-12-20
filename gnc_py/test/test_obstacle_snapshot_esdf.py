"""Unit tests for StaticEsdfMap and immutable ObstacleSnapshot."""
import os

import numpy as np
import pytest

from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleMap
from sobits_intball2_gnc.guidance.search.obstacle_types import ObstacleSnapshot
from sobits_intball2_gnc.guidance.search.static_esdf_map import StaticEsdfMap

MAPS_DIR = os.path.join(os.path.dirname(__file__), "..", "maps")
JEM_BT = os.path.join(MAPS_DIR, "jem_octomap.bt")


def test_static_esdf_prefers_precomputed_jem_esdf():
    esdf = StaticEsdfMap.load_or_build(map_file=JEM_BT, resolution=0.05)
    assert esdf is not None
    assert esdf.source == "precomputed"
    assert esdf.values.dtype == np.float32
    assert esdf.values.ndim == 3
    assert not esdf.values.flags.writeable
    assert not esdf.origin.flags.writeable
    with pytest.raises(ValueError):
        esdf.values[0, 0, 0] = 1.0
    # Center of JEM aisle should lie inside grid and have positive clearance.
    p_aisle = np.array([10.95, -7.0, 4.9])
    assert esdf.inside_grid(p_aisle)
    assert esdf.query_nearest(p_aisle) > 0.1
    assert not esdf.inside_grid(np.array([0.0, 0.0, 0.0]))


def test_static_esdf_from_points_caches_by_sha256(tmp_path):
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.1],
            [0.5, 0.0, 0.0],
        ],
        dtype=float,
    )
    cache_dir = str(tmp_path / "esdf_cache")
    first = StaticEsdfMap.from_points(pts, resolution=0.1, padding_voxels=3, cache_dir=cache_dir)
    assert first.source == "computed"
    assert first.cache_key is not None
    assert not first.values.flags.writeable
    assert first.query_nearest([0.0, 0.0, 0.0]) == pytest.approx(0.0, abs=1e-5)
    assert first.query_nearest([0.2, 0.0, 0.0]) == pytest.approx(0.2, abs=1e-5)

    # Reordered identical geometry must hit the same sha256 cache entry.
    second = StaticEsdfMap.from_points(
        pts[::-1], resolution=0.1, padding_voxels=3, cache_dir=cache_dir
    )
    assert second.source == "cache"
    assert second.cache_key == first.cache_key
    np.testing.assert_array_equal(second.values, first.values)
    np.testing.assert_array_equal(second.origin, first.origin)


def test_obstacle_snapshot_is_immutable_and_separates_static_and_depth():
    static_src = np.array([[1.0, 2.0, 3.0], [1.5, 2.5, 3.5]], dtype=float)
    depth_src = np.array([[4.0, 5.0, 6.0]], dtype=float)
    snap = ObstacleSnapshot(
        version=7,
        static_points=static_src,
        depth_points=depth_src,
        static_esdf=None,
        depth_stamp=12.5,
        depth_point_count=1,
        static_point_count=2,
        inflation=0.2,
        bounds=(np.array([0.0, 0.0, 0.0]), np.array([10.0, 10.0, 10.0])),
    )
    # Mutating original arrays must not alter snapshot arrays.
    static_src[0, 0] = -99.0
    depth_src[0, 0] = -88.0
    assert snap.static_points[0, 0] == pytest.approx(1.0)
    assert snap.depth_points[0, 0] == pytest.approx(4.0)
    assert snap.depth_occupied_cells()[0, 0] == pytest.approx(4.0)
    assert snap.static_point_count == 2
    assert snap.depth_point_count == 1
    assert snap.depth_stamp == pytest.approx(12.5)
    assert not snap.static_points.flags.writeable
    assert not snap.depth_points.flags.writeable
    with pytest.raises(ValueError):
        snap.depth_points[0, 0] = 0.0
    with pytest.raises(Exception):
        snap.version = 8


def test_obstacle_map_snapshot_tracks_depth_and_esdf():
    sobits_intball2_gnc_cpp = pytest.importorskip("sobits_intball2_gnc_cpp")
    del sobits_intball2_gnc_cpp
    depth_params = dict(
        p_hit=0.65,
        p_miss=0.35,
        p_min=0.12,
        p_max=0.90,
        p_occ=0.80,
        min_range=0.25,
        max_range=3.0,
        skip_pixel=1,
    )
    omap = ObstacleMap(0.05, 0.2, JEM_BT, depth_params)
    snap0 = omap.snapshot(include_esdf=True)
    assert snap0.version == 0
    assert snap0.static_point_count > 0
    assert snap0.depth_point_count == 0
    assert snap0.depth_stamp is None
    assert snap0.static_esdf is not None
    assert snap0.static_esdf.source == "precomputed"
    assert not snap0.static_points.flags.writeable
    assert not snap0.depth_points.flags.writeable

    # Integrate an empty depth frame and verify version & depth_stamp advance.
    r_opt = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    omap.integrate_depth(
        np.full((11, 11), np.inf, dtype=np.float32),
        20.0,
        20.0,
        5.0,
        5.0,
        r_opt,
        np.array([10.95, -8.0, 4.9]),
        stamp=42.25,
    )
    snap1 = omap.snapshot(include_esdf=False)
    assert snap1.version == 1
    assert snap1.depth_stamp == pytest.approx(42.25)
    assert snap1.static_esdf is None

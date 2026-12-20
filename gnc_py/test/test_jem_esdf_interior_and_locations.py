"""Tests for JEM ESDF interior flood-fill mask, SHA256 fail-fast, and all 28 official JEM locations."""
import math
import os
import shutil

import numpy as np
import pytest
import yaml

from sobits_intball2_gnc.guidance.search.static_esdf_map import (
    DEFAULT_JEM_INTERIOR_SEED,
    StaticEsdfMap,
)

MAPS_DIR = os.path.join(os.path.dirname(__file__), "..", "maps")
JEM_BT = os.path.join(MAPS_DIR, "jem_octomap.bt")
JEM_ESDF_JSON = os.path.join(MAPS_DIR, "jem_esdf.json")
JEM_ESDF_NPY = os.path.join(MAPS_DIR, "jem_esdf.npy")
ISS_LOCATIONS_YAML = os.path.join(MAPS_DIR, "iss_location.yaml")


def _load_official_jem_locations():
    with open(ISS_LOCATIONS_YAML, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    poses = data["location_pose"]
    return {
        name: np.array(
            [
                float(pose["translation"]["x"]),
                float(pose["translation"]["y"]),
                float(pose["translation"]["z"]),
            ],
            dtype=np.float64,
        )
        for name, pose in poses.items()
    }


def _cube_inflated_occupied(point: np.ndarray, occ_cells: set, resolution: float, inflation_m: float) -> bool:
    """Exact cube-inflation occupancy check matching C++ OccupancyGrid."""
    infl_cells = max(int(math.ceil((inflation_m - 1e-5) / resolution)), 0)
    cx, cy, cz = np.floor(point / resolution).astype(int)
    for dx in range(-infl_cells, infl_cells + 1):
        for dy in range(-infl_cells, infl_cells + 1):
            for dz in range(-infl_cells, infl_cells + 1):
                if (cx + dx, cy + dy, cz + dz) in occ_cells:
                    return True
    return False


def test_interior_flood_fill_mask_excludes_exterior_padding():
    esdf = StaticEsdfMap.load_or_build(
        map_file=JEM_BT, resolution=0.05, strict_precomputed=True
    )
    assert esdf is not None
    assert esdf.source == "precomputed"
    # Raw jem_esdf.npy includes exterior padding reaching 1.761 m at [12.775, -12.425, 2.725].
    assert float(esdf.values.max()) == pytest.approx(1.761, abs=0.01)

    mask = esdf.compute_interior_mask(seed_world=DEFAULT_JEM_INTERIOR_SEED)
    assert mask.shape == esdf.values.shape
    assert mask.dtype == np.uint8
    assert not mask.flags.writeable

    # Exterior padding maximum point [12.775, -12.425, 2.725] must be excluded.
    ext_max_pt = np.array([12.775, -12.425, 2.725], dtype=np.float64)
    assert esdf.inside_grid(ext_max_pt)
    assert not esdf.is_interior(ext_max_pt)

    # All 6 outer boundary faces of the 10-voxel padded grid must be excluded.
    assert not np.any(mask[0, :, :])
    assert not np.any(mask[-1, :, :])
    assert not np.any(mask[:, 0, :])
    assert not np.any(mask[:, -1, :])
    assert not np.any(mask[:, :, 0])
    assert not np.any(mask[:, :, -1])

    # Max ESDF inside the interior mask is bounded by JEM cabin half-width (~1.0 m), not 1.761 m.
    max_interior = float(esdf.values[mask != 0].max())
    assert 0.85 <= max_interior <= 1.05


def test_all_28_official_jem_locations_static_inflation_015_vs_020():
    locations = _load_official_jem_locations()
    assert len(locations) == 28

    esdf = StaticEsdfMap.load_or_build(
        map_file=JEM_BT, resolution=0.05, strict_precomputed=True
    )
    assert esdf is not None
    esdf.compute_interior_mask(seed_world=DEFAULT_JEM_INTERIOR_SEED)

    # Verify every official JEM location is inside the grid and interior mask,
    # and confirm minimum wall distance is ~0.196 m (near_dock).
    distances = {}
    for name, pt in locations.items():
        assert esdf.inside_grid(pt), f"{name} is outside ESDF grid"
        assert esdf.is_interior(pt), f"{name} is outside interior flood-fill mask"
        distances[name] = esdf.query_trilinear(pt)

    min_name = min(distances, key=distances.get)
    assert min_name == "near_dock"
    assert distances[min_name] == pytest.approx(0.196, abs=0.005)

    # Occupied static voxel centers from the un-inflated ESDF (values == 0).
    occ_idx = np.argwhere(esdf.values <= 1e-6)
    occ_pts = esdf.origin[None, :] + occ_idx.astype(np.float64) * esdf.resolution
    occ_cells = set(map(tuple, np.floor(occ_pts / esdf.resolution).astype(int)))

    blocked_015 = [
        name for name, pt in locations.items()
        if _cube_inflated_occupied(pt, occ_cells, esdf.resolution, 0.15)
    ]
    blocked_020 = [
        name for name, pt in locations.items()
        if _cube_inflated_occupied(pt, occ_cells, esdf.resolution, 0.20)
    ]
    assert blocked_015 == [], f"Expected all 28 JEM locations valid at 0.15 m, blocked: {blocked_015}"
    assert "near_dock" in blocked_020, "Expected near_dock (0.196 m) to be blocked at 0.20 m"


def test_all_28_official_jem_locations_cpp_occupancy_grid_inflation_split():
    gnc_cpp = pytest.importorskip("sobits_intball2_gnc_cpp")
    locations = _load_official_jem_locations()
    assert len(locations) == 28

    res, points_flat = gnc_cpp.load_octomap_points(JEM_BT)
    grid_015 = gnc_cpp.OccupancyGrid(res, 0.20, static_inflation=0.15, depth_inflation=0.22)
    grid_015.add_points(points_flat)
    grid_020 = gnc_cpp.OccupancyGrid(res, 0.20)
    grid_020.add_points(points_flat)

    assert grid_015.static_inflation == pytest.approx(0.15)
    assert grid_015.depth_inflation == pytest.approx(0.22)

    blocked_015 = [name for name, pt in locations.items() if grid_015.inflated_occupied(pt.tolist())]
    blocked_020 = [name for name, pt in locations.items() if grid_020.inflated_occupied(pt.tolist())]
    assert blocked_015 == []
    assert "near_dock" in blocked_020


def test_strict_precomputed_esdf_fails_fast_on_sha256_mismatch(tmp_path):
    shutil.copy2(JEM_ESDF_JSON, tmp_path / "jem_esdf.json")
    shutil.copy2(JEM_ESDF_NPY, tmp_path / "jem_esdf.npy")
    tampered_bt = tmp_path / "jem_octomap.bt"
    with open(JEM_BT, "rb") as f:
        raw = bytearray(f.read())
    # Flip one byte while preserving exact file size to trigger SHA256 mismatch specifically.
    raw[-1] ^= 0xFF
    tampered_bt.write_bytes(bytes(raw))

    with pytest.raises(ValueError, match="sha256 mismatch"):
        StaticEsdfMap.load_or_build(
            map_file=str(tampered_bt),
            static_points=np.array([[10.0, -5.0, 5.0]]),
            resolution=0.05,
            cache_dir=str(tmp_path / "cache"),
            strict_precomputed=True,
        )

    # Default non-strict mode (v1.0) still falls back to cached EDT build.
    fallback = StaticEsdfMap.load_or_build(
        map_file=str(tampered_bt),
        static_points=np.array([[10.0, -5.0, 5.0]]),
        resolution=0.05,
        cache_dir=str(tmp_path / "cache"),
        strict_precomputed=False,
    )
    assert fallback is not None
    assert fallback.source == "computed"

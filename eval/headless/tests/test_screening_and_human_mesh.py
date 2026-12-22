"""Unit tests for human mesh discovery, require_dae policy, object cleanup, and screening.yaml."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from eval.headless.core.defaults import load_defaults
from eval.headless.core.human_mesh import build_human_obstacle, discover_human_mesh_dir
from eval.headless.core.scenarios import (
    REPO_ROOT,
    build_scenario,
    load_pattern_definitions,
    resolve_pattern_file_path,
)

SCREENING_PATH = REPO_ROOT / "eval" / "headless" / "configs" / "screening.yaml"
EXPECTED_PATTERNS = [
    "gz_narrow_2h",
    "gz_patrol_1",
    "gz_cross_1",
    "dead_end_blocked",
    "gz_predepart_retry",
    "gz_headon_corridor_pass",
]
EXPECTED_MESH_PATTERNS = {
    "gz_narrow_2h",
    "gz_patrol_1",
    "gz_cross_1",
    "gz_predepart_retry",
    "gz_headon_corridor_pass",
}


def test_discover_human_mesh_dir_via_sibling_tree_without_ament_env(monkeypatch):
    monkeypatch.delenv("INTBALL2_HUMAN_MESH_DIR", raising=False)
    monkeypatch.delenv("AMENT_PREFIX_PATH", raising=False)
    # Force ament_index_python import to fail so sibling-tree search is exercised.
    import builtins

    real_import = builtins.__import__

    def _block_ament(name, *args, **kwargs):
        if name.startswith("ament_index_python"):
            raise ImportError("blocked for sibling-tree discovery test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_ament)

    mesh_dir = discover_human_mesh_dir()
    assert mesh_dir is not None, "Expected sibling source tree human_obstacles dir to be discovered"
    assert mesh_dir.is_dir()
    assert any(mesh_dir.glob("*.dae"))


def test_build_human_obstacle_require_dae_raises_on_missing_or_invalid(tmp_path):
    pos = np.array([10.9, -5.0, 5.0], dtype=np.float64)
    missing_dir = tmp_path / "does_not_exist"

    with pytest.raises(FileNotFoundError):
        build_human_obstacle(
            "h_missing_dir",
            pos,
            mesh_uri="package://intball2_programs/media/meshes/human_obstacles/float2_green.dae",
            mesh_dir=missing_dir,
            require_dae=True,
        )

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        build_human_obstacle(
            "h_missing_file",
            pos,
            mesh_uri="package://intball2_programs/media/meshes/human_obstacles/missing.dae",
            mesh_dir=empty_dir,
            require_dae=True,
        )

    bad_dir = tmp_path / "bad_dae"
    bad_dir.mkdir()
    (bad_dir / "corrupt.dae").write_text("<not valid xml", encoding="utf-8")
    with pytest.raises(RuntimeError):
        build_human_obstacle(
            "h_corrupt",
            pos,
            mesh_uri="package://intball2_programs/media/meshes/human_obstacles/corrupt.dae",
            mesh_dir=bad_dir,
            require_dae=True,
        )


def test_build_human_obstacle_require_dae_false_keeps_capsule_fallback(tmp_path):
    pos = np.array([10.9, -5.0, 5.0], dtype=np.float64)
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    obs = build_human_obstacle(
        "h_fallback",
        pos,
        mesh_uri="package://intball2_programs/media/meshes/human_obstacles/nonexistent.dae",
        mesh_dir=empty_dir,
        require_dae=False,
    )
    assert obs.source_mode == "capsule"


def test_build_human_obstacle_require_dae_loads_real_dae():
    mesh_dir = discover_human_mesh_dir()
    assert mesh_dir is not None
    obs = build_human_obstacle(
        "h_real",
        np.array([10.9, -5.0, 5.0], dtype=np.float64),
        mesh_uri="package://intball2_programs/media/meshes/human_obstacles/float2_green.dae",
        mesh_dir=mesh_dir,
        require_dae=True,
    )
    assert obs.source_mode == "dae"
    assert obs.mesh_path is not None and obs.mesh_path.endswith("float2_green.dae")
    assert obs.faces.shape[0] > 0


def test_resolve_pattern_file_path_ignores_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    p1 = resolve_pattern_file_path("eval/gazebo/configs/gazebo_verification_patterns.yaml")
    p2 = resolve_pattern_file_path("eval/gazebo/configs/gazebo_diverse_human_patterns.yaml")
    assert p1 is not None and p1.is_file()
    assert p2 is not None and p2.is_file()


def test_screening_reuses_gazebo_patterns_without_duplicate_coords(monkeypatch, tmp_path):
    # Ensure resolution works even from an unrelated CWD.
    monkeypatch.chdir(tmp_path)

    with SCREENING_PATH.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    assert raw["levels"] == ["nominal"]
    assert raw["require_dae"] is True
    assert len(raw["methods"]) > 0
    assert len(raw["seeds"]) > 0
    assert raw["max_time_s"] > 0

    refs = raw["patterns"]
    assert isinstance(refs, list)
    assert [r["name"] for r in refs] == EXPECTED_PATTERNS
    for ref in refs:
        assert "pattern_file" in ref
        assert "obstacles" not in ref
        assert "position" not in ref

    defs = load_pattern_definitions(SCREENING_PATH)
    assert list(defs.keys()) == EXPECTED_PATTERNS

    ssot = load_defaults()
    for name in EXPECTED_PATTERNS:
        scenario = build_scenario(
            ssot,
            pattern=name,
            level="nominal",
            pattern_file=SCREENING_PATH,
            require_dae=True,
        )
        assert scenario.pattern == name
        assert len(scenario.obstacles) > 0
        if name in EXPECTED_MESH_PATTERNS:
            assert all(o.source_mode == "dae" for o in scenario.obstacles)
        else:
            assert all(o.source_mode == "box" for o in scenario.obstacles)


def test_expand_trials_supports_screening_dict_entries() -> None:
    from pathlib import Path

    from eval.headless.executors.common import expand_trials

    raw = yaml.safe_load(SCREENING_PATH.read_text(encoding="utf-8"))
    trials = expand_trials(raw, config_dir=SCREENING_PATH.parent)
    expected_count = len(raw["methods"]) * len(raw["levels"]) * len(raw["patterns"]) * len(raw["seeds"])
    assert len(trials) == expected_count

    by_pat: dict[str, set[str]] = {}
    for tr in trials:
        assert tr.level == "nominal"
        assert tr.pattern_file is not None
        assert Path(tr.pattern_file).is_file()
        by_pat.setdefault(tr.pattern, set()).add(Path(tr.pattern_file).name)

    assert set(by_pat.keys()) == set(EXPECTED_PATTERNS)
    assert by_pat["gz_narrow_2h"] == {"gazebo_verification_patterns.yaml"}
    assert by_pat["gz_headon_corridor_pass"] == {"gazebo_diverse_human_patterns.yaml"}


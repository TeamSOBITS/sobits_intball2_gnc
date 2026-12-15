"""Regression tests for eval/headless/tools/plot_trial_3d.py (offline + Gazebo modes)."""
from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from eval.headless.tools import plot_trial_3d  # noqa: E402  (applies the mpl_toolkits fix)


def test_3d_projection_is_available():
    import matplotlib.pyplot as plt

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.plot([0, 1], [0, 1], [0, 1])
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    assert buf.tell() > 0


def test_world_to_iss_pose_transform_exact():
    """Verify p_iss = R_iss^T (p_world - p_iss_world) and R_rel = R_iss^T R_obs."""
    rot_iss = Rotation.from_euler("xyz", [0.25, -0.15, 0.7])
    rot_obs = Rotation.from_euler("xyz", [-0.1, 0.4, 1.2])
    p_iss_w = np.array([[1.5, -2.0, 0.8]], dtype=np.float64)
    p_obs_w = np.array([[12.3, -7.2, 5.9]], dtype=np.float64)

    q_iss_w = rot_iss.as_quat().reshape(1, 4)
    q_obs_w = rot_obs.as_quat().reshape(1, 4)

    p_iss, q_rel = plot_trial_3d._world_poses_to_iss(p_obs_w, q_obs_w, p_iss_w, q_iss_w)

    expected_p = rot_iss.as_matrix().T @ (p_obs_w[0] - p_iss_w[0])
    expected_R = rot_iss.as_matrix().T @ rot_obs.as_matrix()

    np.testing.assert_allclose(p_iss[0], expected_p, atol=1e-9)
    np.testing.assert_allclose(Rotation.from_quat(q_rel[0]).as_matrix(), expected_R, atol=1e-9)


def test_dae_vertices_match_trimesh_and_human_local_rot(tmp_path: Path):
    """Gazebo .dae vertices match trimesh.load(..., force='mesh') + HUMAN_LOCAL_ROT exactly."""
    trimesh = pytest.importorskip("trimesh")
    mesh_dir = plot_trial_3d._resolve_gazebo_mesh_dir(None)
    if mesh_dir is None or not (mesh_dir / "float_blue.dae").is_file():
        pytest.skip("Real human_obstacles .dae meshes not available in this environment")

    dae_path = mesh_dir / "float_blue.dae"
    trial_dir = _write_synthetic_gazebo_trial(
        tmp_path / "gazebo_trimesh_parity",
        obs_name="float_blue_t004",
    )
    loaded = plot_trial_3d._load_gazebo_trial(trial_dir)
    obs = loaded["obstacles"][0]
    assert obs.source_mode == "dae"

    # Ground truth matching eval/gazebo/metrics/mesh_distance.py
    ref_mesh = trimesh.load(str(dae_path), force="mesh")
    ref_local = np.asarray(ref_mesh.vertices, dtype=np.float64)
    human_local_rot = Rotation.from_euler("x", np.pi).as_matrix()
    expected_base = ref_local @ human_local_rot.T

    assert obs.base_vertices.shape == expected_base.shape
    np.testing.assert_allclose(obs.base_vertices, expected_base, atol=1e-6)


def test_offline_npz_compatibility(tmp_path: Path):
    """Existing eval.headless tracked_trajectory.npz mode remains 100% compatible."""
    trial_dir = tmp_path / "offline_trial"
    trial_dir.mkdir()

    t = np.linspace(0.0, 4.0, 10)
    pos = np.column_stack(
        [
            np.full_like(t, 10.936),
            np.linspace(-3.03, -8.33, len(t)),
            np.full_like(t, 5.0),
        ]
    )
    quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (len(t), 1))
    np.savez(
        trial_dir / "tracked_trajectory.npz",
        t=t,
        pos=pos,
        quat=quat,
        start=pos[0],
        goal=pos[-1],
        global_route=pos[[0, -1]],
        pattern=np.array("none"),
        level=np.array(3),
        method=np.array("replan_minco"),
    )
    (trial_dir / "metrics.json").write_text(
        json.dumps({"method": "replan_minco", "pattern": "none", "success": True}),
        encoding="utf-8",
    )

    out_png = trial_dir / "out.png"
    out_gif = trial_dir / "out.gif"
    png_path, gif_path = plot_trial_3d.plot_trial(
        trial_dir,
        out_png=out_png,
        out_gif=out_gif,
        max_frames=4,
    )
    assert png_path.is_file() and png_path.stat().st_size > 0
    assert gif_path is not None and gif_path.is_file() and gif_path.stat().st_size > 0


def _write_synthetic_gazebo_trial(
    trial_dir: Path,
    *,
    obs_name: str = "float_blue_t004",
    collision: bool = False,
    avoidance_success: bool | None = None,
    goal_reached: bool = True,
    write_world: bool = True,
    write_humans: bool = True,
    empty_humans: bool = False,
    single_sample: bool = False,
    async_timestamps: bool = False,
    quats_override: list[tuple[float, float, float, float]] | None = None,
) -> Path:
    """Create a minimal synthetic Gazebo trial directory with configurable edge cases."""
    trial_dir.mkdir(parents=True, exist_ok=True)
    if single_sample:
        t_ctrl = np.array([100.0], dtype=np.float64)
    else:
        t_ctrl = np.linspace(100.0, 105.0, 11)

    t_world = np.linspace(99.85, 105.45, 13) if (async_timestamps and not single_sample) else t_ctrl
    t_humans = t_ctrl + 0.27 if (async_timestamps and not single_sample) else t_ctrl

    # control.csv (iss_body frame)
    with (trial_dir / "control.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sim_time", "x", "y", "z", "qx", "qy", "qz", "qw"])
        for i, ts in enumerate(t_ctrl):
            frac = i / max(len(t_ctrl) - 1, 1)
            x = 10.936 + 0.25 * np.sin(np.pi * frac)
            y = -3.030 + (-8.330 - (-3.030)) * frac
            z = 5.0
            q = (
                quats_override[i]
                if quats_override is not None and i < len(quats_override)
                else (0.0, 0.0, -0.70710678, 0.70710678)
            )
            w.writerow([ts, x, y, z, *q])

    # global_route.csv (iss_body frame)
    with (trial_dir / "global_route.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["x", "y", "z"])
        w.writerow([10.936, -3.030, 5.0])
        w.writerow([10.936, -5.680, 5.0])
        w.writerow([10.936, -8.330, 5.0])

    # world.csv (ISS moves linearly in world frame with a 90-deg yaw rotation)
    rot_iss = Rotation.from_euler("z", 0.5 * np.pi)
    q_iss = rot_iss.as_quat()
    p_iss_base = np.array([2.0, -1.0, 0.5], dtype=np.float64)

    def _iss_pos_at(ts: float) -> np.ndarray:
        return p_iss_base + np.array([0.04 * (ts - 100.0), 0.0, 0.0], dtype=np.float64)

    if write_world:
        with (trial_dir / "world.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "sim_time",
                    "ib2_x", "ib2_y", "ib2_z", "ib2_qx", "ib2_qy", "ib2_qz", "ib2_qw",
                    "iss_x", "iss_y", "iss_z", "iss_qx", "iss_qy", "iss_qz", "iss_qw",
                ]
            )
            for ts in t_world:
                iss_p = _iss_pos_at(float(ts))
                w.writerow([ts, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, *iss_p, *q_iss])

    # humans.csv (obstacle moves +1.2 m along +x in iss_body while rotating)
    if write_humans:
        with (trial_dir / "humans.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["sim_time", "name", "x", "y", "z", "qx", "qy", "qz", "qw"])
            if not empty_humans:
                for i, ts in enumerate(t_humans):
                    frac = i / max(len(t_humans) - 1, 1)
                    iss_p = _iss_pos_at(float(ts))
                    p_obs_iss = np.array([10.4 + 1.2 * frac, -5.8, 5.0], dtype=np.float64)
                    rot_rel = Rotation.from_euler("z", 0.5 * np.pi * frac)
                    p_obs_w = iss_p + rot_iss.apply(p_obs_iss)
                    q_obs_w = (rot_iss * rot_rel).as_quat()
                    w.writerow([ts, obs_name, *p_obs_w, *q_obs_w])

    # summary.json
    if avoidance_success is None and not collision:
        av_val: bool | None = goal_reached
    else:
        av_val = avoidance_success
    summary = {
        "scenario": {
            "method": "replan_gcopter",
            "pattern": "dyn_cross",
            "speed_mps": 0.15,
        },
        "goal_reached": goal_reached,
        "collision": collision,
        "avoidance_success": av_val,
        "closest_approach": {
            "wall": {"distance_m": 0.42, "sim_time": 102.5},
            "human_patrol_1": {"distance_m": 0.31, "sim_time": 103.0, "name": obs_name},
        },
    }
    (trial_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return trial_dir


def test_gazebo_trial_png_gif_and_moving_obstacle_vertices(tmp_path: Path):
    """Gazebo trial auto-detection renders PNG+GIF and moves obstacle vertices across frames."""
    trial_dir = _write_synthetic_gazebo_trial(tmp_path / "gazebo_dyn_trial")

    pattern_yaml = tmp_path / "custom_patterns.yaml"
    pattern_yaml.write_text(
        """patterns:
  dyn_cross:
    - slot: human_patrol_1
      type: mesh
      mesh: float_blue.dae
      position: [10.4, -5.8, 5.0]
      rotation_rpy: [0.0, 0.0, 0.0]
""",
        encoding="utf-8",
    )

    loaded = plot_trial_3d._load_gazebo_trial(trial_dir, pattern_file=pattern_yaml)
    assert loaded["t"][0] == 0.0
    assert abs(loaded["t"][-1] - 5.0) < 1e-9
    assert loaded["global_route"] is not None and loaded["global_route"].shape == (3, 3)
    obstacles = loaded["obstacles"]
    assert len(obstacles) == 1
    obs = obstacles[0]
    assert isinstance(obs, plot_trial_3d.RecordedObstacle)
    assert plot_trial_3d._obstacles_are_dynamic(obstacles) is True

    # Verify obstacle pose and vertices actually move across time in iss_body frame
    p0, r0 = obs.pose_at(float(loaded["t"][0]))
    p1, r1 = obs.pose_at(float(loaded["t"][-1]))
    np.testing.assert_allclose(p1 - p0, np.array([1.2, 0.0, 0.0]), atol=1e-6)
    np.testing.assert_allclose(
        r1 @ r0.T, Rotation.from_euler("z", 0.5 * np.pi).as_matrix(), atol=1e-6
    )

    v0 = obs.vertices_at(float(loaded["t"][0]))
    v1 = obs.vertices_at(float(loaded["t"][-1]))
    assert v0.shape == v1.shape and v0.shape[0] > 0
    assert float(np.linalg.norm(v1.mean(axis=0) - v0.mean(axis=0))) > 0.5
    assert not np.allclose(v0, v1)

    # Render PNG and GIF via CLI main path with --pattern-file
    out_png = trial_dir / "gazebo_3d.png"
    out_gif = trial_dir / "gazebo_3d.gif"
    rc = plot_trial_3d.main(
        [
            str(trial_dir),
            "--png",
            str(out_png),
            "--gif",
            str(out_gif),
            "--max-frames",
            "5",
            "--pattern-file",
            str(pattern_yaml),
        ]
    )
    assert rc == 0
    assert out_png.is_file() and out_png.stat().st_size > 0
    assert out_gif.is_file() and out_gif.stat().st_size > 0

    with Image.open(out_gif) as gif_img:
        assert getattr(gif_img, "n_frames", 1) == 5
        gif_img.seek(0)
        f0 = np.asarray(gif_img.convert("RGB"))
        gif_img.seek(4)
        f4 = np.asarray(gif_img.convert("RGB"))
        assert not np.array_equal(f0, f4)


def test_explicit_empty_mesh_dir_forces_fallback_even_for_known_model(tmp_path: Path):
    """Explicit empty mesh_dir must not bypass to default/env .dae meshes."""
    trial_dir = _write_synthetic_gazebo_trial(
        tmp_path / "gazebo_explicit_empty",
        obs_name="float_blue_t001",
    )
    empty_mesh_dir = tmp_path / "empty_meshes"
    empty_mesh_dir.mkdir()

    loaded = plot_trial_3d._load_gazebo_trial(trial_dir, mesh_dir=empty_mesh_dir)
    assert len(loaded["obstacles"]) == 1
    obs = loaded["obstacles"][0]
    assert obs.source_mode == "capsule"
    assert obs.mesh_path is None
    assert obs.vertices_at(0.0).shape[0] > 0


def test_gazebo_async_timestamps_and_sim_time_offset(tmp_path: Path):
    """Asynchronous control/world/humans timestamps align accurately via ISS interpolation."""
    trial_dir = _write_synthetic_gazebo_trial(
        tmp_path / "gazebo_async",
        obs_name="float_blue_t002",
        async_timestamps=True,
    )
    empty_mesh_dir = tmp_path / "empty_meshes"
    empty_mesh_dir.mkdir()

    loaded = plot_trial_3d._load_gazebo_trial(trial_dir, mesh_dir=empty_mesh_dir)
    obs = loaded["obstacles"][0]
    # Because world.csv moves linearly, interpolating ISS at humans timestamps recovers exact iss_body poses
    p_start, _ = obs.pose_at(0.27)
    p_end, _ = obs.pose_at(5.27)
    np.testing.assert_allclose(p_start, np.array([10.4, -5.8, 5.0]), atol=1e-4)
    np.testing.assert_allclose(p_end, np.array([11.6, -5.8, 5.0]), atol=1e-4)


def test_gazebo_empty_humans_csv_and_single_timestamp(tmp_path: Path):
    """Header-only humans.csv and single-sample trials render cleanly without error."""
    empty_dir = _write_synthetic_gazebo_trial(
        tmp_path / "gazebo_empty_humans",
        empty_humans=True,
    )
    loaded = plot_trial_3d._load_gazebo_trial(empty_dir)
    assert loaded["obstacles"] == []
    png_e, gif_e = plot_trial_3d.plot_trial(
        empty_dir, out_png=empty_dir / "e.png", out_gif=empty_dir / "e.gif", max_frames=3
    )
    assert png_e.is_file() and gif_e is not None and gif_e.is_file()

    single_dir = _write_synthetic_gazebo_trial(
        tmp_path / "gazebo_single_ts",
        single_sample=True,
    )
    empty_mesh_dir = tmp_path / "empty_meshes"
    empty_mesh_dir.mkdir()
    png_s, gif_s = plot_trial_3d.plot_trial(
        single_dir,
        out_png=single_dir / "s.png",
        out_gif=single_dir / "s.gif",
        mesh_dir=empty_mesh_dir,
    )
    assert png_s.is_file() and gif_s is not None and gif_s.is_file()


def test_gazebo_missing_world_csv_emits_warning(tmp_path: Path):
    """Missing world.csv with non-empty humans.csv emits a UserWarning."""
    trial_dir = _write_synthetic_gazebo_trial(
        tmp_path / "gazebo_no_world",
        write_world=False,
    )
    empty_mesh_dir = tmp_path / "empty_meshes"
    empty_mesh_dir.mkdir()

    with pytest.warns(UserWarning, match="world.csv"):
        loaded = plot_trial_3d._load_gazebo_trial(trial_dir, mesh_dir=empty_mesh_dir)
    assert len(loaded["obstacles"]) == 1


def test_gazebo_box_obstacle_from_pattern_file(tmp_path: Path):
    """Box obstacle defined in --pattern-file builds exact box geometry without HUMAN_LOCAL_ROT."""
    trial_dir = _write_synthetic_gazebo_trial(
        tmp_path / "gazebo_box",
        obs_name="cargo_box_1",
    )
    pattern_yaml = tmp_path / "box_patterns.yaml"
    pattern_yaml.write_text(
        """patterns:
  dyn_cross:
    - slot: cargo_box_1
      type: box
      size: [0.4, 0.6, 0.8]
      position: [10.4, -5.8, 5.0]
      rotation_rpy: [0.0, 0.0, 0.0]
""",
        encoding="utf-8",
    )
    loaded = plot_trial_3d._load_gazebo_trial(trial_dir, pattern_file=pattern_yaml)
    obs = loaded["obstacles"][0]
    assert obs.source_mode == "box"
    extents = obs.base_vertices.max(axis=0) - obs.base_vertices.min(axis=0)
    np.testing.assert_allclose(extents, np.array([0.4, 0.6, 0.8]), atol=1e-6)


def test_nan_and_zero_quat_clears_camera_artists(tmp_path: Path, monkeypatch):
    """NaN or zero-norm quaternion frames must clear prior camera arrow, FOV cone, and in-FOV scatter."""
    quats = [
        (0.0, 0.0, -0.70710678, 0.70710678),  # frame 0: valid
        (0.0, 0.0, 0.0, 0.0),                 # frame 1: zero-norm
        (float("nan"), 0.0, 0.0, 1.0),        # frame 2: NaN
    ]
    trial_dir = tmp_path / "gazebo_bad_quat"
    trial_dir.mkdir()
    with (trial_dir / "control.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sim_time", "x", "y", "z", "qx", "qy", "qz", "qw"])
        for i, q in enumerate(quats):
            w.writerow([100.0 + i, 10.936, -3.5 - i * 0.5, 5.0, *q])

    # Track Poly3DCollection count on the axes at each canvas draw
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    cone_counts: list[int] = []
    orig_draw = FigureCanvasAgg.draw

    def _spy_draw(self, *args, **kwargs):
        ax3d = self.figure.axes[0]
        n_cones = sum(
            1 for c in ax3d.collections if isinstance(c, plot_trial_3d.Poly3DCollection)
        )
        cone_counts.append(n_cones)
        return orig_draw(self, *args, **kwargs)

    monkeypatch.setattr(FigureCanvasAgg, "draw", _spy_draw)

    plot_trial_3d.plot_trial(
        trial_dir,
        out_png=trial_dir / "bad_quat.png",
        out_gif=trial_dir / "bad_quat.gif",
        max_frames=3,
        png_frame_frac=0.0,
    )
    # Draws: [PNG at frame 0 (valid -> 1 cone), GIF frame 0 (valid -> 1), GIF frame 1 (zero -> 0), GIF frame 2 (NaN -> 0)]
    assert cone_counts == [1, 1, 0, 0], f"Expected FOV cone cleared on invalid quats, got {cone_counts}"


@pytest.mark.parametrize(
    ("collision", "avoidance_success", "goal_reached", "expected_badge"),
    [
        (False, True, True, "[OK]"),
        (False, False, True, "[FAIL]"),
        (True, False, True, "[COLLISION]"),
        (False, None, True, "[OK]"),
        (False, None, False, "[FAIL]"),
    ],
)
def test_gazebo_title_status_badges(
    tmp_path: Path,
    monkeypatch,
    collision: bool,
    avoidance_success: bool | None,
    goal_reached: bool,
    expected_badge: str,
):
    """Title bar reflects [OK], [FAIL], [COLLISION], and avoidance_success=None fallback."""
    trial_dir = _write_synthetic_gazebo_trial(
        tmp_path / f"badge_{collision}_{avoidance_success}_{goal_reached}",
        collision=collision,
        avoidance_success=avoidance_success,
        goal_reached=goal_reached,
        empty_humans=True,
    )
    # Explicitly preserve None in summary.json when avoidance_success is None
    if avoidance_success is None:
        s_path = trial_dir / "summary.json"
        s_data = json.loads(s_path.read_text(encoding="utf-8"))
        s_data["avoidance_success"] = None
        s_path.write_text(json.dumps(s_data), encoding="utf-8")

    captured_texts: list[str] = []
    orig_fig_text = plot_trial_3d.plt.Figure.text

    def _spy_text(self, x, y, s, *args, **kwargs):
        captured_texts.append(str(s))
        return orig_fig_text(self, x, y, s, *args, **kwargs)

    monkeypatch.setattr(plot_trial_3d.plt.Figure, "text", _spy_text)

    plot_trial_3d.plot_trial(trial_dir, out_png=trial_dir / "b.png", out_gif=None)
    assert any(expected_badge in txt for txt in captured_texts), (
        f"Expected {expected_badge!r} in title texts {captured_texts!r}"
    )


def test_find_closest_human_refines_between_coarse_samples():
    """Dynamic _find_closest_human refines ±step around coarse minimum and hint_times."""
    # 500 samples -> coarse step = 500 // 120 = 4; place sharp dip at index 253 (off coarse grid 252, 256)
    n = 500
    t = np.linspace(0.0, 50.0, n)
    pos = np.zeros((n, 3), dtype=np.float64)
    obs_pos = np.full((n, 3), np.array([2.0, 0.0, 0.0]), dtype=np.float64)
    obs_pos[253] = np.array([0.35, 0.0, 0.0])  # sharp dip between coarse indices 252 and 256
    obs_quats = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (n, 1))
    obs = plot_trial_3d.RecordedObstacle(
        name="dip_obs",
        times=t,
        positions_iss=obs_pos,
        quats_iss=obs_quats,
        base_vertices=np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
    )
    res = plot_trial_3d._find_closest_human(pos, t, [obs], hint_times=[float(t[253])])
    assert res is not None
    rp, hp, clearance = res
    np.testing.assert_allclose(hp, np.array([0.35, 0.0, 0.0]), atol=1e-6)
    assert abs(clearance - (0.35 - plot_trial_3d.INTBALL2_RADIUS_M)) < 1e-6

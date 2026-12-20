"""Unit tests for eval.headless: SSOT loading, human mesh discovery + fallback, look_at metrics, gen_table."""

from __future__ import annotations

import json
from pathlib import Path
import textwrap

import numpy as np
import pytest
import yaml

from eval.headless.adapters import create_adapter, list_methods
from eval.headless.core.esdf import JemEsdf
from eval.headless.core.human_mesh import (
    build_human_obstacle,
    discover_human_mesh_dir,
    load_dae_triangles,
    make_capsule_mesh,
)
from eval.headless.core.metrics import compute_look_at_metrics
from eval.headless.core.scenarios import JAXA_PAPER_GOAL, JAXA_PAPER_START, build_scenario
from eval.headless.core.defaults import load_defaults
from eval.headless.gen_table import format_markdown_table, load_trial_metrics


MINIMAL_DAE = textwrap.dedent(
    """\
    <?xml version="1.0" encoding="utf-8"?>
    <COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
      <library_geometries>
        <geometry id="tri-mesh" name="tri">
          <mesh>
            <source id="tri-positions">
              <float_array id="tri-positions-array" count="9">0 0 0 1 0 0 0 1 0</float_array>
            </source>
            <vertices id="tri-vertices">
              <input semantic="POSITION" source="#tri-positions"/>
            </vertices>
            <triangles count="1">
              <input semantic="VERTEX" source="#tri-vertices" offset="0"/>
              <p>0 1 2</p>
            </triangles>
          </mesh>
        </geometry>
      </library_geometries>
    </COLLADA>
    """
)


@pytest.fixture(scope="module")
def shared_ssot_esdf():
    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)
    return ssot, esdf


def test_ssot_loading_and_esdf(shared_ssot_esdf):
    ssot, esdf = shared_ssot_esdf
    assert ssot.mass_kg == pytest.approx(3.216, rel=1e-4)
    assert ssot.n_fans == 8
    assert ssot.control_rate_hz == pytest.approx(50.0)
    assert ssot.main_camera.ds_width == 200
    assert ssot.main_camera.ds_height == 200
    assert ssot.wrench_H.shape[1] == 6
    assert ssot.wrench_g.shape[0] == ssot.wrench_H.shape[0]

    assert esdf.grid.ndim == 3
    assert esdf.query(JAXA_PAPER_START) > 0.1
    assert esdf.query(JAXA_PAPER_GOAL) > 0.1


def test_registered_adapters_complete():
    methods = set(list_methods())
    expected = {
        "direct_dial_mpc",
        "direct_dial_mpc_x_wls",
        "direct_ipc",
        "direct_ipc_x_wls",
        "replan_gcopter",
        "replan_space_gcopter",
        "replan_space_gcopter_wls",
        "replan_space_gcopter_wls_so3",
        "replan_gusto",
        "replan_gusto_x_wls",
        "replan_scvx",
        "replan_scvx_x_wls",
        "replan_rrt_star",
        "static_minco",
        "static_min_snap",
    }
    assert set(methods) == expected


def test_human_mesh_capsule_fallback_and_dae_discovery(tmp_path: Path, monkeypatch):
    # Capsule fallback when no intball2_programs mesh dir exists
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.delenv("INTBALL2_HUMAN_MESH_DIR", raising=False)
    obs_fb = build_human_obstacle(
        name="fallback_human",
        position=np.array([10.9, -5.5, 5.0]),
        mesh_uri="package://intball2_programs/media/meshes/human_obstacles/nonexistent.dae",
        mesh_dir=empty_dir,
    )
    assert obs_fb.source_mode == "capsule"
    assert obs_fb.mesh_path is None
    assert obs_fb.base_vertices.shape[0] > 20
    assert obs_fb.faces.shape[0] > 20
    assert obs_fb.min_distance(np.array([10.9, -5.5, 5.0])) < 0.30

    # Primary .dae discovery mode
    mesh_dir = tmp_path / "human_obstacles"
    mesh_dir.mkdir()
    dae_file = mesh_dir / "float_blue.dae"
    dae_file.write_text(MINIMAL_DAE, encoding="utf-8")
    (mesh_dir / "float2_orange.dae").write_text(MINIMAL_DAE, encoding="utf-8")

    discovered = discover_human_mesh_dir(override_dir=mesh_dir)
    assert discovered == mesh_dir
    verts, faces = load_dae_triangles(dae_file)
    assert verts.shape == (3, 3)
    assert faces.shape == (1, 3)

    obs_dae = build_human_obstacle(
        name="dae_human",
        position=np.array([1.0, 2.0, 3.0]),
        mesh_uri="package://intball2_programs/media/meshes/human_obstacles/float_blue.dae",
        mesh_dir=mesh_dir,
    )
    assert obs_dae.source_mode == "dae"
    assert obs_dae.mesh_path == str(dae_file)

    # Scenario standardized endpoints
    ssot = load_defaults()
    sc = build_scenario(ssot, pattern="a", level=3, mesh_dir=mesh_dir)
    assert np.allclose(sc.start, [10.936, -3.030, 5.000])
    assert np.allclose(sc.goal, [10.936, -8.330, 5.000])
    assert len(sc.obstacles) == 1
    assert sc.obstacles[0].source_mode == "dae"


def test_load_dae_triangles_applies_visual_scene_matrix(tmp_path: Path):
    dae_text = textwrap.dedent(
        """\
        <?xml version="1.0" encoding="utf-8"?>
        <COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
          <asset>
            <unit name="meter" meter="1"/>
            <up_axis>Z_UP</up_axis>
          </asset>
          <library_geometries>
            <geometry id="tri-mesh" name="tri">
              <mesh>
                <source id="tri-positions">
                  <float_array id="tri-positions-array" count="9">0 0 0 1 0 0 0 2 0</float_array>
                </source>
                <vertices id="tri-vertices">
                  <input semantic="POSITION" source="#tri-positions"/>
                </vertices>
                <triangles count="1">
                  <input semantic="VERTEX" source="#tri-vertices" offset="0"/>
                  <p>0 1 2</p>
                </triangles>
              </mesh>
            </geometry>
          </library_geometries>
          <library_visual_scenes>
            <visual_scene id="Scene" name="Scene">
              <node id="Parent" type="NODE">
                <matrix sid="transform">1 0 0 10  0 1 0 20  0 0 1 30  0 0 0 1</matrix>
                <node id="Child" type="NODE">
                  <matrix sid="transform">0 -1 0 0  1 0 0 0  0 0 2 0  0 0 0 1</matrix>
                  <instance_geometry url="#tri-mesh"/>
                </node>
              </node>
            </visual_scene>
          </library_visual_scenes>
        </COLLADA>
        """
    )
    dae_file = tmp_path / "transformed.dae"
    dae_file.write_text(dae_text, encoding="utf-8")

    verts, faces = load_dae_triangles(dae_file)
    expected = np.array(
        [
            [10.0, 20.0, 30.0],   # (0, 0, 0) -> (10, 20, 30)
            [10.0, 21.0, 30.0],   # (1, 0, 0) -> (0, 1, 0) + (10, 20, 30)
            [8.0, 20.0, 30.0],    # (0, 2, 0) -> (-2, 0, 0) + (10, 20, 30)
        ],
        dtype=np.float64,
    )
    assert verts.shape == (3, 3)
    assert faces.shape == (1, 3)
    assert np.allclose(verts, expected, atol=1e-6)


def test_look_at_metrics_computation():
    ssot = load_defaults()
    n = 50
    t = np.linspace(0.0, 4.9, n)
    # Camera at origin pointing +X (identity quaternion)
    pos = np.zeros((n, 3), dtype=np.float64)
    quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (n, 1))
    q_des = quat.copy()
    omega = np.zeros((n, 3), dtype=np.float64)
    # Violate angular rate on 10 samples
    omega[:10, 2] = np.radians(120.0)
    torque_cmd = np.zeros((n, 3), dtype=np.float64)
    # Saturate torque on 5 samples
    torque_cmd[:5, 0] = ssot.max_torque_nm

    # Target directly ahead (+X) for first 35 samples, then behind (-X) for last 15 samples
    target = np.tile(np.array([2.0, 0.0, 0.0]), (n, 1))
    target[35:] = np.array([-2.0, 0.0, 0.0])

    # Place a blocking capsule between camera and target on samples 0..4 (actually static at [1,0,0])
    blocker = build_human_obstacle(
        name="blocker",
        position=np.array([1.0, 0.0, 0.0]),
        drift_mps=np.zeros(3),
        mesh_uri="",
    )

    m = compute_look_at_metrics(
        t=t,
        pos=pos,
        quat=quat,
        q_des=q_des,
        omega=omega,
        torque_body_cmd=torque_cmd,
        target_pos=target,
        ssot=ssot,
        esdf=None,
        obstacles=[blocker],
    )
    required_keys = {
        "theta_err_rms_deg",
        "fov_drop_longest_s",
        "att_err_rms_deg",
        "att_err_p95_deg",
        "att_err_max_deg",
        "omega_limit_violation_frac",
        "torque_saturation_frac",
        "los_occluded_frac",
        "visible_in_fov_ratio",
    }
    assert required_keys.issubset(m.keys())
    assert m["theta_err_rms_deg"] > 0.0
    assert m["fov_drop_longest_s"] == pytest.approx(1.5, abs=0.15)
    assert m["att_err_rms_deg"] == pytest.approx(0.0, abs=1e-6)
    assert m["omega_limit_violation_frac"] == pytest.approx(10 / n)
    assert m["torque_saturation_frac"] == pytest.approx(5 / n)
    # First 35 rays go through [1,0,0] blocker, last 15 go to [-2,0,0] (unoccluded, out of FOV)
    assert m["los_occluded_frac"] == pytest.approx(35 / n)
    assert m["visible_in_fov_ratio"] == pytest.approx(0.0)


def test_gen_table_formatting_with_and_without_look_at(tmp_path: Path):
    base_rec = {
        "method": "direct_dial_mpc",
        "success": True,
        "flight_time_s": 42.5,
        "path_length_m": 5.42,
        "min_wall_clearance_m": 0.35,
        "min_human_clearance_m": 0.28,
        "track_err_rms_m": 0.04,
        "wrench_usage_p95": 0.62,
        "solve_p95_ms": 14.2,
    }
    md_no_la = format_markdown_table([base_rec])
    assert "Method" in md_no_la
    assert "Theta RMS (deg)" not in md_no_la
    assert "direct_dial_mpc" in md_no_la

    la_rec = dict(base_rec)
    la_rec["look_at"] = {
        "theta_err_rms_deg": 4.25,
        "fov_drop_longest_s": 0.0,
        "att_err_rms_deg": 3.10,
        "visible_in_fov_ratio": 1.0,
        "los_occluded_frac": 0.05,
        "omega_limit_violation_frac": 0.0,
        "torque_saturation_frac": 0.02,
    }
    trial_dir = tmp_path / "direct_dial_mpc__pat_a__L3__s0"
    trial_dir.mkdir()
    (trial_dir / "metrics.json").write_text(json.dumps(la_rec), encoding="utf-8")

    loaded = load_trial_metrics(tmp_path)
    assert len(loaded) == 1
    md_la = format_markdown_table(loaded)
    assert "Theta RMS (deg)" in md_la
    assert "FOV Drop Max (s)" in md_la
    assert "Vis-FOV" in md_la
    assert "4.25" in md_la


def test_ssot_virtual_camera_yaml_parity():
    ssot = load_defaults()
    with ssot.virtual_camera_path.open("r", encoding="utf-8") as f:
        vc = yaml.safe_load(f)["/**"]["ros__parameters"]["virtual_camera"]
    assert ssot.main_camera.horizontal_fov_rad == pytest.approx(
        float(vc["cameras"]["main"]["horizontal_fov"])
    )
    assert ssot.main_camera.width == int(vc["cameras"]["main"]["width"])
    assert ssot.main_camera.height == int(vc["cameras"]["main"]["height"])
    assert ssot.main_camera.downsample == int(vc["downsample"])
    assert ssot.main_camera.min_range_m == pytest.approx(float(vc["min_range"]))
    assert ssot.main_camera.max_range_m == pytest.approx(float(vc["max_range"]))
    assert len(ssot.human_mesh_uris) >= 7
    assert any("float_blue.dae" in u for u in ssot.human_mesh_uris)
    assert ssot.human_mesh_rpy == pytest.approx((3.14159, 0.0, 0.0))
    assert ssot.human_mesh_scale == pytest.approx(1.0)


def test_direct_force_adapters_envelope_scaling(shared_ssot_esdf):
    import sobits_intball2_gnc_cpp as cpp
    from eval.headless.core.occupancy import MeshPerceptionState

    ssot, esdf = shared_ssot_esdf
    sc = build_scenario(ssot, pattern="none", level=1)
    perception = MeshPerceptionState(
        ssot=ssot,
        esdf=esdf,
        obstacles=sc.obstacles,
        perception_mode=sc.level_spec.perception_mode,
        depth_noise_std_m=0.0,
        seed=sc.seed,
    )
    snap = perception.update(0.0, sc.start, np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))
    for method in ("direct_dial_mpc", "direct_ipc"):
        if method == "direct_ipc" and not getattr(cpp, "HAS_IPC_MPC", False):
            continue
        adapter = create_adapter(method, ssot, esdf, sc)
        adapter.global_route = np.vstack([sc.start, sc.goal])
        planner = adapter._make_planner(snap)
        if method == "direct_ipc":
            assert planner._guide is not None
        expected_h = ssot.wrench_g * float(planner._cfg.envelope_safety)
        assert np.allclose(planner._h_body, expected_h, rtol=1e-6), (
            f"{method}: planner._h_body does not match unscaled wrench_g * envelope_safety"
        )


def test_malformed_dae_falls_back_to_capsule(tmp_path: Path):
    mesh_dir = tmp_path / "broken_meshes"
    mesh_dir.mkdir()
    bad_dae = mesh_dir / "float_blue.dae"
    bad_dae.write_text("<COLLADA><broken", encoding="utf-8")
    with pytest.warns(RuntimeWarning, match="Failed to parse Collada mesh"):
        obs = build_human_obstacle(
            name="bad_dae_human",
            position=np.array([10.9, -5.5, 5.0]),
            mesh_uri="package://intball2_programs/media/meshes/human_obstacles/float_blue.dae",
            mesh_dir=mesh_dir,
        )
    assert obs.source_mode == "capsule"
    assert obs.mesh_path is None


def test_patterns_yaml_ssot_and_case_insensitive_lookup():
    from eval.headless.core.scenarios import load_patterns, resolve_pattern

    patterns = load_patterns()
    expected_keys = {"none", "a", "b", "c", "slalom_1", "slalom_2", "slalom_3", "h1", "h2", "h3"}
    assert expected_keys.issubset(patterns.keys())
    assert patterns["none"] == []

    # Canonical score_manager (rules.yaml) coordinates for a / b / c
    assert len(patterns["a"]) == 1
    assert patterns["a"][0].mesh == "float2_orange.dae"
    assert patterns["a"][0].position == pytest.approx((10.8, -6.0, 4.8))
    assert patterns["a"][0].rotation_rpy == pytest.approx((0.0, 0.0, 1.57))

    assert len(patterns["b"]) == 2
    assert [o.mesh for o in patterns["b"]] == ["float2_blue.dae", "float2_green.dae"]
    assert patterns["b"][0].position == pytest.approx((10.8, -6.0, 4.8))
    assert patterns["b"][1].position == pytest.approx((11.6, -7.0, 5.2))

    assert len(patterns["c"]) == 2
    assert [o.mesh for o in patterns["c"]] == ["float_purple.dae", "float2_orange.dae"]

    # Former slalom placements preserved verbatim
    assert len(patterns["slalom_1"]) == 1
    assert patterns["slalom_1"][0].position == pytest.approx((10.95, -5.65, 4.95))
    assert len(patterns["slalom_2"]) == 2
    assert len(patterns["slalom_3"]) == 3

    # Case-insensitive lookup: A == a
    name_upper, specs_upper = resolve_pattern("A")
    name_lower, specs_lower = resolve_pattern("a")
    assert name_upper == name_lower == "a"
    assert specs_upper == specs_lower


def test_custom_pattern_file_with_mesh_and_box_obstacles(tmp_path: Path, shared_ssot_esdf):
    from eval.headless.core.occupancy import MeshPerceptionState

    custom_yaml = tmp_path / "custom_patterns.yaml"
    custom_yaml.write_text(
        yaml.safe_dump(
            {
                "patterns": {
                    "mixed_box": [
                        {
                            "slot": "human_1",
                            "type": "mesh",
                            "mesh": "float_blue.dae",
                            "position": [10.8, -5.5, 5.0],
                            "rotation_rpy": [0.0, 0.0, 1.57],
                        },
                        {
                            "slot": "cargo_box_1",
                            "type": "box",
                            "size": [0.4, 0.6, 0.8],
                            "position": [11.0, -6.5, 5.0],
                            "rotation_rpy": [0.0, 0.0, 0.0],
                            "mass": 2.5,
                        },
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    ssot, esdf = shared_ssot_esdf
    sc = build_scenario(
        ssot,
        pattern="MIXED_BOX",
        level=2,
        pattern_file=custom_yaml,
    )
    assert sc.pattern == "mixed_box"
    assert len(sc.obstacles) == 2
    box_obs = sc.obstacles[1]
    assert box_obs.name == "cargo_box_1"
    assert box_obs.source_mode == "box"
    assert box_obs.mesh_path is None

    # Exact box distance & ray-segment intersection
    assert box_obs.min_distance(np.array([11.0 + 0.2 + 0.5, -6.5, 5.0])) == pytest.approx(0.5, abs=1e-4)
    assert box_obs.segment_intersects(
        np.array([10.0, -6.5, 5.0]),
        np.array([12.0, -6.5, 5.0]),
    )
    assert not box_obs.segment_intersects(
        np.array([10.0, -5.0, 5.0]),
        np.array([12.0, -5.0, 5.0]),
    )

    # Compatible with MeshPerceptionState (DepthRenderer + OccupancyGrid)
    perception = MeshPerceptionState(
        ssot=ssot,
        esdf=esdf,
        obstacles=sc.obstacles,
        perception_mode="camera",
        depth_noise_std_m=0.0,
        seed=0,
    )
    snap = perception.update(0.0, sc.start, np.array([0.0, 0.0, 0.0, 1.0]))
    assert snap.grid is not None


def test_distance_trigger_fires_in_perception_and_resets_across_trials(tmp_path: Path, shared_ssot_esdf):
    from eval.headless.core.occupancy import MeshPerceptionState
    from eval.headless.core.runner import run_trial

    dyn_yaml = tmp_path / "dist_trigger.yaml"
    dyn_yaml.write_text(
        yaml.safe_dump(
            {
                "patterns": {
                    "dist_pat": [
                        {
                            "slot": "box_dist",
                            "type": "box",
                            "size": [0.3, 0.3, 0.3],
                            "position": [10.936, -5.0, 5.0],
                            "motion": {
                                "mode": "kinematic",
                                "trigger": {"type": "distance", "within_m": 1.2},
                                "profile": "linear",
                                "velocity": [0.2, 0.0, 0.0],
                            },
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    ssot, esdf = shared_ssot_esdf
    sc = build_scenario(
        ssot,
        pattern="dist_pat",
        level=3,
        max_time_s=2.0,
        pattern_file=dyn_yaml,
    )
    obs = sc.obstacles[0]
    perception = MeshPerceptionState(
        ssot=ssot,
        esdf=esdf,
        obstacles=sc.obstacles,
        perception_mode="camera",
        depth_noise_std_m=0.0,
        seed=0,
    )
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    # Robot far away (> 1.2 m): obstacle remains stationary
    far_pos = np.array([10.936, -3.0, 5.0], dtype=np.float64)
    perception.update(0.0, far_pos, q0)
    perception.update(1.0, far_pos, q0)
    assert np.allclose(obs.center_at(1.0, robot_pos=far_pos), [10.936, -5.0, 5.0])

    # Robot approaches within 1.2 m at t=2.0: trigger latches at t=2.0
    near_pos = np.array([10.936, -4.0, 5.0], dtype=np.float64)
    perception.update(2.0, near_pos, q0)
    assert np.allclose(obs.center_at(2.0, robot_pos=near_pos), [10.936, -5.0, 5.0])
    # At t=3.0 (1 s after trigger): moved by +0.2 m in X even if robot moves away
    assert np.allclose(obs.center_at(3.0, robot_pos=far_pos), [11.136, -5.0, 5.0], atol=1e-6)

    # reset_motion() clears latch state cleanly
    obs.reset_motion()
    assert np.allclose(obs.center_at(5.0, robot_pos=far_pos), [10.936, -5.0, 5.0])

    # End-to-end run_trial with distance trigger starting within range
    sc_near = build_scenario(
        ssot,
        pattern="dist_pat",
        level=3,
        start=[10.936, -4.2, 5.0],
        goal=[10.936, -3.5, 5.0],
        max_time_s=1.0,
        pattern_file=dyn_yaml,
    )
    m = run_trial("static_min_snap", sc_near, ssot, esdf, save_trajectory=False)
    assert "min_human_clearance_m" in m and m["min_human_clearance_m"] is not None
    # Obstacle moved during trial
    assert sc_near.obstacles[0].center_at(1.0)[0] > 10.936 + 0.1


def test_dynamic_linear_sine_waypoints_obstacles_in_headless_eval(tmp_path: Path, shared_ssot_esdf):
    from eval.headless.core.runner import run_trial

    dyn_yaml = tmp_path / "profiles.yaml"
    dyn_yaml.write_text(
        yaml.safe_dump(
            {
                "patterns": {
                    "multi_dyn": [
                        {
                            "slot": "human_linear",
                            "type": "mesh",
                            "mesh": "float2_blue.dae",
                            "position": [10.7, -5.5, 5.0],
                            "motion": {
                                "mode": "kinematic",
                                "trigger": {"type": "immediate"},
                                "profile": "linear",
                                "velocity": [0.05, 0.0, 0.0],
                            },
                        },
                        {
                            "slot": "box_sine",
                            "type": "box",
                            "size": [0.3, 0.3, 0.3],
                            "position": [11.2, -6.2, 5.0],
                            "motion": {
                                "mode": "kinematic",
                                "trigger": {"type": "time", "after_departure_s": 0.2},
                                "profile": "sine",
                                "amplitude": [0.0, 0.2, 0.0],
                                "period_s": 2.0,
                            },
                        },
                        {
                            "slot": "box_wp",
                            "type": "box",
                            "size": [0.25, 0.25, 0.25],
                            "position": [10.6, -7.0, 5.0],
                            "motion": {
                                "mode": "kinematic",
                                "trigger": {"type": "immediate"},
                                "profile": "waypoints",
                                "points": [[11.0, -7.0, 5.0], [11.0, -6.6, 5.0]],
                                "speed_mps": 0.2,
                                "loop": True,
                            },
                        },
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    ssot, esdf = shared_ssot_esdf
    sc = build_scenario(
        ssot,
        pattern="multi_dyn",
        level=3,
        start=[10.936, -3.5, 5.0],
        goal=[10.936, -4.5, 5.0],
        max_time_s=1.0,
        pattern_file=dyn_yaml,
    )
    m = run_trial("static_min_snap", sc, ssot, esdf, save_trajectory=False)
    assert np.isfinite(m["min_wall_clearance_m"])
    assert m["min_human_clearance_m"] is not None and np.isfinite(m["min_human_clearance_m"])
    # Verify all three obstacles moved from their initial positions by t=1.0
    assert sc.obstacles[0].center_at(1.0)[0] == pytest.approx(10.75, abs=1e-4)
    assert abs(sc.obstacles[1].center_at(1.0)[1] - (-6.2)) > 1e-3
    assert sc.obstacles[2].center_at(1.0)[0] > 10.75


def test_moving_look_at_frame_tracks_dynamic_obstacle_in_runner(tmp_path: Path, shared_ssot_esdf):
    from eval.headless.core.runner import run_trial

    dyn_yaml = tmp_path / "lookat_dyn.yaml"
    dyn_yaml.write_text(
        yaml.safe_dump(
            {
                "patterns": {
                    "track_target": [
                        {
                            "slot": "target_box",
                            "type": "box",
                            "size": [0.2, 0.2, 0.2],
                            "position": [10.936, -6.5, 5.0],
                            "publish_tf": True,
                            "tf_frame": "moving_target_01",
                            "motion": {
                                "mode": "kinematic",
                                "trigger": {"type": "immediate"},
                                "profile": "linear",
                                "velocity": [0.2, 0.0, 0.0],
                            },
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    ssot, esdf = shared_ssot_esdf
    sc = build_scenario(
        ssot,
        pattern="track_target",
        level=2,
        start=[10.936, -3.5, 5.0],
        goal=[10.936, -4.5, 5.0],
        attitude_mode="look_at",
        look_at_frame="moving_target_01",
        max_time_s=1.5,
        pattern_file=dyn_yaml,
    )
    out_dir = tmp_path / "trial_out"
    m = run_trial("replan_rrt_star", sc, ssot, esdf, out_dir=out_dir, save_trajectory=True)
    assert "look_at" in m
    la = m["look_at"]
    assert np.isfinite(la["theta_err_rms_deg"])
    assert 0.0 <= la["fov_ratio"] <= 100.0

    npz = np.load(out_dir / "tracked_trajectory.npz")
    assert "look_at_target_traj" in npz
    traj = npz["look_at_target_traj"]
    assert traj.ndim == 2 and traj.shape[1] == 3
    # Target moved in +X over the 1.5 s trial
    assert traj[-1, 0] > traj[0, 0] + 0.2


def test_sfc_backend_override_wiring(shared_ssot_esdf, monkeypatch):
    from eval.headless.core.occupancy import MeshPerceptionState
    from eval.headless.executors.common import TrialSpec, expand_trials
    from eval.headless.run_benchmark import _parse_args

    # TrialSpec & expand_trials
    spec_default = TrialSpec(method="replan_gcopter", pattern="b", level=3, seed=0)
    assert spec_default.trial_id == "replan_gcopter__pat_b__L3__s0"
    spec_box = TrialSpec(method="replan_gcopter", pattern="b", level=3, seed=0, sfc_backend="box")
    assert spec_box.trial_id == "replan_gcopter__pat_b__L3__s0__sfc_box"

    expanded = expand_trials(
        {"methods": ["replan_gcopter"], "levels": [3], "patterns": ["b"], "seeds": [0], "sfc_backend": "emvp"}
    )
    assert len(expanded) == 1
    assert expanded[0].sfc_backend == "emvp"
    assert expanded[0].trial_id == "replan_gcopter__pat_b__L3__s0__sfc_emvp"

    # CLI argument parsing
    parsed = _parse_args(["--single-trial", "--method", "direct_ipc", "--sfc-backend", "firi"])
    assert parsed.sfc_backend == "firi"

    # Adapter & upstream planner config propagation
    ssot, esdf = shared_ssot_esdf
    sc = build_scenario(ssot, pattern="b", level=3, max_time_s=5.0, seed=0)
    perception = MeshPerceptionState(
        ssot=ssot,
        esdf=esdf,
        obstacles=sc.obstacles,
        perception_mode=sc.level_spec.perception_mode,
        depth_noise_std_m=0.0,
        seed=0,
    )
    snap0 = perception.update(0.0, sc.start, np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))

    import sobits_intball2_gnc_cpp as _cpp

    captured: dict[str, str] = {}

    class _DummyPlanner:
        def __init__(self, *args, **kwargs):
            self._cfg = kwargs["config"]
            captured[type(self._cfg).__name__] = self._cfg.sfc_backend

    import eval.headless.adapters.direct_force as df_mod
    import eval.headless.adapters.replan as rp_mod

    for method, backend, cap_flag, mod, attr in [
        ("replan_gcopter", "box", None, rp_mod, "GcopterLocalPlanner"),
        ("direct_ipc", "firi", "HAS_IPC_MPC", df_mod, "IpcMpcLocalPlanner"),
    ]:
        adapter = create_adapter(method, ssot, esdf, sc, profile="runtime_faithful", sfc_backend=backend)
        assert adapter.sfc_backend == backend
        if cap_flag is not None and not getattr(_cpp, cap_flag, False):
            monkeypatch.setattr(mod, attr, _DummyPlanner)
        adapter.initialize(snap0)
        cfg = getattr(adapter._planner, "_cfg", None) or getattr(adapter._planner, "config", None)
        assert cfg is not None and cfg.sfc_backend == backend

    with pytest.raises(ValueError, match="Unknown sfc_backend"):
        create_adapter("replan_gcopter", ssot, esdf, sc, sfc_backend="invalid_backend")


def test_face_travel_attitude_and_heading_metrics(shared_ssot_esdf):
    from eval.headless.core.metrics import (
        HEADING_SPEED_THRESHOLD_MPS,
        compute_heading_metrics,
        compute_trial_metrics,
    )

    ssot, esdf = shared_ssot_esdf
    n = 6
    t = np.linspace(0.0, 0.5, n)
    pos = np.tile(JAXA_PAPER_START, (n, 1))
    pos_des = pos.copy()
    omega = np.zeros((n, 3), dtype=np.float64)
    force_cmd = np.zeros((n, 3), dtype=np.float64)
    torque_cmd = np.zeros((n, 3), dtype=np.float64)
    duties = np.zeros((n, ssot.n_fans), dtype=np.float64)

    # 2 stopped samples (< 0.02 m/s), 2 moving +X aligned (0 deg), 2 moving +Y misaligned (90 deg)
    vel = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.005, 0.0, 0.0],
            [0.10, 0.0, 0.0],
            [0.20, 0.0, 0.0],
            [0.0, 0.15, 0.0],
            [0.0, 0.15, 0.0],
        ],
        dtype=np.float64,
    )
    q_id = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    # 90 deg yaw about +Z: [0, 0, sin(45), cos(45)]
    q_yaw90 = np.array([0.0, 0.0, np.sin(np.pi / 4.0), np.cos(np.pi / 4.0)], dtype=np.float64)
    quat = np.tile(q_id, (n, 1))
    q_des = np.tile(q_id, (n, 1))
    q_des[4:] = q_yaw90  # 2 of 6 samples have 90 deg attitude error

    # Direct heading helper
    hm = compute_heading_metrics(
        quat=quat,
        vel=vel,
        forward_axis=ssot.main_camera.forward_axis,
        speed_threshold_mps=HEADING_SPEED_THRESHOLD_MPS,
    )
    expected_hdg_rms = float(np.sqrt(np.mean(np.array([0.0, 0.0, 90.0, 90.0]) ** 2)))
    assert hm["heading_err_rms_deg"] == pytest.approx(expected_hdg_rms, abs=1e-6)
    assert hm["heading_err_max_deg"] == pytest.approx(90.0, abs=1e-6)

    # Full compute_trial_metrics in face_travel mode
    m_ft = compute_trial_metrics(
        t=t,
        pos=pos,
        vel=vel,
        quat=quat,
        omega=omega,
        pos_des=pos_des,
        q_des=q_des,
        force_body_cmd=force_cmd,
        torque_body_cmd=torque_cmd,
        duties=duties,
        goal=JAXA_PAPER_GOAL,
        ssot=ssot,
        esdf=esdf,
        obstacles=(),
        attitude_mode="face_travel",
    )
    expected_att_rms = float(np.sqrt(np.mean(np.array([0.0, 0.0, 0.0, 0.0, 90.0, 90.0]) ** 2)))
    assert m_ft["att_err_rms_deg"] == pytest.approx(expected_att_rms, abs=1e-6)
    assert m_ft["att_err_max_deg"] == pytest.approx(90.0, abs=1e-6)
    assert m_ft["heading_err_rms_deg"] == pytest.approx(expected_hdg_rms, abs=1e-6)
    assert m_ft["heading_err_max_deg"] == pytest.approx(90.0, abs=1e-6)

    # All-stopped trajectory: safe None without 0/0 or NaN
    vel_zero = np.zeros((n, 3), dtype=np.float64)
    m_stop = compute_trial_metrics(
        t=t,
        pos=pos,
        vel=vel_zero,
        quat=quat,
        omega=omega,
        pos_des=pos_des,
        q_des=q_des,
        force_body_cmd=force_cmd,
        torque_body_cmd=torque_cmd,
        duties=duties,
        goal=JAXA_PAPER_GOAL,
        ssot=ssot,
        esdf=esdf,
        obstacles=(),
        attitude_mode="face_travel",
    )
    assert m_stop["heading_err_rms_deg"] is None
    assert m_stop["heading_err_max_deg"] is None
    assert np.isfinite(m_stop["att_err_rms_deg"])

    # look_at mode: heading_err_* is None while look_at dict and att_err_* remain intact
    m_la = compute_trial_metrics(
        t=t,
        pos=pos,
        vel=vel,
        quat=quat,
        omega=omega,
        pos_des=pos_des,
        q_des=q_des,
        force_body_cmd=force_cmd,
        torque_body_cmd=torque_cmd,
        duties=duties,
        goal=JAXA_PAPER_GOAL,
        ssot=ssot,
        esdf=esdf,
        obstacles=(),
        attitude_mode="look_at",
        look_at_target=JAXA_PAPER_START + np.array([2.0, 0.0, 0.0]),
    )
    assert m_la["heading_err_rms_deg"] is None
    assert m_la["heading_err_max_deg"] is None
    assert m_la["att_err_rms_deg"] == pytest.approx(expected_att_rms, abs=1e-6)
    assert "look_at" in m_la
    assert m_la["look_at"]["att_err_rms_deg"] == pytest.approx(expected_att_rms, abs=1e-6)
    assert m_la["look_at"]["theta_err_rms_deg"] == pytest.approx(0.0, abs=1e-6)


def test_look_at_entry_guard_rejects_unsupported_methods(shared_ssot_esdf):
    from eval.headless.adapters import (
        LOOK_AT_COMPATIBLE_METHODS,
        validate_attitude_compatibility,
    )
    from eval.headless.core.runner import run_trial

    assert LOOK_AT_COMPATIBLE_METHODS == frozenset({"replan_rrt_star"})
    ssot, esdf = shared_ssot_esdf
    sc_la = build_scenario(
        ssot,
        pattern="none",
        level=2,
        attitude_mode="look_at",
        look_at_target=[10.936, -8.330, 5.0],
        max_time_s=0.5,
    )

    # Compatible method passes validation and adapter creation
    validate_attitude_compatibility("replan_rrt_star", "look_at")
    adapter = create_adapter("replan_rrt_star", ssot, esdf, sc_la)
    assert "look_at" in adapter.supported_attitude_modes

    # All non-compatible methods are rejected at validation, create_adapter, and run_trial
    for method in list_methods():
        if method in LOOK_AT_COMPATIBLE_METHODS:
            continue
        with pytest.raises(ValueError, match="does not support attitude_mode='look_at'"):
            validate_attitude_compatibility(method, "look_at")
        with pytest.raises(ValueError, match="does not support attitude_mode='look_at'"):
            create_adapter(method, ssot, esdf, sc_la)
        with pytest.raises(ValueError, match="does not support attitude_mode='look_at'"):
            run_trial(method, sc_la, ssot, esdf, save_trajectory=False)

    # Unknown attitude mode is also rejected
    with pytest.raises(ValueError, match="Unknown attitude_mode"):
        validate_attitude_compatibility("replan_rrt_star", "invalid_mode")

    # Batch / CLI entry guard rejects unsupported method + look_at before spawning subprocesses
    from eval.headless.adapters.replan import ReplanGcopterAdapter, ReplanRrtStarAdapter
    from eval.headless.executors.common import TrialSpec, expand_trials
    from eval.headless.run_benchmark import main as run_benchmark_main

    assert ReplanRrtStarAdapter.__doc__ is not None and "RRT*" in ReplanRrtStarAdapter.__doc__
    with pytest.raises(ValueError, match="does not support attitude_mode='look_at'"):
        ReplanGcopterAdapter(ssot, esdf, sc_la)
    with pytest.raises(ValueError, match="does not support attitude_mode='look_at'"):
        TrialSpec(method="replan_gcopter", pattern="a", level=3, seed=0, attitude_mode="look_at")
    with pytest.raises(ValueError, match="does not support attitude_mode='look_at'"):
        expand_trials({"methods": ["replan_gcopter"], "attitude_mode": "look_at"})
    with pytest.raises(ValueError, match="does not support attitude_mode='look_at'"):
        run_benchmark_main(["--method", "replan_gcopter", "--attitude-mode", "look_at"])

    # Built-in multi-method configs default to face_travel
    configs_dir = Path(__file__).resolve().parents[1] / "configs"
    for cfg_name in ("smoke.yaml", "level3_holdout.yaml"):
        cfg = yaml.safe_load((configs_dir / cfg_name).read_text(encoding="utf-8"))
        assert cfg["attitude_mode"] == "face_travel"


def test_pillar4a_headless_init_unknown_and_backup_require_known_free(shared_ssot_esdf, monkeypatch):
    from eval.headless.core import runner as runner_mod
    from eval.headless.core.occupancy import MeshPerceptionState

    ssot, esdf = shared_ssot_esdf
    sc = build_scenario(ssot, pattern="none", level=3, max_time_s=0.5, seed=0)

    # MeshPerceptionState defaults to init_unknown=False for backward compatibility,
    # and enables UNKNOWN initialization when init_unknown=True.
    p_default = MeshPerceptionState(
        ssot=ssot,
        esdf=esdf,
        obstacles=sc.obstacles,
        perception_mode=sc.level_spec.perception_mode,
        depth_noise_std_m=0.0,
        seed=0,
    )
    assert p_default.init_unknown is False
    assert p_default.grid.depth_state(sc.start.tolist()) == 0

    p_unk = MeshPerceptionState(
        ssot=ssot,
        esdf=esdf,
        obstacles=sc.obstacles,
        perception_mode=sc.level_spec.perception_mode,
        depth_noise_std_m=0.0,
        seed=0,
        init_unknown=True,
    )
    assert p_unk.init_unknown is True
    assert p_unk.grid.depth_state(sc.start.tolist()) == 1

    snap0 = p_unk.update(0.0, sc.start, np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))

    # replan_space_gcopter & *_x_wls adapters default to depth_init_unknown=True and backup_require_known_free=False,
    # and both can be overridden via kwargs.
    for method in ("replan_space_gcopter", "replan_gusto_x_wls", "replan_scvx_x_wls"):
        adapter = create_adapter(method, ssot, esdf, sc)
        assert adapter.depth_init_unknown is True
        assert adapter.safety_backup_require_known_free is False
        adapter.initialize(snap0)
        assert adapter._gatekeeper is not None
        assert adapter._gatekeeper.config.backup_require_known_free is False

        adapter_override = create_adapter(
            method,
            ssot,
            esdf,
            sc,
            depth_init_unknown=False,
            safety_backup_require_known_free=True,
        )
        assert adapter_override.depth_init_unknown is False
        assert adapter_override.safety_backup_require_known_free is True
        adapter_override.initialize(snap0)
        assert adapter_override._gatekeeper is not None
        assert adapter_override._gatekeeper.config.backup_require_known_free is True

    for method in ("direct_dial_mpc_x_wls", "direct_ipc_x_wls"):
        adapter = create_adapter(method, ssot, esdf, sc)
        assert adapter.depth_init_unknown is True

    # Verify runner.run_trial wires init_unknown=True for replan_space_gcopter and False for v1 baseline.
    captured_init_unknown: list[bool] = []
    orig_mps = runner_mod.MeshPerceptionState

    class _SpyPerception(orig_mps):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured_init_unknown.append(self.init_unknown)

    monkeypatch.setattr(runner_mod, "MeshPerceptionState", _SpyPerception)
    sc_short = build_scenario(ssot, pattern="none", level=3, max_time_s=0.05, seed=0)
    runner_mod.run_trial("replan_space_gcopter", sc_short, ssot, esdf, save_trajectory=False)
    runner_mod.run_trial("replan_gcopter", sc_short, ssot, esdf, save_trajectory=False)
    assert captured_init_unknown == [True, False]

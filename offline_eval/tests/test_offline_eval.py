"""Unit tests for offline_eval: SSOT loading, human mesh discovery + fallback, look_at metrics, gen_table."""

from __future__ import annotations

import json
from pathlib import Path
import textwrap

import numpy as np
import pytest
import yaml

from offline_eval.adapters import create_adapter, list_methods
from offline_eval.core.esdf import JemEsdf
from offline_eval.core.human_mesh import (
    build_human_obstacle,
    discover_human_mesh_dir,
    load_dae_triangles,
    make_capsule_mesh,
)
from offline_eval.core.metrics import compute_look_at_metrics
from offline_eval.core.scenarios import JAXA_PAPER_GOAL, JAXA_PAPER_START, build_scenario
from offline_eval.core.ssot import load_ssot
from offline_eval.gen_table import format_markdown_table, load_trial_metrics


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


def test_ssot_loading_and_esdf():
    ssot = load_ssot()
    assert ssot.mass_kg == pytest.approx(3.216, rel=1e-4)
    assert ssot.n_fans == 8
    assert ssot.control_rate_hz == pytest.approx(50.0)
    assert ssot.main_camera.ds_width == 200
    assert ssot.main_camera.ds_height == 200
    assert ssot.wrench_H.shape[1] == 6
    assert ssot.wrench_g.shape[0] == ssot.wrench_H.shape[0]

    esdf = JemEsdf(ssot.maps_dir)
    assert esdf.grid.ndim == 3
    assert esdf.query(JAXA_PAPER_START) > 0.1
    assert esdf.query(JAXA_PAPER_GOAL) > 0.1


def test_registered_adapters_complete():
    methods = set(list_methods())
    expected = {
        "direct_dial_mpc",
        "direct_mppi",
        "direct_ipc",
        "replan_gcopter",
        "replan_gusto",
        "replan_ct_scvx",
        "replan_corridor_qp",
        "replan_astrobee_qp",
        "replan_dynus",
        "replan_rrt_star",
        "static_minco",
        "static_toppra",
        "static_min_snap",
    }
    assert expected.issubset(methods)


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
    ssot = load_ssot()
    sc = build_scenario(ssot, pattern="a", level=3, mesh_dir=mesh_dir)
    assert np.allclose(sc.start, [10.936, -3.030, 5.000])
    assert np.allclose(sc.goal, [10.936, -8.330, 5.000])
    assert len(sc.obstacles) == 1
    assert sc.obstacles[0].source_mode == "dae"


def test_look_at_metrics_computation():
    ssot = load_ssot()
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
    ssot = load_ssot()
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


def test_direct_force_adapters_envelope_scaling():
    import sobits_intball2_gnc_cpp as cpp

    ssot = load_ssot()
    esdf = JemEsdf(ssot.maps_dir)
    sc = build_scenario(ssot, pattern="none", level=1)
    for method in ("direct_dial_mpc", "direct_mppi", "direct_ipc"):
        if method == "direct_ipc" and not getattr(cpp, "HAS_IPC_MPC", False):
            continue
        adapter = create_adapter(method, ssot, esdf, sc)
        adapter.global_route = np.vstack([sc.start, sc.goal])
        planner = adapter._make_planner()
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


def test_tier2_replan_adapters_creation_and_wrench_parity():
    import sobits_intball2_gnc_cpp as cpp
    from offline_eval.core.occupancy import MeshPerceptionState

    if not getattr(cpp, "HAS_OSQP", False):
        pytest.skip("sobits_intball2_gnc_cpp built without OSQP (HAS_OSQP=False)")

    ssot = load_ssot()
    esdf = JemEsdf(ssot.maps_dir)
    sc = build_scenario(ssot, pattern="none", level=1, attitude_mode="face_travel")
    perception = MeshPerceptionState(
        ssot=ssot,
        esdf=esdf,
        obstacles=sc.obstacles,
        perception_mode=sc.level_spec.perception_mode,
        depth_noise_std_m=0.0,
        seed=sc.seed,
    )
    snap = perception.update(0.0, sc.start, np.array([0.0, 0.0, 0.0, 1.0]))

    for method in ("replan_corridor_qp", "replan_astrobee_qp", "replan_dynus"):
        adapter = create_adapter(method, ssot, esdf, sc)
        adapter.initialize(snap)
        planner = adapter._planner
        assert planner is not None
        assert np.allclose(planner._env_H_force, ssot.wrench_H_safe[:, :3], rtol=1e-6), (
            f"{method}: _env_H_force does not match ssot.wrench_H_safe[:, :3]"
        )
        assert np.allclose(planner._env_h, ssot.wrench_g_safe, rtol=1e-6), (
            f"{method}: _env_h does not match ssot.wrench_g_safe (possible double-scaling)"
        )
        assert np.allclose(
            planner._env_h,
            ssot.wrench_g * ssot.wrench_envelope_safety_margin,
            rtol=1e-6,
        ), f"{method}: _env_h != wrench_g * safety_margin"


@pytest.mark.parametrize("attitude_mode", ["face_travel", "look_at"])
def test_replan_dynus_adapter_attitude_modes_and_t_now(attitude_mode: str):
    import sobits_intball2_gnc_cpp as cpp
    from offline_eval.core.occupancy import MeshPerceptionState

    if not getattr(cpp, "HAS_OSQP", False):
        pytest.skip("sobits_intball2_gnc_cpp built without OSQP (HAS_OSQP=False)")

    ssot = load_ssot()
    esdf = JemEsdf(ssot.maps_dir)
    sc = build_scenario(
        ssot,
        pattern="none",
        level=1,
        attitude_mode=attitude_mode,
        look_at_target=JAXA_PAPER_GOAL if attitude_mode == "look_at" else None,
    )
    perception = MeshPerceptionState(
        ssot=ssot,
        esdf=esdf,
        obstacles=sc.obstacles,
        perception_mode=sc.level_spec.perception_mode,
        depth_noise_std_m=0.0,
        seed=sc.seed,
    )
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    snap = perception.update(0.0, sc.start, q0)

    adapter = create_adapter("replan_dynus", ssot, esdf, sc)
    adapter.initialize(snap)
    assert adapter._planner.attitude_mode == attitude_mode
    assert adapter._plan_kwargs(1.25) == {"t_now": 1.25}

    cmd = adapter.step(0.0, sc.start, np.zeros(3), q0, snap)
    assert not cmd.replan_failed
    assert cmd.replanned
    assert np.all(np.isfinite(cmd.pos_des))
    assert np.all(np.isfinite(cmd.vel_des))
    assert cmd.q_des_override is not None
    assert cmd.q_des_override.shape == (4,)
    assert np.linalg.norm(cmd.q_des_override) == pytest.approx(1.0, abs=1e-6)


def test_tier2_adapters_wiring_and_wrench_parity_mocked(monkeypatch):
    """Verify Tier-2 adapter kwargs, wrench scaling parity, and DYNUS t_now/sample_quat even without OSQP."""
    import offline_eval.adapters.replan as replan_mod
    from offline_eval.core.occupancy import MeshPerceptionState
    from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlan
    from sobits_intball2_gnc.guidance.planners.dynus.dynus_trajectory import DynusTrajectory

    ssot = load_ssot()
    esdf = JemEsdf(ssot.maps_dir)
    captured: dict[str, dict] = {}

    class _DummyPlanner:
        supported_attitude_modes = ("face_travel", "look_at")

        def __init__(self, key, **kwargs):
            captured[key] = kwargs
            self.plan_calls = []

        def plan(self, pos, vel, static_points, depth_points, *, active=None, t_active=0.0, **extra):
            self.plan_calls.append({"t_active": t_active, "extra": extra})
            q_des = np.array([0.0, 0.0, 0.70710678, 0.70710678], dtype=float)
            traj = DynusTrajectory.hold(pos, quat=q_des, dt=1.0)
            return LocalPlan(
                trajectory=traj,
                waypoints=np.vstack([pos, pos + np.array([0.1, 0.0, 0.0])]),
                v_tail=np.zeros(3),
                reaches_goal=False,
                reused=False,
                replan_failure=False,
                info={},
                sample_quat=traj.sample_quat,
            )

    monkeypatch.setattr(
        replan_mod,
        "CorridorQpLocalPlanner",
        lambda **kw: _DummyPlanner("replan_corridor_qp", **kw),
    )
    monkeypatch.setattr(
        replan_mod,
        "AstrobeeQpLocalPlanner",
        lambda **kw: _DummyPlanner("replan_astrobee_qp", **kw),
    )
    class _DynusFactory:
        supported_attitude_modes = ("face_travel", "look_at")

        def __new__(cls, **kw):
            return _DummyPlanner("replan_dynus", **kw)

    monkeypatch.setattr(replan_mod, "DynusLocalPlanner", _DynusFactory)

    sc_ft = build_scenario(ssot, pattern="none", level=1, attitude_mode="face_travel")
    perception = MeshPerceptionState(
        ssot=ssot,
        esdf=esdf,
        obstacles=sc_ft.obstacles,
        perception_mode=sc_ft.level_spec.perception_mode,
        depth_noise_std_m=0.0,
        seed=sc_ft.seed,
    )
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    snap = perception.update(0.0, sc_ft.start, q0)

    for method in ("replan_corridor_qp", "replan_astrobee_qp", "replan_dynus"):
        adapter = create_adapter(method, ssot, esdf, sc_ft)
        adapter.initialize(snap)
        kw = captured[method]
        env_H, env_g = kw["wrench_envelope"]
        assert np.allclose(env_H, ssot.wrench_H_safe)
        assert np.allclose(env_g, ssot.wrench_g_safe)
        cfg = kw["config"]
        assert cfg.envelope_safety == pytest.approx(ssot.wrench_envelope_safety_margin)
        assert cfg.input_envelope_safety == pytest.approx(ssot.wrench_envelope_safety_margin)
        assert (cfg.envelope_safety / cfg.input_envelope_safety) == pytest.approx(1.0)

    # Verify DYNUS look_at wiring, t_now forwarding, and sample_quat -> q_des_override
    sc_la = build_scenario(
        ssot,
        pattern="none",
        level=1,
        attitude_mode="look_at",
        look_at_target=JAXA_PAPER_GOAL,
    )
    dynus_adapter = create_adapter("replan_dynus", ssot, esdf, sc_la)
    dynus_adapter.initialize(snap)
    assert captured["replan_dynus"]["attitude_mode"] == "look_at"
    assert np.allclose(captured["replan_dynus"]["look_at_target_fn"](), JAXA_PAPER_GOAL)
    cmd = dynus_adapter.step(2.5, sc_la.start, np.zeros(3), q0, snap)
    assert dynus_adapter._planner.plan_calls[-1]["extra"] == {"t_now": 2.5}
    assert cmd.q_des_override is not None
    assert np.allclose(cmd.q_des_override, [0.0, 0.0, 0.70710678, 0.70710678], atol=1e-6)


def test_patterns_yaml_ssot_and_case_insensitive_lookup():
    from offline_eval.core.scenarios import load_patterns, resolve_pattern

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
    assert patterns["slalom_1"][0].position == pytest.approx((10.95, -5.65, 5.00))
    assert len(patterns["slalom_2"]) == 2
    assert len(patterns["slalom_3"]) == 3

    # Case-insensitive lookup: A == a
    name_upper, specs_upper = resolve_pattern("A")
    name_lower, specs_lower = resolve_pattern("a")
    assert name_upper == name_lower == "a"
    assert specs_upper == specs_lower


def test_custom_pattern_file_with_mesh_and_box_obstacles(tmp_path: Path):
    from offline_eval.core.occupancy import MeshPerceptionState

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

    ssot = load_ssot()
    esdf = JemEsdf(ssot.maps_dir)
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


def test_distance_trigger_fires_in_perception_and_resets_across_trials(tmp_path: Path):
    from offline_eval.core.occupancy import MeshPerceptionState
    from offline_eval.core.runner import run_trial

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

    ssot = load_ssot()
    esdf = JemEsdf(ssot.maps_dir)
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
    m = run_trial("static_toppra", sc_near, ssot, esdf, save_trajectory=False)
    assert "min_human_clearance_m" in m and m["min_human_clearance_m"] is not None
    # Obstacle moved during trial
    assert sc_near.obstacles[0].center_at(1.0)[0] > 10.936 + 0.1


def test_dynamic_linear_sine_waypoints_obstacles_in_offline_eval(tmp_path: Path):
    from offline_eval.core.runner import run_trial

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

    ssot = load_ssot()
    esdf = JemEsdf(ssot.maps_dir)
    sc = build_scenario(
        ssot,
        pattern="multi_dyn",
        level=3,
        start=[10.936, -3.5, 5.0],
        goal=[10.936, -4.5, 5.0],
        max_time_s=1.0,
        pattern_file=dyn_yaml,
    )
    m = run_trial("static_toppra", sc, ssot, esdf, save_trajectory=False)
    assert np.isfinite(m["min_wall_clearance_m"])
    assert m["min_human_clearance_m"] is not None and np.isfinite(m["min_human_clearance_m"])
    # Verify all three obstacles moved from their initial positions by t=1.0
    assert sc.obstacles[0].center_at(1.0)[0] == pytest.approx(10.75, abs=1e-4)
    assert abs(sc.obstacles[1].center_at(1.0)[1] - (-6.2)) > 1e-3
    assert sc.obstacles[2].center_at(1.0)[0] > 10.75


def test_moving_look_at_frame_tracks_dynamic_obstacle_in_runner(tmp_path: Path):
    from offline_eval.core.runner import run_trial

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

    ssot = load_ssot()
    esdf = JemEsdf(ssot.maps_dir)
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
    m = run_trial("static_toppra", sc, ssot, esdf, out_dir=out_dir, save_trajectory=True)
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

"""Integration tests for OfficialPlantModel in InMemoryGncHarness (realistic)."""

from __future__ import annotations

import numpy as np
import pytest

from sobits_intball2_gnc.guidance.executor.guidance_executor import STATUS_SUCCESS

from eval.headless.core.defaults import load_defaults
from eval.headless.core.esdf import JemEsdf
from eval.headless.core.executor_harness import InMemoryGncHarness
from eval.headless.core.plant import (
    DEFAULT_K_PROP,
    NUM_FANS,
    OfficialPlantConfig,
    OfficialPlantModel,
)
from eval.headless.core.scenarios import build_scenario


def _load_env():
    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)
    return ssot, esdf


def test_thruster_biquad_tau_matches_1000hz_substepping() -> None:
    """Verify tau = 0.01 s using OfficialPlantModel's 1000 Hz thruster substeps."""
    plant = OfficialPlantModel(
        OfficialPlantConfig(
            seed=0,
            thruster_dt_s=0.001,
            thruster_quantize_pca9685=False,
            thruster_noise_enabled=False,
            airflow_enabled=False,
            hill_enabled=False,
            nav_noise_enabled=False,
            imu_noise_enabled=False,
        )
    )
    plant.reset(np.zeros(3), np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3))
    duty = np.full(NUM_FANS, 1.0, dtype=np.float64)
    f_ss = (1.0 / DEFAULT_K_PROP) ** 2

    # 1 control tick of 0.005 s (200 Hz) = 5 substeps at 1000 Hz -> still below 1 - 1/e
    # 2 control ticks of 0.005 s (0.010 s = 1*tau) -> 10 substeps (~61.3% of f_ss)
    # 1 more 1000 Hz tick (0.011 s) -> crosses 1 - 1/e = 0.6321
    for _ in range(10):
        step = plant.step(duty, sim_t=0.0, dt=0.001)
    assert step.fan_forces[0] / f_ss == pytest.approx(0.613082, abs=1.0e-4)
    assert step.fan_forces[0] / f_ss < (1.0 - np.exp(-1.0))

    step_11 = plant.step(duty, sim_t=0.011, dt=0.001)
    assert step_11.fan_forces[0] / f_ss == pytest.approx(0.649931, abs=1.0e-4)
    assert step_11.fan_forces[0] / f_ss > (1.0 - np.exp(-1.0))

    # Steady state after 0.15 s at 200 Hz (30 ticks x 5 substeps = 150 substeps)
    plant.reset(np.zeros(3), np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3))
    for i in range(30):
        step_end = plant.step(duty, sim_t=i * 0.005, dt=0.005)
    assert step_end.fan_forces[0] == pytest.approx(f_ss, rel=1.0e-3)


def test_esdf_collision_hook_stops_velocity() -> None:
    """Verify push-out, inelastic slide (normal velocity removed), and rising-edge count."""
    plant = OfficialPlantModel(
        OfficialPlantConfig(
            seed=1,
            airflow_enabled=False,
            hill_enabled=False,
            thruster_noise_enabled=False,
            nav_noise_enabled=False,
            imu_noise_enabled=False,
        )
    )
    plant.reset(
        np.array([10.936, -3.5, 5.0]),
        np.array([0.1, -0.2, 0.0]),  # tangential X=0.1, approaching Y=-0.2
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.zeros(3),
    )
    s_free = plant.step(
        np.zeros(NUM_FANS),
        sim_t=0.01,
        dt=0.01,
        collision_query_fn=lambda _p: (0.15, np.array([0.0, 1.0, 0.0])),
    )
    assert not s_free.collision
    assert not s_free.collision_rising_edge
    assert plant.collision_count == 0

    # First contact: dist=0.095 < 0.10, outward normal +Y
    pos_before = plant.pos.copy()
    s_hit = plant.step(
        np.zeros(NUM_FANS),
        sim_t=0.02,
        dt=0.01,
        collision_query_fn=lambda _p: (0.095, np.array([0.0, 1.0, 0.0])),
    )
    assert s_hit.collision
    assert s_hit.collision_rising_edge
    assert s_hit.esdf_dist_m == pytest.approx(0.095)
    # Approaching Y velocity is zeroed; tangential X velocity is preserved
    assert s_hit.vel[0] == pytest.approx(0.1, abs=1e-12)
    assert s_hit.vel[1] == pytest.approx(0.0, abs=1e-12)
    # Pushed out along +Y by (0.10 - 0.095) = 0.005 m (on top of 0.01 s drift)
    assert s_hit.pos[1] > pos_before[1]
    assert plant.collision_count == 1

    # Staying in contact does NOT increment rising-edge collision_count
    s_stay = plant.step(
        np.zeros(NUM_FANS),
        sim_t=0.03,
        dt=0.01,
        collision_query_fn=lambda _p: (0.098, np.array([0.0, 1.0, 0.0])),
    )
    assert s_stay.collision
    assert not s_stay.collision_rising_edge
    assert plant.collision_count == 1

    # Leaving contact then re-entering triggers a second rising edge
    s_clear = plant.step(
        np.zeros(NUM_FANS),
        sim_t=0.04,
        dt=0.01,
        collision_query_fn=lambda _p: (0.15, np.array([0.0, 1.0, 0.0])),
    )
    assert not s_clear.collision
    assert plant.collision_count == 1

    s_rehit = plant.step(
        np.zeros(NUM_FANS),
        sim_t=0.05,
        dt=0.01,
        collision_query_fn=lambda _p: (0.095, np.array([0.0, 1.0, 0.0])),
    )
    assert s_rehit.collision
    assert s_rehit.collision_rising_edge
    assert plant.collision_count == 2


def test_level3_keeps_legacy_plant_disabled() -> None:
    ssot, esdf = _load_env()
    scenario = build_scenario(ssot, pattern="none", level="nominal", seed=0)
    harness = InMemoryGncHarness(scenario, ssot, esdf, method="replan_space_gcopter_wls")
    assert not harness.use_official_plant
    assert harness.official_plant is None


@pytest.mark.slow
def test_level3_harness_run_non_regression() -> None:
    ssot, esdf = _load_env()
    scenario = build_scenario(
        ssot,
        pattern="none",
        level="nominal",
        start=[10.936, -3.030, 5.000],
        goal=[10.936, -4.030, 5.000],
        max_time_s=60.0,
        seed=0,
    )
    harness = InMemoryGncHarness(scenario, ssot, esdf, method="replan_space_gcopter_wls")
    assert not harness.use_official_plant
    res = harness.run()
    assert res.executor_status == STATUS_SUCCESS
    assert res.metrics["official_plant"] is False


@pytest.mark.slow
def test_level4_harness_runs_official_plant_with_delay_and_forces() -> None:
    ssot, esdf = _load_env()
    scenario = build_scenario(
        ssot,
        pattern="none",
        level="realistic",
        start=[10.936, -3.030, 5.000],
        goal=[10.936, -4.030, 5.000],
        max_time_s=60.0,
        seed=42,
    )
    harness = InMemoryGncHarness(scenario, ssot, esdf, method="replan_space_gcopter_wls")
    assert harness.use_official_plant
    assert harness.official_plant is not None
    assert harness.official_plant.nav_bus.delay_ticks == 10  # 0.1 s at 100 Hz

    res = harness.run()
    assert res.executor_status == STATUS_SUCCESS
    assert res.metrics["official_plant"] is True
    assert res.metrics["nav_delay_s"] == pytest.approx(0.1)
    assert res.metrics["airflow_force_norm_mean"] > 0.0
    assert res.metrics["hill_force_norm_mean"] > 0.0
    assert res.trajectory["duties"].shape[1] == NUM_FANS
    assert float(np.max(res.trajectory["duties"])) > 0.0


@pytest.mark.slow
def test_level4_pre_align_hold_drift_non_aligned_yaw() -> None:
    """Verify realistic position hold drift under steady airflow from 90 deg yaw error."""
    from dataclasses import replace

    ssot, esdf = _load_env()
    # 90 deg yaw error relative to identity/face_travel heading
    q_yaw90 = np.array([0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)], dtype=np.float64)
    scenario = replace(
        build_scenario(
            ssot,
            pattern="none",
            level="realistic",
            start=[10.936, -3.030, 5.000],
            goal=[10.936, -4.030, 5.000],
            max_time_s=60.0,
            seed=11,
        ),
        initial_quat=q_yaw90,
    )
    harness = InMemoryGncHarness(scenario, ssot, esdf, method="replan_space_gcopter_wls")
    res = harness.run()
    assert res.executor_status == STATUS_SUCCESS
    # Check max drift from start during pre_align phase
    t_arr = res.trajectory["t"]
    p_arr = res.trajectory["pos"]
    pre_mask = t_arr <= max(0.0, res.pre_align_s)
    assert np.any(pre_mask)
    drifts = np.linalg.norm(p_arr[pre_mask] - scenario.start[None, :], axis=1)
    assert float(np.max(drifts)) < 0.35


@pytest.mark.slow
def test_level4_determinism_same_seed_vs_different_seed() -> None:
    ssot, esdf = _load_env()

    def _run_short(seed: int):
        scenario = build_scenario(
            ssot,
            pattern="none",
            level="realistic",
            start=[10.936, -3.030, 5.000],
            goal=[10.936, -3.530, 5.000],
            max_time_s=30.0,
            seed=seed,
        )
        harness = InMemoryGncHarness(scenario, ssot, esdf, method="replan_space_gcopter_wls")
        harness.spin(1.0)
        return (
            harness.pos.copy(),
            harness.vel.copy(),
            harness.quat.copy(),
            harness.airflow_force_norms,
        )

    p1, v1, q1, af1 = _run_short(7)
    p2, v2, q2, af2 = _run_short(7)
    p3, v3, q3, af3 = _run_short(99)

    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_array_equal(v1, v2)
    np.testing.assert_array_equal(q1, q2)
    assert af1 == af2

    # Different seeds must differ in BOTH airflow noise sequence AND state trajectory
    assert not np.array_equal(af1, af3) and not np.allclose(p1, p3, atol=0.0, rtol=0.0)


def test_official_plant_reset_rng_replay_determinism() -> None:
    plant = OfficialPlantModel(OfficialPlantConfig(seed=123))
    p0 = np.array([10.936, -3.5, 5.0])
    v0 = np.zeros(3)
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    w0 = np.zeros(3)
    duty = np.full(NUM_FANS, 0.5, dtype=np.float64)

    plant.reset(p0, v0, q0, w0, sim_t=1.0)
    steps_a = [plant.step(duty, sim_t=1.0 + (i + 1) * 0.01, dt=0.01) for i in range(10)]

    plant.reset(p0, v0, q0, w0, sim_t=1.0)
    steps_b = [plant.step(duty, sim_t=1.0 + (i + 1) * 0.01, dt=0.01) for i in range(10)]

    for sa, sb in zip(steps_a, steps_b):
        np.testing.assert_array_equal(sa.pos, sb.pos)
        np.testing.assert_array_equal(sa.vel, sb.vel)
        np.testing.assert_array_equal(sa.quat, sb.quat)
        np.testing.assert_array_equal(sa.force_world_airflow, sb.force_world_airflow)
        np.testing.assert_array_equal(sa.nav_state.pos, sb.nav_state.pos)
        np.testing.assert_array_equal(sa.imu_sample.gyro, sb.imu_sample.gyro)


def test_require_dae_obstacle_scenario() -> None:
    ssot, _ = _load_env()
    scenario = build_scenario(ssot, pattern="a", level="realistic", seed=0, require_dae=True)
    assert len(scenario.obstacles) > 0
    for obs in scenario.obstacles:
        assert getattr(obs, "source_mode", "dae") == "dae"

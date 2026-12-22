"""Unit tests for eval.headless.core.plant.airflow."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from eval.headless.core.plant.airflow import AirflowConfig, OfficialAirflowModel

GOLDEN_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "golden_airflow_tests.json"
)


def _load_golden() -> dict:
    with GOLDEN_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def test_golden_vectors_match_raw_and_f16() -> None:
    golden = _load_golden()
    assert len(golden["tests"]) == 6

    model = OfficialAirflowModel(
        AirflowConfig(mode="knn", loop_mode="clamp", noise_enabled=False)
    )

    max_wind_diff_raw = 0.0
    max_drag_diff_raw = 0.0
    max_wind_diff_f16 = 0.0
    max_drag_diff_f16 = 0.0

    for case in golden["tests"]:
        pos = np.asarray(case["point_m"], dtype=np.float64)
        vel = np.asarray(case["robot_vel_mps"], dtype=np.float64)
        t_s = float(case["t_s"])

        wind = model.sample_wind(pos, t_s)
        force, torque = model.compute_wrench(pos, vel, t_s)

        assert wind.shape == (3,)
        assert force.shape == (3,)
        assert torque.shape == (3,)
        assert np.all(np.isfinite(wind))
        assert np.all(np.isfinite(force))
        assert np.all(np.isfinite(torque))

        # Check against float64 raw PCD reference
        ref_raw = case["float64_raw_pcd"]
        wind_raw = np.asarray(ref_raw["wind_v_mps"], dtype=np.float64)
        drag_raw = np.asarray(ref_raw["drag_force_N"], dtype=np.float64)
        w_err_raw = float(np.max(np.abs(wind - wind_raw)))
        f_err_raw = float(np.max(np.abs(force - drag_raw)))
        max_wind_diff_raw = max(max_wind_diff_raw, w_err_raw)
        max_drag_diff_raw = max(max_drag_diff_raw, f_err_raw)
        assert w_err_raw < 2e-4, f"{case['id']}: wind diff vs raw = {w_err_raw}"
        assert f_err_raw < 5e-6, f"{case['id']}: drag diff vs raw = {f_err_raw}"

        # Check against float16 NPZ reference
        ref_f16 = case["float16_npz"]
        wind_f16 = np.asarray(ref_f16["wind_v_mps"], dtype=np.float64)
        drag_f16 = np.asarray(ref_f16["drag_force_N"], dtype=np.float64)
        w_err_f16 = float(np.max(np.abs(wind - wind_f16)))
        f_err_f16 = float(np.max(np.abs(force - drag_f16)))
        max_wind_diff_f16 = max(max_wind_diff_f16, w_err_f16)
        max_drag_diff_f16 = max(max_drag_diff_f16, f_err_f16)
        assert w_err_f16 < 1e-6, f"{case['id']}: wind diff vs f16 = {w_err_f16}"
        assert f_err_f16 < 1e-7, f"{case['id']}: drag diff vs f16 = {f_err_f16}"

        if not ref_raw["in_bounds"]:
            assert np.all(wind == 0.0)
            assert np.all(force == 0.0)

    assert max_wind_diff_raw < 2e-4
    assert max_drag_diff_raw < 5e-6
    assert max_wind_diff_f16 < 1e-6
    assert max_drag_diff_f16 < 1e-7


def test_knn_and_trilinear_modes_interior_and_oob() -> None:
    knn_model = OfficialAirflowModel(
        AirflowConfig(mode="knn", loop_mode="clamp", noise_enabled=False)
    )
    tri_model = OfficialAirflowModel(
        AirflowConfig(mode="trilinear", loop_mode="clamp", noise_enabled=False)
    )

    golden = _load_golden()
    for case in golden["tests"]:
        pos = np.asarray(case["point_m"], dtype=np.float64)
        t_s = float(case["t_s"])
        w_knn = knn_model.sample_wind(pos, t_s)
        w_tri = tri_model.sample_wind(pos, t_s)

        if not case["float64_raw_pcd"]["in_bounds"]:
            assert np.array_equal(w_knn, np.zeros(3))
            assert np.array_equal(w_tri, np.zeros(3))
        else:
            # Both interpolation schemes agree closely on the nearly-regular JPM grid
            assert np.all(np.isfinite(w_tri))
            assert float(np.max(np.abs(w_knn - w_tri))) < 0.05


def test_time_boundary_clamp_and_wrap() -> None:
    clamp_model = OfficialAirflowModel(
        AirflowConfig(mode="knn", loop_mode="clamp", noise_enabled=False)
    )
    wrap_model = OfficialAirflowModel(
        AirflowConfig(mode="knn", loop_mode="wrap", noise_enabled=False)
    )
    pos = np.array([0.0, 0.0, 0.0], dtype=np.float64)

    # Clamp: t < 0 -> 0, t > 600 -> 600
    assert np.array_equal(clamp_model.sample_wind(pos, -10.0), clamp_model.sample_wind(pos, 0.0))
    assert np.array_equal(clamp_model.sample_wind(pos, 605.0), clamp_model.sample_wind(pos, 600.0))

    # Wrap period is num_frames * time_step_s = 601.0 s (smooth wrap from frame 600 -> frame 0).
    np.testing.assert_allclose(
        wrap_model.sample_wind(pos, 606.0),
        wrap_model.sample_wind(pos, 5.0),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        wrap_model.sample_wind(pos, 601.0),
        wrap_model.sample_wind(pos, 0.0),
        atol=1e-12,
    )
    # Continuity across t = 600.0 s (no discontinuous jump from frame 600 straight to 0)
    w_5995 = wrap_model.sample_wind(pos, 599.5)
    w_59999 = wrap_model.sample_wind(pos, 599.99)
    w_6000 = wrap_model.sample_wind(pos, 600.0)
    w_6005 = wrap_model.sample_wind(pos, 600.5)
    assert float(np.linalg.norm(w_6000 - w_59999)) < 1e-2
    assert float(np.linalg.norm(w_6005 - w_6000)) < 0.25 * (
        float(np.linalg.norm(wrap_model.sample_wind(pos, 0.0) - w_6000)) + 1e-2
    ) + 0.05
    assert np.all(np.isfinite(w_5995)) and np.all(np.isfinite(w_6005))


def test_force_table_clamp_and_zero_rel_vel() -> None:
    model = OfficialAirflowModel(
        AirflowConfig(mode="knn", loop_mode="clamp", noise_enabled=False)
    )
    assert model.lookup_drag_magnitude(0.0) == 0.0
    assert model.lookup_drag_magnitude(1.10) == pytest.approx(0.02727, abs=1e-6)
    # Must clamp (no extrapolation) above 1.10 m/s
    assert model.lookup_drag_magnitude(5.0) == pytest.approx(0.02727, abs=1e-6)
    assert model.lookup_drag_magnitude(100.0) == pytest.approx(0.02727, abs=1e-6)

    # Robot moving at high speed in OOB region (wind = 0) gets clamped drag opposing vel
    oob_pos = np.array([50.0, 50.0, 50.0], dtype=np.float64)
    high_vel = np.array([3.0, 0.0, 0.0], dtype=np.float64)
    force, torque = model.compute_wrench(oob_pos, high_vel, 0.0)
    np.testing.assert_allclose(force, np.array([-0.02727, 0.0, 0.0]), atol=1e-6)
    # Uniform zero wind across symmetric load points cancels torque
    np.testing.assert_allclose(torque, np.zeros(3), atol=1e-12)

    # Zero relative velocity yields zero drag force
    pos = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    wind = model.sample_wind(pos, 0.0)
    f_zero, _ = model.compute_wrench(pos, wind, 0.0)
    np.testing.assert_allclose(f_zero, np.zeros(3), atol=1e-12)


def test_aerodynamic_torque_matches_formula() -> None:
    model = OfficialAirflowModel(
        AirflowConfig(mode="knn", loop_mode="clamp", noise_enabled=False)
    )
    pos = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    vel = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    _, torque = model.compute_wrench(pos, vel, 12.5)

    radius = 0.1
    kappa = 0.06
    area = 4.0 * np.pi * (radius ** 2)
    pts = [
        (0.1, 0.0, 0.0),
        (-0.1, 0.0, 0.0),
        (0.0, 0.1, 0.0),
        (0.0, -0.1, 0.0),
        (0.0, 0.0, 0.1),
        (0.0, 0.0, -0.1),
    ]
    t_acc = np.zeros(3, dtype=np.float64)
    for p in pts:
        arm = np.asarray(p, dtype=np.float64)
        w = model.sample_wind(pos + arm, 12.5)
        t_acc += np.cross(arm, w - vel) / np.linalg.norm(arm)
    expected = 0.125 * radius * kappa * area * t_acc
    np.testing.assert_allclose(torque, expected, atol=1e-15)


def test_multiplicative_noise_determinism() -> None:
    clean_model = OfficialAirflowModel(
        AirflowConfig(mode="knn", loop_mode="clamp", noise_enabled=False)
    )
    noisy_model = OfficialAirflowModel(
        AirflowConfig(
            mode="knn",
            loop_mode="clamp",
            noise_enabled=True,
            force_stddev=0.005,
            torque_stddev=0.005,
        )
    )
    pos = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    vel = np.array([0.0, 0.0, 0.0], dtype=np.float64)

    f_clean, t_clean = clean_model.compute_wrench(pos, vel, 12.5)
    f1, t1 = noisy_model.compute_wrench(pos, vel, 12.5, rng=np.random.default_rng(123))
    f2, t2 = noisy_model.compute_wrench(pos, vel, 12.5, rng=np.random.default_rng(123))
    f3, t3 = noisy_model.compute_wrench(pos, vel, 12.5, rng=np.random.default_rng(456))

    np.testing.assert_array_equal(f1, f2)
    np.testing.assert_array_equal(t1, t2)
    assert not np.array_equal(f1, f3)
    assert not np.array_equal(f1, f_clean)
    assert not np.array_equal(t1, t_clean)

    # Verify exact multiplicative formula
    ref_rng = np.random.default_rng(123)
    expected_f = f_clean * (1.0 + 0.005 * ref_rng.standard_normal(3))
    expected_t = t_clean * (1.0 + 0.005 * ref_rng.standard_normal(3))
    np.testing.assert_allclose(f1, expected_f, rtol=1e-15, atol=1e-15)
    np.testing.assert_allclose(t1, expected_t, rtol=1e-15, atol=1e-15)


def test_invalid_config_raises() -> None:
    with pytest.raises(ValueError, match="mode"):
        OfficialAirflowModel(AirflowConfig(mode="invalid"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="loop_mode"):
        OfficialAirflowModel(AirflowConfig(loop_mode="bounce"))  # type: ignore[arg-type]


def test_jem_world_to_jpm_transform_nonzero_wind_and_torque() -> None:
    """Verify World->JPM(DS) transform yields nonzero wind and torque at JEM coordinates."""
    model = OfficialAirflowModel(
        AirflowConfig(mode="knn", loop_mode="clamp", noise_enabled=False, use_jpm_transform=True)
    )
    for y_jem in (-3.03, -4.3364698, -6.0, -8.33):
        pos = np.array([10.936, y_jem, 5.0], dtype=np.float64)
        wind = model.sample_wind(pos, 10.0)
        force, torque = model.compute_wrench(pos, np.zeros(3, dtype=np.float64), 10.0)
        assert float(np.linalg.norm(wind)) > 0.0, f"zero wind at JEM y={y_jem}"
        assert float(np.linalg.norm(force)) > 0.0, f"zero drag force at JEM y={y_jem}"
        assert float(np.linalg.norm(torque)) > 0.0, f"zero torque at JEM y={y_jem}"


def test_airflow_nan_inf_guards() -> None:
    model = OfficialAirflowModel(
        AirflowConfig(mode="knn", loop_mode="clamp", noise_enabled=False)
    )
    with pytest.raises(ValueError):
        model.sample_wind(np.array([np.nan, 0.0, 0.0]), 0.0)
    with pytest.raises(ValueError):
        model.sample_wind(np.zeros(3), float("inf"))
    with pytest.raises(ValueError):
        model.compute_wrench(np.zeros(3), np.array([0.0, np.nan, 0.0]), 0.0)
    with pytest.raises(ValueError):
        model.lookup_drag_magnitude(float("nan"))

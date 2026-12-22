"""Unit tests for the official JAXA int-ball2_simulator thruster plant (PR-H3b)."""

from __future__ import annotations

import numpy as np
import pytest

from eval.headless.core.plant.thruster import (
    DEFAULT_CG_M,
    DEFAULT_COEFF_A,
    DEFAULT_COEFF_B,
    DEFAULT_FAN_FORCE_MAX,
    DEFAULT_FAN_POS,
    DEFAULT_FAN_VEC,
    DEFAULT_K_PROP,
    DEFAULT_NOISE_RATIO,
    NUM_FANS,
    PCA9685_MAX_COUNT,
    OfficialThrusterPlant,
    ThrusterConfig,
    duty_to_commanded_force,
    quantize_pca9685_duty,
)


def test_default_constants_match_sim_yaml() -> None:
    cfg = ThrusterConfig()
    assert len(cfg.fan_pos) == NUM_FANS
    assert len(cfg.fan_vec) == NUM_FANS
    assert cfg.cg == pytest.approx(DEFAULT_CG_M)
    assert cfg.fan_force_max == pytest.approx(0.06)
    assert cfg.fan_k == pytest.approx(0.0)
    assert cfg.k_prop == pytest.approx(4.082482905)
    assert cfg.noise_ratio == pytest.approx(0.20)
    assert cfg.coeff_a == pytest.approx((1.0, -0.904761904761905, 0.0))
    assert cfg.coeff_b == pytest.approx((0.0476190476190476, 0.0476190476190476, 0.0))

    norms = np.linalg.norm(np.asarray(DEFAULT_FAN_VEC), axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1.0e-8)


def test_thrust_curve_and_clamp() -> None:
    duties = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.2], dtype=np.float64)
    forces = duty_to_commanded_force(duties)
    expected = np.array(
        [
            0.0,
            (0.25 / DEFAULT_K_PROP) ** 2,
            (0.5 / DEFAULT_K_PROP) ** 2,
            (0.75 / DEFAULT_K_PROP) ** 2,
            (1.0 / DEFAULT_K_PROP) ** 2,
            DEFAULT_FAN_FORCE_MAX,
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(forces, expected, rtol=0.0, atol=1.0e-12)
    assert forces[4] == pytest.approx(0.06, abs=1.0e-10)
    assert forces[5] == DEFAULT_FAN_FORCE_MAX

    scaled = duty_to_commanded_force(duties, force_scale=0.90)
    np.testing.assert_allclose(scaled, expected * 0.90, rtol=0.0, atol=1.0e-12)


def test_pca9685_quantization_round_half_up_and_max_error() -> None:
    # Exact half-LSB boundary: (k + 0.5) / 4095 must round up to (k + 1) / 4095
    half_indices = np.array([0, 1, 100, 2047, 4094], dtype=np.float64)
    duties_half = (half_indices + 0.5) / PCA9685_MAX_COUNT
    q_half = quantize_pca9685_duty(duties_half)
    np.testing.assert_allclose(
        q_half * PCA9685_MAX_COUNT, half_indices + 1.0, rtol=0.0, atol=1.0e-12
    )

    # Clamping outside [0, 1]
    q_clamp = quantize_pca9685_duty(np.array([-0.5, 0.0, 1.0, 1.5]))
    np.testing.assert_allclose(q_clamp, [0.0, 0.0, 1.0, 1.0], rtol=0.0, atol=1.0e-12)

    # Dense grid check: worst-case thrust error from 12-bit quantization <= 1.5e-5 N
    grid = np.linspace(0.0, 1.0, 20001)
    f_exact = duty_to_commanded_force(grid)
    f_quant = duty_to_commanded_force(quantize_pca9685_duty(grid))
    max_err = float(np.max(np.abs(f_quant - f_exact)))
    assert max_err <= 1.5e-5
    assert max_err > 1.0e-5  # sanity: non-trivial near full scale (~1.465e-5 N)


def test_biquad_step_response_and_reset() -> None:
    plant = OfficialThrusterPlant(
        ThrusterConfig(quantize_pca9685=False, noise_enabled=False)
    )
    duty = np.full(NUM_FANS, 1.0, dtype=np.float64)
    f_step = (1.0 / DEFAULT_K_PROP) ** 2

    # Exact recursive check against sim.yaml:168-169 coefficients
    # Note: sim.yaml coefficients are Tustin-discretized at T=0.001 s for tau=0.01 s,
    # so 63.2% (1 - 1/e) is crossed between filter ticks 10 and 11 (0.6131 -> 0.6499).
    a0, a1, a2 = DEFAULT_COEFF_A
    b0, b1, b2 = DEFAULT_COEFF_B
    ibuf = [0.0, 0.0]
    obuf = [0.0, 0.0]
    history = []
    for _ in range(150):
        _, _, fan_f = plant.step(duty)
        exp_out = (b0 * f_step + b1 * ibuf[0] + b2 * ibuf[1] - a1 * obuf[0] - a2 * obuf[1]) / a0
        ibuf = [f_step, ibuf[0]]
        obuf = [exp_out, obuf[0]]
        np.testing.assert_allclose(fan_f, exp_out, rtol=0.0, atol=1.0e-15)
        history.append(float(fan_f[0]))

    assert history[0] == pytest.approx(f_step * 0.0476190476190476, rel=1.0e-12)
    assert history[9] / f_step == pytest.approx(0.613082, abs=1.0e-5)
    assert history[10] / f_step == pytest.approx(0.649931, abs=1.0e-5)
    assert history[9] / f_step < (1.0 - np.exp(-1.0)) < history[10] / f_step
    assert history[-1] == pytest.approx(f_step, rel=1.0e-3)

    # reset() must clear filter buffers identically
    plant.reset()
    _, _, fan_after_reset = plant.step(duty)
    np.testing.assert_allclose(fan_after_reset, history[0], rtol=0.0, atol=1.0e-15)


def test_proportional_noise_statistics_and_determinism() -> None:
    cfg = ThrusterConfig(quantize_pca9685=False, noise_enabled=True, noise_ratio=DEFAULT_NOISE_RATIO)
    duty_full = np.full(NUM_FANS, 1.0, dtype=np.float64)

    # Exact determinism with fixed seed
    p1 = OfficialThrusterPlant(cfg)
    p2 = OfficialThrusterPlant(cfg)
    r1 = np.random.default_rng(12345)
    r2 = np.random.default_rng(12345)
    for _ in range(10):
        f1, t1, ff1 = p1.step(duty_full, rng=r1)
        f2, t2, ff2 = p2.step(duty_full, rng=r2)
        np.testing.assert_array_equal(f1, f2)
        np.testing.assert_array_equal(t1, t2)
        np.testing.assert_array_equal(ff1, ff2)

    # Statistical check: settle noiseless reference at 0.06 N, then sample 2000 ticks
    plant_ref = OfficialThrusterPlant(ThrusterConfig(quantize_pca9685=False, noise_enabled=False))
    plant_noisy = OfficialThrusterPlant(cfg)
    for _ in range(250):
        _, _, f_ref = plant_ref.step(duty_full)
        plant_noisy.step(duty_full, rng=np.random.default_rng(0))

    f_fltrd = float(f_ref[0])
    assert f_fltrd == pytest.approx(0.06, rel=1.0e-4)

    rng = np.random.default_rng(2026)
    samples = np.empty((2000, NUM_FANS), dtype=np.float64)
    for i in range(2000):
        _, _, samples[i] = plant_noisy.step(duty_full, rng=rng)

    mean_est = float(np.mean(samples))
    std_est = float(np.std(samples))
    assert mean_est == pytest.approx(f_fltrd, rel=0.01)
    assert std_est == pytest.approx(f_fltrd * DEFAULT_NOISE_RATIO, rel=0.05)


def test_cg_offset_produces_torque_under_symmetric_fans() -> None:
    # Fire symmetric translational quad (fan1..fan4): pure -X force, zero nominal torque about origin
    duty = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    plant_cg = OfficialThrusterPlant(
        ThrusterConfig(quantize_pca9685=False, noise_enabled=False, cg_offset_enabled=True)
    )
    plant_no_cg = OfficialThrusterPlant(
        ThrusterConfig(quantize_pca9685=False, noise_enabled=False, cg_offset_enabled=False)
    )

    f_cg, t_cg, ff_cg = plant_cg.step(duty)
    f_no_cg, t_no_cg, _ = plant_no_cg.step(duty)

    # Net force is pure -X and identical regardless of cg offset
    np.testing.assert_allclose(f_cg, f_no_cg, rtol=0.0, atol=1.0e-15)
    assert f_cg[0] < -1.0e-3
    np.testing.assert_allclose(f_cg[1:], 0.0, atol=1.0e-12)

    # Without cg offset, symmetric quad torque is ~0
    np.testing.assert_allclose(t_no_cg, 0.0, atol=1.0e-12)

    # With cg offset, torque = -cg x f_net is strictly non-zero
    pos = np.asarray(DEFAULT_FAN_POS, dtype=np.float64)
    vec = np.asarray(DEFAULT_FAN_VEC, dtype=np.float64)
    cg = np.asarray(DEFAULT_CG_M, dtype=np.float64)
    expected_torque = np.sum(np.cross(pos - cg[None, :], ff_cg[:, None] * vec), axis=0)
    np.testing.assert_allclose(t_cg, expected_torque, rtol=0.0, atol=1.0e-15)
    np.testing.assert_allclose(t_cg, -np.cross(cg, f_cg), rtol=0.0, atol=1.0e-12)
    assert float(np.linalg.norm(t_cg)) > 1.0e-6


def test_n_saturation_and_validation() -> None:
    plant = OfficialThrusterPlant(
        ThrusterConfig(quantize_pca9685=False, noise_enabled=False, n_saturation=4)
    )
    plant.step(np.array([1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0]))
    assert plant.last_saturation_triggered is False
    assert plant.n_saturation_triggered == 0

    plant.step(np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]))
    assert plant.last_saturation_triggered is True
    assert plant.n_saturation_triggered == 1

    plant.reset()
    assert plant.last_saturation_triggered is False
    assert plant.n_saturation_triggered == 0

    with pytest.raises(ValueError):
        plant.step(np.zeros(7))

    with pytest.raises(ValueError):
        ThrusterConfig(k_prop=0.0)


def test_fsm_saturation_cutoff_enabled() -> None:
    plant = OfficialThrusterPlant(
        ThrusterConfig(
            quantize_pca9685=False,
            noise_enabled=False,
            cg_offset_enabled=False,
            n_saturation=4,
            fsm_saturation_cutoff_enabled=True,
        )
    )
    # 5 fans > 1.0 triggers fsm.cpp:166-177 hard cutoff: top 4 -> 1.0, bottom 4 -> 0.0
    duty_cmd = np.array([1.2, 0.2, 1.5, 1.1, 0.9, 1.3, 1.4, 0.1], dtype=np.float64)
    _, _, fan_f = plant.step(duty_cmd)
    assert plant.last_saturation_triggered is True
    assert plant.n_saturation_triggered == 1
    top4 = [0, 2, 3, 5, 6]
    # Exact top 4 indices by duty_cmd are 2 (1.5), 6 (1.4), 5 (1.3), 0 (1.2)
    top_idx = [0, 2, 5, 6]
    bot_idx = [1, 3, 4, 7]
    for idx in top_idx:
        assert fan_f[idx] > 0.0
    for idx in bot_idx:
        assert fan_f[idx] == 0.0
    # All active fans received identical 1.0 duty
    np.testing.assert_allclose(fan_f[top_idx], fan_f[top_idx[0]], rtol=0.0, atol=1e-15)
    _ = top4


def test_thruster_nan_inf_guards() -> None:
    with pytest.raises(ValueError):
        quantize_pca9685_duty(np.array([np.nan, 0.5]))
    with pytest.raises(ValueError):
        quantize_pca9685_duty(np.array([np.inf, 0.5]))
    with pytest.raises(ValueError):
        duty_to_commanded_force(np.array([np.nan, 0.5]))
    plant = OfficialThrusterPlant(ThrusterConfig(quantize_pca9685=False, noise_enabled=False))
    bad_duty = np.zeros(NUM_FANS, dtype=np.float64)
    bad_duty[3] = np.nan
    with pytest.raises(ValueError):
        plant.step(bad_duty)
    bad_duty[3] = np.inf
    with pytest.raises(ValueError):
        plant.step(bad_duty)

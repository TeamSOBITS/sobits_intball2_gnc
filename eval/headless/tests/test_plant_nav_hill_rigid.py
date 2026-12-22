"""Unit tests for PR-H3b Worker C plant modules (RNG, NavBus, IMU, Hill, rigid body)."""

from __future__ import annotations

import math
import zlib

import numpy as np
import pytest

from eval.headless.core.plant.hill import (
    DEFAULT_ISS_OMEGA_RAD_S,
    DEFAULT_MASS_KG,
    compute_hill_force,
)
from eval.headless.core.plant.nav_imu import (
    DEG2RAD,
    ImuConfig,
    ImuSensor,
    NavBus,
    NavConfig,
    euler_xyz_to_quat_xyzw,
    quat_xyzw_to_euler_xyz,
)
from eval.headless.core.plant.rigid_body import (
    DEFAULT_URDF_INERTIA_3X3,
    DEFAULT_URDF_MASS_KG,
    DEFAULT_URDF_R_BODY_M,
    UrdfBodyParams,
    check_esdf_collision,
    step_rigid_body_rk4,
)
from eval.headless.core.plant.rng import NamedRngStreams


def test_named_rng_streams_reproducible_and_independent() -> None:
    streams_a = NamedRngStreams(42)
    streams_b = NamedRngStreams(42)

    assert NamedRngStreams.spawn_key_for("nav_state") == (
        zlib.crc32(b"nav_state") & 0xFFFFFFFF,
    )

    # Interleaving an unrelated stream must not shift "nav_state".
    _ = streams_b.get("depth_cam:primary").random(50)
    _ = streams_b["airflow"].normal(size=25)

    draw_a = streams_a.get("nav_state").normal(size=10)
    draw_b = streams_b.get("nav_state").normal(size=10)
    np.testing.assert_array_equal(draw_a, draw_b)

    # Different stream names yield distinct sequences for the same seed.
    other = streams_a.get("imu_noise").normal(size=10)
    assert not np.allclose(draw_a, other)

    # Cached access advances sequentially and membership/listing work.
    assert "nav_state" in streams_a
    assert "missing" not in streams_a
    assert set(streams_a.stream_names) == {"nav_state", "imu_noise"}


def test_nav_config_defaults_and_delay_ticks() -> None:
    cfg = NavConfig()
    assert cfg.delay_s == pytest.approx(0.1)
    assert cfg.dt == pytest.approx(0.005)
    assert cfg.delay_ticks == 20  # 200 Hz
    assert NavConfig(delay_s=0.1, dt=0.01).delay_ticks == 10  # 100 Hz
    assert NavConfig(delay_s=0.0, dt=0.005).delay_ticks == 0

    assert cfg.pos_mean == (-0.0021, -0.0018, -0.000067304)
    assert cfg.pos_stddev == (0.00084609, 0.00085207, 0.00017358)
    assert cfg.vel_mean == (-0.0056, -0.0043, 0.00023766)
    assert cfg.vel_stddev == (0.0018, 0.0013, 0.00041765)
    assert cfg.acc_mean == (0.0089, -0.0069, -0.0032)
    assert cfg.acc_stddev == (0.03, 0.0256, 0.0367)
    assert cfg.att_deg_mean == (0.0032, -0.007, -0.0049)
    assert cfg.att_deg_stddev == (0.0103, 0.0107, 0.0062)
    assert cfg.att_rate_deg_mean == (0.01, 0.0051, -0.0312)
    assert cfg.att_rate_deg_stddev == (0.0092, 0.0221, 0.0116)


def test_nav_bus_fifo_delay_200hz_and_100hz() -> None:
    for dt, expected_ticks in ((0.005, 20), (0.01, 10)):
        bus = NavBus(NavConfig(delay_s=0.1, dt=dt, enabled_noise=False))
        assert bus.delay_ticks == expected_ticks
        assert bus.latest is None

        outputs = []
        for k in range(expected_ticks + 5):
            pos = np.array([float(k), 0.0, 0.0])
            out = bus.push(
                pos=pos,
                vel=np.zeros(3),
                quat=np.array([0.0, 0.0, 0.0, 1.0]),
                att_rate=np.zeros(3),
                stamp=k * dt,
            )
            outputs.append(out)

        # While priming, oldest available state (k=0) is held.
        for k in range(expected_ticks + 1):
            assert outputs[k].pos[0] == pytest.approx(0.0)
            assert outputs[k].stamp == pytest.approx(0.0)

        # After priming, output lags input by exactly expected_ticks.
        for k in range(expected_ticks, len(outputs)):
            expected_k = k - expected_ticks
            assert outputs[k].pos[0] == pytest.approx(float(expected_k))
            assert outputs[k].stamp == pytest.approx(expected_k * dt)

        bus.reset()
        assert bus.latest is None
        assert bus.buffer_size == 0


def test_nav_bus_attitude_noise_direct_euler_addition() -> None:
    base_euler = np.array([0.35, -0.25, 0.80])
    err_deg = (1.5, -2.0, 0.75)
    cfg = NavConfig(
        delay_s=0.0,
        enabled_noise=True,
        pos_mean=(0.0, 0.0, 0.0),
        pos_stddev=(0.0, 0.0, 0.0),
        vel_mean=(0.0, 0.0, 0.0),
        vel_stddev=(0.0, 0.0, 0.0),
        acc_mean=(0.0, 0.0, 0.0),
        acc_stddev=(0.0, 0.0, 0.0),
        att_deg_mean=err_deg,
        att_deg_stddev=(0.0, 0.0, 0.0),
        att_rate_deg_mean=(0.0, 0.0, 0.0),
        att_rate_deg_stddev=(0.0, 0.0, 0.0),
    )
    bus = NavBus(cfg, rng=NamedRngStreams(7).get("nav_state"))
    q_true = euler_xyz_to_quat_xyzw(base_euler)
    out = bus.push(
        pos=np.zeros(3),
        vel=np.zeros(3),
        quat=q_true,
        att_rate=np.zeros(3),
    )

    expected_euler = base_euler + np.asarray(err_deg) * DEG2RAD
    expected_q = euler_xyz_to_quat_xyzw(expected_euler)
    np.testing.assert_allclose(quat_xyzw_to_euler_xyz(out.quat), expected_euler, atol=1e-12)
    np.testing.assert_allclose(out.quat, expected_q, atol=1e-12)
    assert np.linalg.norm(out.quat) == pytest.approx(1.0, abs=1e-12)


def test_nav_bus_5_state_gaussian_statistics() -> None:
    n_samples = 15000
    cfg = NavConfig(delay_s=0.0, enabled_noise=True)
    bus = NavBus(cfg, rng=NamedRngStreams(123).get("nav_state"))

    pos_err = np.empty((n_samples, 3))
    vel_err = np.empty((n_samples, 3))
    acc_err = np.empty((n_samples, 3))
    att_err_deg = np.empty((n_samples, 3))
    rate_err_deg = np.empty((n_samples, 3))

    q_id = np.array([0.0, 0.0, 0.0, 1.0])
    z3 = np.zeros(3)
    for i in range(n_samples):
        s = bus.push(pos=z3, vel=z3, quat=q_id, att_rate=z3, acc=z3, stamp=i * 0.005)
        pos_err[i] = s.pos
        vel_err[i] = s.vel
        acc_err[i] = s.acc
        att_err_deg[i] = quat_xyzw_to_euler_xyz(s.quat) / DEG2RAD
        rate_err_deg[i] = s.att_rate / DEG2RAD

    for samples, mean, std in (
        (pos_err, cfg.pos_mean, cfg.pos_stddev),
        (vel_err, cfg.vel_mean, cfg.vel_stddev),
        (acc_err, cfg.acc_mean, cfg.acc_stddev),
        (att_err_deg, cfg.att_deg_mean, cfg.att_deg_stddev),
        (rate_err_deg, cfg.att_rate_deg_mean, cfg.att_rate_deg_stddev),
    ):
        mean_arr = np.asarray(mean)
        std_arr = np.asarray(std)
        tol = 4.0 * std_arr / math.sqrt(n_samples)
        assert np.all(np.abs(samples.mean(axis=0) - mean_arr) <= tol)
        np.testing.assert_allclose(samples.std(axis=0), std_arr, rtol=0.05)


def test_imu_sensor_iid_gaussian_no_drift() -> None:
    cfg = ImuConfig()
    assert cfg.gyro_mean == (0.01, 0.01, 0.01)
    assert cfg.gyro_stddev == (0.005, 0.005, 0.005)
    assert cfg.accel_mean == (0.01, 0.01, 0.01)
    assert cfg.accel_stddev == (0.005, 0.005, 0.005)

    n_samples = 20000
    imu = ImuSensor(cfg, rng=NamedRngStreams(99).get("imu_noise"))
    gyro_true = np.array([0.2, -0.1, 0.05])
    accel_true = np.array([0.0, 0.03, -0.02])
    gyro_err = np.empty((n_samples, 3))
    accel_err = np.empty((n_samples, 3))

    for i in range(n_samples):
        s = imu.sample(gyro_true, accel_true, stamp=i * 0.01)
        gyro_err[i] = s.gyro - gyro_true
        accel_err[i] = s.accel - accel_true

    for err in (gyro_err, accel_err):
        np.testing.assert_allclose(err.mean(axis=0), 0.01, atol=3e-4)
        np.testing.assert_allclose(err.std(axis=0), 0.005, rtol=0.05)
        # First half and second half means match: no bias drift or trend.
        half = n_samples // 2
        np.testing.assert_allclose(err[:half].mean(axis=0), err[half:].mean(axis=0), atol=4e-4)

    # Disabled noise passes truth directly.
    imu_clean = ImuSensor(ImuConfig(add_noise=False))
    clean = imu_clean.sample(gyro_true, accel_true, stamp=1.5)
    np.testing.assert_array_equal(clean.gyro, gyro_true)
    np.testing.assert_array_equal(clean.accel, accel_true)
    assert clean.stamp == pytest.approx(1.5)


def test_compute_hill_force_exact_values() -> None:
    assert DEFAULT_MASS_KG == pytest.approx(3.324)
    assert DEFAULT_ISS_OMEGA_RAD_S == pytest.approx(0.00116355283466)

    np.testing.assert_array_equal(
        compute_hill_force(np.zeros(3), np.zeros(3)),
        np.zeros(3),
    )

    pos = np.array([1.2, -0.5, 0.8])
    vel = np.array([0.2, 0.1, -0.15])
    m = DEFAULT_MASS_KG
    w = DEFAULT_ISS_OMEGA_RAD_S
    expected = np.array(
        [
            m * (2.0 * w * vel[2]),
            m * (-(w**2) * pos[1]),
            m * (-2.0 * w * vel[0] + 3.0 * (w**2) * pos[2]),
        ]
    )
    actual = compute_hill_force(pos, vel)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-15)


def test_rigid_body_urdf_defaults_and_non_diagonal_coupling() -> None:
    params = UrdfBodyParams()
    assert params.mass_kg == pytest.approx(3.324)
    assert params.r_body_m == pytest.approx(0.10)
    np.testing.assert_array_equal(params.inertia_3x3, DEFAULT_URDF_INERTIA_3X3)
    np.testing.assert_array_equal(params.inertia_3x3, params.inertia_3x3.T)

    # Pure X torque must induce Y and Z angular acceleration through off-diagonal Ixy, Ixz.
    dt = 0.001
    force_world = np.array([0.05, -0.02, 0.01])
    torque_body = np.array([1e-3, 0.0, 0.0])
    p1, v1, q1, w1 = step_rigid_body_rk4(
        pos=np.zeros(3),
        vel=np.zeros(3),
        quat=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        force_world=force_world,
        torque_body=torque_body,
        dt=dt,
        params=params,
    )
    expected_v1 = (force_world / params.mass_kg) * dt
    expected_p1 = 0.5 * (force_world / params.mass_kg) * (dt**2)
    np.testing.assert_allclose(v1, expected_v1, atol=1e-12)
    np.testing.assert_allclose(p1, expected_p1, atol=1e-12)

    expected_alpha = np.linalg.solve(params.inertia_3x3, torque_body)
    np.testing.assert_allclose(w1, expected_alpha * dt, rtol=1e-4)
    assert abs(w1[1]) > 0.0
    assert abs(w1[2]) > 0.0
    assert np.linalg.norm(q1) == pytest.approx(1.0, abs=1e-12)


def test_rigid_body_quaternion_norm_and_torque_free_conservation() -> None:
    params = UrdfBodyParams()
    p = np.zeros(3)
    v = np.zeros(3)
    q = np.array([0.0, 0.0, 0.0, 1.0])
    w = np.array([0.3, -0.2, 0.15])
    I = params.inertia_3x3
    ke0 = 0.5 * float(w @ (I @ w))
    h0 = float(np.linalg.norm(I @ w))

    for _ in range(1000):
        p, v, q, w = step_rigid_body_rk4(
            p, v, q, w, np.zeros(3), np.zeros(3), 0.005, params=params
        )
        assert np.linalg.norm(q) == pytest.approx(1.0, abs=1e-12)

    ke1 = 0.5 * float(w @ (I @ w))
    h1 = float(np.linalg.norm(I @ w))
    assert ke1 == pytest.approx(ke0, rel=1e-10)
    assert h1 == pytest.approx(h0, rel=1e-10)


def test_check_esdf_collision_threshold() -> None:
    assert DEFAULT_URDF_R_BODY_M == pytest.approx(0.10)
    assert check_esdf_collision(0.099) is True
    assert check_esdf_collision(0.10) is False
    assert check_esdf_collision(0.101) is False
    assert check_esdf_collision(-0.02) is True
    assert check_esdf_collision(0.14, r_body_m=0.15) is True
    assert check_esdf_collision(0.16, r_body_m=0.15) is False


def test_compute_hill_force_with_iss_pos_and_quat() -> None:
    iss_pos = np.array([10.0, -5.0, 4.0])
    pos = iss_pos + np.array([0.0, -0.5, 0.8])
    vel = np.array([0.2, 0.1, -0.15])
    # Identity iss_quat matches relative position pr = pos - iss_pos
    f_rel = compute_hill_force(pos, vel, iss_pos=iss_pos, iss_quat=np.array([0.0, 0.0, 0.0, 1.0]))
    f_direct = compute_hill_force(pos - iss_pos, vel)
    np.testing.assert_allclose(f_rel, f_direct, rtol=0.0, atol=1e-15)


def test_nav_bus_prefill_monotonic_stamps() -> None:
    bus = NavBus(NavConfig(delay_s=0.1, dt=0.01, enabled_noise=False))
    t0 = 1.0
    p0 = np.array([10.936, -3.5, 5.0])
    s0 = bus.prefill(p0, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), stamp_end=t0)
    assert s0.stamp == pytest.approx(t0 - 0.1)
    # Next push at t0 + 0.01 produces strictly increasing stamps without initial spike
    s1 = bus.push(p0, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), stamp=t0 + 0.01)
    assert s1.stamp > s0.stamp
    assert s1.stamp == pytest.approx(t0 - 0.09)


def test_nav_hill_rigid_nan_inf_guards() -> None:
    q_id = np.array([0.0, 0.0, 0.0, 1.0])
    z3 = np.zeros(3)
    bad = np.array([np.nan, 0.0, 0.0])

    with pytest.raises(ValueError):
        step_rigid_body_rk4(bad, z3, q_id, z3, z3, z3, 0.01)
    with pytest.raises(ValueError):
        step_rigid_body_rk4(z3, z3, np.array([np.inf, 0.0, 0.0, 1.0]), z3, z3, z3, 0.01)
    with pytest.raises(ValueError):
        check_esdf_collision(float("nan"))
    with pytest.raises(ValueError):
        compute_hill_force(bad, z3)
    with pytest.raises(ValueError):
        compute_hill_force(z3, np.array([0.0, np.inf, 0.0]))

    bus = NavBus(NavConfig(delay_s=0.0, enabled_noise=False))
    with pytest.raises(ValueError):
        bus.push(bad, z3, q_id, z3, stamp=1.0)
    imu = ImuSensor(ImuConfig(add_noise=False))
    with pytest.raises(ValueError):
        imu.sample(bad, z3, stamp=1.0)

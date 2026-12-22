"""JAXA int-ball2_simulator NavBus (delay + 5-state Gaussian error) and IMU sensor."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

DEG2RAD = math.pi / 180.0
_DELAY_EPS = 1e-10


def _normalize_quat_xyzw(q: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=float).reshape(4)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Quaternion must be finite, got {q}")
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    return arr / norm


def quat_xyzw_to_euler_xyz(q: np.ndarray) -> np.ndarray:
    """Convert scalar-last quaternion ``[x, y, z, w]`` to Gazebo/ROS RPY ``[roll, pitch, yaw]`` [rad].

    Uses intrinsic ZYX / extrinsic XYZ (roll about X, pitch about Y, yaw about Z),
    matching ``ignition::math::Quaterniond::Euler()`` in ``nav.cpp:652``.
    """
    x, y, z, w = _normalize_quat_xyzw(q)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return np.array([roll, pitch, yaw], dtype=float)


def euler_xyz_to_quat_xyzw(euler_xyz: np.ndarray) -> np.ndarray:
    """Convert Gazebo/ROS RPY ``[roll, pitch, yaw]`` [rad] to unit quaternion ``[x, y, z, w]``.

    Uses intrinsic ZYX / extrinsic XYZ order matching
    ``ignition::math::Quaterniond::EulerToQuaternion()`` in ``nav.cpp:654``.
    """
    roll, pitch, yaw = (float(v) for v in np.asarray(euler_xyz, dtype=float).reshape(3))
    if not (np.isfinite(roll) and np.isfinite(pitch) and np.isfinite(yaw)):
        raise ValueError(f"Euler angles must be finite, got {euler_xyz}")
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return _normalize_quat_xyzw(np.array([x, y, z, w], dtype=float))


@dataclass(frozen=True)
class NavConfig:
    """Parameters matching ``sim.yaml:41-73`` and ``nav.cpp:147-161, 650-662``."""

    delay_s: float = 0.1
    dt: float = 0.005
    enabled_noise: bool = True

    pos_mean: tuple[float, float, float] = (-0.0021, -0.0018, -0.000067304)
    pos_stddev: tuple[float, float, float] = (0.00084609, 0.00085207, 0.00017358)

    vel_mean: tuple[float, float, float] = (-0.0056, -0.0043, 0.00023766)
    vel_stddev: tuple[float, float, float] = (0.0018, 0.0013, 0.00041765)

    acc_mean: tuple[float, float, float] = (0.0089, -0.0069, -0.0032)
    acc_stddev: tuple[float, float, float] = (0.03, 0.0256, 0.0367)

    att_deg_mean: tuple[float, float, float] = (0.0032, -0.007, -0.0049)
    att_deg_stddev: tuple[float, float, float] = (0.0103, 0.0107, 0.0062)

    att_rate_deg_mean: tuple[float, float, float] = (0.01, 0.0051, -0.0312)
    att_rate_deg_stddev: tuple[float, float, float] = (0.0092, 0.0221, 0.0116)

    @property
    def delay_ticks(self) -> int:
        if self.delay_s <= 0.0:
            return 0
        if self.dt <= 0.0:
            raise ValueError(f"NavConfig.dt must be positive, got {self.dt}")
        return int(self.delay_s / self.dt + 0.5 + _DELAY_EPS)


@dataclass(frozen=True)
class NavState:
    """Single navigation state snapshot in scalar-last quaternion convention."""

    pos: np.ndarray
    vel: np.ndarray
    acc: np.ndarray
    quat: np.ndarray
    att_rate: np.ndarray
    stamp: float = 0.0


class NavBus:
    """FIFO/ring-buffer navigation bus with 5-state Gaussian error and delay.

    Attitude noise follows ``nav.cpp:650-658`` directly: Gazebo/ROS RPY angles
    (intrinsic ZYX) are perturbed by ``err_deg * pi/180`` and converted back to
    a unit quaternion.
    """

    def __init__(
        self,
        config: NavConfig | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.config = config if config is not None else NavConfig()
        self._rng = rng if rng is not None else np.random.default_rng(0)
        self._buffer: deque[NavState] = deque()
        self._latest: NavState | None = None

    @property
    def delay_ticks(self) -> int:
        return self.config.delay_ticks

    @property
    def buffer_size(self) -> int:
        return len(self._buffer)

    @property
    def is_primed(self) -> bool:
        return len(self._buffer) >= self.delay_ticks

    @property
    def latest(self) -> NavState | None:
        return self._latest

    def reset(self, rng: np.random.Generator | None = None) -> None:
        self._buffer.clear()
        self._latest = None
        if rng is not None:
            self._rng = rng

    def prefill(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        quat: np.ndarray,
        att_rate: np.ndarray,
        *,
        acc: np.ndarray | None = None,
        stamp_end: float = 0.0,
    ) -> NavState:
        """Prefill ``delay_ticks`` historical entries ending before ``stamp_end``."""
        dt = float(self.config.dt)
        n = self.delay_ticks
        for k in range(n, 0, -1):
            s = float(stamp_end) - k * dt
            self.push(pos, vel, quat, att_rate, acc=acc, stamp=s)
        return self.push(pos, vel, quat, att_rate, acc=acc, stamp=float(stamp_end))

    def _draw_normal(
        self,
        mean: tuple[float, float, float],
        stddev: tuple[float, float, float],
    ) -> np.ndarray:
        return self._rng.normal(
            loc=np.asarray(mean, dtype=float),
            scale=np.asarray(stddev, dtype=float),
            size=3,
        )

    def _apply_error(self, state: NavState) -> NavState:
        cfg = self.config
        if not cfg.enabled_noise:
            return NavState(
                pos=state.pos.copy(),
                vel=state.vel.copy(),
                acc=state.acc.copy(),
                quat=_normalize_quat_xyzw(state.quat),
                att_rate=state.att_rate.copy(),
                stamp=state.stamp,
            )

        pos = state.pos + self._draw_normal(cfg.pos_mean, cfg.pos_stddev)
        vel = state.vel + self._draw_normal(cfg.vel_mean, cfg.vel_stddev)
        acc = state.acc + self._draw_normal(cfg.acc_mean, cfg.acc_stddev)

        euler_rad = quat_xyzw_to_euler_xyz(state.quat)
        att_err_rad = self._draw_normal(cfg.att_deg_mean, cfg.att_deg_stddev) * DEG2RAD
        quat = euler_xyz_to_quat_xyzw(euler_rad + att_err_rad)

        rate_err_rad = (
            self._draw_normal(cfg.att_rate_deg_mean, cfg.att_rate_deg_stddev) * DEG2RAD
        )
        att_rate = state.att_rate + rate_err_rad
        return NavState(pos=pos, vel=vel, acc=acc, quat=quat, att_rate=att_rate, stamp=state.stamp)

    def push(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        quat: np.ndarray,
        att_rate: np.ndarray,
        *,
        acc: np.ndarray | None = None,
        stamp: float = 0.0,
    ) -> NavState:
        p_arr = np.asarray(pos, dtype=float).reshape(3)
        v_arr = np.asarray(vel, dtype=float).reshape(3)
        acc_arr = np.zeros(3, dtype=float) if acc is None else np.asarray(acc, dtype=float).reshape(3)
        w_arr = np.asarray(att_rate, dtype=float).reshape(3)
        s_val = float(stamp)
        if not (
            np.all(np.isfinite(p_arr))
            and np.all(np.isfinite(v_arr))
            and np.all(np.isfinite(acc_arr))
            and np.all(np.isfinite(w_arr))
            and np.isfinite(s_val)
        ):
            raise ValueError("All inputs to NavBus.push must be finite")

        truth = NavState(
            pos=p_arr.copy(),
            vel=v_arr.copy(),
            acc=acc_arr.copy(),
            quat=_normalize_quat_xyzw(quat),
            att_rate=w_arr.copy(),
            stamp=s_val,
        )
        noisy = self._apply_error(truth)
        self._buffer.append(noisy)

        if len(self._buffer) >= self.delay_ticks + 1:
            self._latest = self._buffer.popleft()
        elif self._latest is None:
            self._latest = self._buffer[0]
        return self._latest


@dataclass(frozen=True)
class ImuConfig:
    """Parameters matching ``Ib2ImuSensorPlugin.cc:125-163`` and ``sim.yaml:264-272``.

    Official simulator applies i.i.d. Gaussian noise only (no bias drift or sinusoid).
    """

    add_noise: bool = True
    gyro_mean: tuple[float, float, float] = (0.01, 0.01, 0.01)
    gyro_stddev: tuple[float, float, float] = (0.005, 0.005, 0.005)
    accel_mean: tuple[float, float, float] = (0.01, 0.01, 0.01)
    accel_stddev: tuple[float, float, float] = (0.005, 0.005, 0.005)


@dataclass(frozen=True)
class ImuSample:
    """Single IMU reading with gyro [rad/s] and accel [m/s^2]."""

    gyro: np.ndarray
    accel: np.ndarray
    stamp: float = 0.0


class ImuSensor:
    """IMU model adding i.i.d. Gaussian noise only (no drift or periodic terms)."""

    def __init__(
        self,
        config: ImuConfig | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.config = config if config is not None else ImuConfig()
        self._rng = rng if rng is not None else np.random.default_rng(0)
        self._latest = ImuSample(
            gyro=np.zeros(3, dtype=float),
            accel=np.zeros(3, dtype=float),
            stamp=0.0,
        )

    def reset(self, rng: np.random.Generator | None = None) -> None:
        self._latest = ImuSample(
            gyro=np.zeros(3, dtype=float),
            accel=np.zeros(3, dtype=float),
            stamp=0.0,
        )
        if rng is not None:
            self._rng = rng

    @property
    def gyro(self) -> np.ndarray:
        return self._latest.gyro.copy()

    @property
    def accel(self) -> np.ndarray:
        return self._latest.accel.copy()

    @property
    def stamp(self) -> float:
        return self._latest.stamp

    @property
    def latest(self) -> ImuSample:
        return self._latest

    def sample(
        self,
        gyro_true: np.ndarray,
        accel_true: np.ndarray,
        *,
        stamp: float = 0.0,
    ) -> ImuSample:
        gyro = np.asarray(gyro_true, dtype=float).reshape(3).copy()
        accel = np.asarray(accel_true, dtype=float).reshape(3).copy()
        s_val = float(stamp)
        if not (np.all(np.isfinite(gyro)) and np.all(np.isfinite(accel)) and np.isfinite(s_val)):
            raise ValueError("All inputs to ImuSensor.sample must be finite")
        cfg = self.config
        if cfg.add_noise:
            gyro = gyro + self._rng.normal(
                loc=np.asarray(cfg.gyro_mean, dtype=float),
                scale=np.asarray(cfg.gyro_stddev, dtype=float),
                size=3,
            )
            accel = accel + self._rng.normal(
                loc=np.asarray(cfg.accel_mean, dtype=float),
                scale=np.asarray(cfg.accel_stddev, dtype=float),
                size=3,
            )
        self._latest = ImuSample(gyro=gyro, accel=accel, stamp=s_val)
        return self._latest

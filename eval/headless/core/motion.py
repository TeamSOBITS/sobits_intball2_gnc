"""Shared obstacle motion & trigger evaluation (pure Python, no rclpy dependency).

Used by both ``eval.headless`` (closed-loop simulation) and ``eval.gazebo``
(pattern verification via ``check_patterns.py`` and live Gazebo execution via
``eval/gazebo/ros/motion_driver.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

MOTION_MODES: tuple[str, ...] = ("physics", "kinematic")
TRIGGER_TYPES: tuple[str, ...] = ("immediate", "time", "distance")
MOTION_PROFILES: tuple[str, ...] = ("linear", "sine", "waypoints")

DEFAULT_LINEAR_SAMPLE_HORIZON_S = 10.0


def _as_vec3_tuple(raw: Any, field_name: str) -> tuple[float, float, float]:
    if not isinstance(raw, (list, tuple, np.ndarray)) or len(raw) != 3:
        raise ValueError(f"Motion field {field_name!r} must be a 3-element sequence, got {raw!r}")
    return (float(raw[0]), float(raw[1]), float(raw[2]))


@dataclass(frozen=True)
class MotionTriggerSpec:
    """Trigger condition that starts an obstacle's motion (latched once fired)."""

    type: str = "immediate"
    after_departure_s: float = 0.0
    within_m: float | None = None

    def __post_init__(self) -> None:
        t = str(self.type).strip().lower()
        object.__setattr__(self, "type", t)
        if t not in TRIGGER_TYPES:
            raise ValueError(
                f"Unsupported motion.trigger.type {self.type!r}; expected one of {TRIGGER_TYPES}"
            )
        if t == "time":
            if float(self.after_departure_s) < 0.0:
                raise ValueError(
                    f"motion.trigger.after_departure_s must be >= 0, got {self.after_departure_s}"
                )
        elif t == "distance":
            if self.within_m is None or float(self.within_m) <= 0.0:
                raise ValueError(
                    f"motion.trigger.within_m must be > 0 for type='distance', got {self.within_m!r}"
                )


@dataclass(frozen=True)
class MotionSpec:
    """YAML-defined obstacle motion specification (``iss_body`` reference frame)."""

    mode: str = "kinematic"
    trigger: MotionTriggerSpec = field(default_factory=MotionTriggerSpec)
    profile: str = "linear"
    velocity: tuple[float, float, float] | None = None
    amplitude: tuple[float, float, float] | None = None
    period_s: float | None = None
    points: tuple[tuple[float, float, float], ...] | None = None
    speed_mps: float | None = None
    loop: bool = False

    def __post_init__(self) -> None:
        m = str(self.mode).strip().lower()
        p = str(self.profile).strip().lower()
        object.__setattr__(self, "mode", m)
        object.__setattr__(self, "profile", p)

        if m not in MOTION_MODES:
            raise ValueError(
                f"Unsupported motion.mode {self.mode!r}; expected one of {MOTION_MODES}"
            )
        if p not in MOTION_PROFILES:
            raise ValueError(
                f"Unsupported motion.profile {self.profile!r}; expected one of {MOTION_PROFILES}"
            )
        # Physics mode injects an initial velocity impulse once on trigger, so
        # only constant-velocity linear motion is physically valid.
        if m == "physics" and p != "linear":
            raise ValueError(
                f"motion.mode='physics' only supports profile='linear' "
                f"(got profile={p!r}; use mode='kinematic' for {p!r})"
            )

        if p == "linear":
            if self.velocity is None or len(self.velocity) != 3:
                raise ValueError("motion.profile='linear' requires 3-element 'velocity'")
        elif p == "sine":
            if self.amplitude is None or len(self.amplitude) != 3:
                raise ValueError("motion.profile='sine' requires 3-element 'amplitude'")
            if self.period_s is None or float(self.period_s) <= 0.0:
                raise ValueError(
                    f"motion.profile='sine' requires positive 'period_s', got {self.period_s!r}"
                )
        elif p == "waypoints":
            if not self.points or len(self.points) < 1:
                raise ValueError("motion.profile='waypoints' requires non-empty 'points' list")
            if self.speed_mps is None or float(self.speed_mps) <= 0.0:
                raise ValueError(
                    f"motion.profile='waypoints' requires positive 'speed_mps', got {self.speed_mps!r}"
                )


def parse_motion_spec(raw: Any) -> MotionSpec | None:
    """Parse an optional ``motion`` YAML mapping into a validated ``MotionSpec``."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"'motion' field must be a mapping, got {type(raw).__name__}")

    raw_trig = raw.get("trigger")
    if raw_trig is None:
        trigger = MotionTriggerSpec()
    elif isinstance(raw_trig, dict):
        trigger = MotionTriggerSpec(
            type=str(raw_trig.get("type", "immediate")),
            after_departure_s=float(raw_trig.get("after_departure_s", 0.0)),
            within_m=(
                float(raw_trig["within_m"]) if raw_trig.get("within_m") is not None else None
            ),
        )
    else:
        raise ValueError(f"'motion.trigger' must be a mapping, got {type(raw_trig).__name__}")

    velocity = _as_vec3_tuple(raw["velocity"], "velocity") if raw.get("velocity") is not None else None
    amplitude = (
        _as_vec3_tuple(raw["amplitude"], "amplitude") if raw.get("amplitude") is not None else None
    )
    period_s = float(raw["period_s"]) if raw.get("period_s") is not None else None

    points: tuple[tuple[float, float, float], ...] | None = None
    if raw.get("points") is not None:
        raw_pts = raw["points"]
        if not isinstance(raw_pts, (list, tuple)):
            raise ValueError(f"'motion.points' must be a list of [x, y, z], got {raw_pts!r}")
        points = tuple(_as_vec3_tuple(pt, f"points[{i}]") for i, pt in enumerate(raw_pts))

    speed_mps = float(raw["speed_mps"]) if raw.get("speed_mps") is not None else None
    loop = bool(raw.get("loop", False))

    return MotionSpec(
        mode=str(raw.get("mode", "kinematic")),
        trigger=trigger,
        profile=str(raw.get("profile", "linear")),
        velocity=velocity,
        amplitude=amplitude,
        period_s=period_s,
        points=points,
        speed_mps=speed_mps,
        loop=loop,
    )


def _waypoint_chain(base_position: np.ndarray, spec: MotionSpec) -> list[np.ndarray]:
    """Build ordered polyline vertices starting from ``base_position``."""
    p0 = np.asarray(base_position, dtype=np.float64).reshape(3)
    assert spec.points is not None
    pts = [np.asarray(pt, dtype=np.float64).reshape(3) for pt in spec.points]
    chain: list[np.ndarray] = [p0]
    for pt in pts:
        if float(np.linalg.norm(pt - chain[-1])) > 1e-9:
            chain.append(pt)
    if spec.loop and len(chain) >= 2 and float(np.linalg.norm(chain[-1] - chain[0])) > 1e-9:
        chain.append(chain[0].copy())
    return chain


def evaluate_profile(
    base_position: np.ndarray | Sequence[float],
    spec: MotionSpec,
    tau_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ``(position_iss, velocity_iss)`` at time ``tau_s >= 0`` after trigger."""
    p0 = np.asarray(base_position, dtype=np.float64).reshape(3)
    tau = max(0.0, float(tau_s))

    if spec.profile == "linear":
        assert spec.velocity is not None
        vel = np.asarray(spec.velocity, dtype=np.float64)
        return p0 + vel * tau, vel

    if spec.profile == "sine":
        assert spec.amplitude is not None and spec.period_s is not None
        amp = np.asarray(spec.amplitude, dtype=np.float64)
        omega = 2.0 * math.pi / float(spec.period_s)
        pos = p0 + amp * math.sin(omega * tau)
        vel = amp * (omega * math.cos(omega * tau))
        return pos, vel

    if spec.profile == "waypoints":
        assert spec.speed_mps is not None
        speed = float(spec.speed_mps)
        chain = _waypoint_chain(p0, spec)
        if len(chain) < 2:
            return p0.copy(), np.zeros(3, dtype=np.float64)

        seg_vecs = [chain[i + 1] - chain[i] for i in range(len(chain) - 1)]
        seg_lens = [float(np.linalg.norm(v)) for v in seg_vecs]
        total_len = sum(seg_lens)
        if total_len <= 1e-12:
            return p0.copy(), np.zeros(3, dtype=np.float64)

        dist = speed * tau
        if spec.loop:
            dist = dist % total_len
        elif dist >= total_len:
            return chain[-1].copy(), np.zeros(3, dtype=np.float64)

        acc = 0.0
        for i, seg_len in enumerate(seg_lens):
            if seg_len <= 1e-12:
                continue
            if dist <= acc + seg_len or i == len(seg_lens) - 1:
                local_d = max(0.0, min(seg_len, dist - acc))
                direction = seg_vecs[i] / seg_len
                return chain[i] + direction * local_d, direction * speed
            acc += seg_len
        return chain[-1].copy(), np.zeros(3, dtype=np.float64)

    raise ValueError(f"Unsupported motion profile: {spec.profile!r}")


def sample_motion_positions(
    base_position: np.ndarray | Sequence[float],
    spec: MotionSpec,
    *,
    linear_horizon_s: float = DEFAULT_LINEAR_SAMPLE_HORIZON_S,
    linear_samples: int = 21,
    sine_samples: int = 24,
    waypoint_step_m: float = 0.15,
) -> list[tuple[float, np.ndarray]]:
    """Sample ``(tau_s, pos_iss)`` points along an obstacle's motion path for FCL checks."""
    p0 = np.asarray(base_position, dtype=np.float64).reshape(3)

    if spec.profile == "linear":
        n = max(2, int(linear_samples))
        horizon = max(0.0, float(linear_horizon_s))
        taus = np.linspace(0.0, horizon, n)
        return [(float(t), evaluate_profile(p0, spec, float(t))[0]) for t in taus]

    if spec.profile == "sine":
        assert spec.period_s is not None
        period = float(spec.period_s)
        n = max(8, int(sine_samples))
        # Include exact quarter-period extrema alongside uniform samples
        tau_set = set(float(t) for t in np.linspace(0.0, period, n, endpoint=False))
        tau_set.update({0.0, 0.25 * period, 0.5 * period, 0.75 * period, period})
        taus = sorted(tau_set)
        return [(t, evaluate_profile(p0, spec, t)[0]) for t in taus]

    if spec.profile == "waypoints":
        assert spec.speed_mps is not None
        speed = float(spec.speed_mps)
        chain = _waypoint_chain(p0, spec)
        if len(chain) < 2:
            return [(0.0, p0.copy())]
        step = max(1e-3, float(waypoint_step_m))
        samples: list[tuple[float, np.ndarray]] = []
        elapsed_d = 0.0
        for i in range(len(chain) - 1):
            a, b = chain[i], chain[i + 1]
            seg_len = float(np.linalg.norm(b - a))
            n_sub = max(1, int(math.ceil(seg_len / step)))
            for k in range(n_sub):
                frac = k / n_sub
                d = elapsed_d + frac * seg_len
                samples.append((d / speed, a + frac * (b - a)))
            elapsed_d += seg_len
        samples.append((elapsed_d / speed, chain[-1].copy()))
        return samples

    raise ValueError(f"Unsupported motion profile: {spec.profile!r}")


class MotionController:
    """Stateful per-obstacle trigger + trajectory evaluator shared by offline & Gazebo."""

    def __init__(self, base_position: np.ndarray | Sequence[float], spec: MotionSpec) -> None:
        self.base_position = np.asarray(base_position, dtype=np.float64).reshape(3)
        self.spec = spec
        self.triggered: bool = False
        self.trigger_time_s: float | None = None
        self.physics_impulse_sent: bool = False

    def reset(self) -> None:
        self.triggered = False
        self.trigger_time_s = None
        self.physics_impulse_sent = False

    def check_trigger(
        self,
        elapsed_since_departure_s: float,
        robot_pos_iss: np.ndarray | Sequence[float] | None = None,
    ) -> bool:
        """Update and return latched trigger state."""
        if self.triggered:
            return True
        t = float(elapsed_since_departure_s)
        trig = self.spec.trigger
        if trig.type == "immediate":
            if t >= 0.0:
                self.triggered = True
                self.trigger_time_s = t
        elif trig.type == "time":
            if t >= float(trig.after_departure_s):
                self.triggered = True
                self.trigger_time_s = t
        elif trig.type == "distance":
            if robot_pos_iss is not None and trig.within_m is not None:
                rpos = np.asarray(robot_pos_iss, dtype=np.float64).reshape(3)
                if float(np.linalg.norm(rpos - self.base_position)) <= float(trig.within_m):
                    self.triggered = True
                    self.trigger_time_s = t
        return self.triggered

    def evaluate(
        self,
        elapsed_since_departure_s: float,
        robot_pos_iss: np.ndarray | Sequence[float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Return ``(pos_iss, vel_iss, is_triggered)``."""
        if not self.check_trigger(elapsed_since_departure_s, robot_pos_iss=robot_pos_iss):
            return self.base_position.copy(), np.zeros(3, dtype=np.float64), False
        assert self.trigger_time_s is not None
        tau = max(0.0, float(elapsed_since_departure_s) - self.trigger_time_s)
        pos, vel = evaluate_profile(self.base_position, self.spec, tau)
        return pos, vel, True


def world_velocity_from_iss_body(
    iss_quat_xyzw: np.ndarray | Sequence[float],
    iss_pos_world: np.ndarray | Sequence[float],
    iss_lin_vel_world: np.ndarray | Sequence[float],
    iss_ang_vel_world: np.ndarray | Sequence[float],
    obs_pos_world: np.ndarray | Sequence[float],
    v_iss: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Convert an ``iss_body``-frame velocity to world linear velocity including ISS rotation.

    ``v_world = R_iss @ v_iss + v_iss_linear + np.cross(omega_iss, p_obs_world - p_iss_world)``
    """
    r_iss = Rotation.from_quat(np.asarray(iss_quat_xyzw, dtype=np.float64)).as_matrix()
    p_iss = np.asarray(iss_pos_world, dtype=np.float64).reshape(3)
    v_iss_lin = np.asarray(iss_lin_vel_world, dtype=np.float64).reshape(3)
    omega_iss = np.asarray(iss_ang_vel_world, dtype=np.float64).reshape(3)
    p_obs = np.asarray(obs_pos_world, dtype=np.float64).reshape(3)
    v_rel = np.asarray(v_iss, dtype=np.float64).reshape(3)
    return r_iss @ v_rel + v_iss_lin + np.cross(omega_iss, p_obs - p_iss)


def iss_body_pose_from_world(
    iss_pos_world: np.ndarray | Sequence[float],
    iss_quat_xyzw: np.ndarray | Sequence[float],
    model_pos_world: np.ndarray | Sequence[float],
    model_quat_xyzw: np.ndarray | Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a model's ``(position, quat_xyzw)`` relative to ``iss_body`` from world poses."""
    p_iss = np.asarray(iss_pos_world, dtype=np.float64).reshape(3)
    r_iss_inv = Rotation.from_quat(np.asarray(iss_quat_xyzw, dtype=np.float64)).inv()
    p_mod = np.asarray(model_pos_world, dtype=np.float64).reshape(3)
    r_mod = Rotation.from_quat(np.asarray(model_quat_xyzw, dtype=np.float64))
    pos_rel = r_iss_inv.apply(p_mod - p_iss)
    quat_rel = (r_iss_inv * r_mod).as_quat()
    if quat_rel[3] < 0.0:
        quat_rel = -quat_rel
    return pos_rel, quat_rel

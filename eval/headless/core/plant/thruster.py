"""Official JAXA int-ball2_simulator thruster plant model (PR-H3b).

References (read-only verified against int-ball2_simulator):
  - thr.cpp:139,162-165,244-250,286-295,307-324
  - prop_pca9685.cpp:89-93 (RESOLUTION = 4096, EPS = 1e-10)
  - sim.yaml:13,94-157,168-169

Signal chain per substep (1000 Hz, T = 0.001 s matching sim.yaml:168-169):
  duty_8 -> clamp[0,1] -> optional fsm.cpp:163-186 saturation cutoff
         -> optional PCA9685 12-bit round-half-up quantization (count / 4095)
         -> quadratic thrust curve min((duty_q / Kprop)^2, F_max) * force_scale
         -> 2nd-order biquad IIR filter (per-fan state initialized to 0)
         -> optional proportional Gaussian noise N(0, |f_fltrd| * noise_ratio)
            (matching thr.cpp:290-292: no explicit non-negative clip)
         -> body wrench sum(f_i * vec_i), sum((pos_i - cg) x (f_i * vec_i) + kappa * f_i * vec_i)

Note on biquad coefficients:
  sim.yaml:168-169 stores Tustin-discretized coefficients for tau = 0.01 s
  computed at Gazebo's 1000 Hz step (T = 0.001 s):
    a = (1.0, -0.904761904761905, 0.0)
    b = (0.0476190476190476, 0.0476190476190476, 0.0)
  These exact official coefficients are preserved verbatim.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PCA9685_RESOLUTION: int = 4096
PCA9685_MAX_COUNT: float = float(PCA9685_RESOLUTION - 1)  # 4095.0
PCA9685_EPS: float = 1.0e-10
NUM_FANS: int = 8

# sim.yaml:13
DEFAULT_CG_M: tuple[float, float, float] = (0.001489, 0.001363, 0.000249)

# sim.yaml:94-157 (fan1..fan8 mounting positions [m] in body frame)
DEFAULT_FAN_POS: tuple[tuple[float, float, float], ...] = (
    (0.045, 0.070, 0.0555),   # fan1
    (0.045, -0.070, 0.0555),  # fan2
    (0.045, -0.070, -0.0555), # fan3
    (0.045, 0.070, -0.0555),  # fan4
    (-0.045, 0.070, -0.0555), # fan5
    (-0.045, 0.070, 0.0555),  # fan6
    (-0.045, -0.070, 0.0555), # fan7
    (-0.045, -0.070, -0.0555),# fan8
)

# sim.yaml:94-157 (fan1..fan8 unit thrust vectors in body frame)
DEFAULT_FAN_VEC: tuple[tuple[float, float, float], ...] = (
    (-0.754180198, -0.414799109, -0.509071634), # fan1
    (-0.754180198, 0.414799109, -0.509071634),  # fan2
    (-0.754180198, 0.414799109, 0.509071634),   # fan3
    (-0.754180198, -0.414799109, 0.509071634),  # fan4
    (0.754180198, -0.414799109, 0.509071634),   # fan5
    (0.754180198, -0.414799109, -0.509071634),  # fan6
    (0.754180198, 0.414799109, -0.509071634),   # fan7
    (0.754180198, 0.414799109, 0.509071634),    # fan8
)

# sim.yaml:97-100
DEFAULT_FAN_FORCE_MAX: float = 0.06
DEFAULT_FAN_STDDEV: float = 0.012
DEFAULT_FAN_K: float = 0.0
DEFAULT_K_PROP: float = 4.082482905
DEFAULT_NOISE_RATIO: float = DEFAULT_FAN_STDDEV / DEFAULT_FAN_FORCE_MAX  # 0.20

# sim.yaml:168-169 (tau = 0.01 s)
DEFAULT_COEFF_A: tuple[float, float, float] = (1.0, -0.904761904761905, 0.0)
DEFAULT_COEFF_B: tuple[float, float, float] = (0.0476190476190476, 0.0476190476190476, 0.0)


@dataclass(frozen=True)
class ThrusterConfig:
    """Configuration for the official JAXA 8-fan thruster plant model."""

    fan_pos: tuple[tuple[float, float, float], ...] = DEFAULT_FAN_POS
    fan_vec: tuple[tuple[float, float, float], ...] = DEFAULT_FAN_VEC
    cg: tuple[float, float, float] = DEFAULT_CG_M
    fan_force_max: float = DEFAULT_FAN_FORCE_MAX
    fan_k: float = DEFAULT_FAN_K
    k_prop: float = DEFAULT_K_PROP
    coeff_a: tuple[float, float, float] = DEFAULT_COEFF_A
    coeff_b: tuple[float, float, float] = DEFAULT_COEFF_B
    quantize_pca9685: bool = True
    noise_enabled: bool = True
    noise_ratio: float = DEFAULT_NOISE_RATIO
    force_scale: float = 1.0
    cg_offset_enabled: bool = True
    n_saturation: int | None = None
    fsm_saturation_cutoff_enabled: bool = False

    def __post_init__(self) -> None:
        if len(self.fan_pos) != NUM_FANS or len(self.fan_vec) != NUM_FANS:
            raise ValueError(f"Expected {NUM_FANS} fans, got {len(self.fan_pos)} pos / {len(self.fan_vec)} vec")
        if abs(self.k_prop) <= PCA9685_EPS:
            raise ValueError(f"k_prop must be non-zero, got {self.k_prop}")
        if abs(self.coeff_a[0]) <= PCA9685_EPS:
            raise ValueError(f"coeff_a[0] must be non-zero, got {self.coeff_a[0]}")
        if self.n_saturation is not None and self.n_saturation <= 0:
            raise ValueError(f"n_saturation must be positive or None, got {self.n_saturation}")


def quantize_pca9685_duty(duty: np.ndarray) -> np.ndarray:
    """Apply PCA9685 12-bit round-half-up quantization matching prop_pca9685.cpp:89-93."""
    duty_arr = np.asarray(duty, dtype=np.float64)
    if not np.all(np.isfinite(duty_arr)):
        raise ValueError(f"duty must be finite, got {duty}")
    duty_c = np.clip(duty_arr, 0.0, 1.0)
    pwm = np.floor(duty_c * PCA9685_MAX_COUNT + 0.5 + PCA9685_EPS).astype(np.int64)
    return pwm.astype(np.float64) / PCA9685_MAX_COUNT


def duty_to_commanded_force(
    duty: np.ndarray,
    *,
    k_prop: float = DEFAULT_K_PROP,
    fan_force_max: float = DEFAULT_FAN_FORCE_MAX,
    force_scale: float = 1.0,
) -> np.ndarray:
    """Map duty cycle [0, 1] to commanded fan thrust [N] matching thr.cpp:248-249."""
    duty_arr = np.asarray(duty, dtype=np.float64)
    if not np.all(np.isfinite(duty_arr)):
        raise ValueError(f"duty must be finite, got {duty}")
    t = duty_arr / k_prop
    return np.minimum(t * t, fan_force_max) * force_scale


class OfficialThrusterPlant:
    """Stateful 8-fan thruster plant matching JAXA int-ball2_simulator."""

    def __init__(self, config: ThrusterConfig | None = None) -> None:
        self.config: ThrusterConfig = config if config is not None else ThrusterConfig()
        self._fan_pos = np.asarray(self.config.fan_pos, dtype=np.float64)
        self._fan_vec = np.asarray(self.config.fan_vec, dtype=np.float64)
        cg = (
            np.asarray(self.config.cg, dtype=np.float64)
            if self.config.cg_offset_enabled
            else np.zeros(3, dtype=np.float64)
        )
        tarm = self._fan_pos - cg[None, :]
        trqv = np.cross(tarm, self._fan_vec)
        dtrq = self.config.fan_k * self._fan_vec
        self._fan_trq_vec = trqv + dtrq

        self._ibuf = np.zeros((NUM_FANS, 2), dtype=np.float64)
        self._obuf = np.zeros((NUM_FANS, 2), dtype=np.float64)
        self._default_rng = np.random.default_rng(0)
        self.n_saturation_triggered: int = 0
        self.last_saturation_triggered: bool = False

    def reset(self) -> None:
        """Reset biquad filter state buffers, default RNG, and saturation counter."""
        self._ibuf.fill(0.0)
        self._obuf.fill(0.0)
        self._default_rng = np.random.default_rng(0)
        self.n_saturation_triggered = 0
        self.last_saturation_triggered = False

    def _biquad_step(self, inp: np.ndarray) -> np.ndarray:
        """Advance the 2nd-order biquad IIR filter matching thr.cpp:307-324."""
        a0, a1, a2 = self.config.coeff_a
        b0, b1, b2 = self.config.coeff_b
        out = (
            b0 * inp
            + b1 * self._ibuf[:, 0]
            + b2 * self._ibuf[:, 1]
            - a1 * self._obuf[:, 0]
            - a2 * self._obuf[:, 1]
        ) / a0
        self._ibuf[:, 1] = self._ibuf[:, 0]
        self._ibuf[:, 0] = inp
        self._obuf[:, 1] = self._obuf[:, 0]
        self._obuf[:, 0] = out
        return out

    def step(
        self,
        duty_8: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance the thruster plant by one substep.

        Args:
            duty_8: Array-like of 8 fan duty cycles in [0, 1].
            rng: Optional numpy Generator for deterministic thrust noise.

        Returns:
            (force_body, torque_body, fan_forces):
              - force_body: (3,) net force in body frame [N].
              - torque_body: (3,) net torque about cg in body frame [N*m].
              - fan_forces: (8,) per-fan realized thrust [N].
        """
        duty = np.asarray(duty_8, dtype=np.float64)
        if duty.shape != (NUM_FANS,):
            raise ValueError(f"duty_8 must have shape ({NUM_FANS},), got {duty.shape}")
        if not np.all(np.isfinite(duty)):
            raise ValueError(f"duty_8 must be finite, got {duty_8}")

        n_sat = (
            self.config.n_saturation
            if self.config.n_saturation is not None
            else (4 if self.config.fsm_saturation_cutoff_enabled else None)
        )
        if n_sat is not None:
            if self.config.fsm_saturation_cutoff_enabled:
                # fsm.cpp:166 checks pwm > pwm_max (1.0); accept >= 1.0 - 1e-12 for clipped commands
                saturated = int(np.count_nonzero(duty >= 1.0 - 1.0e-12))
            else:
                saturated = int(np.count_nonzero(np.clip(duty, 0.0, 1.0) >= 1.0 - 1.0e-12))
            self.last_saturation_triggered = saturated >= n_sat
            if self.last_saturation_triggered:
                self.n_saturation_triggered += 1
        else:
            self.last_saturation_triggered = False

        if self.config.fsm_saturation_cutoff_enabled and self.last_saturation_triggered and n_sat is not None:
            # Exact port of fsm.cpp:163-177: top n_sat fans -> 1.0, remaining -> 0.0
            order = np.argsort(-duty, kind="mergesort")
            duty_c = np.zeros(NUM_FANS, dtype=np.float64)
            duty_c[order[:n_sat]] = 1.0
        else:
            duty_c = np.clip(duty, 0.0, 1.0)

        duty_q = quantize_pca9685_duty(duty_c) if self.config.quantize_pca9685 else duty_c
        f_cmd = duty_to_commanded_force(
            duty_q,
            k_prop=self.config.k_prop,
            fan_force_max=self.config.fan_force_max,
            force_scale=self.config.force_scale,
        )
        f_fltrd = self._biquad_step(f_cmd)

        if self.config.noise_enabled and self.config.noise_ratio > 0.0:
            gen = rng if rng is not None else self._default_rng
            sigma = np.abs(f_fltrd) * self.config.noise_ratio
            fan_forces = f_fltrd + gen.normal(0.0, sigma)
        else:
            fan_forces = f_fltrd.copy()

        force_body = fan_forces @ self._fan_vec
        torque_body = fan_forces @ self._fan_trq_vec
        return force_body, torque_body, fan_forces

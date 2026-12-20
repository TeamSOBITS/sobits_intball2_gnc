#!/usr/bin/env python3
"""JAXA-controller tracking/direct-force/hold logic for ``jaxa_control_node`` (ROS-agnostic).

Drives the ported JAXA position/attitude controllers (``sobits_intball2_gnc_cpp``)
from TF pose, IMU gyro, Guidance's trajectory setpoint, optional direct-force
commands, and the checkpoint hold target.

One control computation per new TF pose (JAXA computes once per navigation
message); between poses the previous command is returned (except when a
safety transition such as ``FREE_DRIFT`` or ``FAULT_STOP`` occurs).
"""
from collections import deque
import math

import numpy as np

from sobits_intball2_gnc.common.dynamics.wrench_envelope import (
    _parse_allocator_params,
    project_force_to_wrench_envelope_with_alpha,
    project_wrench_for_allocator,
    rotate_and_project_force,
    wrench_envelope_halfspaces,
    wrench_usage,
)
from sobits_intball2_gnc.control.controllers.control_mode_manager import (
    ControlMode,
    ControlModeManager,
    DEFAULT_DIRECT_FORCE_TIMEOUT,
    DEFAULT_MAX_FORCE_NORM,
    DEFAULT_STAMP_TOLERANCE,
)
from sobits_intball2_gnc.control.allocators.optimal_thrust_allocator import (
    OptimalThrustAllocator,
)
from sobits_intball2_gnc.control.allocators.thrust_allocator import ThrustAllocator
from sobits_intball2_gnc.control.controllers.delay_predictor import (
    DEFAULT_DELAY_COMPENSATION_S,
    StateDelayPredictor,
    validate_delay_compensation_s,
)
from sobits_intball2_gnc.control.utils.quat_math import quat_rotate

DEFAULT_MASS_KG = 3.216
ZERO3 = [0.0, 0.0, 0.0]
# Velocity EMA's vel_filter_alpha is defined at this period (50 Hz).
EMA_REFERENCE_PERIOD_S = 0.02
DEFAULT_VEL_FILTER_ALPHA = 0.3
DEFAULT_HOLD_LATCH_SPEED = 0.005
DEFAULT_TRAJECTORY_ENVELOPE_PROJECTION = False
DEFAULT_TRAJECTORY_ENVELOPE_RHO = 0.98
DEFAULT_TRAJECTORY_ENVELOPE_TORQUE_RHO = 0.0
DEFAULT_TRAJECTORY_ENVELOPE_ALLOCATOR_AWARE = False
DEFAULT_OPTIMAL_THRUST_ALLOCATION_ENABLED = False
_DIAG_WINDOW_SIZE = 10000


def ema_alpha(alpha_ref, dt, reference_period=EMA_REFERENCE_PERIOD_S):
    """Alpha giving the same decay per ``reference_period`` as ``alpha_ref`` at step ``dt``."""
    return 1.0 - (1.0 - alpha_ref) ** (dt / reference_period)


def _validate_envelope_rho(rho: float) -> float:
    val = float(rho)
    if not np.isfinite(val) or not (0.0 < val <= 1.0):
        raise ValueError(
            "trajectory_envelope_rho must be finite and in (0, 1] (got %r)" % (rho,)
        )
    return val


def _validate_envelope_torque_rho(torque_rho: float, rho: float = None) -> float:
    val = float(torque_rho)
    if not np.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(
            "trajectory_envelope_torque_rho must be finite and in [0, 1] (got %r)"
            % (torque_rho,)
        )
    if rho is not None and val > 0.0 and val > float(rho):
        raise ValueError(
            "trajectory_envelope_torque_rho (%r) must be <= trajectory_envelope_rho (%r)"
            % (val, float(rho))
        )
    return val


class JaxaTrackingController:
    """Unified JAXA position/attitude/direct-force controller (ROS-agnostic).

    Args:
        position_controller, attitude_controller: ``JaxaPositionController`` /
            ``JaxaAttitudeController`` (from ``jaxa_control_params``).
        vel_filter_alpha: EMA weight defined at 50 Hz.
        trajectory_timeout: setpoint older than this [s] counts as ended.
        tf_timeout: TF pose older than this [s] (TF stamp vs. ``t``) gives a zero wrench.
        imu_timeout: optional IMU receive timeout [s]; ``None`` disables timeout check
            (preserving compatibility when callers only pass ``gyro``).
        direct_force_timeout: ``/gnc/direct_force_cmd`` watchdog timeout [s] (default ``0.15``).
        stamp_tolerance: max ``|df_stamp - traj_stamp|`` [s] for ``DIRECT_FORCE`` (default ``0.05``).
        max_force_norm: max allowed ``||f||`` [N] for ``DIRECT_FORCE`` (default ``0.25``).
        hold_latch_speed: speed threshold [m/s] below which decelerating hold latches
            the stationary position (default ``0.005``).
        wrench_envelope: optional ``(H, g)`` 24-facet 6-DoF physical envelope tuple; if ``None``,
            computed lazily from ``ThrustAllocator`` defaults on first projection use.
        trajectory_envelope_projection: when ``True``, project ``TRAJECTORY`` and ``HOLD``
            forces onto the 24-facet physical wrench envelope scaled by
            ``trajectory_envelope_rho`` and freeze the position integrator when
            ``alpha < 1.0`` (default ``False`` for v1.0 bit-for-bit compatibility).
        trajectory_envelope_rho: homothetic envelope scaling factor in ``(0, 1]`` for
            ``TRAJECTORY``/``HOLD`` projection (default ``0.98``).
        delay_compensation_s: Smith-predictor actuation transport delay [s] (default
            ``0.0``). Compensates pure actuation delay (not planner compute latency)
            by rolling state forward over ``[stamp, stamp + tau]`` and advancing the
            translational reference ``(r_ref, v_ref)`` by ``tau`` in lockstep.

    Note:
        Velocity source differs between ROS and headless evaluation: this class
        computes an EMA-filtered finite difference of TF pose (``vel_filter_alpha``,
        default ``0.3`` at 50 Hz, ~2-3 samples of phase lag), whereas the headless
        ``JaxaControlChain`` receives raw rigid-body velocity directly.
    """

    def __init__(
        self,
        position_controller,
        attitude_controller,
        vel_filter_alpha=DEFAULT_VEL_FILTER_ALPHA,
        trajectory_timeout=0.2,
        tf_timeout=1.0,
        *,
        imu_timeout=None,
        direct_force_timeout=DEFAULT_DIRECT_FORCE_TIMEOUT,
        stamp_tolerance=DEFAULT_STAMP_TOLERANCE,
        max_force_norm=DEFAULT_MAX_FORCE_NORM,
        hold_latch_speed=DEFAULT_HOLD_LATCH_SPEED,
        wrench_envelope=None,
        trajectory_envelope_projection=DEFAULT_TRAJECTORY_ENVELOPE_PROJECTION,
        trajectory_envelope_rho=DEFAULT_TRAJECTORY_ENVELOPE_RHO,
        trajectory_envelope_torque_rho=DEFAULT_TRAJECTORY_ENVELOPE_TORQUE_RHO,
        trajectory_envelope_allocator_aware=DEFAULT_TRAJECTORY_ENVELOPE_ALLOCATOR_AWARE,
        allocator_params=None,
        optimal_thrust_allocation_enabled=DEFAULT_OPTIMAL_THRUST_ALLOCATION_ENABLED,
        optimal_thrust_allocator=None,
        mass=DEFAULT_MASS_KG,
        delay_compensation_s=DEFAULT_DELAY_COMPENSATION_S,
    ):
        self._pos = position_controller
        self._att = attitude_controller
        self._alpha_ref = float(vel_filter_alpha)
        self._trajectory_timeout = float(trajectory_timeout)
        self._tf_timeout = float(tf_timeout)
        self._imu_timeout = None if imu_timeout is None else float(imu_timeout)
        self._hold_latch_speed = float(hold_latch_speed)
        self._wrench_envelope = wrench_envelope
        validated_rho = _validate_envelope_rho(trajectory_envelope_rho)
        validated_torque_rho = _validate_envelope_torque_rho(
            trajectory_envelope_torque_rho, validated_rho
        )
        parsed_alloc = (
            _parse_allocator_params(allocator_params)
            if allocator_params is not None
            else None
        )
        if allocator_params is not None and parsed_alloc is None:
            raise ValueError("Invalid allocator_params for JaxaTrackingController")
        alloc_aware = bool(trajectory_envelope_allocator_aware)
        if alloc_aware and parsed_alloc is None:
            raise ValueError(
                "trajectory_envelope_allocator_aware=True requires valid allocator_params"
            )
        self._trajectory_envelope_projection = bool(trajectory_envelope_projection)
        self._trajectory_envelope_rho = validated_rho
        self._trajectory_envelope_torque_rho = validated_torque_rho
        self._trajectory_envelope_allocator_aware = alloc_aware
        self._allocator_params = parsed_alloc
        # IDEA-C4 (Step 1): Optional GNC-side WLS-QP optimal thrust allocator.
        # Default OFF preserves bit-for-bit parity with the existing JAXA fsm path.
        # Note on trajectory_envelope_allocator_aware: when optimal_thrust_allocation_enabled
        # is True, Wp/Wm artificial shrinkage is unnecessary because the WLS-QP allocator
        # exploits the full 24-facet physical wrench envelope; however, an explicitly set
        # trajectory_envelope_allocator_aware parameter still takes precedence here.
        self._optimal_thrust_allocation_enabled = bool(optimal_thrust_allocation_enabled)
        if self._optimal_thrust_allocation_enabled and optimal_thrust_allocator is None:
            self._optimal_allocator = OptimalThrustAllocator()
        else:
            self._optimal_allocator = optimal_thrust_allocator
        self._mode_mgr = ControlModeManager(
            direct_force_timeout=direct_force_timeout,
            stamp_tolerance=stamp_tolerance,
            max_force_norm=max_force_norm,
        )
        self._hold = None
        self._hold_version = 0
        self._version_at_motion_start = None
        self._hold_braking = False
        self._hold_braking_quat = None
        self._last_pos = None
        self._last_stamp = None
        self._vel = np.zeros(3)
        self._force = list(ZERO3)
        self._torque = list(ZERO3)
        self.status = "waiting"
        # True when the last step() computed a new command (new TF pose or a stop).
        self.updated = False
        # Projection diagnostics (populated when trajectory_envelope_projection is enabled).
        self._proj_steps = 0
        self._proj_triggered = 0
        self._last_proj_alpha = 1.0
        self._last_proj_beta = 1.0
        self._max_wrench_usage = 0.0
        self._wrench_usages = deque(maxlen=_DIAG_WINDOW_SIZE)
        # Optimal thrust allocation diagnostics (populated only when enabled).
        self._last_allocation = None
        self._alloc_steps = 0
        self._alloc_saturated_steps = 0
        self._alloc_power_l2_window = deque(maxlen=_DIAG_WINDOW_SIZE)
        self._alloc_power_l2_max = 0.0
        self._alloc_force_err_max = 0.0
        self._alloc_torque_err_max = 0.0
        # Independent optional upgrades (all default OFF for bit-for-bit parity).
        mass_kg = float(mass)
        if isinstance(mass, bool) or not math.isfinite(mass_kg) or mass_kg <= 0.0:
            raise ValueError("mass must be finite and > 0 (got %r)" % (mass,))
        delay_s = validate_delay_compensation_s(delay_compensation_s)
        self._mass = mass_kg
        self._delay_compensation_s = delay_s
        self._delay_predictor = (
            StateDelayPredictor(delay_s=delay_s) if delay_s > 0.0 else None
        )
        self._prev_applied_accel_world = np.zeros(3, dtype=float)

    def _get_wrench_envelope(self):
        if self._wrench_envelope is None:
            alloc = ThrustAllocator()
            self._wrench_envelope = wrench_envelope_halfspaces(alloc.A, alloc.fj_max)
        return self._wrench_envelope

    def _set_pos_freeze_integral(self, freeze: bool) -> None:
        setter = getattr(self._pos, "set_freeze_integral", None)
        if setter is not None:
            setter(bool(freeze))

    @property
    def mass(self) -> float:
        return self._mass

    @property
    def trajectory_envelope_projection(self) -> bool:
        return self._trajectory_envelope_projection

    @property
    def trajectory_envelope_rho(self) -> float:
        return self._trajectory_envelope_rho

    @property
    def trajectory_envelope_torque_rho(self) -> float:
        return self._trajectory_envelope_torque_rho

    @property
    def trajectory_envelope_allocator_aware(self) -> bool:
        return self._trajectory_envelope_allocator_aware

    def set_trajectory_envelope_projection(
        self,
        enabled: bool,
        rho: float = None,
        torque_rho: float = None,
        allocator_aware: bool = None,
    ) -> None:
        """Dynamically toggle ``TRAJECTORY``/``HOLD`` 24-facet envelope projection."""
        new_enabled = bool(enabled)
        new_rho = (
            _validate_envelope_rho(rho)
            if rho is not None
            else self._trajectory_envelope_rho
        )
        new_torque_rho = _validate_envelope_torque_rho(
            self._trajectory_envelope_torque_rho if torque_rho is None else torque_rho,
            new_rho,
        )
        new_alloc_aware = (
            self._trajectory_envelope_allocator_aware
            if allocator_aware is None
            else bool(allocator_aware)
        )
        if new_alloc_aware and self._allocator_params is None:
            raise ValueError(
                "trajectory_envelope_allocator_aware=True requires valid allocator_params"
            )
        self._trajectory_envelope_rho = new_rho
        self._trajectory_envelope_torque_rho = new_torque_rho
        self._trajectory_envelope_allocator_aware = new_alloc_aware
        self._trajectory_envelope_projection = new_enabled
        if not self._trajectory_envelope_projection:
            self._set_pos_freeze_integral(False)

    def reset_projection_diagnostics(self) -> None:
        self._proj_steps = 0
        self._proj_triggered = 0
        self._last_proj_alpha = 1.0
        self._last_proj_beta = 1.0
        self._max_wrench_usage = 0.0
        self._wrench_usages.clear()

    def projection_diagnostics(self) -> dict:
        """Return projection trigger count/rate and physical envelope usage summary."""
        rate = (
            float(self._proj_triggered) / float(self._proj_steps)
            if self._proj_steps > 0
            else 0.0
        )
        p95 = (
            float(np.percentile(np.asarray(self._wrench_usages, dtype=float), 95))
            if self._wrench_usages
            else 0.0
        )
        return {
            "proj_steps": int(self._proj_steps),
            "proj_triggered": int(self._proj_triggered),
            "proj_rate": rate,
            "last_alpha": float(self._last_proj_alpha),
            "last_beta": float(self._last_proj_beta),
            "wrench_usage_max": float(self._max_wrench_usage),
            "wrench_usage_p95": p95,
        }

    @property
    def optimal_thrust_allocation_enabled(self) -> bool:
        return self._optimal_thrust_allocation_enabled

    @property
    def optimal_thrust_allocator(self):
        return self._optimal_allocator

    @property
    def last_allocation(self):
        return self._last_allocation

    def _run_optimal_allocation(self) -> None:
        if not self._optimal_thrust_allocation_enabled:
            return
        if self._optimal_allocator is None:
            self._optimal_allocator = OptimalThrustAllocator()
        res = self._optimal_allocator.allocate(self._force, self._torque)
        self._last_allocation = res
        self._alloc_steps += 1
        if res.saturated:
            self._alloc_saturated_steps += 1
        self._alloc_power_l2_window.append(res.power_l2)
        if res.power_l2 > self._alloc_power_l2_max:
            self._alloc_power_l2_max = res.power_l2
        f_err = float(np.linalg.norm(res.wrench_error[:3]))
        t_err = float(np.linalg.norm(res.wrench_error[3:]))
        if f_err > self._alloc_force_err_max:
            self._alloc_force_err_max = f_err
        if t_err > self._alloc_torque_err_max:
            self._alloc_torque_err_max = t_err

    def reset_allocation_diagnostics(self) -> None:
        self._alloc_steps = 0
        self._alloc_saturated_steps = 0
        self._alloc_power_l2_window.clear()
        self._alloc_power_l2_max = 0.0
        self._alloc_force_err_max = 0.0
        self._alloc_torque_err_max = 0.0

    def allocation_diagnostics(self) -> dict:
        """Return optimal thrust allocation saturation/power/error diagnostics."""
        sat_rate = (
            float(self._alloc_saturated_steps) / float(self._alloc_steps)
            if self._alloc_steps > 0
            else 0.0
        )
        mean_power = (
            float(np.mean(np.asarray(self._alloc_power_l2_window, dtype=float)))
            if self._alloc_power_l2_window
            else 0.0
        )
        last = self._last_allocation
        return {
            "alloc_steps": int(self._alloc_steps),
            "alloc_saturated_steps": int(self._alloc_saturated_steps),
            "alloc_sat_rate": sat_rate,
            "power_l2_mean": mean_power,
            "power_l2_max": float(self._alloc_power_l2_max),
            "wrench_error_force_max": float(self._alloc_force_err_max),
            "wrench_error_torque_max": float(self._alloc_torque_err_max),
            "last_power_l2": float(last.power_l2) if last is not None else 0.0,
            "last_saturated": bool(last.saturated) if last is not None else False,
            "last_iterations": int(last.iterations) if last is not None else 0,
        }

    @property
    def attitude_controller(self):
        return self._att

    def set_attitude_controller(self, attitude_controller) -> None:
        self._att = attitude_controller

    @property
    def delay_compensation_s(self) -> float:
        return self._delay_compensation_s

    def set_delay_compensation(self, delay_s: float) -> None:
        val = validate_delay_compensation_s(delay_s)
        self._delay_compensation_s = val
        if val > 0.0:
            if self._delay_predictor is None:
                self._delay_predictor = StateDelayPredictor(delay_s=val)
            else:
                self._delay_predictor.set_delay_s(val)
        else:
            if self._delay_predictor is not None:
                self._delay_predictor.reset()
                self._delay_predictor.set_delay_s(0.0)

    def delay_predictor_diagnostics(self) -> dict:
        if self._delay_predictor is not None:
            return self._delay_predictor.diagnostics()
        return {
            "delay_s": float(self._delay_compensation_s),
            "buffer_len": 0,
            "predict_count": 0,
            "max_pos_shift": 0.0,
            "max_vel_shift": 0.0,
        }

    def _reset_delay(self, *, reset_delay: bool = True) -> None:
        if reset_delay and self._delay_predictor is not None:
            self._delay_predictor.reset()
        self._prev_applied_accel_world = np.zeros(3, dtype=float)

    def _record_applied_accel(self, stamp: float, quat) -> None:
        """Record post-saturation world-frame acceleration for DelayPredictor."""
        if self._delay_predictor is None or self._delay_compensation_s <= 0.0:
            return
        if self._optimal_thrust_allocation_enabled and self._last_allocation is not None:
            f_applied = self._last_allocation.wrench_achieved[:3]
        else:
            f_applied = self._force
        a_world = quat_rotate(quat, f_applied) / self._mass
        self._prev_applied_accel_world = a_world
        self._delay_predictor.record(stamp, a_world)

    @property
    def mode(self) -> ControlMode:
        return self._mode_mgr.mode

    @property
    def mode_manager(self) -> ControlModeManager:
        return self._mode_mgr

    @property
    def trajectory_active(self) -> bool:
        return self._mode_mgr.mode in (ControlMode.TRAJECTORY, ControlMode.DIRECT_FORCE)

    @property
    def hold_braking(self) -> bool:
        return self._hold_braking

    @property
    def hold_target(self):
        return self._hold

    @property
    def velocity(self):
        return self._vel.tolist()

    def set_checkpoints(self, poses):
        """``[(pos, quat), ...]``: hold the first; empty -> hold the next pose seen."""
        self._hold = (list(poses[0][0]), list(poses[0][1])) if poses else None
        self._hold_version += 1
        self._hold_braking = False
        self._hold_braking_quat = None
        self._pos.reset()

    def release(self):
        """Forget all tracking state when control resumes after being cut off (free drift).

        The next ``step`` holds the pose it first sees, with a fresh integrator and velocity
        estimate, instead of pulling back toward a target left from before the cut-off.
        """
        self._pos.reset()
        self._mode_mgr.reset()
        self._hold = None
        self._hold_version += 1
        self._version_at_motion_start = None
        self._hold_braking = False
        self._hold_braking_quat = None
        self._last_pos = self._last_stamp = None
        self._vel = np.zeros(3)
        self._force, self._torque = list(ZERO3), list(ZERO3)
        self._last_allocation = None
        self._reset_delay(reset_delay=True)
        self.updated = False

    def step(
        self,
        t,
        pose,
        gyro,
        setpoint,
        setpoint_t,
        *,
        setpoint_stamp=None,
        setpoint_stamp_ns=None,
        direct_force=None,
        direct_force_t=None,
        direct_force_stamp=None,
        direct_force_stamp_ns=None,
        free_drift=False,
        imu_t=None,
    ):
        """Returns ``(force_body, torque_body)``.

        ``pose`` is ``(pos, quat, stamp)`` or None; ``setpoint`` has ``p_des``/
        ``v_des``/``a_des``/``q_des``/``omega_des`` (``q_des`` body frame for omega)
        or is None; ``setpoint_t`` is when it arrived on the ``t`` clock.
        """
        tf_missing = pose is None
        tf_stale = (not tf_missing) and (float(t) - float(pose[2]) > self._tf_timeout)
        tf_ok = not tf_missing and not tf_stale

        imu_missing = gyro is None
        imu_stale = (
            not imu_missing
            and self._imu_timeout is not None
            and imu_t is not None
            and (float(t) - float(imu_t) > self._imu_timeout)
        )
        imu_ok = not imu_missing and not imu_stale

        traj_live = (
            setpoint is not None
            and setpoint_t is not None
            and (0.0 <= float(t) - float(setpoint_t) <= self._trajectory_timeout)
        )

        # Evaluate FREE_DRIFT / FAULT_STOP before the same-TF-stamp short-circuit
        # so safety stops take effect immediately even between TF frames.
        if free_drift or not (tf_ok and imu_ok):
            decision = self._mode_mgr.evaluate(
                float(t),
                free_drift=free_drift,
                tf_ok=tf_ok,
                imu_ok=imu_ok,
                traj_live=traj_live,
                traj_stamp=setpoint_stamp,
                traj_stamp_ns=setpoint_stamp_ns,
                direct_force=direct_force,
                direct_force_t=direct_force_t,
                direct_force_stamp=direct_force_stamp,
                direct_force_stamp_ns=direct_force_stamp_ns,
            )
            if decision.mode == ControlMode.FREE_DRIFT:
                self.status = "free_drift"
            elif tf_missing:
                self.status = "stopped (no TF)"
            elif tf_stale:
                self.status = "stopped (TF stale)"
            elif imu_missing:
                self.status = "stopped (no IMU)"
            else:
                self.status = "stopped (IMU stale)"
            self._last_pos = None
            self._vel = np.zeros(3)
            self._hold = None
            self._hold_braking = False
            self._hold_braking_quat = None
            self._reset_delay(reset_delay=True)
            self.updated = self._force != ZERO3 or self._torque != ZERO3
            self._force, self._torque = list(ZERO3), list(ZERO3)
            if self._optimal_thrust_allocation_enabled:
                self._run_optimal_allocation()
            return self._force, self._torque

        pos, quat, stamp = (
            np.asarray(pose[0], dtype=float),
            list(pose[1]),
            float(pose[2]),
        )
        # Do not short-circuit on an unchanged/rewound TF stamp if DIRECT_FORCE's
        # watchdog has expired or sim time has rewound, so ControlModeManager's
        # timeout and clock-reset guards always run promptly.
        df_age = None if direct_force_t is None else (float(t) - float(direct_force_t))
        df_watchdog_or_rewind = (
            self._mode_mgr.mode == ControlMode.DIRECT_FORCE
            and (
                df_age is None
                or not np.isfinite(df_age)
                or df_age < 0.0
                or df_age > self._mode_mgr.direct_force_timeout
            )
        )
        stamp_rewound = (
            self._last_stamp is not None and (stamp - self._last_stamp) < -1e-9
        )
        if (
            not df_watchdog_or_rewind
            and not stamp_rewound
            and self._last_stamp is not None
            and stamp - self._last_stamp <= 1e-9
            and self._last_pos is not None
        ):
            self.updated = False
            return self._force, self._torque

        if stamp_rewound:
            self._vel = np.zeros(3)
            self._reset_delay(reset_delay=True)
        elif self._last_pos is not None and self._last_stamp is not None:
            # ROS TF velocity is EMA-filtered finite difference (vs raw velocity
            # in headless JaxaControlChain).
            dt = stamp - self._last_stamp
            if dt > 1e-9:
                a = ema_alpha(self._alpha_ref, dt)
                self._vel = a * (pos - self._last_pos) / dt + (1.0 - a) * self._vel
        self._last_pos, self._last_stamp = pos, stamp

        decision = self._mode_mgr.evaluate(
            float(t),
            free_drift=False,
            tf_ok=True,
            imu_ok=True,
            traj_live=traj_live,
            traj_stamp=setpoint_stamp,
            traj_stamp_ns=setpoint_stamp_ns,
            direct_force=direct_force,
            direct_force_t=direct_force_t,
            direct_force_stamp=direct_force_stamp,
            direct_force_stamp_ns=direct_force_stamp_ns,
        )

        was_active_motion = decision.prev_mode in (
            ControlMode.TRAJECTORY,
            ControlMode.DIRECT_FORCE,
        )
        is_active_motion = decision.mode in (
            ControlMode.TRAJECTORY,
            ControlMode.DIRECT_FORCE,
        )

        # Entering active motion from HOLD/FAULT_STOP/FREE_DRIFT: clear stale hold target.
        if is_active_motion and not was_active_motion:
            self._hold = None
            self._version_at_motion_start = self._hold_version
            self._hold_braking = False
            self._hold_braking_quat = None

        # Falling edge: both topics stopped -> decelerate first, then latch stationary pose.
        if decision.mode == ControlMode.HOLD and was_active_motion:
            if self._hold_version == self._version_at_motion_start:
                if float(np.linalg.norm(self._vel)) > self._hold_latch_speed:
                    self._hold = None
                    self._hold_braking = True
                    self._hold_braking_quat = list(quat)
                else:
                    self._hold = (pos.tolist(), list(quat))
                    self._hold_braking = False
                    self._hold_braking_quat = None

        if decision.needs_pos_reset:
            self._pos.reset()
            self._reset_delay(reset_delay=False)

        if decision.mode == ControlMode.DIRECT_FORCE:
            q_ref = setpoint["q_des"] or quat
            w_ref = setpoint["omega_des"] or ZERO3
            self._torque = self._att.torque_command(
                quat, list(gyro), list(q_ref), list(w_ref)
            )
            H, g = self._get_wrench_envelope()
            self._force = rotate_and_project_force(
                decision.direct_force, quat, self._torque, H, g
            ).tolist()
            if self._optimal_thrust_allocation_enabled:
                self._run_optimal_allocation()
            self._record_applied_accel(stamp, quat)
            self.status = "direct_force"
            self.updated = True
            return self._force, self._torque

        if decision.mode == ControlMode.TRAJECTORY:
            r_ref = setpoint["p_des"]
            v_ref = setpoint["v_des"]
            a_ref = setpoint["a_des"]
            q_ref = setpoint["q_des"] or quat
            w_ref = setpoint["omega_des"] or ZERO3
            self.status = "tracking"
        else:
            # ControlMode.HOLD
            if self._hold_braking:
                if float(np.linalg.norm(self._vel)) <= self._hold_latch_speed:
                    # Vehicle decelerated to rest: latch stationary pose now.
                    self._hold = (pos.tolist(), list(quat))
                    self._hold_braking = False
                    self._hold_braking_quat = None
                    self._pos.reset()
                    (r_ref, q_ref), v_ref, a_ref, w_ref = self._hold, ZERO3, ZERO3, ZERO3
                else:
                    # Pure velocity damping without pulling back to falling-edge position.
                    self._pos.reset()
                    r_ref = pos.tolist()
                    q_ref = self._hold_braking_quat or quat
                    v_ref, a_ref, w_ref = ZERO3, ZERO3, ZERO3
            else:
                if self._hold is None:
                    self._hold = (pos.tolist(), list(quat))
                (r_ref, q_ref), v_ref, a_ref, w_ref = self._hold, ZERO3, ZERO3, ZERO3
            self.status = "holding"

        if self._delay_predictor is not None and self._delay_compensation_s > 0.0:
            # Smith-predictor roll-forward over actuation delay tau = delay_compensation_s:
            # advance both predicted state (pos_ctrl, vel_ctrl) and translational
            # reference (r_ref_eff, v_ref_eff) by tau so constant-velocity tracking
            # incurs zero steady-state v_ref * tau lag.
            pos_ctrl, vel_ctrl = self._delay_predictor.predict(stamp, pos, self._vel)
            tau = self._delay_compensation_s
            r_ref_arr = np.asarray(r_ref, dtype=float)
            v_ref_arr = np.asarray(v_ref, dtype=float)
            a_ref_arr = np.asarray(a_ref, dtype=float)
            r_ref_eff = (r_ref_arr + v_ref_arr * tau + 0.5 * a_ref_arr * (tau ** 2)).tolist()
            v_ref_eff = (v_ref_arr + a_ref_arr * tau).tolist()
        else:
            pos_ctrl, vel_ctrl = pos, self._vel
            r_ref_eff, v_ref_eff = r_ref, v_ref

        self._force = self._pos.force_command(
            stamp,
            pos_ctrl.tolist(),
            vel_ctrl.tolist(),
            quat,
            list(r_ref_eff),
            list(v_ref_eff),
            list(a_ref),
        )
        self._torque = self._att.torque_command(
            quat, list(gyro), list(q_ref), list(w_ref)
        )
        if self._trajectory_envelope_projection:
            H, g = self._get_wrench_envelope()
            if (
                self._trajectory_envelope_torque_rho > 0.0
                or self._trajectory_envelope_allocator_aware
            ):
                f_proj, tau_proj, alpha, beta = project_wrench_for_allocator(
                    self._force,
                    self._torque,
                    H,
                    g,
                    rho_ctl=self._trajectory_envelope_rho,
                    torque_rho=self._trajectory_envelope_torque_rho,
                    allocator_aware=self._trajectory_envelope_allocator_aware,
                    allocator_params=self._allocator_params,
                )
                self._force = f_proj.tolist()
                self._torque = tau_proj.tolist()
            else:
                f_proj, alpha = project_force_to_wrench_envelope_with_alpha(
                    self._force,
                    self._torque,
                    H,
                    g * self._trajectory_envelope_rho,
                )
                self._force = f_proj.tolist()
                beta = 1.0
            saturated = alpha < 1.0 - 1e-12
            self._set_pos_freeze_integral(saturated)
            self._proj_steps += 1
            if saturated:
                self._proj_triggered += 1
            self._last_proj_alpha = float(alpha)
            self._last_proj_beta = float(beta)
            usage = float(
                wrench_usage(
                    H,
                    g,
                    np.concatenate(
                        [f_proj, np.asarray(self._torque, dtype=float)]
                    ),
                )
            )
            self._wrench_usages.append(usage)
            if usage > self._max_wrench_usage:
                self._max_wrench_usage = usage
        if self._optimal_thrust_allocation_enabled:
            self._run_optimal_allocation()
        self._record_applied_accel(stamp, quat)
        self.updated = True
        return self._force, self._torque

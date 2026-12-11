#!/usr/bin/env python3
"""JAXA-controller tracking/direct-force/hold logic for ``jaxa_control_node`` (ROS-agnostic).

Drives the ported JAXA position/attitude controllers (``sobits_intball2_gnc_cpp``)
from TF pose, IMU gyro, Guidance's trajectory setpoint, optional direct-force
commands, and the checkpoint hold target.

One control computation per new TF pose (JAXA computes once per navigation
message); between poses the previous command is returned (except when a
safety transition such as ``FREE_DRIFT`` or ``FAULT_STOP`` occurs).
"""
import numpy as np

from sobits_intball2_gnc.common.dynamics.wrench_envelope import (
    rotate_and_project_force,
    wrench_envelope_halfspaces,
)
from sobits_intball2_gnc.control.utils.control_mode_manager import (
    ControlMode,
    ControlModeManager,
    DEFAULT_DIRECT_FORCE_TIMEOUT,
    DEFAULT_MAX_FORCE_NORM,
    DEFAULT_STAMP_TOLERANCE,
)
from sobits_intball2_gnc.control.utils.thrust_allocator import ThrustAllocator

ZERO3 = [0.0, 0.0, 0.0]
# Velocity EMA's vel_filter_alpha is defined at this period (50 Hz).
EMA_REFERENCE_PERIOD_S = 0.02
DEFAULT_VEL_FILTER_ALPHA = 0.3
DEFAULT_HOLD_LATCH_SPEED = 0.005


def ema_alpha(alpha_ref, dt, reference_period=EMA_REFERENCE_PERIOD_S):
    """Alpha giving the same decay per ``reference_period`` as ``alpha_ref`` at step ``dt``."""
    return 1.0 - (1.0 - alpha_ref) ** (dt / reference_period)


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
        wrench_envelope: optional ``(H, g)`` 24-facet 6-DoF envelope tuple; if ``None``,
            computed lazily from ``ThrustAllocator`` defaults on first ``DIRECT_FORCE`` use.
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
    ):
        self._pos = position_controller
        self._att = attitude_controller
        self._alpha_ref = float(vel_filter_alpha)
        self._trajectory_timeout = float(trajectory_timeout)
        self._tf_timeout = float(tf_timeout)
        self._imu_timeout = None if imu_timeout is None else float(imu_timeout)
        self._hold_latch_speed = float(hold_latch_speed)
        self._wrench_envelope = wrench_envelope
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

    def _get_wrench_envelope(self):
        if self._wrench_envelope is None:
            alloc = ThrustAllocator()
            self._wrench_envelope = wrench_envelope_halfspaces(alloc.A, alloc.fj_max)
        return self._wrench_envelope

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
            self.updated = self._force != ZERO3 or self._torque != ZERO3
            self._force, self._torque = list(ZERO3), list(ZERO3)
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
                or df_age > self._mode_mgr._direct_force_timeout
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
        elif self._last_pos is not None and self._last_stamp is not None:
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

        self._force = self._pos.force_command(
            stamp,
            pos.tolist(),
            self._vel.tolist(),
            quat,
            list(r_ref),
            list(v_ref),
            list(a_ref),
        )
        self._torque = self._att.torque_command(
            quat, list(gyro), list(q_ref), list(w_ref)
        )
        self.updated = True
        return self._force, self._torque

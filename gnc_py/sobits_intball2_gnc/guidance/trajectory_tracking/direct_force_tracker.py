#!/usr/bin/env python3
"""Reusable direct-force tracker for 10 Hz sampling/MPC planners (ROS-agnostic).

Wraps a local direct-force planner (such as :class:`DialMpcLocalPlanner`) with:
- 10 Hz asynchronous solve worker thread (or deterministic synchronous mode
  when ``async_solve=False`` for unit tests and offline verification).
- 50 Hz analytic zero-order-hold (ZOH) trajectory & acceleration interpolation.
- Low-gain clamped disturbance observer estimating residual world force.
- Emergency brake fallback on solver failure, solver timeout, collision hazard,
  or stale sensor/TF state.
- ``solve_age > stale_timeout_s`` (default ``0.30`` s) direct-force suppression
  so the control node safely falls back to trajectory tracking or decelerated hold.
- Attitude reference generation following :mod:`attitude_reference` conventions
  with an extensible internal hook for future ``look_at`` support; ``look_at``
  is explicitly rejected during initialization in the current release.
"""
from collections import deque
from dataclasses import dataclass, field
import inspect
import math
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from sobits_intball2_gnc.guidance.planners.common.local_plan import LocalPlanError
from sobits_intball2_gnc.guidance.utils.attitude_reference import (
    compute_q_des,
    resolve_attitude_mode,
)

_ZERO3 = np.zeros(3, dtype=float)
DEFAULT_SOLVE_PERIOD_S = 0.10
DEFAULT_STALE_TIMEOUT_S = 0.80
DEFAULT_DIST_OBS_GAIN = 0.5
DEFAULT_DIST_EST_MAX_N = 0.015
DEFAULT_BRAKE_FALLBACK_GAIN = 1.0
DEFAULT_MAX_FORCE_NORM_N = 0.245
DEFAULT_GOAL_FACING_HOLD_M = 0.30
DEFAULT_ATT_RATE_LIMIT_DEG_S = 18.0
DEFAULT_ATT_VEL_LPF_TAU_S = 0.50
DEFAULT_ATT_RATE_MIN_SCALE = 0.35
DEFAULT_ATT_SPEED_THRESHOLD = 0.02
DEFAULT_GOAL_TOLERANCE_M = 0.08
DEFAULT_GOAL_SPEED_TOLERANCE_MPS = 0.02
DEFAULT_INPUT_ENVELOPE_SAFETY = 0.70
DEFAULT_DIST_ENVELOPE_CAP = 0.90
# JAXA attitude PD gains (gnc_py/config/jaxa_control.yaml) for 6-DoF coupled torque estimation
_JAXA_INERTIA_DIAG = 0.0136
_JAXA_ATT_KP = 2.6181
_JAXA_ATT_KD = 3.2361


@dataclass(frozen=True)
class DirectForcePlan:
    """One 10 Hz direct-force planner rollout."""

    p_seq: np.ndarray
    v_seq: np.ndarray
    a_seq: np.ndarray
    dt: float
    t_solve: float
    collided: bool = False
    info: Dict[str, Any] = field(default_factory=dict)
    sfc_halfspaces: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
    sfc_version: Optional[int] = None


@dataclass(frozen=True)
class DirectForceCommand:
    """Single 50 Hz command produced by :class:`DirectForceTracker`."""

    p_des: np.ndarray
    v_des: np.ndarray
    a_des: np.ndarray
    q_des: np.ndarray
    omega_des: np.ndarray
    alpha_des: np.ndarray
    f_req_world: Optional[np.ndarray]
    solve_age: float
    emergency_braking: bool
    finished: bool


def _project_world_force(
    f_world: np.ndarray,
    quat: np.ndarray,
    H_body_force: Optional[np.ndarray],
    h_body: Optional[np.ndarray],
    scale: float = 1.0,
) -> np.ndarray:
    """Direction-preserving radial projection of ``f_world`` into ``H_f @ R^T @ f <= scale * h``."""
    f = np.asarray(f_world, dtype=float)
    if not np.all(np.isfinite(f)):
        return _ZERO3.copy()
    if H_body_force is None or h_body is None or len(h_body) == 0:
        return f.copy()
    q = np.asarray(quat, dtype=float).reshape(4)
    nq = float(np.linalg.norm(q))
    if not np.isfinite(nq) or nq < 1e-12:
        return _ZERO3.copy()
    R = Rotation.from_quat(q / nq).as_matrix()
    H_w = H_body_force @ R.T
    h_s = h_body * float(scale)
    dots = H_w @ f
    pos = h_s > 1e-12
    if np.any((~pos) & (dots > h_s)):
        return _ZERO3.copy()
    ratios = np.where(pos, dots / np.where(pos, h_s, 1.0), 0.0)
    max_ratio = float(np.max(ratios))
    if max_ratio > 1.0:
        return f / (max_ratio * (1.0 + 1e-12))
    return f.copy()


def _clamp_force_norm(f_world: np.ndarray, max_norm: float) -> np.ndarray:
    if max_norm <= 0.0 or not np.isfinite(max_norm):
        return _ZERO3.copy()
    nrm = float(np.linalg.norm(f_world))
    if not np.isfinite(nrm):
        return _ZERO3.copy()
    if nrm > max_norm:
        return f_world * (max_norm / nrm)
    return f_world


def _body_angular_rate(q_prev: np.ndarray, q_curr: np.ndarray, dt: float, max_rate: float) -> np.ndarray:
    if dt <= 1e-6:
        return _ZERO3.copy()
    dq = Rotation.from_quat(q_prev).inv() * Rotation.from_quat(q_curr)
    omega = dq.as_rotvec() / float(dt)
    nrm = float(np.linalg.norm(omega))
    if not np.isfinite(nrm):
        return _ZERO3.copy()
    if nrm > max_rate > 0.0:
        omega = omega * (max_rate / nrm)
    return omega


def _callable_accepts_kwarg(fn: Any, kwarg_name: str) -> bool:
    if not callable(fn):
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kwarg_name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def estimate_attitude_pd_torque(
    quat: np.ndarray,
    omega_body: np.ndarray,
    q_des: np.ndarray,
    omega_des_body: Optional[np.ndarray] = None,
    *,
    inertia_diag: float = _JAXA_INERTIA_DIAG,
    kp: float = _JAXA_ATT_KP,
    kd: float = _JAXA_ATT_KD,
) -> np.ndarray:
    """Estimate body-frame attitude PD torque matching ``JaxaAttitudeController``."""
    q = np.asarray(quat, dtype=float).reshape(4)
    qd = np.asarray(q_des, dtype=float).reshape(4)
    w = np.asarray(omega_body, dtype=float).reshape(3)
    wd = _ZERO3 if omega_des_body is None else np.asarray(omega_des_body, dtype=float).reshape(3)
    nq = float(np.linalg.norm(q))
    nqd = float(np.linalg.norm(qd))
    if not (
        np.all(np.isfinite(q))
        and np.all(np.isfinite(qd))
        and np.all(np.isfinite(w))
        and np.all(np.isfinite(wd))
        and nq > 1e-12
        and nqd > 1e-12
    ):
        return _ZERO3.copy()
    q_err = (Rotation.from_quat(q / nq).inv() * Rotation.from_quat(qd / nqd)).as_quat()
    if q_err[3] < 0.0:
        q_err = -q_err
    return float(inertia_diag) * (2.0 * float(kp) * q_err[:3] + float(kd) * (wd - w))


class DirectForceTracker:
    """10 Hz async/sync direct-force planner wrapper with 50 Hz ZOH output.

    Exposes the same ``sample(t) -> (p, v, a, q)`` interface as trajectory trackers
    for :class:`GuidanceExecutor`, plus ``supports_direct_force = True``,
    ``last_direct_force``, ``last_solve_age``, and ``step(...)`` for deterministic
    synchronous evaluation.
    """

    supports_direct_force = True

    def __init__(
        self,
        p0,
        p_target,
        pose_fn: Optional[Callable[[], Any]],
        tf_fresh_fn: Optional[Callable[[Any], bool]],
        q0,
        planner: Any,
        *,
        obstacle_map: Any = None,
        velocity_fn: Optional[Callable[[], Any]] = None,
        angular_velocity_fn: Optional[Callable[[], Any]] = None,
        wrench_envelope: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        mass: float = 3.216,
        forward_axis=(1.0, 0.0, 0.0),
        attitude_mode: str = "face_travel",
        look_at_target_fn: Optional[Callable[[], Optional[np.ndarray]]] = None,
        solve_period: float = DEFAULT_SOLVE_PERIOD_S,
        stale_timeout_s: float = DEFAULT_STALE_TIMEOUT_S,
        async_solve: bool = True,
        goal_facing_hold_m: float = DEFAULT_GOAL_FACING_HOLD_M,
        path_facing_max_rate_deg: float = DEFAULT_ATT_RATE_LIMIT_DEG_S,
        att_vel_lpf_tau_s: float = DEFAULT_ATT_VEL_LPF_TAU_S,
        att_rate_min_scale: float = DEFAULT_ATT_RATE_MIN_SCALE,
        v_ref_scale_mps: float = 0.24,
        dist_obs_gain: float = DEFAULT_DIST_OBS_GAIN,
        dist_est_max_n: float = DEFAULT_DIST_EST_MAX_N,
        brake_fallback_gain: float = DEFAULT_BRAKE_FALLBACK_GAIN,
        outer_envelope_scale: float = 1.0,
        input_envelope_safety: float = DEFAULT_INPUT_ENVELOPE_SAFETY,
        dist_envelope_cap: float = DEFAULT_DIST_ENVELOPE_CAP,
        max_torque_deduction_ratio: Optional[float] = None,
        min_residual_ratio: float = 0.0,
        max_force_norm_n: float = DEFAULT_MAX_FORCE_NORM_N,
        goal_tolerance_m: float = DEFAULT_GOAL_TOLERANCE_M,
        goal_speed_tolerance_mps: float = DEFAULT_GOAL_SPEED_TOLERANCE_MPS,
    ) -> None:
        resolved_mode = resolve_attitude_mode(attitude_mode)
        if resolved_mode == "look_at":
            raise ValueError(
                "DirectForceTracker does not support attitude_mode='look_at' yet; "
                "use 'face_travel' or 'fixed'"
            )
        if solve_period <= 0.0:
            raise ValueError("solve_period must be positive")
        if stale_timeout_s <= 0.0:
            raise ValueError("stale_timeout_s must be positive")
        if mass <= 0.0 or not np.isfinite(mass):
            raise ValueError("mass must be finite and positive")
        if path_facing_max_rate_deg <= 0.0:
            raise ValueError("path_facing_max_rate_deg must be positive")
        if max_force_norm_n <= 0.0 or not np.isfinite(max_force_norm_n):
            raise ValueError("max_force_norm_n must be finite and positive")

        self._p0 = np.asarray(p0, dtype=float).reshape(3)
        self._goal = np.asarray(p_target, dtype=float).reshape(3)
        self._pose_fn = pose_fn
        self._tf_fresh_fn = tf_fresh_fn
        self._velocity_fn = velocity_fn
        self._angular_velocity_fn = angular_velocity_fn
        self._planner = planner
        self._map = obstacle_map
        self._mass = float(mass)
        self._forward_axis = np.asarray(forward_axis, dtype=float).reshape(3)
        self._attitude_mode = resolved_mode
        self._look_at_target_fn = look_at_target_fn
        self._solve_period = float(solve_period)
        self._stale_timeout_s = float(stale_timeout_s)
        self._async = bool(async_solve)
        self._hold_m = float(goal_facing_hold_m)
        self._max_rate_rad = math.radians(float(path_facing_max_rate_deg))
        self._att_vel_lpf_tau_s = float(att_vel_lpf_tau_s)
        self._att_rate_min_scale = float(att_rate_min_scale)
        self._v_ref_scale_mps = max(1e-6, float(v_ref_scale_mps))
        self._dist_obs_gain = float(dist_obs_gain)
        self._dist_est_max_n = float(dist_est_max_n)
        self._brake_gain = float(brake_fallback_gain)
        if input_envelope_safety <= 0.0 or not np.isfinite(input_envelope_safety):
            raise ValueError("input_envelope_safety must be finite and positive")
        if dist_envelope_cap <= 0.0 or not np.isfinite(dist_envelope_cap):
            raise ValueError("dist_envelope_cap must be finite and positive")
        if max_torque_deduction_ratio is not None and (
            max_torque_deduction_ratio < 0.0 or not np.isfinite(max_torque_deduction_ratio)
        ):
            raise ValueError("max_torque_deduction_ratio must be finite and non-negative")
        if min_residual_ratio < 0.0 or min_residual_ratio > 1.0 or not np.isfinite(min_residual_ratio):
            raise ValueError("min_residual_ratio must be in [0.0, 1.0]")

        self._outer_envelope_scale = float(outer_envelope_scale)
        self._input_envelope_safety = float(input_envelope_safety)
        self._dist_envelope_cap = float(dist_envelope_cap)
        self._max_torque_deduction_ratio = (
            None if max_torque_deduction_ratio is None else float(max_torque_deduction_ratio)
        )
        self._min_residual_ratio = float(min_residual_ratio)
        self._max_force_norm_n = float(max_force_norm_n)
        self._goal_tol_m = float(goal_tolerance_m)
        self._goal_speed_tol_mps = float(goal_speed_tolerance_mps)

        if wrench_envelope is not None:
            H_env, h_env = wrench_envelope
            H_arr = np.asarray(H_env, dtype=float)
            self._H_body_force = np.ascontiguousarray(H_arr[:, :3], dtype=float)
            self._H_body_torque = (
                np.ascontiguousarray(H_arr[:, 3:6], dtype=float)
                if H_arr.ndim == 2 and H_arr.shape[1] >= 6
                else None
            )
            self._h_body = np.ascontiguousarray(np.asarray(h_env, dtype=float))
            self._h_true = np.ascontiguousarray(
                self._h_body / self._input_envelope_safety, dtype=float
            )
            self._h_cap = np.ascontiguousarray(
                self._h_true * self._dist_envelope_cap, dtype=float
            )
        else:
            self._H_body_force = None
            self._H_body_torque = None
            self._h_body = None
            self._h_true = None
            self._h_cap = None

        q0_arr = np.asarray(q0, dtype=float).reshape(4)
        q0_nrm = float(np.linalg.norm(q0_arr))
        self._q = (q0_arr / q0_nrm) if q0_nrm > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0])
        self._v_att_filt: Optional[np.ndarray] = None
        self._p_hold = self._p0.copy()

        # Runtime state
        self._last_t: Optional[float] = None
        self._last_dispatch_t: float = 0.0
        self._goal_reached_t: Optional[float] = None
        self._last_v_obs = _ZERO3.copy()
        self._last_a_des_cmd = _ZERO3.copy()
        self._f_dist_est = _ZERO3.copy()
        self._last_pos_for_fd: Optional[np.ndarray] = None
        self._last_quat: Optional[np.ndarray] = None
        self._prev_direct_force_active: bool = False

        # Async worker state (single worker with 1-slot latest-wins overwrite queue)
        self._stopped = threading.Event()
        self._max_in_flight: int = 1
        self._planner_solve_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._worker_active: bool = False
        self._queued_request: Optional[Tuple[Any, ...]] = None
        self._pending_threads: List[threading.Thread] = []
        self._pending_thread: Optional[threading.Thread] = None
        self._pending_results: List[Tuple[Any, float, float, Any]] = []
        self._last_solver_t_solve: float = 0.0
        self._continuing_failed_plan: bool = False
        self._stale_recheck_period_s: float = 0.20
        self._last_stale_recheck_t: float = -float("inf")

        # Public tracker contract attributes
        self.failed: Optional[str] = None
        self.fallback_events: List[str] = []
        self.last_body_angular: Tuple[np.ndarray, np.ndarray] = (_ZERO3.copy(), _ZERO3.copy())
        self.last_direct_force: Optional[np.ndarray] = None
        self.last_solve_age: float = 0.0
        self.last_command: Optional[DirectForceCommand] = None
        self.last_replan_occurred: bool = False
        self.last_replan_solve_seconds: Optional[float] = None
        self.last_replan_lag_seconds: Optional[float] = None
        self.last_replan_source: Optional[str] = None
        self.plans: deque = deque(maxlen=256)
        self.n_solves: int = 0
        self.n_replan_failures: int = 0
        self.n_emergency_stops: int = 0

        # Initial synchronous solve at t=0
        t0 = time.perf_counter()
        snapshot = self._take_snapshot()
        initial_plan = self._call_planner_solve(
            self._p0,
            _ZERO3.copy(),
            self._q,
            _ZERO3.copy(),
            snapshot,
            shift_s=0.0,
            t_now=0.0,
            initial=True,
            tau_est_body=_ZERO3.copy(),
        )
        solve_s = time.perf_counter() - t0
        if not self._is_valid_plan(initial_plan):
            raise LocalPlanError("DirectForceTracker initial solve returned invalid plan")
        self._active: Optional[DirectForcePlan] = initial_plan
        self.n_solves = 1
        self.last_replan_solve_seconds = solve_s
        self.plans.append(dict(initial_plan.info))

    @property
    def stale_timeout_s(self) -> float:
        return self._stale_timeout_s

    @property
    def total_duration(self) -> float:
        return np.inf if self._goal_reached_t is None else self._goal_reached_t

    @property
    def goal_position(self) -> np.ndarray:
        return self._goal

    @property
    def replanning_stopped(self) -> bool:
        return self.failed is not None

    @property
    def disturbance_force_est(self) -> np.ndarray:
        return self._f_dist_est.copy()

    @property
    def path(self) -> Optional[np.ndarray]:
        """Current predicted position rollout for RViz preview."""
        if self._active is None:
            return None
        return self._active.p_seq.copy()

    @property
    def predicted_positions(self) -> Optional[np.ndarray]:
        """Current predicted MPC horizon positions ``(N, 3)``."""
        if self._active is None:
            return None
        return self._active.p_seq.copy()

    @property
    def predicted_speeds(self) -> Optional[np.ndarray]:
        """Current predicted MPC horizon speeds ``(N,)`` [m/s]."""
        if self._active is None:
            return None
        if self._active.v_seq is not None and len(self._active.v_seq) == len(self._active.p_seq):
            return np.linalg.norm(self._active.v_seq, axis=1)
        p_seq = self._active.p_seq
        if len(p_seq) < 2 or self._active.dt <= 0.0:
            return np.zeros(len(p_seq), dtype=float)
        diffs = np.linalg.norm(np.diff(p_seq, axis=0), axis=1) / float(self._active.dt)
        return np.concatenate([diffs, diffs[-1:]])

    @property
    def local_speed_samples(self) -> Optional[List[Tuple[List[float], float]]]:
        """``[(pos, speed), ...]`` samples of the predicted MPC horizon for RViz."""
        pos = self.predicted_positions
        if pos is None or len(pos) < 2:
            return None
        speeds = self.predicted_speeds
        if speeds is None or len(speeds) != len(pos):
            speeds = np.zeros(len(pos), dtype=float)
        return [(p.tolist(), float(s)) for p, s in zip(pos, speeds)]

    @property
    def sfc_halfspaces(self) -> Optional[List[Tuple[np.ndarray, np.ndarray]]]:
        """Current Safe Flight Corridor halfspaces ``[(A, b), ...]`` if any."""
        if self._active is None:
            return None
        return self._active.sfc_halfspaces

    @property
    def sfc_version(self) -> Optional[int]:
        """Monotonic Safe Flight Corridor rebuild version if available."""
        if self._active is None:
            return None
        return self._active.sfc_version

    def set_obstacle_grid(self, grid) -> None:
        """Forward a replaced grid to a planner that keeps a detour guide."""
        hook = getattr(self._planner, "set_obstacle_grid", None)
        if hook is not None:
            hook(grid)

    def close(self, timeout: float = 0.5) -> None:
        """Stop dispatching/adopting solves and join any in-flight worker threads."""
        self._stopped.set()
        deadline = time.monotonic() + max(0.0, float(timeout))
        threads = list(self._pending_threads)
        if self._pending_thread is not None and self._pending_thread not in threads:
            threads.append(self._pending_thread)
        for thread in threads:
            if thread.is_alive():
                rem = max(0.0, deadline - time.monotonic())
                thread.join(timeout=rem)
        self._pending_threads = [t for t in threads if t.is_alive()]
        self._pending_thread = self._pending_threads[-1] if self._pending_threads else None
        with self._pending_lock:
            self._queued_request = None
            self._worker_active = False
            self._pending_results.clear()

    def _take_snapshot(self):
        if self._map is None:
            return None
        if hasattr(self._map, "snapshot"):
            return self._map.snapshot(include_esdf=True)
        return self._map

    @staticmethod
    def _is_valid_plan(plan: Any) -> bool:
        if not isinstance(plan, DirectForcePlan):
            return False
        if plan.dt <= 0.0 or not np.isfinite(plan.dt):
            return False
        for arr in (plan.p_seq, plan.v_seq, plan.a_seq):
            if (
                arr is None
                or arr.ndim != 2
                or arr.shape[1] != 3
                or arr.size == 0
                or not np.all(np.isfinite(arr))
            ):
                return False
        n_a = len(plan.a_seq)
        return n_a >= 1 and len(plan.p_seq) == n_a + 1 and len(plan.v_seq) == n_a + 1

    def _eval_zoh(self, plan: DirectForcePlan, t_eval: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        dt_s = float(plan.dt)
        horizon = len(plan.a_seq)
        age = max(0.0, float(t_eval - plan.t_solve))
        total_t = horizon * dt_s
        if age >= total_t:
            return plan.p_seq[-1].copy(), _ZERO3.copy(), _ZERO3.copy()
        idx = min(int(age / dt_s), horizon - 1)
        tau = max(0.0, min(age - idx * dt_s, dt_s))
        a_des = plan.a_seq[idx].copy()
        v_des = plan.v_seq[idx] + a_des * tau
        p_des = plan.p_seq[idx] + plan.v_seq[idx] * tau + 0.5 * a_des * (tau * tau)
        return p_des, v_des, a_des

    def _call_planner_solve(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        quat: np.ndarray,
        a_prev: np.ndarray,
        snapshot: Any,
        *,
        shift_s: float,
        t_now: float,
        initial: bool,
        tau_est_body: Optional[np.ndarray] = None,
    ) -> Any:
        kwargs: Dict[str, Any] = {
            "shift_s": shift_s,
            "t_now": t_now,
            "initial": initial,
        }
        pass_tau = tau_est_body is not None and _callable_accepts_kwarg(
            self._planner.solve, "tau_est_body"
        )
        if pass_tau:
            try:
                return self._planner.solve(
                    pos, vel, quat, a_prev, snapshot, tau_est_body=tau_est_body, **kwargs
                )
            except TypeError as exc:
                if "tau_est_body" not in str(exc):
                    raise
        return self._planner.solve(pos, vel, quat, a_prev, snapshot, **kwargs)

    def _remaining_horizon_points(self, plan: DirectForcePlan, t_check: float) -> np.ndarray:
        p_now, _, _ = self._eval_zoh(plan, t_check)
        dt_s = float(plan.dt)
        age = max(0.0, float(t_check - plan.t_solve))
        k_next = int(age / dt_s) + 1
        if k_next < len(plan.p_seq):
            return np.vstack([p_now[None, :], plan.p_seq[k_next:]])
        return p_now[None, :]

    def _check_points_clearance_against_snapshot(
        self, p_rem: np.ndarray, snapshot: Any
    ) -> bool:
        if len(p_rem) == 0:
            return True
        if len(p_rem) > 1:
            probes = [p_rem]
            for k in range(len(p_rem) - 1):
                a_pt = p_rem[k]
                b_pt = p_rem[k + 1]
                seg_len = float(np.linalg.norm(b_pt - a_pt))
                if seg_len > 0.05:
                    n_sub = max(2, int(math.ceil(seg_len / 0.05)))
                    fracs = np.arange(1, n_sub, dtype=float) / float(n_sub)
                    probes.append(a_pt[None, :] + fracs[:, None] * (b_pt - a_pt)[None, :])
            check_pts = np.vstack(probes)
        else:
            check_pts = p_rem

        cfg = getattr(self._planner, "config", None)
        obs_clear = getattr(cfg, "obs_hard_dist", None)
        if obs_clear is None:
            obs_clear = getattr(cfg, "min_depth_clearance_m", None)
        if obs_clear is None:
            snap_infl = getattr(snapshot, "inflation", None)
            obs_clear = float(snap_infl) if (snap_infl is not None and float(snap_infl) > 0.0) else 0.18
        obs_clear = float(obs_clear)

        for attr in ("depth_points", "static_points"):
            raw = getattr(snapshot, attr, None)
            if raw is None and attr == "depth_points" and hasattr(snapshot, "depth_occupied_cells"):
                raw = snapshot.depth_occupied_cells()
            if raw is None or len(raw) == 0:
                continue
            pts = np.asarray(raw, dtype=float).reshape(-1, 3)
            lo = np.min(check_pts, axis=0) - (obs_clear + 1e-6)
            hi = np.max(check_pts, axis=0) + (obs_clear + 1e-6)
            mask = (
                (pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0])
                & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1])
                & (pts[:, 2] >= lo[2]) & (pts[:, 2] <= hi[2])
            )
            near = pts[mask]
            if len(near) == 0:
                continue
            diff = check_pts[:, None, :] - near[None, :, :]
            d2 = np.einsum("ijk,ijk->ij", diff, diff)
            if float(np.min(d2)) < obs_clear * obs_clear:
                return False
        return True

    def _recheck_plan_clearance(
        self, plan: DirectForcePlan, t_check: float, snapshot: Any
    ) -> bool:
        if snapshot is None:
            try:
                snapshot = self._take_snapshot()
            except Exception:  # noqa: BLE001
                return False
        if snapshot is None:
            return True
        p_rem = self._remaining_horizon_points(plan, t_check)
        hook = getattr(self._planner, "_check_horizon_clearance", None)
        if callable(hook):
            try:
                hook(p_rem, snapshot)
                return True
            except LocalPlanError:
                return False
            except Exception:  # noqa: BLE001
                return False
        try:
            return self._check_points_clearance_against_snapshot(p_rem, snapshot)
        except Exception:  # noqa: BLE001
            return False

    def _solve_worker(self, initial_req: Tuple[Any, ...]) -> None:
        req: Optional[Tuple[Any, ...]] = initial_req
        while req is not None and not self._stopped.is_set():
            pos, vel, quat, a_prev, t_solve, tau_est_body, dispatch_wall_t = req
            snapshot = None
            try:
                # Take grid snapshot on the worker thread so the 50 Hz control loop
                # never blocks on the occupancy grid read lock (H-1).
                snapshot = self._take_snapshot()
                with self._planner_solve_lock:
                    if self._stopped.is_set():
                        break
                    shift_s = max(
                        self._solve_period,
                        float(t_solve - self._last_solver_t_solve),
                    )
                    res = self._call_planner_solve(
                        pos,
                        vel,
                        quat,
                        a_prev,
                        snapshot,
                        shift_s=shift_s,
                        t_now=t_solve,
                        initial=False,
                        tau_est_body=tau_est_body,
                    )
                    if not isinstance(res, Exception) and self._is_valid_plan(res):
                        self._last_solver_t_solve = float(t_solve)
            except Exception as exc:  # noqa: BLE001
                res = exc
            wall_s = time.perf_counter() - dispatch_wall_t
            with self._pending_lock:
                if not self._stopped.is_set():
                    self._pending_results.append((res, float(t_solve), wall_s, snapshot))
                if self._stopped.is_set() or self._queued_request is None:
                    self._worker_active = False
                    req = None
                else:
                    req = self._queued_request
                    self._queued_request = None
        if self._stopped.is_set():
            with self._pending_lock:
                self._worker_active = False
                self._queued_request = None

    def _dispatch_solve(
        self,
        t_now: float,
        pos: np.ndarray,
        vel: np.ndarray,
        quat: np.ndarray,
        tau_est_body: Optional[np.ndarray] = None,
    ) -> None:
        if self._stopped.is_set():
            return
        self._last_dispatch_t = float(t_now)
        tau_copy = None if tau_est_body is None else np.asarray(tau_est_body, dtype=float).copy()

        if not self._async:
            t0 = time.perf_counter()
            snapshot = None
            try:
                snapshot = self._take_snapshot()
                shift_s = max(self._solve_period, float(t_now - self._last_solver_t_solve))
                res = self._call_planner_solve(
                    pos.copy(),
                    vel.copy(),
                    quat.copy(),
                    self._last_a_des_cmd.copy(),
                    snapshot,
                    shift_s=shift_s,
                    t_now=float(t_now),
                    initial=False,
                    tau_est_body=tau_copy,
                )
                if not isinstance(res, Exception) and self._is_valid_plan(res):
                    self._last_solver_t_solve = float(t_now)
            except Exception as exc:  # noqa: BLE001
                res = exc
            self._adopt_solve_result(
                res,
                float(t_now),
                0.0,
                "sync",
                time.perf_counter() - t0,
                eval_t=float(t_now),
                snapshot=snapshot,
            )
            return

        req = (
            pos.copy(),
            vel.copy(),
            quat.copy(),
            self._last_a_des_cmd.copy(),
            float(t_now),
            tau_copy,
            time.perf_counter(),
        )
        with self._pending_lock:
            if self._stopped.is_set():
                return
            if self._worker_active:
                self._queued_request = req
                return
            self._worker_active = True
            thread = threading.Thread(target=self._solve_worker, args=(req,), daemon=True)
            self._pending_threads = [t for t in self._pending_threads if t.is_alive()]
            self._pending_threads.append(thread)
            self._pending_thread = thread
        thread.start()

    def _adopt_solve_result(
        self,
        res: Any,
        t_solve: float,
        lag_s: float,
        source: str,
        wall_s: float,
        *,
        eval_t: Optional[float] = None,
        snapshot: Any = None,
    ) -> None:
        if self._stopped.is_set():
            return
        self.n_solves += 1
        t_check = float(t_solve if eval_t is None else eval_t)
        if isinstance(res, Exception) or not self._is_valid_plan(res):
            self.n_replan_failures += 1
            # H-7 / High-2: keep following the previous valid, non-collided plan only while
            # within remaining horizon and stale_timeout_s, and only if remaining p_seq
            # still clears the latest obstacle snapshot.
            if self._active is not None and not self._active.collided:
                age = float(t_check - float(self._active.t_solve))
                horizon_t = len(self._active.a_seq) * float(self._active.dt)
                if (
                    age < horizon_t
                    and age <= self._stale_timeout_s
                    and self._recheck_plan_clearance(self._active, t_check, snapshot)
                ):
                    self._continuing_failed_plan = True
                    return
            self._continuing_failed_plan = False
            self.n_emergency_stops += 1
            self._active = None
            self.fallback_events.append("emergency_brake")
            return
        if self._active is not None and float(res.t_solve) < float(self._active.t_solve) - 1e-12:
            return
        self._active = res
        self._continuing_failed_plan = False
        self._last_stale_recheck_t = -float("inf")
        self.last_replan_occurred = True
        self.last_replan_solve_seconds = max(float(wall_s), float(res.info.get("solve_s", 0.0)))
        self.last_replan_lag_seconds = float(lag_s)
        self.last_replan_source = source
        self.plans.append(dict(res.info))
        if res.collided:
            self.n_emergency_stops += 1
            self.fallback_events.append("collision_hazard")

    def _resolve_attitude_target(
        self,
        pos: np.ndarray,
        v_filt: np.ndarray,
        prev_q: np.ndarray,
        dt: float,
        rate_limited: bool = True,
    ) -> np.ndarray:
        """Extensible attitude-reference hook following ``attitude_reference.py`` conventions.

        Currently handles ``"fixed"`` and ``"face_travel"``; ``"look_at"`` is
        explicitly rejected in ``__init__`` and reserved for future extension.
        """
        if self._attitude_mode == "fixed":
            return prev_q.copy()

        dist_goal = float(np.linalg.norm(self._goal - pos))
        if dist_goal <= self._hold_m:
            return prev_q.copy()

        spd_filt = float(np.linalg.norm(v_filt))
        if spd_filt < DEFAULT_ATT_SPEED_THRESHOLD:
            return prev_q.copy()

        rate_scale = max(
            self._att_rate_min_scale,
            min(1.0, spd_filt / self._v_ref_scale_mps),
        )
        eff_rate = self._max_rate_rad * rate_scale
        return np.asarray(
            compute_q_des(
                v_filt,
                prev_q,
                DEFAULT_ATT_SPEED_THRESHOLD,
                forward_axis=self._forward_axis,
                dt=(dt if rate_limited else None),
                max_angular_rate=(eff_rate if rate_limited else None),
            ),
            dtype=float,
        )

    def _compute_attitude_reference(
        self,
        pos: np.ndarray,
        v_des: np.ndarray,
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self._v_att_filt is None:
            self._v_att_filt = v_des.copy()
        elif self._att_vel_lpf_tau_s > 1e-6 and dt > 0.0:
            alpha = 1.0 - math.exp(-dt / self._att_vel_lpf_tau_s)
            self._v_att_filt = (1.0 - alpha) * self._v_att_filt + alpha * v_des
        else:
            self._v_att_filt = v_des.copy()

        q_prev = self._q.copy()
        q_des = self._resolve_attitude_target(pos, self._v_att_filt, q_prev, dt, rate_limited=True)
        omega_des = _body_angular_rate(q_prev, q_des, dt, self._max_rate_rad)
        self._q = q_des.copy()
        return q_des, omega_des

    def _coupled_envelope_rhs(
        self, tau_est_body: Optional[np.ndarray], *, outer: bool = False
    ) -> Optional[np.ndarray]:
        """Compute 6-DoF torque-subtracted force envelope RHS ``h``."""
        if self._h_body is None:
            return None
        if self._H_body_torque is None or tau_est_body is None:
            return self._h_body.copy()
        tau = np.asarray(tau_est_body, dtype=float).reshape(3)
        if not np.all(np.isfinite(tau)):
            return self._h_cap.copy() if outer else self._h_body.copy()
        h_tau = self._H_body_torque @ tau
        if self._max_torque_deduction_ratio is not None and self._h_true is not None:
            h_tau = np.minimum(h_tau, self._max_torque_deduction_ratio * self._h_true)
        h_res_cap = np.maximum(0.0, self._h_cap - h_tau)
        if outer:
            h_eff = h_res_cap
            if self._min_residual_ratio > 0.0:
                h_eff = np.maximum(self._min_residual_ratio * self._h_cap, h_eff)
            return h_eff
        h_eff = np.minimum(np.maximum(0.0, self._h_body - 0.5 * h_tau), h_res_cap)
        if self._min_residual_ratio > 0.0:
            h_eff = np.maximum(self._min_residual_ratio * self._h_body, h_eff)
        return h_eff

    def _update_disturbance_observer(self, v_now: np.ndarray, dt: float) -> None:
        if not np.isfinite(self._dist_est_max_n) or self._dist_est_max_n <= 0.0:
            self._f_dist_est = _ZERO3.copy()
            return
        if self._last_t is None or dt <= 1e-6:
            return
        v_pred = self._last_v_obs + self._last_a_des_cmd * dt
        v_res = v_now - v_pred
        self._f_dist_est = self._f_dist_est - self._dist_obs_gain * self._mass * v_res
        dist_nrm = float(np.linalg.norm(self._f_dist_est))
        if not np.isfinite(dist_nrm):
            self._f_dist_est = _ZERO3.copy()
        elif dist_nrm > self._dist_est_max_n:
            self._f_dist_est *= self._dist_est_max_n / dist_nrm

    def step(
        self,
        t: float,
        pos,
        quat,
        vel=None,
        omega=None,
        *,
        tf_fresh: bool = True,
        sensor_fresh: bool = True,
    ) -> DirectForceCommand:
        """Execute one 50 Hz tracker tick given explicit vehicle state."""
        t_now = float(t)
        dt = 0.02 if self._last_t is None else max(0.0, t_now - self._last_t)
        self.last_replan_occurred = False

        # Poll completed background solves before evaluating ZOH.
        self._pending_threads = [th for th in self._pending_threads if th.is_alive()]
        self._pending_thread = self._pending_threads[-1] if self._pending_threads else None
        with self._pending_lock:
            ready = list(self._pending_results)
            self._pending_results.clear()
        if not self._stopped.is_set() and ready:
            ready.sort(key=lambda item: item[1])
            for res, solve_t, wall_s, snap in ready:
                self._adopt_solve_result(
                    res,
                    solve_t,
                    max(0.0, t_now - solve_t),
                    "async",
                    wall_s,
                    eval_t=t_now,
                    snapshot=snap,
                )

        if not tf_fresh or pos is None or quat is None:
            self._f_dist_est = _ZERO3.copy()
            self._last_pos_for_fd = None
            self._last_quat = None
            self._last_v_obs = _ZERO3.copy()
            self._last_a_des_cmd = _ZERO3.copy()
            self._last_t = None
            self._prev_direct_force_active = False
            self.last_direct_force = None
            self.last_solve_age = float("inf")
            self.last_body_angular = (_ZERO3.copy(), _ZERO3.copy())
            cmd = DirectForceCommand(
                p_des=self._p_hold.copy(),
                v_des=_ZERO3.copy(),
                a_des=_ZERO3.copy(),
                q_des=self._q.copy(),
                omega_des=_ZERO3.copy(),
                alpha_des=_ZERO3.copy(),
                f_req_world=None,
                solve_age=float("inf"),
                emergency_braking=True,
                finished=False,
            )
            self.last_command = cmd
            return cmd

        pos_arr = np.asarray(pos, dtype=float).reshape(3)
        quat_arr = np.asarray(quat, dtype=float).reshape(4)
        q_nrm = float(np.linalg.norm(quat_arr))
        if not np.isfinite(q_nrm) or q_nrm < 1e-12:
            quat_arr = self._q.copy()
        else:
            quat_arr = quat_arr / q_nrm
        if vel is not None:
            v_now = np.asarray(vel, dtype=float).reshape(3)
        elif self._last_pos_for_fd is not None and dt > 1e-6:
            v_now = (pos_arr - self._last_pos_for_fd) / dt
        else:
            v_now = _ZERO3.copy()
        self._last_pos_for_fd = pos_arr.copy()

        # 1. Disturbance observer update (only when direct force was active on previous tick)
        if self._prev_direct_force_active:
            self._update_disturbance_observer(v_now, dt)

        # 2. Check goal arrival
        if (
            self._goal_reached_t is None
            and float(np.linalg.norm(self._goal - pos_arr)) <= self._goal_tol_m
            and float(np.linalg.norm(v_now)) <= self._goal_speed_tol_mps
        ):
            self._goal_reached_t = t_now

        if omega is not None:
            omega_est = np.asarray(omega, dtype=float).reshape(3)
            if not np.all(np.isfinite(omega_est)):
                omega_est = _ZERO3.copy()
        elif self._last_quat is not None and dt > 1e-6:
            omega_est = _body_angular_rate(self._last_quat, quat_arr, dt, max_rate=2.0)
        else:
            omega_est = _ZERO3.copy()

        # 3. 10 Hz solve dispatch (single worker; overwrites 1-slot queue while busy)
        if (
            not self._stopped.is_set()
            and sensor_fresh
            and self._goal_reached_t is None
            and (t_now - self._last_dispatch_t) >= self._solve_period - 1e-9
        ):
            tau_for_solve = estimate_attitude_pd_torque(
                quat_arr, omega_est, self._q, self.last_body_angular[0]
            )
            self._dispatch_solve(
                t_now, pos_arr, v_now, quat_arr, tau_est_body=tau_for_solve
            )

        # 4. Staleness & emergency brake evaluation (with post-arrival settling handoff)
        solve_age = (
            float("inf")
            if self._active is None
            else max(0.0, t_now - float(self._active.t_solve))
        )
        if self._goal_reached_t is not None:
            # Goal reached: command stationary goal pose and suppress direct-force
            # output so GuidanceExecutor hands off cleanly to closed-loop TRAJECTORY
            # PD hold during final settling even when t_now is clamped to total_duration.
            p_des = self._goal.copy()
            v_des = _ZERO3.copy()
            a_des = _ZERO3.copy()
            emergency_braking = False
            stale = False
            q_des, omega_des = self._compute_attitude_reference(pos_arr, v_des, dt)
            self._f_dist_est = _ZERO3.copy()
            f_req_world: Optional[np.ndarray] = None
        else:
            stale = solve_age > self._stale_timeout_s
            stale_hard_expired = solve_age > 2.0 * self._stale_timeout_s
            plan_within_horizon = (
                self._active is not None
                and solve_age < len(self._active.a_seq) * float(self._active.dt)
            )
            failed_plan_expired = self._continuing_failed_plan and stale
            stale_clearance_violated = False
            if (
                stale
                and not stale_hard_expired
                and not failed_plan_expired
                and self._active is not None
                and not self._active.collided
                and sensor_fresh
                and plan_within_horizon
                and (t_now - self._last_stale_recheck_t) >= self._stale_recheck_period_s - 1e-9
            ):
                self._last_stale_recheck_t = t_now
                if not self._recheck_plan_clearance(self._active, t_now, None):
                    stale_clearance_violated = True

            if self._active is not None and (stale_hard_expired or stale_clearance_violated):
                self._continuing_failed_plan = False
                self.n_emergency_stops += 1
                self._active = None
                self.fallback_events.append("emergency_brake")

            hazard = (
                self._active is None
                or self._active.collided
                or not sensor_fresh
                or not plan_within_horizon
                or failed_plan_expired
                or stale_hard_expired
                or stale_clearance_violated
            )

            if not hazard and self._active is not None:
                p_des, v_des, a_des_raw = self._eval_zoh(self._active, t_now)
                emergency_braking = False
            else:
                p_des = pos_arr.copy()
                v_des = _ZERO3.copy()
                a_des_raw = -self._brake_gain * v_now
                emergency_braking = True

            # 5. Attitude reference
            q_des, omega_des = self._compute_attitude_reference(pos_arr, v_des, dt)

            # 6. 6-DoF coupled wrench envelope projection + disturbance compensation
            tau_est_body = estimate_attitude_pd_torque(quat_arr, omega_est, q_des, omega_des)
            h_inner = self._coupled_envelope_rhs(tau_est_body, outer=False)
            h_outer = self._coupled_envelope_rhs(tau_est_body, outer=True)

            f_des = _project_world_force(
                self._mass * a_des_raw, quat_arr, self._H_body_force, h_inner, scale=1.0
            )
            a_des = f_des / self._mass

            if stale or emergency_braking:
                self._f_dist_est = _ZERO3.copy()

            if stale:
                # Suppress /gnc/direct_force_cmd when solver is stale (> 0.30 s) so
                # control_node safely falls back to TRAJECTORY or decelerated HOLD.
                f_req_world = None
            else:
                f_raw = f_des if emergency_braking else (f_des + self._f_dist_est)
                if h_outer is not None and self._h_true is not None:
                    h_outer_proj = np.minimum(
                        h_outer * self._outer_envelope_scale, self._h_true
                    )
                    outer_scale = 1.0
                else:
                    h_outer_proj = h_outer
                    outer_scale = self._outer_envelope_scale
                f_proj = _project_world_force(
                    f_raw,
                    quat_arr,
                    self._H_body_force,
                    h_outer_proj,
                    scale=outer_scale,
                )
                f_req_world = _clamp_force_norm(f_proj, self._max_force_norm_n)

        # Save state for next tick
        self._last_t = t_now
        self._last_quat = quat_arr.copy()
        self._last_v_obs = v_now.copy()
        self._last_a_des_cmd = a_des.copy()
        self._p_hold = p_des.copy()
        self._prev_direct_force_active = (
            not stale and not emergency_braking and f_req_world is not None
        )

        self.last_body_angular = (omega_des.copy(), _ZERO3.copy())
        self.last_direct_force = None if f_req_world is None else f_req_world.copy()
        self.last_solve_age = solve_age

        cmd = DirectForceCommand(
            p_des=p_des.copy(),
            v_des=v_des.copy(),
            a_des=a_des.copy(),
            q_des=q_des.copy(),
            omega_des=omega_des.copy(),
            alpha_des=_ZERO3.copy(),
            f_req_world=None if f_req_world is None else f_req_world.copy(),
            solve_age=solve_age,
            emergency_braking=emergency_braking,
            finished=self._goal_reached_t is not None,
        )
        self.last_command = cmd
        return cmd

    def sample(self, t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``GuidanceExecutor`` tracker interface: reads TF/velocity and returns ``(p, v, a, q)``."""
        pose = self._pose_fn() if self._pose_fn is not None else None
        tf_fresh = (
            pose is not None
            and (self._tf_fresh_fn is None or self._tf_fresh_fn(pose[2]))
        )
        sensor_fn = getattr(self._map, "sensor_fresh_fn", None)
        sensor_fresh = True if sensor_fn is None else bool(sensor_fn())

        pos = pose[0] if pose is not None else None
        quat = pose[1] if pose is not None else None
        vel = self._velocity_fn() if self._velocity_fn is not None else None
        # Guidance passes VelocityEstimator.get(), which returns a VelocityEstimate snapshot.
        vel = getattr(vel, "vel", vel)
        omega = self._angular_velocity_fn() if self._angular_velocity_fn is not None else None

        cmd = self.step(
            t,
            pos,
            quat,
            vel=vel,
            omega=omega,
            tf_fresh=tf_fresh,
            sensor_fresh=sensor_fresh,
        )
        return cmd.p_des, cmd.v_des, cmd.a_des, cmd.q_des

    def diagnostics(self) -> Dict[str, Any]:
        return {
            "attitude_mode": self._attitude_mode,
            "solve_period_s": self._solve_period,
            "stale_timeout_s": self._stale_timeout_s,
            "async_solve": self._async,
            "n_solves": int(self.n_solves),
            "n_replan_failures": int(self.n_replan_failures),
            "n_emergency_stops": int(self.n_emergency_stops),
            "last_solve_age": float(self.last_solve_age),
            "f_dist_est_norm_n": float(np.linalg.norm(self._f_dist_est)),
        }

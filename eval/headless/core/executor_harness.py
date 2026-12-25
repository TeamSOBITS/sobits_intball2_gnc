"""In-memory harness driving production ``GuidanceExecutor`` directly."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Callable, Sequence

import numpy as np

import sobits_intball2_gnc_cpp as cpp
from sobits_intball2_gnc.control.utils.quat_math import quat_exp, quat_mul
from sobits_intball2_gnc.guidance.estimation.velocity_estimator import (
    VelocityEstimate,
    VelocityEstimator,
)
from sobits_intball2_gnc.guidance.executor.guidance_executor import (
    GuidanceExecutor,
    STATUS_ABORTED,
    STATUS_SUCCESS,
)
from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleMap
from sobits_intball2_gnc.guidance.trajectory_tracking.replan_scheduler import (
    SimulatedLatencyScheduler,
)
from sobits_intball2_gnc.guidance.utils.attitude_reference import compute_attitude_q_des

from eval.headless.core.defaults import GncDefaults, JaxaControlChain
from eval.headless.core.esdf import JemEsdf
from eval.headless.core.method_presets import MethodPreset, get_method_preset
from eval.headless.core.metrics import (
    DUTY_SATURATION,
    INTBALL2_RADIUS_M,
    compute_trial_metrics,
)
from eval.headless.core.plant import OfficialPlantConfig, OfficialPlantModel
from eval.headless.core.plant.rng import NamedRngStreams
from eval.headless.core.scenarios import Scenario

DEFAULT_BASE_DT_S = 0.01
DEFAULT_T0_S = 1.0
_LOG_KEYS = (
    "t", "pos", "vel", "quat", "omega", "pos_des", "q_des",
    "force_body_cmd", "torque_body_cmd", "force_body_act", "torque_body_act", "duties",
)


@dataclass(frozen=True)
class _ClockStamp:
    """Minimal ROS-style stamp supporting ``float()``, ``.sec``, and ``.nanosec``."""
    seconds: float

    @property
    def sec(self) -> int: return int(math.floor(self.seconds))

    @property
    def nanosec(self) -> int: return int(round((self.seconds - math.floor(self.seconds)) * 1e9))

    def __float__(self) -> float: return float(self.seconds)


def _validate_stamp(stamp: Any) -> float | None:
    if stamp is None:
        return None
    if isinstance(stamp, _ClockStamp):
        val = float(stamp.seconds)
    elif hasattr(stamp, "sec") and hasattr(stamp, "nanosec"):
        val = float(stamp.sec) + float(stamp.nanosec) * 1e-9
    elif isinstance(stamp, (int, float, np.floating, np.integer)):
        val = float(stamp)
    else:
        raise TypeError(f"Unsupported stamp type: {type(stamp).__name__}")
    if not math.isfinite(val):
        raise ValueError(f"Non-finite stamp value: {stamp!r}")
    return val


class FakeClock:
    """100 Hz integer-tick clock with residual accumulation (no banker's rounding)."""

    def __init__(self, *, base_dt: float = DEFAULT_BASE_DT_S, t0: float = DEFAULT_T0_S) -> None:
        self.base_dt, self.t0 = float(base_dt), float(t0)
        self.tick_index: int = 0
        self.residual: float = 0.0

    def now_seconds(self) -> float: return self.t0 + self.tick_index * self.base_dt
    def now_stamp(self) -> _ClockStamp: return _ClockStamp(self.now_seconds())

    def consume_ticks(self, seconds: float) -> int:
        req = float(seconds)
        if req <= 0.0:
            return 0
        self.residual += req
        n = max(1, int(math.floor(self.residual / self.base_dt + 1e-9)))
        self.residual -= n * self.base_dt
        return n

    def step_one_tick(self) -> float:
        self.tick_index += 1
        return self.now_seconds()


@dataclass(frozen=True)
class NavSample:
    pos: np.ndarray
    vel: np.ndarray
    quat: np.ndarray
    omega: np.ndarray
    stamp: float


class NavBus:
    """Tick-delayed observation buffer (nominal: 0 ticks, realistic: 10 ticks)."""

    def __init__(self, *, delay_ticks: int = 0) -> None:
        if delay_ticks < 0:
            raise ValueError(f"delay_ticks must be >= 0, got {delay_ticks}")
        self.delay_ticks = int(delay_ticks)
        self._buf: deque[NavSample] = deque(maxlen=max(1, self.delay_ticks + 1))

    def push(self, pos: np.ndarray, vel: np.ndarray, quat: np.ndarray, omega: np.ndarray, stamp: float) -> None:
        self._buf.append(NavSample(
            np.asarray(pos, dtype=np.float64).copy(), np.asarray(vel, dtype=np.float64).copy(),
            np.asarray(quat, dtype=np.float64).copy(), np.asarray(omega, dtype=np.float64).copy(),
            float(stamp),
        ))

    def latest(self) -> NavSample:
        if not self._buf:
            raise RuntimeError("NavBus is empty; call push() before latest()")
        return self._buf[0]


class FakeTfClient:
    def __init__(self, nav_bus: NavBus) -> None:
        self._nav_bus = nav_bus

    def get_pose(self) -> tuple[list[float], list[float], float]:
        s = self._nav_bus.latest()
        return s.pos.tolist(), s.quat.tolist(), float(s.stamp)


class CapturingLogger:
    def __init__(self, clock: FakeClock) -> None:
        self._clock = clock
        self.records: list[tuple[float, str, str]] = []

    def _rec(self, level: str, msg: Any) -> None:
        self.records.append((self._clock.now_seconds(), level, str(msg)))

    def info(self, msg: Any) -> None: self._rec("INFO", msg)
    def warn(self, msg: Any) -> None: self._rec("WARN", msg)
    def warning(self, msg: Any) -> None: self._rec("WARN", msg)
    def debug(self, msg: Any) -> None: self._rec("DEBUG", msg)
    def error(self, msg: Any) -> None: self._rec("ERROR", msg)


class HarnessEventLogger:
    def __init__(self, clock: FakeClock) -> None:
        self._clock, self._enabled, self._goal_id = clock, True, None
        self.events: list[dict[str, Any]] = []

    @property
    def enabled(self) -> bool: return self._enabled

    def set_goal_id(self, goal_id: str | None) -> None:
        self._goal_id = str(goal_id) if goal_id else None

    def emit(self, event: str, *, goal_id: str | None = None,
             sim_t: float | None = None, wall_t: float | None = None, **fields: Any) -> bool:
        if not self._enabled:
            return False
        _ = wall_t
        rec: dict[str, Any] = {
            "goal_id": goal_id if goal_id is not None else self._goal_id,
            "event": str(event),
            "sim_t": self._clock.now_seconds() if sim_t is None else float(sim_t),
        }
        rec.update(fields)
        self.events.append(rec)
        return True

    def close(self) -> None: self._enabled = False


def summarize_harness_events(
    events: Sequence[dict[str, Any]],
    *,
    sim_t_end: float | None = None,
) -> dict[str, Any]:
    """Aggregate replan timing, relaxation, and gatekeeper metrics from structured events."""
    plan_times: list[float] = []
    solve_times_ms: list[float] = []
    plan_lags_ms: list[float] = []
    replan_count = 0
    replan_failures = 0
    n_relaxed_total = 0
    n_relaxed_by_layer: dict[str, int] = {}

    gk_final_state: str | None = None
    gk_transition_count = 0
    gk_summary_seen = False
    safe_hold_dwell_s = 0.0
    backup_stop_dwell_s = 0.0
    yield_dwell_s = 0.0
    gk_ebrake_dwell_s = 0.0
    ebrake_dwell_s = 0.0

    # Fallback dwell accumulator for transition-only event streams
    prev_gk_t: float | None = None
    prev_gk_state: str | None = None
    trans_dwell: dict[str, float] = {}
    trans_count = 0

    for ev in events:
        name = str(ev.get("event", "") or "")
        sim_t = float(ev.get("sim_t", 0.0)) if ev.get("sim_t") is not None else 0.0
        if "replan" in name:
            if "fail" in name or ev.get("ok") is False:
                replan_failures += 1
            elif name == "replan" or "adopt" in name or "complete" in name or ev.get("ok") is True:
                replan_count += 1
                plan_times.append(sim_t)
                if ev.get("solve_s") is not None:
                    solve_val = float(ev["solve_s"])
                    if math.isfinite(solve_val):
                        solve_times_ms.append(solve_val * 1000.0)
                if ev.get("lag_ms") is not None:
                    lag_val = float(ev["lag_ms"])
                    if math.isfinite(lag_val):
                        plan_lags_ms.append(lag_val)
                elif ev.get("lag_s") is not None:
                    lag_val = float(ev["lag_s"])
                    if math.isfinite(lag_val):
                        plan_lags_ms.append(lag_val * 1000.0)
                elif ev.get("pending_lag_sim_s") is not None:
                    lag_val = float(ev["pending_lag_sim_s"])
                    if math.isfinite(lag_val):
                        plan_lags_ms.append(lag_val * 1000.0)
                if ev.get("n_relaxed") is not None:
                    n_relaxed_total += int(ev["n_relaxed"])
                layer_map = ev.get("n_relaxed_by_layer")
                if isinstance(layer_map, dict):
                    for k, v in layer_map.items():
                        n_relaxed_by_layer[str(k)] = n_relaxed_by_layer.get(str(k), 0) + int(v)
        elif name == "gatekeeper_summary":
            gk_summary_seen = True
            st = ev.get("state")
            if st is not None and str(st):
                gk_final_state = str(st)
            if ev.get("transition_count") is not None:
                gk_transition_count = int(ev["transition_count"])
            if ev.get("safe_hold_dwell_s") is not None:
                safe_hold_dwell_s = float(ev["safe_hold_dwell_s"])
            if ev.get("backup_stop_dwell_s") is not None:
                backup_stop_dwell_s = float(ev["backup_stop_dwell_s"])
            if ev.get("yield_dwell_s") is not None:
                yield_dwell_s = float(ev["yield_dwell_s"])
            if ev.get("gatekeeper_emergency_brake_dwell_s") is not None:
                gk_ebrake_dwell_s = float(ev["gatekeeper_emergency_brake_dwell_s"])
            elif ev.get("emergency_brake_dwell_s") is not None:
                gk_ebrake_dwell_s = float(ev["emergency_brake_dwell_s"])
            if ev.get("emergency_brake_dwell_s") is not None:
                ebrake_dwell_s = float(ev["emergency_brake_dwell_s"])
        elif name == "gatekeeper_transition":
            new_state = str(ev.get("to_state") or ev.get("state") or "")
            old_state = str(ev.get("from_state") or prev_gk_state or "")
            if prev_gk_t is not None and old_state and sim_t > prev_gk_t:
                trans_dwell[old_state] = trans_dwell.get(old_state, 0.0) + (sim_t - prev_gk_t)
            if new_state:
                trans_count += 1
                prev_gk_state = new_state
            prev_gk_t = sim_t

    if not gk_summary_seen and trans_count > 0:
        if sim_t_end is not None and prev_gk_t is not None and prev_gk_state and float(sim_t_end) > prev_gk_t:
            trans_dwell[prev_gk_state] = trans_dwell.get(prev_gk_state, 0.0) + (float(sim_t_end) - prev_gk_t)
        gk_final_state = prev_gk_state
        gk_transition_count = trans_count
        safe_hold_dwell_s = float(trans_dwell.get("SAFE_HOLD", 0.0))
        backup_stop_dwell_s = float(trans_dwell.get("BACKUP_STOP", 0.0))
        yield_dwell_s = float(trans_dwell.get("YIELD", 0.0))
        gk_ebrake_dwell_s = float(trans_dwell.get("EMERGENCY_BRAKE", 0.0))
        ebrake_dwell_s = gk_ebrake_dwell_s

    return {
        "plan_times": plan_times,
        "solve_times_ms": solve_times_ms,
        "plan_lags_ms": plan_lags_ms,
        "replan_count": replan_count,
        "replan_failures": replan_failures,
        "n_relaxed_total": n_relaxed_total,
        "n_relaxed_by_layer": n_relaxed_by_layer,
        "gk_final_state": gk_final_state,
        "gk_transition_count": gk_transition_count,
        "safe_hold_dwell_s": safe_hold_dwell_s,
        "backup_stop_dwell_s": backup_stop_dwell_s,
        "yield_dwell_s": yield_dwell_s,
        "gatekeeper_emergency_brake_dwell_s": gk_ebrake_dwell_s,
        "emergency_brake_dwell_s": ebrake_dwell_s,
    }


class FakeSetpointPublisher:
    def __init__(self, on_publish: Callable[[dict[str, Any]], None]) -> None:
        self._on_publish, self.count, self.last_stamp = on_publish, 0, None

    def publish(self, p: Any, v: Any, a: Any, q: Any, omega_des: Any, alpha_des: Any, stamp: Any = None) -> None:
        vs = _validate_stamp(stamp)
        self.count += 1
        self.last_stamp = vs
        self._on_publish({
            "pos_des": np.asarray(p, dtype=np.float64).reshape(3).copy(),
            "vel_des": np.asarray(v, dtype=np.float64).reshape(3).copy(),
            "acc_des": np.asarray(a, dtype=np.float64).reshape(3).copy(),
            "q_des": np.asarray(q, dtype=np.float64).reshape(4).copy(),
            "omega_des": np.asarray(omega_des, dtype=np.float64).reshape(3).copy(),
            "alpha_des": np.asarray(alpha_des, dtype=np.float64).reshape(3).copy(),
            "stamp": vs,
        })


class FakeCheckpointPublisher:
    def __init__(self, clock: FakeClock, on_publish: Callable[[np.ndarray, np.ndarray], None]) -> None:
        self._clock, self._on_publish = clock, on_publish
        self.publish_ticks: list[int] = []

    def wait_for_subscriber(self, timeout_sec: float = 5.0, spin_fn: Any = None) -> bool:
        _ = (timeout_sec, spin_fn)
        return True

    def publish(self, pos: Any, quat: Any) -> None:
        self.publish_ticks.append(self._clock.tick_index)
        self._on_publish(np.asarray(pos, dtype=np.float64).reshape(3).copy(),
                         np.asarray(quat, dtype=np.float64).reshape(4).copy())


@dataclass
class HarnessResult:
    executor_status: str
    success: bool
    final_pos_error_m: float
    final_speed_mps: float
    flight_time_s: float
    sim_t_end: float
    final_pos: np.ndarray
    final_quat: np.ndarray
    final_vel: np.ndarray
    global_route: np.ndarray | None
    plan_times: list[float]
    solve_times_ms: list[float]
    replan_count: int
    replan_failures: int
    n_saturation_triggered: int
    min_clearance_m: float
    pre_align_s: float
    checkpoint_ticks: list[int]
    metrics: dict[str, Any] = field(default_factory=dict)
    trajectory: dict[str, np.ndarray] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    logs: list[tuple[float, str, str]] = field(default_factory=list)


def _quat_to_rot(q: np.ndarray) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n > 1e-12:
        x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _default_quat(start: np.ndarray, goal: np.ndarray, attitude_mode: str,
                  ssot: GncDefaults, override: np.ndarray | None = None) -> np.ndarray:
    if override is not None:
        q = np.asarray(override, dtype=np.float64).reshape(4)
        return q / max(float(np.linalg.norm(q)), 1e-12)
    q_id = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if attitude_mode == "face_travel":
        d = goal - start
        norm_d = float(np.linalg.norm(d))
        if norm_d > 1e-3:
            return np.asarray(compute_attitude_q_des(
                "face_travel", prev_q_des=q_id, v_des=d / norm_d, speed_threshold=0.01,
                forward_axis=tuple(float(x) for x in ssot.main_camera.forward_axis),
            ), dtype=np.float64)
    return q_id


def _build_depth_params(ssot: GncDefaults) -> dict[str, Any]:
    dm, cam = ssot.depth_map, ssot.main_camera
    params: dict[str, Any] = {
        "p_hit": float(dm.p_hit), "p_miss": float(dm.p_miss),
        "p_min": float(dm.p_min), "p_max": float(dm.p_max), "p_occ": float(dm.p_occ),
        "min_range": float(cam.min_range_m), "max_range": float(dm.max_range_m),
        "skip_pixel": 1, "depth_max_range_m": float(dm.max_range_m),
        "near_out_of_fov_keep_radius_m": float(dm.near_out_of_fov_keep_radius_m),
        "near_out_of_fov_max_ttl_s": float(dm.near_out_of_fov_max_ttl_s),
        "init_unknown": bool(dm.init_unknown), "depth_source": "gt",
    }
    if dm.ttl_s > 0.0:
        params["depth_ttl_s"] = float(dm.ttl_s)
    return params


class _TimeoutAbort(Exception):
    pass


def _extract_observer_points(items: Sequence[Any]) -> np.ndarray | None:
    """Safely extract an ``(N, 3)`` float64 point array without raising into the executor."""
    if not items:
        return None
    rows: list[np.ndarray] = []
    for item in items:
        try:
            raw = item[0]
            arr = np.asarray(raw, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError, IndexError):
            return None
        if arr.size != 3 or not np.all(np.isfinite(arr)):
            return None
        rows.append(arr)
    if not rows:
        return None
    return np.vstack(rows)


class _ObserverLocalPlanPublisher:
    """Read-only stub capturing path-only local plans for step observers."""

    def __init__(self, on_plan: Callable[[np.ndarray], None]) -> None:
        self._on_plan = on_plan

    def publish(self, poses: Sequence[Any]) -> None:
        pts = _extract_observer_points(poses)
        if pts is not None:
            self._on_plan(pts.copy())


class _ObserverLocalSpeedPublisher:
    """Read-only stub capturing velocity-bearing local plans for step observers."""

    def __init__(self, on_plan: Callable[[np.ndarray], None]) -> None:
        self._on_plan = on_plan

    def publish(self, points_and_speeds: Sequence[Any]) -> None:
        pts = _extract_observer_points(points_and_speeds)
        if pts is not None:
            self._on_plan(pts.copy())


class InMemoryGncHarness:
    """Runs a ``Scenario`` through production ``GuidanceExecutor.execute()``."""

    def __init__(self, scenario: Scenario, ssot: GncDefaults, esdf: JemEsdf, *,
                 method: str = "replan_space_gcopter_wls", preset: MethodPreset | None = None,
                 enabled_cameras: Sequence[str] | None = None,
                 render_threads: int = 1,
                 nav_delay_ticks: int | None = None,
                 compute_latency_ms: float | None = None,
                 hold_delay_s: float = 0.0,
                 base_dt: float = DEFAULT_BASE_DT_S, t0: float = DEFAULT_T0_S,
                 step_observer: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.scenario, self.ssot, self.esdf = scenario, ssot, esdf
        self._step_observer = step_observer
        self._obs_last_local_plan: np.ndarray | None = None
        self._obs_last_event_idx: int = 0
        self._obs_gk_state: str = "NOMINAL"
        self.preset = preset if preset is not None else get_method_preset(method)
        self.enabled_cameras: tuple[str, ...] = tuple(
            ssot.enabled_cameras if enabled_cameras is None else enabled_cameras
        )
        for name in self.enabled_cameras:
            if name not in ssot.cameras:
                raise ValueError(f"Unknown camera {name!r}; expected one of {sorted(ssot.cameras)}")
        self.render_threads = max(1, int(render_threads))
        self._departure_sim_t: float | None = None
        if compute_latency_ms is not None:
            self.compute_latency_ms: float | None = max(0.0, float(compute_latency_ms))
        elif scenario.level_spec.enable_compute_latency:
            self.compute_latency_ms = max(0.0, float(scenario.level_spec.default_compute_latency_ms))
        else:
            self.compute_latency_ms = None
        self.hold_delay_s = max(0.0, float(hold_delay_s))
        self.use_official_plant: bool = bool(
            scenario.level == "realistic" or scenario.level_spec.official_plant
        )
        self.clock = FakeClock(base_dt=base_dt, t0=t0)
        delay = (0 if scenario.level == "nominal" else 10) if nav_delay_ticks is None else int(nav_delay_ticks)
        self.nav_bus = NavBus(delay_ticks=0 if self.use_official_plant else delay)
        self.tf_client = FakeTfClient(self.nav_bus)
        self.logger = CapturingLogger(self.clock)
        self.event_logger = HarnessEventLogger(self.clock)
        self._vel_est = VelocityEstimator(alpha=0.3, max_dt=1.0)
        self._rng_streams = NamedRngStreams(int(scenario.seed))

        self.pos = np.asarray(scenario.start, dtype=np.float64).copy()
        self.vel = np.zeros(3, dtype=np.float64)
        self.quat = _default_quat(scenario.start, scenario.goal, scenario.attitude_mode, ssot, scenario.initial_quat)
        self.omega = np.zeros(3, dtype=np.float64)
        self.active_mode = "checkpoint"
        self.cmd_pos, self.cmd_quat = self.pos.copy(), self.quat.copy()
        self.cmd_vel = np.zeros(3, dtype=np.float64)
        self.cmd_acc = np.zeros(3, dtype=np.float64)
        self.cmd_omega = np.zeros(3, dtype=np.float64)
        self.cmd_alpha = np.zeros(3, dtype=np.float64)
        self._last_f_body_act = self._last_tau_body_act = np.zeros(3, dtype=np.float64)
        self._last_f_body_cmd = self._last_tau_body_cmd = np.zeros(3, dtype=np.float64)
        self._last_f_world_act = np.zeros(3, dtype=np.float64)
        self._last_duties = np.zeros(ssot.n_fans, dtype=np.float64)
        self.n_saturation_triggered = 0
        self.global_route: np.ndarray | None = None
        self._first_traj_t: float | None = None
        self._af_force_norms: list[float] = []
        self._hill_force_norms: list[float] = []

        self.official_plant: OfficialPlantModel | None = (
            OfficialPlantModel(OfficialPlantConfig(
                seed=int(scenario.seed), force_scale=float(scenario.level_spec.force_scale),
                nav_dt_s=base_dt, nav_delay_s=delay * base_dt,
            ))
            if self.use_official_plant else None
        )

        self.ctl = JaxaControlChain(ssot, dt=1.0 / ssot.control_rate_hz, **self.preset.control_chain_kwargs())
        self.setpoint_pub = FakeSetpointPublisher(self._on_setpoint)
        self.checkpoint_pub = FakeCheckpointPublisher(self.clock, self._on_checkpoint)
        self.obstacle_map = self._build_obstacle_map()
        self._renderer, self._shape_ids = self._build_depth_renderer()
        self._obs_aabbs: list[tuple[np.ndarray, np.ndarray]] = [
            (obs.base_vertices.min(axis=0).astype(np.float64), obs.base_vertices.max(axis=0).astype(np.float64))
            for obs in self.scenario.obstacles
        ]

        t_init = self.clock.now_seconds()
        if self.official_plant is not None:
            ns, _ = self.official_plant.reset(self.pos, self.vel, self.quat, self.omega, sim_t=t_init)
            self.nav_bus.push(ns.pos, ns.vel, ns.quat, ns.att_rate, ns.stamp)
        else:
            self.nav_bus.push(self.pos, self.vel, self.quat, self.omega, t_init)
        obs_init = self.nav_bus.latest()
        self._vel_est._latest = VelocityEstimate(
            pos=obs_init.pos.tolist(), vel=[0.0, 0.0, 0.0], stamp=obs_init.stamp, max_dt=1.0
        )
        self._logs: dict[str, list[Any]] = {k: [] for k in _LOG_KEYS}

    @property
    def airflow_force_norms(self) -> list[float]:
        """Per-tick airflow force norms (N) recorded while official_plant is active."""
        return list(self._af_force_norms)

    @property
    def hill_force_norms(self) -> list[float]:
        """Per-tick Hill force norms (N) recorded while official_plant is active."""
        return list(self._hill_force_norms)

    def _build_obstacle_map(self) -> ObstacleMap:
        dm = self.ssot.depth_map
        map_bt, esdf_npy = self.ssot.maps_dir / "jem_octomap.bt", self.ssot.maps_dir / "jem_esdf.npy"
        wg_cfg = ({"enabled": True, "tol_hard_m": dm.wall_gate_tol_hard_m,
                   "tol_soft_m": dm.wall_gate_tol_soft_m, "keep_cell_m": dm.wall_gate_anchor_radius_m}
                  if dm.wall_gate_enabled else None)
        omap = ObstacleMap(
            dm.resolution_m, dm.inflation_m, map_file=str(map_bt) if map_bt.is_file() else None,
            depth_params=_build_depth_params(self.ssot), esdf_file=str(esdf_npy) if esdf_npy.is_file() else None,
            static_inflation=dm.static_inflation_m if dm.separate_inflation else None,
            depth_inflation=dm.depth_inflation_m if dm.separate_inflation else None,
            wall_gate_config=wg_cfg, sphere_inflation=dm.sphere_inflation,
        )
        timeout = float(self.ssot.raw_gnc_params.get("guidance", {}).get("depth", {}).get("timeout", 1.5))
        for name in self.enabled_cameras:
            omap.register_depth_source(self.ssot.cameras[name].source_id, role="required", timeout=timeout, profile="gt")
        return omap

    def _build_depth_renderer(self) -> tuple[cpp.DepthRenderer, list[int]]:
        renderer = cpp.DepthRenderer()
        static_pts = self.esdf.surface_points(max_dist_m=0.05, stride=2)
        if static_pts.shape[0] > 0:
            renderer.set_static(static_pts.reshape(-1).tolist(), max(self.ssot.depth_map.resolution_m, 0.05))
        mesh_res = float(self.ssot.raw_virtual_camera.get("mesh_resolution", 0.02))
        shape_ids = []
        for obs in self.scenario.obstacles:
            pts = obs.base_vertices
            if pts.shape[0] > 4000:
                pts = pts[:: max(1, pts.shape[0] // 4000)]
            shape_ids.append(int(renderer.add_shape(pts.reshape(-1).tolist(), max(mesh_res, 0.06))))
        return renderer, shape_ids

    def _on_setpoint(self, msg: dict[str, Any]) -> None:
        if self.active_mode != "trajectory":
            self.ctl.reset_position_and_delay_state()
            if self._first_traj_t is None:
                self._first_traj_t = self.clock.now_seconds()
        self.active_mode = "trajectory"
        self.cmd_pos, self.cmd_vel, self.cmd_acc = msg["pos_des"], msg["vel_des"], msg["acc_des"]
        self.cmd_quat, self.cmd_omega, self.cmd_alpha = msg["q_des"], msg["omega_des"], msg["alpha_des"]

    def _on_checkpoint(self, pos: np.ndarray, quat: np.ndarray) -> None:
        self.active_mode = "checkpoint"
        self.cmd_pos, self.cmd_quat = pos, quat
        self.cmd_vel = self.cmd_acc = self.cmd_omega = self.cmd_alpha = np.zeros(3, dtype=np.float64)
        self.ctl.reset_for_checkpoint()  # Matches tracking_controller.py:468-474 (only pos_ctl.reset()).

    def _on_reference_route(self, route: Any) -> None:
        if route is not None:
            self.global_route = np.asarray(route, dtype=np.float64).copy()

    def _on_departure(self, sim_t: float) -> None:
        if self._departure_sim_t is None:
            self._departure_sim_t = float(sim_t)

    def _obs_time_s(self, obs: Any, sim_t: float) -> float:
        # Matches Gazebo eval/gazebo/run_trial.py:651-652 and motion_driver.py:219:
        # mark_departure(goal_sent) fires at goal submission (clock.t0), so
        # immediate/time triggers advance during pre_align_s as well.
        return max(0.0, float(sim_t) - self.clock.t0)

    def _signed_dist(self, pos: np.ndarray, t: float, *, max_dist: float | None = None) -> float:
        d_min = float(self.esdf.query(pos))
        p = np.asarray(pos, dtype=np.float64).reshape(3)
        limit = d_min if max_dist is None else min(d_min, float(max_dist))
        for obs, (vmin, vmax) in zip(self.scenario.obstacles, self._obs_aabbs):
            t_eval = max(0.0, self._obs_time_s(obs, t))
            center = np.asarray(obs.center_at(t_eval, robot_pos=p), dtype=np.float64).reshape(3)
            p_local = p - center
            dx = np.maximum(np.maximum(vmin - p_local, 0.0), p_local - vmax)
            if float(np.linalg.norm(dx)) >= limit:
                continue
            d_obs = float(obs.min_distance(p, t_eval, robot_pos=p))
            if d_obs < d_min:
                d_min = d_obs
                limit = d_min if max_dist is None else min(d_min, float(max_dist))
        return d_min

    def _collision_query(self, pos: np.ndarray, t: float) -> tuple[float, np.ndarray]:
        p = np.asarray(pos, dtype=np.float64).reshape(3)
        d_min = self._signed_dist(p, t, max_dist=INTBALL2_RADIUS_M)
        if d_min >= INTBALL2_RADIUS_M:
            return d_min, np.zeros(3, dtype=np.float64)
        eps = 0.01
        grad = np.zeros(3, dtype=np.float64)
        for i in range(3):
            dp = np.zeros(3, dtype=np.float64)
            dp[i] = eps
            grad[i] = (self._signed_dist(p + dp, t) - self._signed_dist(p - dp, t)) / (2.0 * eps)
        norm = float(np.linalg.norm(grad))
        if norm > 1e-9 and np.isfinite(norm):
            return d_min, grad / norm
        return d_min, np.zeros(3, dtype=np.float64)

    def _render_and_integrate_depth(self, t: float) -> None:
        # Physical camera raycasting uses TRUE robot pose (self.pos, self.quat);
        # map integration uses OBSERVED NavBus pose (obs_s.pos, obs_s.quat).
        obs_s = self.nav_bus.latest()
        r_wb_true = _quat_to_rot(self.quat)
        r_wb_obs = _quat_to_rot(obs_s.quat)
        eye3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        instances = [(sid, eye3, obs.center_at(max(0.0, self._obs_time_s(obs, t)), robot_pos=self.pos).tolist())
                     for sid, obs in zip(self._shape_ids, self.scenario.obstacles)]
        std = float(self.scenario.level_spec.depth_noise_std_m)
        for name in self.enabled_cameras:
            cam = self.ssot.cameras[name]
            r_world_link_true = r_wb_true @ cam.R_body_link
            cam_pos_true = self.pos + r_wb_true @ cam.mount_translation_body_m
            r_wc_true = np.column_stack(
                [-r_world_link_true[:, 1], -r_world_link_true[:, 2], r_world_link_true[:, 0]]
            ).astype(np.float64)

            r_world_link_obs = r_wb_obs @ cam.R_body_link
            cam_pos_obs = obs_s.pos + r_wb_obs @ cam.mount_translation_body_m
            r_wc_obs = np.column_stack(
                [-r_world_link_obs[:, 1], -r_world_link_obs[:, 2], r_world_link_obs[:, 0]]
            ).astype(np.float64)

            fx = 0.5 * cam.ds_width / math.tan(0.5 * cam.horizontal_fov_rad)
            depth = np.asarray(self._renderer.render(
                cam_pos_true.tolist(), r_wc_true.reshape(-1).tolist(), fx, fx, 0.5 * cam.ds_width, 0.5 * cam.ds_height,
                cam.ds_width, cam.ds_height, instances, [], cam.max_range_m, self.render_threads,
            ), dtype=np.float32).reshape(cam.ds_height, cam.ds_width)
            if std > 0.0:
                cam_rng = self._rng_streams.get(f"depth_cam:{cam.source_id}")
                valid = np.isfinite(depth) & (depth >= cam.min_range_m) & (depth <= cam.max_range_m)
                depth[valid] = np.clip(
                    depth[valid] + cam_rng.normal(0.0, std, int(np.sum(valid))).astype(np.float32),
                    cam.min_range_m, cam.max_range_m,
                )
            # Map NaN miss rays strictly past max_range_m so raycasting clears free space without p_hit.
            depth[~np.isfinite(depth)] = float(max(cam.max_range_m, self.ssot.depth_map.max_range_m)) + 0.1
            self.obstacle_map.integrate_depth(
                depth, fx, fx, 0.5 * cam.ds_width, 0.5 * cam.ds_height,
                r_wc_obs, cam_pos_obs, t, source_id=cam.source_id, body_position=obs_s.pos,
            )

    def _step_one_tick(self) -> None:
        t, dt = self.clock.step_one_tick(), self.clock.base_dt
        if self.clock.tick_index % 2 == 0:
            obs_s = self.nav_bus.latest()
            # Matches production control node (gnc_py/control/control.py:311, 703-717),
            # which feeds /imu gyro directly to ctl.step() rather than /nav att_rate.
            omega_ctl = self.official_plant.imu.gyro if self.official_plant is not None else obs_s.omega
            out = self.ctl.step(
                t, obs_s.pos, obs_s.vel, obs_s.quat, omega_ctl, self.cmd_pos, self.cmd_vel, self.cmd_quat,
                acc_des_world=self.cmd_acc, omega_des=self.cmd_omega, alpha_des=self.cmd_alpha,
                force_scale=self.scenario.level_spec.force_scale,
            )
            self._last_f_body_cmd, self._last_tau_body_cmd = out["force_body_cmd"], out["torque_body_cmd"]
            self._last_f_body_act, self._last_tau_body_act = out["force_body_act"], out["torque_body_act"]
            self._last_f_world_act, self._last_duties = out["force_world_act"], out["duties"]
            if bool(out.get("alloc_saturated", False)) or bool(np.any(self._last_duties >= DUTY_SATURATION)):
                self.n_saturation_triggered += 1

        if self.official_plant is not None:
            pstep = self.official_plant.step(
                self._last_duties,
                t,
                dt,
                esdf_fn=self.esdf.query,
                collision_query_fn=lambda p: self._collision_query(p, t),
            )
            self.pos, self.vel, self.quat, self.omega = pstep.pos, pstep.vel, pstep.quat, pstep.omega
            self._last_f_body_act, self._last_tau_body_act = pstep.force_body_thr, pstep.torque_body_thr
            self._af_force_norms.append(float(np.linalg.norm(pstep.force_world_airflow)))
            self._hill_force_norms.append(float(np.linalg.norm(pstep.force_world_hill)))
            if pstep.collision_rising_edge:
                self.event_logger.emit(
                    "collision",
                    sim_t=t,
                    dist_m=pstep.esdf_dist_m,
                    collision_count=int(self.official_plant.collision_count),
                    pos=self.pos.tolist(),
                )
            ns = pstep.nav_state
            self.nav_bus.push(ns.pos, ns.vel, ns.quat, ns.att_rate, ns.stamp)
        else:
            self.vel = self.vel + (self._last_f_world_act / self.ssot.mass_kg) * dt
            self.pos = self.pos + self.vel * dt
            self.omega = self.omega + (self._last_tau_body_act / self.ssot.inertia_scalar) * dt
            self.quat = quat_mul(self.quat, quat_exp(self.omega * dt))
            self.quat = self.quat / max(float(np.linalg.norm(self.quat)), 1e-12)
            dist_c, normal_c = self._collision_query(self.pos, t)
            if dist_c < INTBALL2_RADIUS_M:
                n_norm = float(np.linalg.norm(normal_c))
                if n_norm > 1e-9:
                    n = normal_c / n_norm
                    self.pos = self.pos + (INTBALL2_RADIUS_M - dist_c) * n
                    vn = float(np.dot(self.vel, n))
                    if vn < 0.0:
                        self.vel = self.vel - vn * n
                else:
                    self.vel = np.zeros(3, dtype=np.float64)
            self.nav_bus.push(self.pos, self.vel, self.quat, self.omega, t)
        if self.clock.tick_index % 10 == 0:
            obs_s = self.nav_bus.latest()
            self._vel_est.update(obs_s.pos.tolist(), obs_s.stamp)
            self._render_and_integrate_depth(t)
        if self.clock.tick_index % 2 == 0:
            self._record_sample(t)
            if self._step_observer is not None:
                self._notify_step_observer(t)
        if (t - self.clock.t0) > float(self.scenario.max_time_s):
            raise _TimeoutAbort(f"Exceeded max_time_s={self.scenario.max_time_s}")

    def _on_obs_local_plan(self, pts: np.ndarray) -> None:
        self._obs_last_local_plan = pts

    def _notify_step_observer(self, t: float) -> None:
        observer = self._step_observer
        if observer is None:
            return
        new_events = list(self.event_logger.events[self._obs_last_event_idx:])
        self._obs_last_event_idx = len(self.event_logger.events)
        for ev in new_events:
            name = str(ev.get("event", "") or "")
            if name == "gatekeeper_transition":
                st = ev.get("to_state") or ev.get("state")
                if st is not None and str(st):
                    self._obs_gk_state = str(st)
            elif name == "gatekeeper_summary":
                st = ev.get("state")
                if st is not None and str(st):
                    self._obs_gk_state = str(st)
            elif name == "collision":
                self._obs_gk_state = "EMERGENCY_BRAKE"
            elif name == "abort":
                self._obs_gk_state = "ABORT"
        phase = "track" if self.active_mode == "trajectory" else "align"
        snapshot: dict[str, Any] = {
            "sim_t": float(t - self.clock.t0),
            "sim_t_abs": float(t),
            "tick_index": int(self.clock.tick_index),
            "pos": self.pos.copy(),
            "vel": self.vel.copy(),
            "quat": self.quat.copy(),
            "omega": self.omega.copy(),
            "pos_des": self.cmd_pos.copy(),
            "q_des": self.cmd_quat.copy(),
            "force_body_cmd": self._last_f_body_cmd.copy(),
            "torque_body_cmd": self._last_tau_body_cmd.copy(),
            "force_body_act": self._last_f_body_act.copy(),
            "torque_body_act": self._last_tau_body_act.copy(),
            # Note: force_world_act is always the 50 Hz ctl.step() command allocator output
            # in the world frame (not overwritten by official plant thruster/disturbance forces).
            "force_world_act": self._last_f_world_act.copy(),
            "duties": self._last_duties.copy(),
            "active_mode": str(self.active_mode),
            "phase": phase,
            "gk_state": self._obs_gk_state,
            "global_route": self.global_route.copy() if self.global_route is not None else None,
            "local_plan": self._obs_last_local_plan.copy() if self._obs_last_local_plan is not None else None,
            "new_events": new_events,
            "obstacles_eval_t": [max(0.0, self._obs_time_s(obs, t)) for obs in self.scenario.obstacles],
        }
        observer(snapshot)

    def _record_sample(self, t: float) -> None:
        vals = (
            t - self.clock.t0, self.pos.copy(), self.vel.copy(), self.quat.copy(), self.omega.copy(),
            self.cmd_pos.copy(), self.cmd_quat.copy(), self._last_f_body_cmd.copy(),
            self._last_tau_body_cmd.copy(), self._last_f_body_act.copy(),
            self._last_tau_body_act.copy(), self._last_duties.copy(),
        )
        for k, v in zip(_LOG_KEYS, vals):
            self._logs[k].append(v)

    def spin(self, seconds: float) -> None:
        for _ in range(self.clock.consume_ticks(seconds)):
            self._step_one_tick()

    def run(self, *, async_replan: bool = False) -> HarnessResult:
        """Execute one full goal via production ``GuidanceExecutor.execute()``."""
        self._departure_sim_t = None
        self._obs_last_local_plan = None
        self._obs_last_event_idx = 0
        self._obs_gk_state = "NOMINAL"
        for obs in self.scenario.obstacles:
            obs.reset_motion()
        self._render_and_integrate_depth(self.clock.now_seconds())
        self._record_sample(self.clock.now_seconds())
        if self._step_observer is not None:
            self._notify_step_observer(self.clock.now_seconds())
        guid = self.ssot.raw_gnc_params.get("guidance", {})
        latency_s = 0.0 if self.compute_latency_ms is None else self.compute_latency_ms / 1000.0
        replan_scheduler_factory = lambda: SimulatedLatencyScheduler(
            fixed_latency_s=latency_s,
            clock_seconds_fn=self.clock.now_seconds,
        )
        hold_delay_hook = (
            (lambda: self.spin(self.hold_delay_s))
            if self.hold_delay_s > 0.0
            else None
        )
        obs_plan_pub = (
            _ObserverLocalPlanPublisher(self._on_obs_local_plan)
            if self._step_observer is not None
            else None
        )
        obs_speed_pub = (
            _ObserverLocalSpeedPublisher(self._on_obs_local_plan)
            if self._step_observer is not None
            else None
        )
        executor = GuidanceExecutor(
            tf_client=self.tf_client, setpoint_publisher=self.setpoint_pub,
            checkpoint_publisher=self.checkpoint_pub, clock_seconds_fn=self.clock.now_seconds,
            spin_fn=self.spin, logger=self.logger, target_speed=float(self.ssot.max_vel_mps),
            rate=float(self.ssot.control_rate_hz), max_accel=float(min(self.ssot.a_max_axis)),
            camera_forward_axis={
                name: self.ssot.cameras[name].forward_axis.tolist() for name in self.enabled_cameras
            },
            align_pos_tolerance_m=0.05, align_pos_settle_time=0.5, align_pos_timeout=10.0,
            align_angular_speed_deg=guid.get("align_angular_speed_deg"),
            align_angular_accel_deg=guid.get("align_angular_accel_deg"),
            align_traj_publish_rate_hz=20.0, velocity_fn=self._vel_est.get,
            angular_velocity_fn=(
                (lambda: self.official_plant.imu.gyro.tolist())
                if self.official_plant is not None
                else (lambda: self.nav_bus.latest().omega.tolist())
            ),
            allocator=self.ssot.allocator, mass=float(self.ssot.mass_kg),
            inertia=float(self.ssot.inertia_scalar),
            wrench_envelope=(self.ssot.wrench_H_safe, self.ssot.wrench_g_safe),
            physical_wrench_envelope=(self.ssot.wrench_H, self.ssot.wrench_g),
            wrench_envelope_safety_margin=float(self.ssot.wrench_envelope_safety_margin),
            obstacle_map=self.obstacle_map, reference_route_callback=self._on_reference_route,
            stamp_fn=self.clock.now_stamp, event_logger=self.event_logger,
            replan_scheduler_factory=replan_scheduler_factory,
            hold_delay_hook=hold_delay_hook,
            departure_callback=self._on_departure,
            local_plan_path_publisher=obs_plan_pub,
            local_speed_path_publisher=obs_speed_pub,
        )
        request = self.preset.build_execution_request(self.scenario, self.ssot, async_replan=async_replan)
        q_target = _default_quat(self.scenario.start, self.scenario.goal, self.scenario.attitude_mode, self.ssot)
        status = STATUS_ABORTED
        try:
            status = executor.execute(
                self.scenario.goal.tolist(), q_target.tolist(), lambda *_fb: None, lambda: False, request=request,
            )
        except _TimeoutAbort:
            status = STATUS_ABORTED
        finally:
            executor.close()
        return self._build_result(status)

    def _build_result(self, status: str) -> HarnessResult:
        arr = {k: np.asarray(v, dtype=np.float64) for k, v in self._logs.items()}
        ev_summary = summarize_harness_events(
            self.event_logger.events,
            sim_t_end=self.clock.now_seconds(),
        )
        plan_times: list[float] = ev_summary["plan_times"]
        solve_times_ms: list[float] = ev_summary["solve_times_ms"]
        replan_count = int(ev_summary["replan_count"])
        replan_failures = int(ev_summary["replan_failures"])

        metrics = compute_trial_metrics(
            t=arr["t"], pos=arr["pos"], vel=arr["vel"], quat=arr["quat"], omega=arr["omega"],
            pos_des=arr["pos_des"], q_des=arr["q_des"], force_body_cmd=arr["force_body_cmd"],
            torque_body_cmd=arr["torque_body_cmd"], duties=arr["duties"], goal=self.scenario.goal,
            ssot=self.ssot, esdf=self.esdf, obstacles=self.scenario.obstacles,
            arrival_tol_m=self.scenario.arrival_tol_m, arrival_vel_tol_mps=self.scenario.arrival_vel_tol_mps,
            start=self.scenario.start,
            solve_times_ms=solve_times_ms,
            plan_lags_ms=ev_summary["plan_lags_ms"],
            replan_count=replan_count, replan_failures=replan_failures,
            n_relaxed_total=ev_summary["n_relaxed_total"],
            n_relaxed_by_layer=ev_summary["n_relaxed_by_layer"],
            emergency_brake_dwell_s=ev_summary["emergency_brake_dwell_s"],
            gatekeeper_emergency_brake_dwell_s=ev_summary["gatekeeper_emergency_brake_dwell_s"],
            backup_stop_dwell_s=ev_summary["backup_stop_dwell_s"],
            yield_dwell_s=ev_summary["yield_dwell_s"],
            safe_hold_dwell_s=ev_summary["safe_hold_dwell_s"],
            gk_final_state=ev_summary["gk_final_state"],
            gk_transition_count=ev_summary["gk_transition_count"],
            attitude_mode=self.scenario.attitude_mode,
            look_at_target=self.scenario.look_at_target,
            motion_start_s=(
                None if self._first_traj_t is None else float(self._first_traj_t - self.clock.t0)
            ),
            force_body_act=arr["force_body_act"], torque_body_act=arr["torque_body_act"],
        )
        success = status == STATUS_SUCCESS
        pre_align_s = (float(self._first_traj_t - self.clock.t0)
                       if self._first_traj_t is not None else float(arr["t"][-1]))
        metrics.update({"executor_status": status, "success": success,
                        "n_saturation_triggered": int(self.n_saturation_triggered),
                        "final_pos_error_m": float(metrics["final_dist_m"]), "pre_align_s": pre_align_s,
                        "official_plant": self.use_official_plant})
        if self.official_plant is not None:
            metrics["airflow_force_norm_mean"] = float(np.mean(self._af_force_norms)) if self._af_force_norms else 0.0
            metrics["hill_force_norm_mean"] = float(np.mean(self._hill_force_norms)) if self._hill_force_norms else 0.0
            metrics["collision_count"] = int(self.official_plant.collision_count)
            metrics["nav_delay_s"] = float(self.official_plant.config.nav_delay_s)
        min_wall = float(metrics["min_wall_clearance_m"])
        min_human = metrics.get("min_human_clearance_m")
        min_clear = min(min_wall, float(min_human)) if min_human is not None else min_wall
        traj_keys = ("t", "pos", "vel", "quat", "omega", "pos_des", "q_des",
                     "force_body_cmd", "torque_body_cmd", "duties")
        return HarnessResult(
            executor_status=status, success=success, final_pos_error_m=float(metrics["final_dist_m"]),
            final_speed_mps=float(metrics["final_speed_mps"]), flight_time_s=float(metrics["flight_time_s"]),
            sim_t_end=self.clock.now_seconds(), final_pos=self.pos.copy(), final_quat=self.quat.copy(),
            final_vel=self.vel.copy(), global_route=self.global_route, plan_times=plan_times,
            solve_times_ms=solve_times_ms, replan_count=replan_count, replan_failures=replan_failures,
            n_saturation_triggered=int(self.n_saturation_triggered), min_clearance_m=min_clear,
            pre_align_s=pre_align_s, checkpoint_ticks=list(self.checkpoint_pub.publish_ticks),
            metrics=metrics, trajectory={k: arr[k] for k in traj_keys},
            events=list(self.event_logger.events), logs=list(self.logger.records),
        )

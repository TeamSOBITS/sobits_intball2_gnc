"""Unit and parity tests for PR-7b structured telemetry (events.jsonl) and log_scan fallback."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from eval.gazebo.recording import log_scan, schema
from sobits_intball2_gnc.guidance.safety.event_logger import (
    NULL_EVENT_LOGGER,
    StructuredEventLogger,
)


def test_event_logger_module_has_no_rclpy_dependency():
    src_path = (
        Path(__file__).resolve().parents[3]
        / "gnc_py"
        / "sobits_intball2_gnc"
        / "guidance"
        / "safety"
        / "event_logger.py"
    )
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("rclpy")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("rclpy")


def test_event_logger_disabled_noop_by_default():
    logger = StructuredEventLogger(None)
    assert logger.enabled is False
    assert logger._thread is None
    assert logger.emit("replan", goal_id="g1", sim_t=1.0) is False
    logger.close()
    logger.close()  # idempotent
    assert NULL_EVENT_LOGGER.enabled is False
    assert NULL_EVENT_LOGGER.emit("replan", goal_id="g1") is False


def test_event_logger_requires_goal_id(tmp_path: Path):
    # strict=True raises ValueError when goal_id is missing/empty
    strict_path = tmp_path / "strict_test.jsonl"
    strict_logger = StructuredEventLogger(strict_path, strict=True)
    try:
        with pytest.raises(ValueError, match="goal_id"):
            strict_logger.emit("replan", sim_t=1.0)
        with pytest.raises(ValueError, match="goal_id"):
            strict_logger.emit("replan", goal_id="   ", sim_t=1.0)
    finally:
        strict_logger.close()
    assert not strict_path.exists() or strict_path.read_text(encoding="utf-8") == ""


def test_event_logger_nonblocking_drain_idempotent_close_and_sanitization(tmp_path: Path):
    out_path = tmp_path / schema.EVENTS_JSONL
    logger = StructuredEventLogger(out_path)
    assert logger.enabled is True

    # Missing goal_id is safely dropped in default mode
    assert logger.emit("replan", sim_t=0.5) is False
    assert logger.dropped_count == 1

    for i in range(50):
        assert logger.emit(
            "replan",
            goal_id="goal-abc",
            sim_t=float(i) * 0.1,
            wall_t=100.0 + i,
            solve_s=np.float64(0.012),
            nan_val=float("nan"),
            inf_val=float("inf"),
            idx=i,
        ) is True

    # Emit reset_depth_layer and sensor_stale operational events
    assert logger.emit(
        "reset_depth_layer",
        goal_id="goal-abc",
        sim_t=5.0,
        reason="ros_service",
        cleared_cells=123,
    ) is True
    assert logger.emit(
        "sensor_stale",
        goal_id="goal-abc",
        sim_t=5.2,
        stage=2,
        reason="depth_sensor_stale",
    ) is True

    logger.close()
    logger.close()  # idempotent
    assert logger.enabled is False

    events = log_scan.load_events_jsonl(out_path)
    assert events is not None
    assert len(events) == 52
    assert events[0]["goal_id"] == "goal-abc"
    assert events[0]["nan_val"] is None
    assert events[0]["inf_val"] is None
    assert events[0]["solve_s"] == pytest.approx(0.012)
    assert events[-2]["event"] == "reset_depth_layer"
    assert events[-2]["cleared_cells"] == 123
    assert events[-1]["event"] == "sensor_stale"
    assert events[-1]["stage"] == 2
    assert logger.written_count == 52


def test_event_logger_invalid_path_does_not_crash(tmp_path: Path):
    # Directory path cannot be opened as a regular file for writing.
    dir_path = tmp_path / "is_a_directory"
    dir_path.mkdir()
    logger = StructuredEventLogger(dir_path)
    logger.emit("replan", goal_id="g1", sim_t=1.0)
    logger.close()
    assert logger.write_error is not None
    assert logger.dropped_count >= 1


def test_log_scan_parity_between_jsonl_and_legacy_text(tmp_path: Path):
    replan_lines = [
        "[sim=0.500] [GuidanceExecutor] reference route: 14 vertices, 6.25 m",
        "[sim=0.600] [GuidanceExecutor] latched options: envelope=True, local_max_vel=0.18, accel_limit=0.0560, ang_accel_limit=0.1200",
        "[sim=1.000] [GuidanceExecutor] replanning: re-planned trajectory at t=1.00s (solve=0.015s, lag=0.020s, source=scvx, collides=False, jump=0.002m, att_jump=0.5deg, wrench_use=0.42)",
        "[sim=4.500] [GuidanceExecutor] replanning: re-planned trajectory at t=4.50s (solve=0.025s, lag=0.030s, source=scvx, collides=True, jump=0.010m, att_jump=1.2deg, wrench_use=0.71)",
        "[sim=5.000] [GuidanceExecutor] replanning: fallback (reason=replan_failure) at t=5.00s, re-planning continues [osqp_infeasible]",
        "[sim=6.000] [GuidanceExecutor] replanning: rest replan failed (reason=no_corridor, failure 1) at t=6.00s [empty_sfc]",
        "[sim=7.000] [GuidanceExecutor] gatekeeper: summary (state=YIELD, yield_dwell_s=1.200, backup_stop_dwell_s=0.000, emergency_brake_dwell_s=0.000, transition_count=1, escalation_level=1, escape_latch=False, safe_hold_dwell_s=0.000, max_cluster_yield=1, collides=False, suppress_reason=none, abort_triggered=False) [reason=dynamic_yield]",
        "[sim=9.000] [GuidanceExecutor] gatekeeper: summary (state=SAFE_HOLD, yield_dwell_s=2.000, backup_stop_dwell_s=0.500, emergency_brake_dwell_s=0.000, transition_count=3, escalation_level=3, escape_latch=True, safe_hold_dwell_s=1.500, max_cluster_yield=2, collides=True, suppress_reason=cooldown, abort_triggered=False) [reason=stall_escalated]",
        # Second goal segment (counter decreases -> segment boundary accumulation)
        "[sim=12.000] [GuidanceExecutor] gatekeeper: summary (state=EMERGENCY_BRAKE, yield_dwell_s=0.500, backup_stop_dwell_s=0.200, emergency_brake_dwell_s=0.800, transition_count=2, escalation_level=2, escape_latch=False, safe_hold_dwell_s=0.000, max_cluster_yield=1, collides=False, suppress_reason=none, abort_triggered=False) [reason=hard_floor]",
    ]
    rosout_lines = [
        "[sim=1.500] [INFO] [control]: jaxa-control: mode=DIRECT_FORCE (ok), ctrl_ms=1.2/3.4 mpc_ms=4.0/6.5",
        "[sim=2.000] [INFO] [control]: jaxa-control: mode=TRAJECTORY (timeout), ctrl_ms=1.8/4.2 mpc_ms=5.0/8.0",
        "[sim=3.000] [WARN] [guidance]: callback_jitter=92.5ms exceeds 75ms threshold",
        "[sim=3.500] [WARN] [guidance]: direct_force solve_age=0.210s exceeds timeout=0.150s",
        "[sim=10.000] [ERROR] [guidance]: [GuidanceNode] planning failed mid-goal (tracker.failed: infeasible), aborting [detail_a]",
    ]

    replan_path = tmp_path / schema.REPLAN_LOG
    rosout_path = tmp_path / "rosout.log"
    events_path = tmp_path / schema.EVENTS_JSONL
    replan_text = "\n".join(replan_lines) + "\n"
    rosout_text = "\n".join(rosout_lines) + "\n"
    replan_path.write_text(replan_text, encoding="utf-8")
    rosout_path.write_text(rosout_text, encoding="utf-8")

    # Emit exact dual-write events via StructuredEventLogger
    with StructuredEventLogger(events_path) as ev_log:
        ev_log.emit("reference_route", goal_id="g1", sim_t=0.5, vertices=14, length_m=6.25)
        ev_log.emit(
            "latched_options",
            goal_id="g1",
            sim_t=0.6,
            envelope=True,
            local_max_vel=0.18,
            accel_limit=0.056,
            ang_accel_limit=0.12,
        )
        ev_log.emit(
            "replan",
            goal_id="g1",
            sim_t=1.0,
            t=1.0,
            solve_s=0.015,
            lag_s=0.020,
            source="scvx",
            collides=False,
            jump_m=0.002,
            att_jump_deg=0.5,
            wrench_use=0.42,
        )
        ev_log.emit(
            "replan",
            goal_id="g1",
            sim_t=4.5,
            t=4.5,
            solve_s=0.025,
            lag_s=0.030,
            source="scvx",
            collides=True,
            jump_m=0.010,
            att_jump_deg=1.2,
            wrench_use=0.71,
        )
        ev_log.emit(
            "fallback",
            goal_id="g1",
            sim_t=5.0,
            t=5.0,
            reason="replan_failure",
            detail="osqp_infeasible",
            stopped=False,
        )
        ev_log.emit(
            "rest_replan_failure",
            goal_id="g1",
            sim_t=6.0,
            t=6.0,
            reason="no_corridor",
            failure_count=1,
            detail="empty_sfc",
        )
        ev_log.emit(
            "gatekeeper_summary",
            goal_id="g1",
            sim_t=7.0,
            state="YIELD",
            yield_dwell_s=1.2,
            backup_stop_dwell_s=0.0,
            emergency_brake_dwell_s=0.0,
            safe_hold_dwell_s=0.0,
            transition_count=1,
            escalation_level=1,
            escape_latch=False,
            max_cluster_yield=1,
            collides=False,
            suppress_reason="none",
            abort_triggered=False,
            reason="dynamic_yield",
        )
        ev_log.emit(
            "gatekeeper_summary",
            goal_id="g1",
            sim_t=9.0,
            state="SAFE_HOLD",
            yield_dwell_s=2.0,
            backup_stop_dwell_s=0.5,
            emergency_brake_dwell_s=0.0,
            safe_hold_dwell_s=1.5,
            transition_count=3,
            escalation_level=3,
            escape_latch=True,
            max_cluster_yield=2,
            collides=True,
            suppress_reason="cooldown",
            abort_triggered=False,
            reason="stall_escalated",
        )
        ev_log.emit(
            "gatekeeper_summary",
            goal_id="g2",
            sim_t=12.0,
            state="EMERGENCY_BRAKE",
            yield_dwell_s=0.5,
            backup_stop_dwell_s=0.2,
            emergency_brake_dwell_s=0.8,
            safe_hold_dwell_s=0.0,
            transition_count=2,
            escalation_level=2,
            escape_latch=False,
            max_cluster_yield=1,
            collides=False,
            suppress_reason="none",
            abort_triggered=False,
            reason="hard_floor",
        )
        ev_log.emit(
            "control_timing",
            goal_id="g1",
            sim_t=1.5,
            ctrl_ms_avg=1.2,
            ctrl_ms_max=3.4,
            mpc_ms_avg=4.0,
            mpc_ms_max=6.5,
        )
        ev_log.emit(
            "control_timing",
            goal_id="g1",
            sim_t=2.0,
            ctrl_ms_avg=1.8,
            ctrl_ms_max=4.2,
            mpc_ms_avg=5.0,
            mpc_ms_max=8.0,
        )
        ev_log.emit(
            "mode_switch",
            goal_id="g1",
            sim_t=1.5,
            from_mode="",
            to_mode="DIRECT_FORCE",
        )
        ev_log.emit(
            "mode_switch",
            goal_id="g1",
            sim_t=2.0,
            from_mode="DIRECT_FORCE",
            to_mode="TRAJECTORY",
        )
        ev_log.emit(
            "callback_jitter",
            goal_id="g1",
            sim_t=3.0,
            level="WARN",
            jitter_ms=92.5,
            msg="[sim=3.000] [WARN] [guidance]: callback_jitter=92.5ms exceeds 75ms threshold",
        )
        ev_log.emit(
            "solve_age",
            goal_id="g1",
            sim_t=3.5,
            level="WARN",
            solve_age_s=0.210,
            warn=True,
            msg="[sim=3.500] [WARN] [guidance]: direct_force solve_age=0.210s exceeds timeout=0.150s",
        )
        ev_log.emit(
            "abort",
            goal_id="g2",
            sim_t=10.0,
            level="ERROR",
            reason="tracker.failed: infeasible",
            detail="detail_a",
            msg="[GuidanceNode] planning failed mid-goal (tracker.failed: infeasible), aborting [detail_a]",
        )

    # Compare JSONL-first vs legacy regex text parser
    assert log_scan.parse_reference_route(replan_text, events_path=events_path) == (
        log_scan.parse_reference_route(replan_text)
    )
    assert log_scan.parse_latched_options(replan_text, events_path=events_path) == (
        log_scan.parse_latched_options(replan_text)
    )
    assert log_scan.parse_replans(replan_text, events_path=events_path) == (
        log_scan.parse_replans(replan_text)
    )
    assert log_scan.parse_gatekeeper(replan_text, events_path=events_path) == (
        log_scan.parse_gatekeeper(replan_text)
    )
    assert log_scan.parse_control_timing(rosout_text, events_path=events_path) == (
        log_scan.parse_control_timing(rosout_text)
    )
    assert log_scan.parse_runtime_diagnostics(rosout_text, events_path=events_path) == (
        log_scan.parse_runtime_diagnostics(rosout_text)
    )

    scanned_jsonl = log_scan.scan_log(rosout_path, events_path=events_path)
    # Remove events.jsonl to verify transparent fallback to legacy text logs
    events_path.unlink()
    scanned_text = log_scan.scan_log(rosout_path)

    for key in (
        "warn",
        "error",
        "warn_other",
        "abort_reason",
        "abort_detail",
        "df_to_traj_count",
        "traj_to_df_count",
        "df_traj_switch_count",
        "callback_jitter_warn_count",
        "callback_jitter_max_ms",
        "solve_age_warn_count",
        "solve_age_max_s",
        "control_timing",
    ):
        assert scanned_jsonl[key] == scanned_text[key], f"mismatch on key {key!r}"


def test_log_scan_prefers_jsonl_over_divergent_text(tmp_path: Path):
    rosout_path = tmp_path / "rosout.log"
    rosout_path.write_text("[WARN] [guidance]: old legacy warning\n", encoding="utf-8")

    events_path = tmp_path / schema.EVENTS_JSONL
    events_path.write_text(
        json.dumps(
            {
                "goal_id": "g-priority",
                "event": "callback_jitter",
                "sim_t": 2.0,
                "wall_t": 100.0,
                "level": "WARN",
                "jitter_ms": 145.0,
                "msg": "jitter=145.0ms",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Without explicit events_path, scan_log auto-discovers sibling events.jsonl
    scanned = log_scan.scan_log(rosout_path)
    assert scanned["callback_jitter_warn_count"] == 1
    assert scanned["callback_jitter_max_ms"] == pytest.approx(145.0)


def test_log_scan_null_and_nonfinite_numeric_fields_do_not_crash(tmp_path: Path):
    events_path = tmp_path / schema.EVENTS_JSONL
    with StructuredEventLogger(events_path) as ev_log:
        # Sanitized NaN/Inf -> JSON null in replan and control_timing
        ev_log.emit(
            "replan",
            goal_id="g-null",
            sim_t=float("nan"),
            t=None,
            solve_s=float("nan"),
            lag_s=float("inf"),
            jump_m=float("nan"),
            att_jump_deg=None,
            wrench_use=float("inf"),
            collides=False,
        )
        ev_log.emit(
            "replan",
            goal_id="g-null",
            sim_t=2.5,
            t=2.5,
            solve_s=0.02,
            lag_s=0.03,
            jump_m=0.01,
            att_jump_deg=1.0,
            wrench_use=0.5,
            collides=True,
        )
        ev_log.emit(
            "rest_replan_failure",
            goal_id="g-null",
            sim_t=None,
            t=None,
            reason="no_corridor",
            detail="null_t",
        )
        ev_log.emit(
            "control_timing",
            goal_id="g-null",
            sim_t=1.0,
            ctrl_ms_avg=float("nan"),
            ctrl_ms_max=3.0,
            mpc_ms_avg=4.0,
            mpc_ms_max=float("inf"),
        )
        ev_log.emit(
            "control_timing",
            goal_id="g-null",
            sim_t=2.0,
            ctrl_ms_avg=1.5,
            ctrl_ms_max=3.5,
            mpc_ms_avg=4.5,
            mpc_ms_max=7.5,
        )
        ev_log.emit(
            "reference_route",
            goal_id="g-null",
            sim_t=0.5,
            vertices=8,
            length_m=float("nan"),
        )
        ev_log.emit(
            "reference_route",
            goal_id="g-null",
            sim_t=0.6,
            vertices=10,
            length_m=4.5,
        )
        ev_log.emit(
            "latched_options",
            goal_id="g-null",
            sim_t=0.7,
            envelope=True,
            local_max_vel=float("nan"),
            accel_limit=float("inf"),
            ang_accel_limit=0.1,
        )
        ev_log.emit(
            "callback_jitter",
            goal_id="g-null",
            sim_t=3.0,
            level="WARN",
            jitter_ms=float("nan"),
            msg="jitter=nan",
        )
        ev_log.emit(
            "solve_age",
            goal_id="g-null",
            sim_t=3.1,
            level="WARN",
            solve_age_s=float("inf"),
            warn=True,
            msg="solve_age=inf",
        )

    events = log_scan.load_events_jsonl(events_path)
    assert events is not None
    # Inject raw non-numeric strings to verify ValueError/TypeError guards too
    events.append(
        {
            "event": "replan",
            "goal_id": "g-null",
            "t": "bad",
            "lag_s": "bad",
            "jump_m": True,
            "solve_s": "bad",
        }
    )
    events.append(
        {
            "event": "control_timing",
            "goal_id": "g-null",
            "ctrl_ms_avg": "bad",
            "ctrl_ms_max": "bad",
            "mpc_ms_avg": False,
            "mpc_ms_max": 1.0,
        }
    )

    replan = log_scan.parse_replans_events(events)
    assert replan["replans"] == 3
    assert replan["collides"] == 1
    assert replan["lag_s"]["max"] == pytest.approx(0.03)
    assert replan["jump_m"]["max"] == pytest.approx(0.01)
    assert replan["solve_s"]["max"] == pytest.approx(0.02)
    assert replan["first_adoption_t_s"] == pytest.approx(2.5)
    assert replan["rest_replan_failures"]["count"] == 1
    assert replan["rest_replan_failures"]["first_t"] == pytest.approx(0.0)

    ct = log_scan.parse_control_timing_events(events)
    assert ct is not None
    assert ct["ctrl_samples"] == 1
    assert ct["mpc_samples"] == 1
    assert ct["ctrl_ms_avg"] == pytest.approx(1.5)
    assert ct["mpc_ms_max"] == pytest.approx(7.5)

    route = log_scan.parse_reference_route_events(events)
    assert route == {"vertices": 10, "length_m": pytest.approx(4.5)}

    assert log_scan.parse_latched_options_events(events) is None

    diag = log_scan.parse_runtime_diagnostics_events(events)
    assert diag["callback_jitter_warn_count"] == 1
    assert diag["callback_jitter_max_ms"] is None
    assert diag["solve_age_warn_count"] == 1
    assert diag["solve_age_max_s"] is None


def test_guidance_executor_real_dual_write_gatekeeper_parity(tmp_path: Path):
    from sobits_intball2_gnc.guidance.executor.guidance_executor import GuidanceExecutor

    class _CaptureLog:
        def __init__(self):
            self.lines: list[str] = []

        def info(self, msg: str):
            self.lines.append(msg)

        def warn(self, msg: str):
            self.lines.append(msg)

        def error(self, msg: str):
            self.lines.append(msg)

    events_path = tmp_path / schema.EVENTS_JSONL
    capture = _CaptureLog()
    sim_t = {"val": 1.0}

    executor = GuidanceExecutor.__new__(GuidanceExecutor)
    executor._log = capture
    executor._active_goal_id = "g-dual-1"
    executor._clock_seconds = lambda: sim_t["val"]

    with StructuredEventLogger(events_path) as ev_log:
        executor._event_logger = ev_log
        executor._log_gatekeeper_summary(
            {
                "state": "YIELD",
                "yield_dwell_s": 1.25,
                "backup_stop_dwell_s": 0.0,
                "emergency_brake_dwell_s": 0.0,
                "safe_hold_dwell_s": 0.0,
                "transition_count": 1,
                "escalation_level": 1,
                "escape_latch_active": False,
                "max_cluster_yield_count": 2,
                "collides": False,
                "suppress_reason": "none",
                "abort_triggered": False,
                "last_transition_reason": "dynamic_yield",
            },
            transitioned=True,
        )
        sim_t["val"] = 3.0
        executor._active_goal_id = "g-dual-2"
        executor._log_gatekeeper_summary(
            {
                "state": "EMERGENCY_BRAKE",
                "yield_dwell_s": 0.5,
                "backup_stop_dwell_s": 0.25,
                "emergency_brake_dwell_s": 0.75,
                "safe_hold_dwell_s": 0.0,
                "transition_count": 2,
                "escalation_level": 3,
                "escape_latch_active": True,
                "max_cluster_yield_count": 1,
                "collides": True,
                "suppress_reason": "cooldown",
                "abort_triggered": False,
                "last_transition_reason": "hard_floor",
            },
            transitioned=True,
        )

    replan_text = "\n".join(capture.lines) + "\n"
    assert log_scan.parse_gatekeeper(replan_text, events_path=events_path) == (
        log_scan.parse_gatekeeper(replan_text)
    )


def test_summarize_trial_without_events_jsonl_omits_events_path_kwarg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from eval.gazebo.metrics import summary as summary_mod

    trial_dir = tmp_path / "trial"
    trial_dir.mkdir()
    (trial_dir / "trial.json").write_text(
        json.dumps(
            {
                "label": "no_events_monkeypatch",
                "scenario": {"name": "smoke"},
                "goal_reached": True,
                "goal_result_type": 4,
                "goal_sent_sim_time": 0.0,
                "start_xyz": [0.0, 0.0, 0.0],
                "goal_xyz": [1.0, 0.0, 0.0],
                "spawned": [],
            }
        ),
        encoding="utf-8",
    )
    control_row_0 = {c: "0" for c in schema.CONTROL_COLUMNS}
    control_row_0.update({"sim_time": "0.0", "qw": "1.0", "ref_qw": "1.0"})
    control_row_1 = {c: "0" for c in schema.CONTROL_COLUMNS}
    control_row_1.update(
        {"sim_time": "1.0", "x": "1.0", "ref_x": "1.0", "qw": "1.0", "ref_qw": "1.0"}
    )
    (trial_dir / schema.CONTROL_CSV).write_text(
        ",".join(schema.CONTROL_COLUMNS)
        + "\n"
        + ",".join(control_row_0[c] for c in schema.CONTROL_COLUMNS)
        + "\n"
        + ",".join(control_row_1[c] for c in schema.CONTROL_COLUMNS)
        + "\n",
        encoding="utf-8",
    )
    (trial_dir / schema.WORLD_CSV).write_text(
        ",".join(schema.WORLD_COLUMNS) + "\n",
        encoding="utf-8",
    )
    (trial_dir / schema.HUMANS_CSV).write_text(
        ",".join(schema.HUMANS_COLUMNS) + "\n",
        encoding="utf-8",
    )
    (trial_dir / schema.REPLAN_LOG).write_text(
        "[GuidanceExecutor] gatekeeper: summary (state=NOMINAL, yield_dwell_s=0.000, "
        "backup_stop_dwell_s=0.000, emergency_brake_dwell_s=0.000, transition_count=0)\n",
        encoding="utf-8",
    )
    (trial_dir / "rosout.log").write_text("[INFO] [guidance]: ok\n", encoding="utf-8")

    # Legacy 1-arg monkeypatches must not receive events_path=None
    monkeypatch.setattr(summary_mod, "parse_gatekeeper", lambda text: {"final_state": "NOMINAL"})
    monkeypatch.setattr(summary_mod, "parse_replans", lambda text: {"replans": 0})
    monkeypatch.setattr(summary_mod, "parse_latched_options", lambda text: None)
    monkeypatch.setattr(
        summary_mod,
        "scan_log",
        lambda path: {
            "warn": 0,
            "error": 0,
            "warn_other": 0,
            "abort_reason": None,
            "abort_detail": None,
            "kinds": {},
            "samples": [],
            "df_to_traj_count": 0,
            "traj_to_df_count": 0,
            "df_traj_switch_count": 0,
            "callback_jitter_warn_count": 0,
            "callback_jitter_max_ms": None,
            "solve_age_warn_count": 0,
            "solve_age_max_s": None,
            "control_timing": None,
        },
    )

    out = summary_mod.summarize_trial(str(trial_dir))
    assert out["gatekeeper"] == {"final_state": "NOMINAL"}
    assert out["replan"] == {"replans": 0}
    assert out["log"]["warn"] == 0


def test_events_jsonl_path_default_off_and_dynamic_switch(tmp_path: Path):
    import sys
    import types
    from types import SimpleNamespace

    from sobits_intball2_gnc.guidance.executor.guidance_executor import GuidanceExecutor
    from sobits_intball2_gnc.guidance.guidance_params import GUIDANCE_PARAM_DEFAULTS
    from sobits_intball2_gnc.guidance.ros import param_updates

    # 1. SSOT default is disabled ("")
    assert GUIDANCE_PARAM_DEFAULTS["guidance.events_jsonl_path"] == ""

    # 2. GuidanceExecutor defaults to NULL_EVENT_LOGGER
    ex = GuidanceExecutor.__new__(GuidanceExecutor)
    ex._event_logger = NULL_EVENT_LOGGER
    ex._active_goal_id = "goal-dyn-1"
    assert ex._event_logger is NULL_EVENT_LOGGER
    assert ex._event_logger.enabled is False

    # Stub rcl_interfaces.msg.SetParametersResult if running outside ROS env
    injected = False
    if "rcl_interfaces" not in sys.modules:
        rcl_mod = types.ModuleType("rcl_interfaces")
        msg_mod = types.ModuleType("rcl_interfaces.msg")

        class _SetParametersResult:
            def __init__(self, successful=True, reason=""):
                self.successful = successful
                self.reason = reason

        msg_mod.SetParametersResult = _SetParametersResult
        rcl_mod.msg = msg_mod
        sys.modules["rcl_interfaces"] = rcl_mod
        sys.modules["rcl_interfaces.msg"] = msg_mod
        injected = True
    try:
        node = SimpleNamespace(_executor_logic=ex)
        events_path = tmp_path / schema.EVENTS_JSONL

        # 3. Dynamic enable via param_updates.on_set_parameters
        res = param_updates.on_set_parameters(
            node, [SimpleNamespace(name="guidance.events_jsonl_path", value=str(events_path))]
        )
        assert res.successful is True
        assert ex._event_logger is not NULL_EVENT_LOGGER
        assert ex._event_logger.enabled is True
        assert ex._event_logger.emit("replan", sim_t=1.25, source="test") is True

        # 4. Dynamic disable via empty string closes logger and restores NULL_EVENT_LOGGER
        res_off = param_updates.on_set_parameters(
            node, [SimpleNamespace(name="guidance.events_jsonl_path", value="")]
        )
        assert res_off.successful is True
        assert ex._event_logger is NULL_EVENT_LOGGER
        assert ex._event_logger.enabled is False

        loaded = log_scan.load_events_jsonl(events_path)
        assert loaded is not None
        assert len(loaded) == 1
        assert loaded[0]["event"] == "replan"
        assert loaded[0]["goal_id"] == "goal-dyn-1"
        assert loaded[0]["source"] == "test"
    finally:
        ex.close()
        if injected:
            sys.modules.pop("rcl_interfaces.msg", None)
            sys.modules.pop("rcl_interfaces", None)


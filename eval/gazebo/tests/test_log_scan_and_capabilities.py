"""Focused unit tests for eval.gazebo log_scan (Pillars 3 & 4) and capabilities metadata."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from eval.gazebo.core.capabilities import (
    CAPABILITY_KEYS,
    format_capabilities_banner,
    get_cpp_capabilities,
)
from eval.gazebo.metrics.direct_force import direct_force_stats
from eval.gazebo.recording.log_scan import (
    parse_replans,
    parse_runtime_diagnostics,
    scan_log,
)


def test_log_scan_fallback_with_optional_detail_and_unparsed_counter():
    sample_log = "\n".join(
        [
            "[INFO] [guidance]: [GuidanceExecutor] replanning: re-planned trajectory at t=1.00s "
            "(solve=0.015s, lag=0.020s, source=scvx, collides=False, jump=0.002m, att_jump=0.5deg, wrench_use=0.42)",
            "[INFO] [guidance]: [GuidanceExecutor] replanning: fallback (reason=replan_failure) [osqp_infeasible]",
            "[INFO] [guidance]: [GuidanceExecutor] replanning: fallback (reason=minco_infeasible_local) at t=4.20s, re-planning continues",
            "[INFO] [guidance]: [GuidanceExecutor] replanning: fallback (reason=replan_failure) at t=6.10s, re-planning continues [corridor_empty]",
            "[INFO] [guidance]: [GuidanceExecutor] replanning: stopped re-planning for the rest of this goal (reason=max_failures) at t=9.00s [consecutive_limit]",
            "[INFO] [guidance]: [GuidanceExecutor] replanning: unexpected_new_format reason=drift_test",
        ]
    )

    parsed = parse_replans(sample_log)
    assert parsed["replans"] == 1
    assert parsed["fallbacks"] == [
        "replan_failure",
        "minco_infeasible_local",
        "replan_failure",
        "max_failures",
    ]
    assert parsed["fallback_details"] == [
        "osqp_infeasible",
        "corridor_empty",
        "consecutive_limit",
    ]
    assert parsed["fallback_events"] == [
        {"reason": "replan_failure", "detail": "osqp_infeasible"},
        {"reason": "minco_infeasible_local", "detail": None},
        {"reason": "replan_failure", "detail": "corridor_empty"},
        {"reason": "max_failures", "detail": "consecutive_limit"},
    ]
    assert parsed["unparsed_replanning_lines"] == 1
    assert len(parsed["unparsed_replanning_samples"]) == 1
    assert "unexpected_new_format" in parsed["unparsed_replanning_samples"][0]


def test_log_scan_df_traj_switches_and_jitter_solve_age_warnings(tmp_path: Path):
    rosout_text = "\n".join(
        [
            "[INFO] [control]: jaxa-control: mode=DIRECT_FORCE (ok), /fsm msgs=50, held=0",
            "[INFO] [control]: jaxa-control: mode=TRAJECTORY (direct_force_timeout), /fsm msgs=50, held=0",
            "[INFO] [control]: jaxa-control: mode=DIRECT_FORCE (ok), /fsm msgs=50, held=0",
            "[WARN] [control]: mode transition DIRECT_FORCE -> TRAJECTORY (timeout)",
            "[WARN] [guidance]: callback_jitter=92.5ms exceeds 75ms threshold",
            "[WARN] [guidance]: timer_jitter overrun wall_time=0.115s",
            "[WARN] [guidance]: direct_force solve_age=0.210s exceeds timeout=0.150s",
            "[WARN] [guidance]: direct_force solve_age=180ms stale",
        ]
    )
    diag = parse_runtime_diagnostics(rosout_text)
    assert diag["df_to_traj_count"] == 2
    assert diag["traj_to_df_count"] == 1
    assert diag["df_traj_switch_count"] == 3
    assert diag["callback_jitter_warn_count"] == 2
    assert diag["callback_jitter_max_ms"] == pytest.approx(115.0)
    assert diag["solve_age_warn_count"] == 2
    assert diag["solve_age_max_s"] == pytest.approx(0.210)

    log_path = tmp_path / "rosout.log"
    log_path.write_text(rosout_text, encoding="utf-8")
    scanned = scan_log(str(log_path))
    assert scanned["df_traj_switch_count"] == 3
    assert scanned["df_to_traj_count"] == 2
    assert scanned["traj_to_df_count"] == 1
    assert scanned["callback_jitter_warn_count"] == 2
    assert scanned["callback_jitter_max_ms"] == pytest.approx(115.0)
    assert scanned["solve_age_warn_count"] == 2
    assert scanned["solve_age_max_s"] == pytest.approx(0.210)


def test_direct_force_stats_bidirectional_switch_count():
    df_data = {
        "sim_time": [0.0, 1.0, 2.0, 3.0, 4.0],
        "df_fx": [0.1, 0.0, 0.1, 0.0, 0.1],
        "df_fy": [0.0, 0.0, 0.0, 0.0, 0.0],
        "df_fz": [0.0, 0.0, 0.0, 0.0, 0.0],
        "df_valid": [1.0, 0.0, 1.0, 0.0, 1.0],
        "control_mode": ["DIRECT_FORCE", "TRAJECTORY", "DIRECT_FORCE", "TRAJECTORY", "DIRECT_FORCE"],
    }
    stats = direct_force_stats(df_data)
    assert stats is not None
    assert stats["fallback_to_trajectory_count"] == 2
    assert stats["df_traj_switch_count"] == 4


def test_gazebo_eval_capabilities_helper_real_and_mocked():
    caps_real = get_cpp_capabilities()
    assert tuple(caps_real.keys()) == CAPABILITY_KEYS
    assert set(caps_real.keys()) == {"HAS_OMPL", "HAS_OSQP", "HAS_IPC_MPC"}
    banner = format_capabilities_banner(caps_real)
    assert (
        "HAS_OMPL=" in banner
        and "HAS_OSQP=" in banner
        and "HAS_IPC_MPC=" in banner
    )

    caps_off = get_cpp_capabilities(
        SimpleNamespace(HAS_OMPL=False, HAS_OSQP=False, HAS_IPC_MPC=False)
    )
    assert caps_off == {"HAS_OMPL": False, "HAS_OSQP": False, "HAS_IPC_MPC": False}

    caps_on = get_cpp_capabilities(
        SimpleNamespace(HAS_OMPL=True, HAS_OSQP=True, HAS_IPC_MPC=True)
    )
    assert caps_on == {"HAS_OMPL": True, "HAS_OSQP": True, "HAS_IPC_MPC": True}


def test_timer_jitter_monitor_e2e_parsed_by_log_scan(tmp_path: Path):
    from sobits_intball2_gnc.guidance.utils.timer_monitor import (
        CALLBACK_WARN_THRESHOLD_S,
        TimerJitterMonitor,
    )

    emitted: list[str] = []
    mon = TimerJitterMonitor(
        "depth_marker_timer",
        nominal_period_s=1.0,
        warn_threshold_s=CALLBACK_WARN_THRESHOLD_S,
        logger=emitted.append,
        warn_throttle_s=0.0,
    )
    # Tick 1: baseline (no jitter yet, fast wall)
    assert mon.record(10.000, 10.005, period_start_s=10.000) is False
    # Tick 2: slow wall (90.0ms), zero jitter (+0.0ms)
    assert mon.record(11.000, 11.090, period_start_s=11.000) is True
    # Tick 3: fast wall (2.0ms), positive period jitter (+120.0ms)
    assert mon.record(12.120, 12.122, period_start_s=12.120) is True
    # Tick 4: fast wall (3.0ms), negative period jitter (-85.0ms)
    assert mon.record(13.035, 13.038, period_start_s=13.035) is True

    # Non-periodic callback: wall-only warning (82.5ms)
    non_periodic = TimerJitterMonitor("depth_callback", nominal_period_s=None, logger=emitted.append)
    assert non_periodic.record(0.0, 0.0825) is True

    assert len(emitted) == 4
    rosout_lines = [f"[WARN] [guidance]: {msg}" for msg in emitted]
    rosout_text = "\n".join(rosout_lines)

    diag = parse_runtime_diagnostics(rosout_text)
    assert diag["callback_jitter_warn_count"] == 4
    assert diag["callback_jitter_max_ms"] == pytest.approx(120.0)

    # Verify negative jitter magnitude is parsed accurately on its own
    neg_diag = parse_runtime_diagnostics(rosout_lines[2])
    assert neg_diag["callback_jitter_warn_count"] == 1
    assert neg_diag["callback_jitter_max_ms"] == pytest.approx(85.0)

    # Verify wall-only warning is parsed accurately on its own
    wall_diag = parse_runtime_diagnostics(rosout_lines[3])
    assert wall_diag["callback_jitter_warn_count"] == 1
    assert wall_diag["callback_jitter_max_ms"] == pytest.approx(82.5)

    log_path = tmp_path / "rosout.log"
    log_path.write_text(rosout_text, encoding="utf-8")
    scanned = scan_log(str(log_path))
    assert scanned["callback_jitter_warn_count"] == 4
    assert scanned["callback_jitter_max_ms"] == pytest.approx(120.0)


def test_log_scan_abort_with_nested_parentheses(tmp_path: Path):
    log_with_detail = tmp_path / "rosout_detail.log"
    log_with_detail.write_text(
        "[ERROR] [guidance]: [GuidanceNode] planning failed mid-goal "
        "(tracker.failed: solve_ipc_mpc failed (status=max_iter)), aborting [ipc_osqp_limit]\n",
        encoding="utf-8",
    )
    scanned = scan_log(str(log_with_detail))
    assert scanned["abort_reason"] == "tracker.failed: solve_ipc_mpc failed (status=max_iter)"
    assert scanned["abort_detail"] == "ipc_osqp_limit"

    log_no_detail = tmp_path / "rosout_no_detail.log"
    log_no_detail.write_text(
        "[ERROR] [guidance]: [GuidanceNode] planning failed mid-goal "
        "(tracker.failed: solve_ipc_mpc failed (status=infeasible)), aborting\n",
        encoding="utf-8",
    )
    scanned_no_detail = scan_log(str(log_no_detail))
    assert scanned_no_detail["abort_reason"] == "tracker.failed: solve_ipc_mpc failed (status=infeasible)"
    assert scanned_no_detail["abort_detail"] is None


def test_build_runtime_diagnostics_does_not_double_count_overlapping_logs():
    from eval.gazebo.metrics.summary import _build_runtime_diagnostics

    shared_text = "\n".join(
        [
            "[WARN] [guidance]: [GuidanceNode] callback 'depth_marker_timer' exceeded 75ms threshold: wall=2.0ms, jitter=+110.0ms (nominal=1000.0ms)",
            "[WARN] [guidance]: direct_force solve_age=0.220s exceeds timeout=0.150s",
        ]
    )
    log_summary = parse_runtime_diagnostics(shared_text)
    merged = _build_runtime_diagnostics(shared_text, log_summary, df_summary=None)
    assert merged["callback_jitter_warn_count"] == 1
    assert merged["callback_jitter_max_ms"] == pytest.approx(110.0)
    assert merged["solve_age_warn_count"] == 1
    assert merged["solve_age_max_s"] == pytest.approx(0.220)

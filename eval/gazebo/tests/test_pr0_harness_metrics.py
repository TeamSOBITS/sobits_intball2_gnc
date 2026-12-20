"""Unit tests for PR-0 evaluation harness normalization and reproducibility snapshots."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from eval.gazebo import audit_results, run_trial
from eval.gazebo.metrics import progress, trajectory
from eval.gazebo.recording import log_scan, schema


def _make_control_dict(t, x, quats=None):
    n = len(t)
    xs = np.asarray(x, dtype=float)
    zeros = np.zeros(n, dtype=float)
    if quats is None:
        q = np.tile([0.0, 0.0, 0.0, 1.0], (n, 1))
    else:
        q = np.asarray(quats, dtype=float)
    return {
        "sim_time": np.asarray(t, dtype=float),
        "x": xs,
        "y": zeros,
        "z": zeros,
        "qx": q[:, 0],
        "qy": q[:, 1],
        "qz": q[:, 2],
        "qw": q[:, 3],
    }


def test_duty_saturation_threshold_catches_sqrt_098():
    assert trajectory.DUTY_SATURATION == pytest.approx(0.989)
    assert audit_results.DUTY_SATURATION == pytest.approx(0.989)

    sqrt_098 = math.sqrt(0.98)  # 0.98994949... (masked by old 0.99 threshold)
    t = np.array([0.0, 0.1, 0.2, 0.3])
    control = {"sim_time": t}
    for i in range(8):
        control[f"duty{i}"] = np.full(4, sqrt_098 if i == 0 else 0.1)

    stats = trajectory.duty_stats(control, depart=0, end=3)
    assert stats["saturated_fraction"] == pytest.approx(1.0)
    assert stats["saturated_fans_max"] == 1
    assert stats["saturated_longest_s"] == pytest.approx(0.3)


def test_progress_no_progress_stats_pause_mask():
    # Goal at x=10.0. Stalls from t=5..35 (30 s), but t=10..25 (15 s) is paused.
    t = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0]
    x = [0.0, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.5]
    pause_mask = [False, False, False, True, True, True, False, False, False]
    ctrl = _make_control_dict(t, x)

    res_no_pause = progress.no_progress_stats(ctrl, [10.0, 0.0, 0.0], window_s=20.0)
    assert res_no_pause["paused_s"] == pytest.approx(0.0)
    assert res_no_pause["max_no_progress_s"] == pytest.approx(30.0)
    assert res_no_pause["exceeded_window"] is True

    res_paused = progress.no_progress_stats(
        ctrl, [10.0, 0.0, 0.0], window_s=20.0, pause_mask=pause_mask
    )
    assert res_paused["paused_s"] == pytest.approx(15.0)
    assert res_paused["max_no_progress_s"] == pytest.approx(15.0)
    assert res_paused["total_no_progress_s"] == pytest.approx(0.0)
    assert res_paused["exceeded_window"] is False

    with pytest.raises(ValueError, match="pause_mask length"):
        progress.no_progress_stats(ctrl, [10.0, 0.0, 0.0], pause_mask=[False, True])


def test_audit_log_file_filters_since_line_and_sim_time_window(tmp_path: Path):
    log_path = tmp_path / "rosout.log"
    lines = [
        "[sim=1.000] [WARN] [guidance_node] stale frame before window",
        "[sim=5.000] [ERROR] [guidance_node] solve_overrun at t=5",
        "[sim=10.500] [WARN] [jaxa_control] callback exceeded 75ms threshold",
        "legacy line without timestamp [ERROR] [guidance_node] ignored in ts mode",
        "[sim=20.000] [ERROR] [guidance_node] gcopter overextension after window",
    ]
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    full = audit_results.audit_log_file(log_path)
    assert full.lines == 5
    assert full.warn_count == 2
    assert full.error_count == 3
    assert full.stale_count == 1
    assert full.solve_overrun_count == 1
    assert full.overextension_count == 1
    assert full.callback_overrun_count == 1

    by_line = audit_results.audit_log_file(log_path, since_line=3)
    assert by_line.lines == 3
    assert by_line.warn_count == 1
    assert by_line.error_count == 2
    assert by_line.stale_count == 0

    by_ts = audit_results.audit_log_file(log_path, since_ts=4.0, until_ts=15.0)
    assert by_ts.lines == 2
    assert by_ts.skipped_untimestamped == 1
    assert by_ts.warn_count == 1
    assert by_ts.error_count == 1
    assert by_ts.solve_overrun_count == 1
    assert by_ts.overextension_count == 0


def test_audit_control_csv_zero_duty_diagnostics_and_saturation(tmp_path: Path):
    csv_path = tmp_path / "control.csv"
    cols = ["sim_time"] + [f"duty{i}" for i in range(8)] + list(schema.WRENCH_COLUMNS)
    sqrt_098 = math.sqrt(0.98)
    rows = [
        [0.0, sqrt_098, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0],  # dropout w/ wrench
        [1.0, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # dropout w/o wrench
        [2.0, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(cols)
        writer.writerows(rows)

    audit = audit_results.audit_control_csv(csv_path)
    assert audit.present is True
    assert audit.rows == 5
    assert audit.duration_s == pytest.approx(2.0)
    assert audit.duty_sat_ratio == pytest.approx(1.0 / 5.0)
    assert audit.duty_zero_rows == 2
    assert audit.duty_zero_ratio == pytest.approx(2.0 / 5.0)
    assert audit.zero_dropout_count == 2
    assert audit.zero_dropout_hz == pytest.approx(1.0)
    assert audit.zero_duty_nonzero_wrench_rows == 1

    windowed = audit_results.audit_control_csv(csv_path, since_ts=0.5, until_ts=1.5)
    assert windowed.rows == 3
    assert windowed.duty_sat_ratio == pytest.approx(0.0)


def test_audit_results_cli_end_to_end_and_report_sections(tmp_path: Path, capsys):
    trial_dir = tmp_path / "trial_000"
    trial_dir.mkdir()
    (trial_dir / "summary.json").write_text(
        json.dumps(
            {
                "expected_outcome": "reach",
                "goal_reached": True,
                "goal_result_type": 0,
                "final_goal_error_m": 0.02,
                "collision_count": 0,
                "motion": {"travel_time_s": 10.0},
            }
        ),
        encoding="utf-8",
    )
    (trial_dir / "rosout.log").write_text(
        "[sim=1.000] [WARN] [guidance_node] transient warning\n"
        "[sim=5.000] [ERROR] [guidance_node] sample error\n",
        encoding="utf-8",
    )
    cols = ["sim_time"] + [f"duty{i}" for i in range(8)] + list(schema.WRENCH_COLUMNS)
    with (trial_dir / "control.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        w.writerow([1.0] + [0.9895] * 8 + [0.1] * 6)
        w.writerow([2.0] + [0.0] * 8 + [0.1] * 6)
        w.writerow([3.0] + [0.2] * 8 + [0.1] * 6)

    rc = audit_results.main([str(trial_dir), "--since-ts", "0.5", "--until-ts", "4.0"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "sat>=0.989" in out
    assert "Rosout (W/E)" in out
    assert "1/0" in out
    assert "Control 0-Duty Diagnostics" in out

    rc_full = audit_results.main([str(trial_dir)])
    assert rc_full == 0
    assert "1/1" in capsys.readouterr().out


def test_log_scan_parses_sim_time_prefixed_logs(tmp_path: Path):
    replan_text = "\n".join(
        [
            "[sim=12.340] replanning: re-planned trajectory at t=1.20s "
            "(solve=0.015s, lag=0.020s, source=scvx, collides=False, jump=0.002m, att_jump=0.5deg, wrench_use=0.42)",
            "[sim=13.500] gatekeeper: summary (state=SAFE_HOLD, yield_dwell_s=0.50, backup_stop_dwell_s=0.00, "
            "emergency_brake_dwell_s=0.00, transition_count=1, safe_hold_dwell_s=1.25)",
        ]
    )
    parsed = log_scan.parse_replans(replan_text)
    assert parsed["replans"] == 1
    assert parsed["unparsed_replanning_lines"] == 0
    gk = log_scan.parse_gatekeeper(replan_text)
    assert gk is not None
    assert gk["final_state"] == "SAFE_HOLD"
    assert gk["safe_hold_dwell_s"] == pytest.approx(1.25)

    legacy_rosout = tmp_path / "rosout_legacy.log"
    legacy_lines = [
        "[WARN] [guidance_node] callback_jitter=92.5ms exceeds 75ms threshold",
        "[ERROR] [guidance_node] planning failed mid-goal (timeout), aborting [gk_timeout]",
    ]
    legacy_rosout.write_text("\n".join(legacy_lines) + "\n", encoding="utf-8")

    rosout_path = tmp_path / "rosout.log"
    rosout_path.write_text(
        f"[sim=15.000] {legacy_lines[0]}\n[sim=16.000] {legacy_lines[1]}\n",
        encoding="utf-8",
    )
    scanned_legacy = log_scan.scan_log(str(legacy_rosout))
    scanned = log_scan.scan_log(str(rosout_path))
    assert scanned["warn"] == 1
    assert scanned["error"] == 1
    assert scanned["callback_jitter_warn_count"] == 1
    assert scanned["abort_reason"] == "timeout"
    assert scanned["abort_detail"] == "gk_timeout"
    assert scanned["kinds"] == scanned_legacy["kinds"]


def test_audit_results_counts_fatal_in_status_and_trial_errors(tmp_path: Path):
    trial_dir = tmp_path / "fatal_trial"
    trial_dir.mkdir()
    (trial_dir / "summary.json").write_text(
        json.dumps(
            {
                "expected_outcome": "reach",
                "goal_reached": True,
                "goal_result_type": 0,
                "collision_count": 0,
            }
        ),
        encoding="utf-8",
    )
    (trial_dir / "rosout.log").write_text(
        "[sim=1.000] [FATAL] [guidance_node] unrecoverable failure\n",
        encoding="utf-8",
    )
    la = audit_results.audit_log_file(trial_dir / "rosout.log")
    assert la.fatal_count == 1
    assert la.error_count == 0
    ta = audit_results.audit_trial("run", trial_dir)
    assert ta.trial_log_errors == 1
    report = audit_results.format_report([ta], [la])
    assert "| **FAIL** |" in report
    assert "0/1" in report


def test_run_trial_goal_termination_and_reproducibility_helpers(tmp_path: Path):
    assert run_trial.classify_goal_termination(True, 0, None) == "goal_reached"
    assert run_trial.classify_goal_termination(False, None, "result timeout after 300s") == "timeout"
    assert run_trial.classify_goal_termination(False, None, "cancelled by user") == "cancelled"
    assert run_trial.classify_goal_termination(False, 1, None) == "aborted"
    assert run_trial.classify_goal_termination(False, 2, "custom_err") == "failure:custom_err"
    assert run_trial.classify_goal_termination(False, None, None) == "unknown"

    cfg = tmp_path / "params.yaml"
    payload = b"guidance:\n  max_vel: 0.24\n"
    cfg.write_bytes(payload)
    expected_sha = hashlib.sha256(payload).hexdigest()
    assert run_trial.compute_file_sha256(cfg) == expected_sha
    assert run_trial.compute_file_sha256(tmp_path / "missing.yaml") is None

    snaps = run_trial.collect_yaml_snapshots([cfg, cfg, tmp_path / "missing.yaml", None])
    assert snaps == [{"path": str(cfg), "sha256": expected_sha}]

    assert run_trial.read_node_all_params(None, "/guidance_node") == {}

    fake_scenario = SimpleNamespace(pattern_file=str(cfg))
    repro = run_trial.build_reproducibility_snapshot(
        None,
        fake_scenario,
        repo_root=tmp_path,
    )
    assert repro["config_yaml_snapshots"] == [{"path": str(cfg), "sha256": expected_sha}]
    assert repro["guidance_params"] == {}
    assert repro["jaxa_control_params"] == {}
    assert repro["external_depth_params"] == {}

    # Absent external depth nodes are skipped immediately via get_node_names()
    class _FakeNode:
        def get_node_names(self):
            return ["guidance_node", "jaxa_control_node"]

        def create_client(self, *args, **kwargs):
            raise AssertionError("should not query absent external depth nodes")

    repro_gt = run_trial.build_reproducibility_snapshot(
        _FakeNode(),
        fake_scenario,
        repo_root=tmp_path,
    )
    assert repro_gt["external_depth_params"] == {}

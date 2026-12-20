"""Unit tests for Task 2 (progress, retreat_mask, summary fields) and Task 3 (dead_end_blocked)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from eval.gazebo.core import scenario as scenario_mod
from eval.gazebo.metrics import progress, summary as summary_mod, tracking
from eval.gazebo.recording import schema

_PATTERNS_YAML = (
    Path(__file__).resolve().parents[1] / "configs" / "gazebo_verification_patterns.yaml"
)


def _make_control(t, xs, ys=None, zs=None, quats=None):
    n = len(t)
    xs_arr = np.asarray(xs, dtype=float)
    ys_arr = np.zeros(n, dtype=float) if ys is None else np.asarray(ys, dtype=float)
    zs_arr = np.zeros(n, dtype=float) if zs is None else np.asarray(zs, dtype=float)
    if quats is None:
        q = np.tile([0.0, 0.0, 0.0, 1.0], (n, 1))
    else:
        q = np.asarray(quats, dtype=float)
    return {
        "sim_time": np.asarray(t, dtype=float),
        "x": xs_arr,
        "y": ys_arr,
        "z": zs_arr,
        "qx": q[:, 0],
        "qy": q[:, 1],
        "qz": q[:, 2],
        "qw": q[:, 3],
        "ref_x": xs_arr,
        "ref_y": ys_arr,
        "ref_z": zs_arr,
        "ref_qx": q[:, 0],
        "ref_qy": q[:, 1],
        "ref_qz": q[:, 2],
        "ref_qw": q[:, 3],
    }


def test_no_progress_stats_distance_and_backward_displacement():
    # Goal at x=10.0; robot advances steadily at first, then stalls/oscillates backward
    t = [0.0, 5.0, 10.0, 15.0, 25.0, 35.0, 40.0]
    x = [0.0, 0.2, 0.2, 0.1, 0.15, 0.25, 0.40]
    ctrl = _make_control(t, x)
    res = progress.no_progress_stats(
        ctrl, [10.0, 0.0, 0.0], window_s=20.0, min_net_dist_m=0.08, min_angle_deg=15.0
    )
    # Progress at t=5.0 (x=0.2, d=9.8); then backward to 0.1, 0.15, 0.25 (d=9.75 > 9.8-0.08)
    # until t=40.0 (x=0.40, d=9.6 <= 9.72). Max no-progress gap is 35.0 - 5.0 = 30.0 s.
    assert res["max_no_progress_s"] == pytest.approx(30.0)
    assert res["total_no_progress_s"] == pytest.approx(10.0)
    assert res["exceeded_window"] is True


def test_no_progress_stats_attitude_and_invalid_quaternions():
    # Stationary position, but rotates by 20 deg around Z at t=10.0, and has -q flip at t=20.0
    ang20 = np.radians(20.0) / 2.0
    q_id = [0.0, 0.0, 0.0, 1.0]
    q_rot20 = [0.0, 0.0, np.sin(ang20), np.cos(ang20)]
    q_neg = [-v for v in q_rot20]
    q_zero = [0.0, 0.0, 0.0, 0.0]
    t = [0.0, 5.0, 10.0, 20.0, 25.0, 35.0]
    quats = [q_id, q_id, q_rot20, q_neg, q_zero, q_rot20]
    ctrl = _make_control(t, [0.0] * len(t), quats=quats)
    res = progress.no_progress_stats(
        ctrl, [10.0, 0.0, 0.0], window_s=20.0, min_net_dist_m=0.08, min_angle_deg=15.0
    )
    # Progress at t=10.0 (20 deg rotation); -q_rot20 at t=20.0 is 0 deg change; zero-norm skipped
    assert res["max_no_progress_s"] == pytest.approx(25.0)
    assert res["total_no_progress_s"] == pytest.approx(5.0)
    assert res["exceeded_window"] is True


def test_no_progress_stats_edge_cases():
    ctrl = _make_control([0.0, 1.0], [0.0, np.nan])
    res = progress.no_progress_stats(ctrl, [1.0, 0.0, 0.0])
    assert res["max_no_progress_s"] is None
    assert res["total_no_progress_s"] == 0.0
    assert res["exceeded_window"] is False

    ctrl2 = _make_control([0.0, 5.0, 10.0], [0.0, 0.0, 0.0])
    res_masked = progress.no_progress_stats(
        ctrl2, [1.0, 0.0, 0.0], mask=np.array([True, False, False])
    )
    assert res_masked["max_no_progress_s"] is None
    assert res_masked["exceeded_window"] is False


def test_build_retreat_mask_variants():
    t = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    assert not np.any(tracking.build_retreat_mask(t, None))
    assert not np.any(tracking.build_retreat_mask(t, []))

    intervals = [
        [1.0, 2.0],
        {"t_start": 4.0, "t_end": 5.0},
        {"start": 10.0, "end": 5.0},  # inverted -> ignored
        "bad",
    ]
    m = tracking.build_retreat_mask(t, intervals)
    assert m.dtype == bool
    assert np.array_equal(m, np.array([False, True, True, False, True, True]))


def _write_synthetic_trial(
    trial_dir: Path,
    *,
    pattern: str = "gz_narrow_2h",
    expected_outcome: str | None = None,
    attitude_mode: str = "face_travel",
    goal_reached: bool = True,
    goal_result_type: str = "SUCCEEDED",
    departed: bool = True,
    end_t: float = 20.0,
    replan_log: str | None = None,
):
    trial_dir.mkdir(parents=True, exist_ok=True)
    times = np.linspace(0.0, end_t, int(end_t * 2) + 1)
    if departed:
        xs = np.linspace(0.0, 5.0 if goal_reached else 1.5, len(times))
    else:
        xs = np.zeros(len(times))

    with open(trial_dir / schema.CONTROL_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(schema.CONTROL_COLUMNS)
        tail = [0.0] * (len(schema.CONTROL_COLUMNS) - 15)
        for ti, xi in zip(times, xs):
            w.writerow(
                [
                    ti,
                    xi,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    xi,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    *tail,
                ]
            )

    with open(trial_dir / schema.WORLD_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(schema.WORLD_COLUMNS)
        for ti, xi in zip(times, xs):
            w.writerow([ti, xi, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])

    with open(trial_dir / schema.HUMANS_CSV, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(schema.HUMANS_COLUMNS)

    sc_dict = {
        "pattern": pattern,
        "method": "replan_space_gcopter_wls",
        "speed_mps": 0.15,
        "attitude_mode": attitude_mode,
        "look_at_camera": "main",
    }
    if expected_outcome is not None:
        sc_dict["expected_outcome"] = expected_outcome

    with open(trial_dir / "trial.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "label": f"{pattern}_test",
                "scenario": sc_dict,
                "start_xyz": [0.0, 0.0, 0.0],
                "goal_xyz": [5.0, 0.0, 0.0],
                "goal_sent_sim_time": 0.0,
                "goal_reached": goal_reached,
                "goal_result_type": goal_result_type,
                "spawned": [],
            },
            f,
        )

    if replan_log is not None:
        (trial_dir / schema.REPLAN_LOG).write_text(replan_log, encoding="utf-8")


def test_summary_task2_and_task3_integration(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(summary_mod.clearance, "wall_clearance", lambda w, _m=None: (w["sim_time"], np.full(len(w["sim_time"]), 0.25)))
    monkeypatch.setattr(summary_mod, "_refine_closest_with_interpolation", lambda t, d, mask, *a, **kw: {"distance_m": float(np.min(d[mask])) if np.any(mask) else float(np.min(d)), "sim_time": 1.0})

    # 1. Unreachable dead_end_blocked with SAFE_HOLD -> ABORT within 45s
    gk_log = (
        "gatekeeper: summary (state=SAFE_HOLD, yield_dwell_s=1.00, backup_stop_dwell_s=0.00, "
        "emergency_brake_dwell_s=0.00, transition_count=2, safe_hold_dwell_s=2.00, escalation_level=3)\n"
        "gatekeeper: summary (state=ABORT, yield_dwell_s=1.00, backup_stop_dwell_s=0.00, "
        "emergency_brake_dwell_s=0.00, transition_count=3, safe_hold_dwell_s=5.00, escalation_level=3)\n"
    )
    t_abort = tmp_path / "t_abort"
    _write_synthetic_trial(
        t_abort,
        pattern="dead_end_blocked",
        goal_reached=False,
        goal_result_type="ABORTED",
        departed=True,
        end_t=30.0,
        replan_log=gk_log,
    )
    s_abort = summary_mod.summarize_trial(str(t_abort))
    assert s_abort["expected_outcome"] == "abort"
    assert s_abort["motion"]["termination_time_s"] == pytest.approx(30.0)
    assert s_abort["full_min_wall_m"] == pytest.approx(0.25)
    assert s_abort["full_min_human_m"] is None
    assert s_abort["pre_departure_abort"] is False
    assert s_abort["safe_hold_to_abort_within_45s"] is True
    assert s_abort["unreachable_termination_success"] is True
    assert "max_no_progress_s" in s_abort["progress"]
    assert "fov_aligned_fraction" in s_abort["tracking"]

    # 2. Pre-departure abort (depart is None, ABORTED)
    t_pre = tmp_path / "t_pre"
    _write_synthetic_trial(
        t_pre,
        pattern="gz_narrow_2h",
        goal_reached=False,
        goal_result_type="ABORTED",
        departed=False,
        end_t=10.0,
        replan_log=gk_log,
    )
    s_pre = summary_mod.summarize_trial(str(t_pre))
    assert s_pre["expected_outcome"] == "reach"
    assert s_pre["pre_departure_abort"] is True
    assert s_pre["unreachable_termination_success"] is None

    # 3. Exceeding 45s fails safe_hold_to_abort_within_45s and unreachable_termination_success
    t_slow = tmp_path / "t_slow"
    _write_synthetic_trial(
        t_slow,
        pattern="dead_end_blocked",
        goal_reached=False,
        goal_result_type="ABORTED",
        departed=True,
        end_t=50.0,
        replan_log=gk_log,
    )
    s_slow = summary_mod.summarize_trial(str(t_slow))
    assert s_slow["motion"]["termination_time_s"] == pytest.approx(50.0)
    assert s_slow["safe_hold_to_abort_within_45s"] is False
    assert s_slow["unreachable_termination_success"] is False

    # 4. retreat_intervals wiring + refresh_log_sections consistency
    monkeypatch.setattr(
        summary_mod,
        "parse_gatekeeper",
        lambda _txt: {
            "enabled": True,
            "final_state": "ABORT",
            "safe_hold_count": 1,
            "safe_hold_dwell_s": 5.0,
            "abort_count": 1,
            "retreat_intervals": [[2.0, 4.0]],
            "pre_departure_abort": False,
        },
    )
    refreshed = summary_mod.refresh_log_sections(str(t_abort))
    assert refreshed["tracking"]["retreat_sample_count"] > 0
    assert refreshed["safe_hold_to_abort_within_45s"] is True
    assert refreshed["unreachable_termination_success"] is True

    # 5. attitude_mode != face_travel preserves None heading fields
    t_look = tmp_path / "t_look"
    _write_synthetic_trial(t_look, attitude_mode="look_at", end_t=10.0)
    s_look = summary_mod.summarize_trial(str(t_look))
    assert s_look["tracking"]["heading_err_rms_deg"] is None
    assert s_look["tracking"]["heading_err_max_deg"] is None


def test_dead_end_blocked_pattern_and_scenario_expected_outcome():
    patterns = scenario_mod.load_patterns(_PATTERNS_YAML)
    assert "dead_end_blocked" in patterns
    assert patterns["dead_end_blocked"] == patterns["gz_blocked_corridor"]

    sc_dead = scenario_mod.Scenario(
        "dead_end_blocked", "replan_space_gcopter_wls", 0.15, pattern_file=str(_PATTERNS_YAML)
    )
    assert sc_dead.expected_outcome == "abort"
    assert sc_dead.to_dict()["expected_outcome"] == "abort"

    sc_blocked = scenario_mod.Scenario(
        "gz_blocked_corridor", "replan_space_gcopter_wls", 0.15, pattern_file=str(_PATTERNS_YAML)
    )
    assert sc_blocked.expected_outcome == "abort"

    sc_reach = scenario_mod.Scenario(
        "gz_narrow_2h", "replan_space_gcopter_wls", 0.15, pattern_file=str(_PATTERNS_YAML)
    )
    assert sc_reach.expected_outcome == "reach"

    with pytest.raises(ValueError, match="expected_outcome"):
        scenario_mod.Scenario(
            "gz_narrow_2h",
            "replan_space_gcopter_wls",
            0.15,
            pattern_file=str(_PATTERNS_YAML),
            expected_outcome="invalid",
        )


def test_gk_outcome_flags_safe_hold_to_abort_and_int_result():
    base_gk = {
        "safe_hold_count": 1,
        "safe_hold_dwell_s": 5.0,
        "abort_count": 1,
        "final_state": "ABORT",
    }

    # Explicit safe_hold_to_abort_s overrides termination_time_s > 45s
    res_fast_sh = summary_mod._gk_outcome_flags(
        goal_reached=False,
        goal_result_type=1,
        depart_is_none=False,
        termination_time_s=60.0,
        collided=False,
        expected_outcome="abort",
        gk_summary={**base_gk, "safe_hold_to_abort_s": 12.0},
    )
    assert res_fast_sh["safe_hold_to_abort_within_45s"] is True
    assert res_fast_sh["unreachable_termination_success"] is True

    res_slow_sh = summary_mod._gk_outcome_flags(
        goal_reached=False,
        goal_result_type=1,
        depart_is_none=False,
        termination_time_s=60.0,
        collided=False,
        expected_outcome="abort",
        gk_summary={**base_gk, "safe_hold_to_abort_s": 50.0},
    )
    assert res_slow_sh["safe_hold_to_abort_within_45s"] is False
    assert res_slow_sh["unreachable_termination_success"] is False

    # Timestamp pair fallback when safe_hold_to_abort_s is absent
    res_ts = summary_mod._gk_outcome_flags(
        goal_reached=False,
        goal_result_type=1,
        depart_is_none=False,
        termination_time_s=60.0,
        collided=False,
        expected_outcome="abort",
        gk_summary={
            **base_gk,
            "first_safe_hold_sim_time": 25.0,
            "abort_sim_time": 40.0,
        },
    )
    assert res_ts["safe_hold_to_abort_within_45s"] is True

    res_ts_slow = summary_mod._gk_outcome_flags(
        goal_reached=False,
        goal_result_type=1,
        depart_is_none=False,
        termination_time_s=60.0,
        collided=False,
        expected_outcome="abort",
        gk_summary={
            **base_gk,
            "first_safe_hold_sim_time": 10.0,
            "abort_sim_time": 56.0,
        },
    )
    assert res_ts_slow["safe_hold_to_abort_within_45s"] is False

    # Real integer goal_result_type = 1 triggers pre_departure_abort when depart_is_none
    res_int_pre = summary_mod._gk_outcome_flags(
        goal_reached=False,
        goal_result_type=1,
        depart_is_none=True,
        termination_time_s=5.0,
        collided=False,
        expected_outcome="reach",
        gk_summary=None,
    )
    assert res_int_pre["pre_departure_abort"] is True

    res_int_ok = summary_mod._gk_outcome_flags(
        goal_reached=False,
        goal_result_type=0,
        depart_is_none=True,
        termination_time_s=5.0,
        collided=False,
        expected_outcome="reach",
        gk_summary=None,
    )
    assert res_int_ok["pre_departure_abort"] is False


def test_refresh_log_sections_backfills_legacy_summary(tmp_path: Path):
    gk_log = (
        "gatekeeper: summary (state=SAFE_HOLD, yield_dwell_s=1.00, backup_stop_dwell_s=0.00, "
        "emergency_brake_dwell_s=0.00, transition_count=2, safe_hold_dwell_s=2.00, escalation_level=3)\n"
        "gatekeeper: summary (state=ABORT, yield_dwell_s=1.00, backup_stop_dwell_s=0.00, "
        "emergency_brake_dwell_s=0.00, transition_count=3, safe_hold_dwell_s=5.00, escalation_level=3)\n"
    )
    t_legacy = tmp_path / "t_legacy"
    _write_synthetic_trial(
        t_legacy,
        pattern="dead_end_blocked",
        goal_reached=False,
        goal_result_type=1,
        departed=True,
        end_t=30.0,
        replan_log=gk_log,
    )
    legacy_summary = {
        "label": "dead_end_blocked_test",
        "scenario": {
            "pattern": "dead_end_blocked",
            "method": "replan_space_gcopter_wls",
            "speed_mps": 0.15,
            "attitude_mode": "face_travel",
            "look_at_camera": "main",
        },
        "goal_reached": False,
        "goal_result_type": 1,
        "collision": False,
        "motion": {
            "pre_departure_s": 0.5,
            "total_time_s": None,
        },
    }
    (t_legacy / "summary.json").write_text(json.dumps(legacy_summary), encoding="utf-8")

    refreshed = summary_mod.refresh_log_sections(str(t_legacy))
    assert refreshed["motion"]["termination_time_s"] == pytest.approx(30.0)
    assert "max_no_progress_s" in refreshed["progress"]
    assert refreshed["safe_hold_to_abort_within_45s"] is True
    assert refreshed["unreachable_termination_success"] is True

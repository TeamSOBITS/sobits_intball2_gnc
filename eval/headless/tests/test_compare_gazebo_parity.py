"""Unit tests for eval/headless/compare_gazebo_parity.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.headless import compare_gazebo_parity as cgp


def _make_gazebo_summary(
    *,
    pattern: str,
    speed_mps: float = 0.15,
    max_depth_m: float = 2.5,
    depth_source: str = "virtual",
    attitude_mode: str = "face_travel",
    goal_reached: bool = True,
    collision: bool = False,
    travel_time_s: float = 50.0,
    path_length_m: float = 6.0,
    min_wall_m: float = 0.18,
    min_human_m: float = 0.25,
    include_fan_duty: bool = True,
    gk_transitions: int = 1,
    gk_yield_s: float = 2.0,
) -> dict:
    data: dict = {
        "label": f"{pattern}_replan_x_wls_v{speed_mps}_d{max_depth_m}",
        "scenario": {
            "pattern": pattern,
            "method": "replan_x_wls",
            "speed_mps": speed_mps,
            "max_depth_m": max_depth_m,
            "depth_source": depth_source,
            "attitude_mode": attitude_mode,
        },
        "goal_reached": goal_reached,
        "collision": collision,
        "avoidance_success": bool(goal_reached and not collision),
        "full_min_wall_m": min_wall_m,
        "full_min_human_m": min_human_m,
        "motion": {
            "travel_time_s": travel_time_s,
            "total_time_s": travel_time_s + 10.0,
            "path_length_m": path_length_m,
            "speed_max_mps": 0.152,
        },
        "tracking": {
            "setpoint_distance_m": {"rms": 0.006, "max": 0.02},
            "attitude_deg": {"rms": 2.5, "max": 18.0},
            "heading_err_rms_deg": 2.8,
        },
        "wrench_usage": {
            "total": {"p95": 0.96, "max": 0.98},
        },
        "replan": {
            "replans": 4,
            "solve_s": {"n": 4, "p95": 1.05, "max": 1.10},
            "lag_s": {"n": 4, "p95": 0.85, "max": 0.95},
            "rest_replan_failures": {"count": 0},
        },
        "gatekeeper": {
            "enabled": True,
            "final_state": "NOMINAL",
            "transition_count": gk_transitions,
            "yield_dwell_s": gk_yield_s,
            "backup_stop_dwell_s": 0.0,
            "gatekeeper_emergency_brake_dwell_s": 0.0,
            "safe_hold_dwell_s": 0.0,
        },
        "provenance": {
            "code_commit": "33b42bb24cac3d3c90d98d88a9dc7f7c4869cb90",
            "timeout_sim_s": 300.0,
        },
    }
    if include_fan_duty:
        data["fan_duty"] = {
            "mean": 0.40,
            "max": 0.99,
            "saturated_fraction": 0.05,
            "zero_dropouts": 3,
        }
    return data


def _make_headless_trial(
    *,
    pattern: str,
    success: bool = True,
    collision: bool = False,
    flight_time_s: float = 55.0,
    path_length_m: float = 6.2,
    min_wall_m: float = 0.20,
    min_human_m: float | None = 0.28,
    track_err_rms_m: float = 0.008,
    att_err_rms_deg: float = 4.0,
) -> dict:
    return {
        "pattern": pattern,
        "method": "replan_space_gcopter_wls",
        "attitude_mode": "face_travel",
        "success": success,
        "arrived": success,
        "collision": collision,
        "flight_time_s": flight_time_s,
        "path_length_m": path_length_m,
        "min_wall_clearance_m": min_wall_m,
        "min_human_clearance_m": min_human_m,
        "track_err_rms_m": track_err_rms_m,
        "att_err_rms_deg": att_err_rms_deg,
        "heading_err_rms_deg": 4.2,
        "max_speed_mps": 0.151,
        "fan_saturation_frac": 0.02,
        "wrench_usage_p95": 0.92,
        "wrench_usage_max": 0.98,
        "replan_count": 5,
        "replan_failures": 0,
        "solve_p95_ms": 450.0,
        "solve_max_ms": 720.0,
        "plan_lag_p95_ms": 120.0,
        "plan_lag_max_ms": 180.0,
        "yield_dwell_s": 1.5,
        "backup_stop_dwell_s": 0.0,
        "gatekeeper_emergency_brake_dwell_s": 0.0,
    }


def test_normalize_gazebo_with_control_csv_fallback() -> None:
    summary = _make_gazebo_summary(pattern="gz_narrow_2h", include_fan_duty=False)
    csv_text = (
        "sim_time,duty0,duty1,duty2,duty3,duty4,duty5,duty6,duty7\n"
        "1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0\n"
        "1.1,1.0,0.2,0.2,0.2,0.2,0.2,0.2,0.2\n"
    )
    rec = cgp.normalize_gazebo_record(
        summary,
        source="mock:summary.json",
        control_csv_text=csv_text,
    )
    assert rec["pattern"] == "gz_narrow_2h"
    assert rec["replan_solve_p95_ms"] == pytest.approx(1050.0)
    assert rec["replan_lag_p95_ms"] == pytest.approx(850.0)
    assert rec["fan_duty_sat_frac"] == pytest.approx(0.5)
    assert rec["zero_dropouts"] == 1
    assert rec["fan_duty_mean"] == pytest.approx(2.4 / 16.0)


def test_load_headless_results_formats(tmp_path: Path) -> None:
    trial = _make_headless_trial(pattern="gz_cross_1")

    list_file = tmp_path / "list.json"
    list_file.write_text(json.dumps([trial]), encoding="utf-8")
    assert len(cgp.load_headless_results(list_file)) == 1

    trials_file = tmp_path / "wrapped.json"
    trials_file.write_text(json.dumps({"trials": [trial, trial]}), encoding="utf-8")
    assert len(cgp.load_headless_results(trials_file)) == 2

    nested_dir = tmp_path / "runs" / "r0"
    nested_dir.mkdir(parents=True)
    (nested_dir / "metrics.json").write_text(json.dumps(trial), encoding="utf-8")
    loaded = cgp.load_headless_results(tmp_path / "runs")
    assert len(loaded) == 1
    assert loaded[0]["pattern"] == "gz_cross_1"


def test_comparison_deltas_and_headless_only_dead_end() -> None:
    gz_recs = [
        cgp.normalize_gazebo_record(
            _make_gazebo_summary(pattern="gz_narrow_2h", travel_time_s=48.0, path_length_m=6.0),
            source="gz0",
        ),
        cgp.normalize_gazebo_record(
            _make_gazebo_summary(pattern="gz_narrow_2h", travel_time_s=52.0, path_length_m=6.4),
            source="gz1",
        ),
        cgp.normalize_gazebo_record(
            _make_gazebo_summary(pattern="gz_patrol_1", travel_time_s=60.0),
            source="gz2",
        ),
    ]
    hl_recs = [
        cgp.normalize_headless_record(
            _make_headless_trial(pattern="gz_narrow_2h", flight_time_s=55.0, path_length_m=6.1),
            source="hl0",
        ),
        cgp.normalize_headless_record(
            _make_headless_trial(
                pattern="dead_end_blocked",
                success=False,
                collision=False,
                flight_time_s=42.0,
                min_human_m=None,
            ),
            source="hl1",
        ),
    ]

    report = cgp.build_comparison_report(
        gz_recs,
        hl_recs,
        target_patterns=("gz_narrow_2h", "gz_patrol_1"),
    )
    by_pat = {r["pattern"]: r for r in report["patterns"]}

    assert by_pat["gz_narrow_2h"]["status"] == "compared"
    assert by_pat["gz_narrow_2h"]["gazebo"]["time_s"]["median"] == pytest.approx(50.0)
    assert by_pat["gz_narrow_2h"]["delta"]["time_s_median"] == pytest.approx(5.0)
    assert by_pat["gz_narrow_2h"]["delta"]["time_s_median_pct"] == pytest.approx(10.0)

    assert by_pat["gz_patrol_1"]["status"] == "gazebo_only"
    assert by_pat["dead_end_blocked"]["status"] == "headless_only"

    # Must be strictly valid JSON without NaN/Inf.
    json.dumps(report, allow_nan=False)

    md = cgp.format_markdown(report, gazebo_only=False)
    assert "`gz_narrow_2h`" in md
    assert "`dead_end_blocked`" in md
    assert "headless_only" in md
    assert "10.0%" in md


def test_cli_gazebo_dir_and_outputs(tmp_path: Path) -> None:
    gz_trial_dir = tmp_path / "gz" / "trial_000"
    gz_trial_dir.mkdir(parents=True)
    (gz_trial_dir / "summary.json").write_text(
        json.dumps(_make_gazebo_summary(pattern="gz_cross_1")),
        encoding="utf-8",
    )
    # Non-matching speed should be filtered out.
    gz_fast_dir = tmp_path / "gz" / "trial_fast"
    gz_fast_dir.mkdir(parents=True)
    (gz_fast_dir / "summary.json").write_text(
        json.dumps(_make_gazebo_summary(pattern="gz_cross_1", speed_mps=0.24)),
        encoding="utf-8",
    )

    hl_file = tmp_path / "results.json"
    hl_file.write_text(
        json.dumps({"trials": [_make_headless_trial(pattern="gz_cross_1")]}),
        encoding="utf-8",
    )
    out_md = tmp_path / "report.md"
    out_json = tmp_path / "report.json"

    rc = cgp.main(
        [
            "--gazebo-dir",
            str(tmp_path / "gz"),
            "--patterns",
            "gz_cross_1",
            "--headless-json",
            str(hl_file),
            "--out-md",
            str(out_md),
            "--out-json",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_md.is_file()
    assert out_json.is_file()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["gazebo_trial_count"] == 1
    assert data["patterns"][0]["pattern"] == "gz_cross_1"
    assert data["patterns"][0]["status"] == "compared"


def test_real_gazebo_archive_five_patterns_baseline(tmp_path: Path) -> None:
    import subprocess

    repo_root = Path(__file__).resolve().parents[3]
    probe = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", cgp.DEFAULT_GAZEBO_REF],
        cwd=str(repo_root),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if probe.returncode == 0:
        records = cgp.load_gazebo_from_git(repo_root=repo_root)
    else:
        # Podman mounts only ros2_gnc_ws so the worktree's parent .git is absent;
        # exercise the identical 5-pattern baseline path with synthetic summaries.
        for idx, pat in enumerate(cgp.DEFAULT_PATTERNS):
            d = tmp_path / f"t_{idx}_{pat}"
            d.mkdir(parents=True)
            (d / "summary.json").write_text(
                json.dumps(_make_gazebo_summary(pattern=pat, travel_time_s=45.0 + idx)),
                encoding="utf-8",
            )
        records = cgp.load_gazebo_from_dir(tmp_path)

    report = cgp.build_comparison_report(records, target_patterns=cgp.DEFAULT_PATTERNS)
    by_pat = {r["pattern"]: r for r in report["patterns"]}

    assert len(cgp.DEFAULT_PATTERNS) == 5
    for pat in cgp.DEFAULT_PATTERNS:
        assert pat in by_pat, f"missing pattern {pat}"
        assert by_pat[pat]["gazebo"]["n"] >= 1, f"expected n >= 1 for {pat}"
        assert by_pat[pat]["status"] == "gazebo_only"

    md = cgp.format_markdown(report, gazebo_only=True)
    for pat in cgp.DEFAULT_PATTERNS:
        assert f"`{pat}`" in md


def test_normalize_headless_subtracts_pre_align_s() -> None:
    rec = cgp.normalize_headless_record(
        {
            "pattern": "gz_narrow_2h",
            "method": "replan_space_gcopter_wls",
            "metrics": {
                "arrived": True,
                "collision": False,
                "flight_time_s": 50.0,
                "pre_align_s": 8.5,
            },
        },
        source="synthetic",
    )
    assert rec["time_s"] == pytest.approx(41.5)
    assert rec["total_time_s"] == pytest.approx(50.0)
    assert rec["pre_align_s"] == pytest.approx(8.5)

    # Without positive pre_align_s, time_s falls back to flight_time_s.
    rec_no_align = cgp.normalize_headless_record(
        {
            "pattern": "gz_narrow_2h",
            "method": "replan_space_gcopter_wls",
            "metrics": {"arrived": True, "collision": False, "flight_time_s": 40.0},
        },
        source="synthetic",
    )
    assert rec_no_align["time_s"] == pytest.approx(40.0)
    assert rec_no_align["total_time_s"] == pytest.approx(40.0)

    # Explicit travel_time_s takes precedence over flight_time_s - pre_align_s.
    rec_explicit = cgp.normalize_headless_record(
        {
            "pattern": "gz_patrol_1",
            "method": "replan_space_gcopter_wls",
            "metrics": {
                "arrived": True,
                "collision": False,
                "flight_time_s": 79.06,
                "pre_align_s": 9.61,
                "travel_time_s": 44.2,
            },
        },
        source="synthetic",
    )
    assert rec_explicit["time_s"] == pytest.approx(44.2)
    assert rec_explicit["total_time_s"] == pytest.approx(79.06)
    assert rec_explicit["pre_align_s"] == pytest.approx(9.61)


def test_control_csv_fallback_uses_0989_saturation_threshold() -> None:
    header = "duty0,duty1,duty2,duty3,duty4,duty5,duty6,duty7\n"
    row_below = "0.988,0.1,0.1,0.1,0.1,0.1,0.1,0.1\n"
    row_at = "0.989,0.1,0.1,0.1,0.1,0.1,0.1,0.1\n"
    stats = cgp._parse_control_csv_fallback(header + row_below + row_at)
    assert cgp.DUTY_SATURATION == pytest.approx(0.989)
    assert stats["fan_duty_sat_frac"] == pytest.approx(0.5)


def test_metrics_duty_saturation_0989_and_zero_dropouts_excludes_t0() -> None:
    import numpy as np

    from eval.headless.core.defaults import load_defaults
    from eval.headless.core.esdf import JemEsdf
    from eval.headless.core.metrics import DUTY_SATURATION, compute_trial_metrics

    assert DUTY_SATURATION == pytest.approx(0.989)
    ssot = load_defaults()
    esdf = JemEsdf(ssot.maps_dir)

    t = np.array([0.0, 0.02, 0.04, 0.06], dtype=np.float64)
    pos = np.broadcast_to(np.array([10.936, -3.030, 5.0]), (4, 3)).copy()
    vel = np.zeros((4, 3), dtype=np.float64)
    quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (4, 1))
    omega = np.zeros((4, 3), dtype=np.float64)
    f_cmd = np.zeros((4, 3), dtype=np.float64)
    tau_cmd = np.zeros((4, 3), dtype=np.float64)
    duties = np.array(
        [
            [0.0] * 8,  # t=0 pre-control init sample -> must be excluded from zero_dropouts
            [0.988, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],  # below 0.989
            [0.989, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],  # saturated (>= 0.989)
            [0.0] * 8,  # mid-flight dropout -> must be counted
        ],
        dtype=np.float64,
    )

    m = compute_trial_metrics(
        t=t,
        pos=pos,
        vel=vel,
        quat=quat,
        omega=omega,
        pos_des=pos,
        q_des=quat,
        force_body_cmd=f_cmd,
        torque_body_cmd=tau_cmd,
        duties=duties,
        goal=np.array([10.936, -3.030, 5.0]),
        ssot=ssot,
        esdf=esdf,
        obstacles=(),
    )
    assert m["fan_saturation_frac"] == pytest.approx(1.0 / 4.0)
    assert m["zero_dropouts"] == 1


"""Unit tests for Gatekeeper metrics wiring across GuidanceExecutor and eval/gazebo."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from eval.gazebo.core import aggregate as agg
from eval.gazebo.metrics import summary as summary_mod
from eval.gazebo.recording import schema
from eval.gazebo.recording.log_scan import parse_gatekeeper, parse_replans


def _make_fake_executor(clock_state, log_lines):
    from sobits_intball2_gnc.guidance.executor.guidance_executor import GuidanceExecutor

    class _FakeTf:
        def get_pose(self):
            return (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0]), clock_state["t"] + 1.0)

    class _FakePub:
        def publish(self, *args, **kwargs):
            pass

    class _FakeLogger:
        def info(self, msg):
            log_lines.append(str(msg))

        def warn(self, msg):
            log_lines.append("WARN: " + str(msg))

        def error(self, msg):
            log_lines.append("ERROR: " + str(msg))

    def _spin(dt):
        clock_state["t"] += float(dt)

    return GuidanceExecutor(
        _FakeTf(),
        _FakePub(),
        _FakePub(),
        clock_seconds_fn=lambda: clock_state["t"],
        spin_fn=_spin,
        logger=_FakeLogger(),
        rate=10.0,
        align_pos_tolerance_m=0.1,
        align_pos_settle_time=0.0,
        align_pos_timeout=1.0,
    )


class _ScriptedTracker:
    """Minimal tracker stub with optional Gatekeeper metrics sequence."""

    def __init__(self, duration_s: float, gk_sequence=None):
        self.total_duration = float(duration_s)
        self.last_body_angular = (np.zeros(3), np.zeros(3))
        self.last_replan_occurred = False
        self.fallback_events = []
        self.failed = None
        self._gk_sequence = list(gk_sequence) if gk_sequence is not None else None
        self._idx = -1

    @property
    def gatekeeper_metrics(self):
        if self._gk_sequence is None:
            return None
        idx = min(max(self._idx, 0), len(self._gk_sequence) - 1)
        return dict(self._gk_sequence[idx])

    def sample(self, t):
        self._idx += 1
        return (
            np.array([1.0, 0.0, 0.0]),
            np.zeros(3),
            np.zeros(3),
            np.array([0.0, 0.0, 0.0, 1.0]),
        )


def test_guidance_executor_v1_default_off_emits_no_gatekeeper_logs():
    clock = {"t": 0.0}
    logs: list[str] = []
    executor = _make_fake_executor(clock, logs)
    tracker = _ScriptedTracker(duration_s=0.15, gk_sequence=None)

    status = executor._run_trajectory(
        tracker,
        np.array([1.0, 0.0, 0.0]),
        feedback_cb=lambda *_a: None,
        is_cancel_requested=lambda: False,
    )
    assert status == "success"
    assert executor.last_gatekeeper_metrics is None
    assert not any("gatekeeper:" in line for line in logs)
    assert parse_gatekeeper("\n".join(logs)) is None


def test_guidance_executor_logs_gatekeeper_transitions_and_final_summary():
    clock = {"t": 0.0}
    logs: list[str] = []
    executor = _make_fake_executor(clock, logs)
    gk_seq = [
        {
            "state": "NOMINAL",
            "yield_dwell_s": 0.0,
            "backup_stop_dwell_s": 0.0,
            "emergency_brake_dwell_s": 0.0,
            "transition_count": 0,
        },
        {
            "state": "YIELD",
            "yield_dwell_s": 0.5,
            "backup_stop_dwell_s": 0.0,
            "emergency_brake_dwell_s": 0.0,
            "transition_count": 1,
        },
        {
            "state": "BACKUP_STOP",
            "yield_dwell_s": 0.5,
            "backup_stop_dwell_s": 1.25,
            "emergency_brake_dwell_s": 0.0,
            "transition_count": 2,
        },
        {
            "state": "NOMINAL",
            "yield_dwell_s": 0.5,
            "backup_stop_dwell_s": 1.25,
            "emergency_brake_dwell_s": 0.35,
            "transition_count": 3,
        },
    ]
    tracker = _ScriptedTracker(duration_s=0.35, gk_sequence=gk_seq)

    status = executor._run_trajectory(
        tracker,
        np.array([1.0, 0.0, 0.0]),
        feedback_cb=lambda *_a: None,
        is_cancel_requested=lambda: False,
    )
    assert status == "success"
    gk_lines = [line for line in logs if "gatekeeper:" in line]
    assert len(gk_lines) >= 2
    assert executor.last_gatekeeper_metrics["transition_count"] == 3

    joined = "\n".join(logs)
    parsed = parse_gatekeeper(joined)
    assert parsed is not None
    assert parsed["enabled"] is True
    assert parsed["final_state"] == "NOMINAL"
    assert parsed["yield_dwell_s"] == pytest.approx(0.0)
    assert parsed["backup_stop_dwell_s"] == pytest.approx(1.25)
    assert parsed["gatekeeper_emergency_brake_dwell_s"] == pytest.approx(0.35)
    assert parsed["transition_count"] == 3

    # Must not be counted as unparsed replanning lines
    replan_parsed = parse_replans(joined)
    assert replan_parsed["unparsed_replanning_lines"] == 0


def test_guidance_executor_logs_gatekeeper_summary_on_cancel():
    clock = {"t": 0.0}
    logs: list[str] = []
    executor = _make_fake_executor(clock, logs)
    gk_seq = [
        {
            "state": "EMERGENCY_BRAKE",
            "yield_dwell_s": 0.2,
            "backup_stop_dwell_s": 0.4,
            "emergency_brake_dwell_s": 1.8,
            "transition_count": 2,
        }
    ]
    tracker = _ScriptedTracker(duration_s=5.0, gk_sequence=gk_seq)
    calls = {"n": 0}

    def _cancel_after_one():
        calls["n"] += 1
        return calls["n"] >= 2

    status = executor._run_trajectory(
        tracker,
        np.array([1.0, 0.0, 0.0]),
        feedback_cb=lambda *_a: None,
        is_cancel_requested=_cancel_after_one,
    )
    assert status == "canceled"
    parsed = parse_gatekeeper("\n".join(logs))
    assert parsed is not None
    assert parsed["final_state"] == "EMERGENCY_BRAKE"
    assert parsed["gatekeeper_emergency_brake_dwell_s"] == pytest.approx(1.8)


def _write_minimal_trial(trial_dir: Path, method: str, replan_log_text: str | None) -> None:
    trial_dir.mkdir(parents=True, exist_ok=True)
    with open(trial_dir / "trial.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "label": f"pat_a_{method}",
                "scenario": {
                    "pattern": "a",
                    "method": method,
                    "speed_mps": 0.15,
                    "max_depth_m": 3.0,
                    "envelope": None,
                    "depth_source": "virtual",
                    "look_at_camera": "main",
                    "attitude_mode": "face_travel",
                },
                "start_xyz": [0.0, 0.0, 0.0],
                "goal_xyz": [1.0, 0.0, 0.0],
                "goal_sent_sim_time": 0.0,
                "goal_reached": True,
                "spawned": [],
            },
            f,
        )
    with open(trial_dir / schema.CONTROL_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(schema.CONTROL_COLUMNS)
        for t, x in [(0.0, 0.0), (1.0, 0.5), (2.0, 1.0)]:
            w.writerow(
                [t, x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
                + [x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
                + [0.1] * schema.N_FANS
                + [0.0] * 6
                + [0.0, 0.0, 0.0, 0.0]
            )
    with open(trial_dir / schema.WORLD_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(schema.WORLD_COLUMNS)
        for t, x in [(0.0, 0.0), (1.0, 0.5), (2.0, 1.0)]:
            w.writerow([t, x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    with open(trial_dir / schema.HUMANS_CSV, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(schema.HUMANS_COLUMNS)
    if replan_log_text is not None:
        (trial_dir / schema.REPLAN_LOG).write_text(replan_log_text, encoding="utf-8")


def test_summarize_trial_and_refresh_gatekeeper_and_legacy_compat(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        summary_mod.clearance,
        "wall_clearance",
        lambda world, _mesh_dir=None: (np.asarray(world["sim_time"]), np.full(len(world["sim_time"]), 0.5)),
    )

    # 1. replan_space_gcopter trial with gatekeeper summary in replan.log
    t_x = tmp_path / "pat_a_replan_space_gcopter_000"
    _write_minimal_trial(
        t_x,
        "replan_space_gcopter",
        "[GuidanceExecutor] gatekeeper: summary (state=NOMINAL, yield_dwell_s=1.400, "
        "backup_stop_dwell_s=0.600, emergency_brake_dwell_s=0.250, transition_count=4)\n",
    )
    s_x = summary_mod.summarize_trial(str(t_x))
    assert "gatekeeper" in s_x
    assert s_x["gatekeeper"]["yield_dwell_s"] == pytest.approx(1.4)
    assert s_x["gatekeeper"]["backup_stop_dwell_s"] == pytest.approx(0.6)
    assert s_x["gatekeeper"]["gatekeeper_emergency_brake_dwell_s"] == pytest.approx(0.25)
    assert s_x["gatekeeper"]["transition_count"] == 4
    assert s_x["gatekeeper"]["final_state"] == "NOMINAL"

    # 2. v1.0 / replan_gcopter trial without gatekeeper log
    t_v1 = tmp_path / "pat_a_replan_gcopter_000"
    _write_minimal_trial(t_v1, "replan_gcopter", "")
    s_v1 = summary_mod.summarize_trial(str(t_v1))
    assert "gatekeeper" not in s_v1

    # 3. refresh_log_sections backfills gatekeeper when replan.log has it
    summary_json_x = t_x / "summary.json"
    stripped = json.loads(summary_json_x.read_text(encoding="utf-8"))
    stripped.pop("gatekeeper", None)
    summary_json_x.write_text(json.dumps(stripped), encoding="utf-8")
    refreshed = summary_mod.refresh_log_sections(str(t_x))
    assert refreshed["gatekeeper"]["yield_dwell_s"] == pytest.approx(1.4)
    assert refreshed["gatekeeper"]["gatekeeper_emergency_brake_dwell_s"] == pytest.approx(0.25)


def test_aggregate_backward_compat_and_gatekeeper_table(tmp_path: Path):
    # Legacy run directory (simulating data/gazebo-results-20261211 with NO gatekeeper keys)
    legacy_dir = tmp_path / "legacy_run"
    legacy_trial = legacy_dir / "pat_a_replan_gcopter_000"
    legacy_trial.mkdir(parents=True)
    legacy_summary = {
        "label": "pat_a_replan_gcopter",
        "scenario": {
            "pattern": "a",
            "method": "replan_gcopter",
            "speed_mps": 0.15,
            "max_depth_m": 3.0,
            "envelope": None,
            "depth_source": "virtual",
            "look_at_camera": "main",
            "attitude_mode": "face_travel",
        },
        "goal_reached": True,
        "collision": False,
        "avoidance_success": True,
        "final_goal_error_m": 0.02,
        "closest_approach": {"wall": {"distance_m": 0.35}},
        "motion": {"travel_time_s": 20.0},
        "tracking": {"position_cross_track_m": {"rms": 0.01}},
        "fan_duty": {"saturated_fraction": 0.0},
    }
    (legacy_trial / "summary.json").write_text(json.dumps(legacy_summary), encoding="utf-8")

    legacy_rows = agg.aggregate(str(legacy_dir), warn_duplicates=False)
    assert len(legacy_rows) == 1
    lm = legacy_rows[0]["metrics"]
    assert lm["yield_dwell_s"]["n"] == 0
    assert lm["yield_dwell_s"]["mean"] is None
    assert lm["backup_stop_dwell_s"]["n"] == 0
    assert lm["gatekeeper_emergency_brake_dwell_s"]["n"] == 0
    legacy_md = agg.summary_markdown_table(legacy_rows)
    assert "Yield (s)" not in legacy_md
    assert "BackupStop (s)" not in legacy_md
    assert "GK E-Brake (s)" not in legacy_md

    # Mixed run directory: replan_gcopter (no gatekeeper) + replan_space_gcopter (with gatekeeper)
    mixed_dir = tmp_path / "mixed_run"
    for idx, (yd, bsd, ebd) in enumerate([(1.0, 0.5, 0.0), (2.0, 1.5, 0.4)]):
        td = mixed_dir / f"pat_a_replan_space_gcopter_{idx:03d}"
        td.mkdir(parents=True)
        s = dict(legacy_summary)
        s["label"] = "pat_a_replan_space_gcopter"
        s["scenario"] = {**legacy_summary["scenario"], "method": "replan_space_gcopter"}
        s["gatekeeper"] = {
            "enabled": True,
            "final_state": "NOMINAL",
            "yield_dwell_s": yd,
            "backup_stop_dwell_s": bsd,
            "gatekeeper_emergency_brake_dwell_s": ebd,
            "transition_count": 2,
        }
        (td / "summary.json").write_text(json.dumps(s), encoding="utf-8")
    td_v1 = mixed_dir / "pat_a_replan_gcopter_000"
    td_v1.mkdir(parents=True)
    (td_v1 / "summary.json").write_text(json.dumps(legacy_summary), encoding="utf-8")

    mixed_rows = agg.aggregate(str(mixed_dir), warn_duplicates=False)
    by_method = {r["method"]: r for r in mixed_rows}
    assert by_method["replan_space_gcopter"]["metrics"]["yield_dwell_s"]["mean"] == pytest.approx(1.5)
    assert by_method["replan_space_gcopter"]["metrics"]["backup_stop_dwell_s"]["mean"] == pytest.approx(1.0)
    assert by_method["replan_space_gcopter"]["metrics"]["gatekeeper_emergency_brake_dwell_s"]["mean"] == pytest.approx(0.2)
    assert by_method["replan_gcopter"]["metrics"]["yield_dwell_s"]["n"] == 0

    mixed_md = agg.summary_markdown_table(mixed_rows)
    assert "Yield (s)" in mixed_md
    assert "BackupStop (s)" in mixed_md
    assert "GK E-Brake (s)" in mixed_md
    assert "1.50 +/- 0.71" in mixed_md
    assert "1.00 +/- 0.71" in mixed_md
    assert "0.20 +/- 0.28" in mixed_md
    # replan_gcopter row renders "-" for gatekeeper columns
    v1_line = [ln for ln in mixed_md.splitlines() if "replan_gcopter" in ln][0]
    assert v1_line.endswith("| - | - | - |")

    # Flat top-level key fallback also works
    assert agg.METRICS["yield_dwell_s"]({"yield_dwell_s": 0.75}) == pytest.approx(0.75)
    assert agg.METRICS["backup_stop_dwell_s"]({"backup_stop_dwell_s": 0.25}) == pytest.approx(0.25)
    assert agg.METRICS["gatekeeper_emergency_brake_dwell_s"](
        {"gatekeeper_emergency_brake_dwell_s": 0.1}
    ) == pytest.approx(0.1)


def test_parse_gatekeeper_malformed_floats_do_not_crash():
    """Malformed numeric tokens like '1.2.3' or '.' must not raise ValueError."""
    bad_log = (
        "[GuidanceExecutor] gatekeeper: summary (state=YIELD, yield_dwell_s=1.2.3, "
        "backup_stop_dwell_s=0.1, emergency_brake_dwell_s=0.0, transition_count=1)\n"
        "[GuidanceExecutor] gatekeeper: summary (state=YIELD, yield_dwell_s=., "
        "backup_stop_dwell_s=., emergency_brake_dwell_s=0.0, transition_count=2)\n"
    )
    assert parse_gatekeeper(bad_log) is None

    mixed_log = (
        bad_log
        + "[GuidanceExecutor] gatekeeper: summary (state=NOMINAL, yield_dwell_s=0.75, "
        "backup_stop_dwell_s=0.25, emergency_brake_dwell_s=0.0, transition_count=2)\n"
    )
    parsed = parse_gatekeeper(mixed_log)
    assert parsed is not None
    assert parsed["yield_dwell_s"] == pytest.approx(0.75)
    assert parsed["backup_stop_dwell_s"] == pytest.approx(0.25)
    assert parsed["transition_count"] == 2


def test_parse_gatekeeper_accumulates_across_multi_goal_segment_boundaries():
    """Decreasing transition_count or dwell starts a new segment whose maxes are summed."""
    multi_goal_log = (
        # Goal 1 (monotonic)
        "[GuidanceExecutor] gatekeeper: summary (state=YIELD, yield_dwell_s=0.500, "
        "backup_stop_dwell_s=0.000, emergency_brake_dwell_s=0.000, transition_count=1)\n"
        "[GuidanceExecutor] gatekeeper: summary (state=NOMINAL, yield_dwell_s=1.200, "
        "backup_stop_dwell_s=0.400, emergency_brake_dwell_s=0.000, transition_count=3)\n"
        # Goal 2 (counters reset -> segment boundary)
        "[GuidanceExecutor] gatekeeper: summary (state=YIELD, yield_dwell_s=0.300, "
        "backup_stop_dwell_s=0.000, emergency_brake_dwell_s=0.150, transition_count=1)\n"
        "[GuidanceExecutor] gatekeeper: summary (state=BACKUP_STOP, yield_dwell_s=0.800, "
        "backup_stop_dwell_s=0.600, emergency_brake_dwell_s=0.150, transition_count=2)\n"
    )
    parsed = parse_gatekeeper(multi_goal_log)
    assert parsed is not None
    assert parsed["final_state"] == "BACKUP_STOP"
    assert parsed["yield_dwell_s"] == pytest.approx(2.0)
    assert parsed["backup_stop_dwell_s"] == pytest.approx(1.0)
    assert parsed["gatekeeper_emergency_brake_dwell_s"] == pytest.approx(0.15)
    assert parsed["transition_count"] == 5


def test_refresh_log_sections_clears_stale_gatekeeper(tmp_path: Path, monkeypatch):
    """refresh_log_sections removes stale summary['gatekeeper'] when logs have no gatekeeper lines."""
    monkeypatch.setattr(
        summary_mod.clearance,
        "wall_clearance",
        lambda world, _mesh_dir=None: (
            np.asarray(world["sim_time"]),
            np.full(len(world["sim_time"]), 0.5),
        ),
    )
    t_dir = tmp_path / "pat_a_replan_space_gcopter_stale"
    _write_minimal_trial(
        t_dir,
        "replan_space_gcopter",
        "[GuidanceExecutor] gatekeeper: summary (state=NOMINAL, yield_dwell_s=1.000, "
        "backup_stop_dwell_s=0.200, emergency_brake_dwell_s=0.000, transition_count=2)\n",
    )
    s0 = summary_mod.summarize_trial(str(t_dir))
    assert "gatekeeper" in s0

    # Replace replan.log with content containing no gatekeeper summary
    (t_dir / schema.REPLAN_LOG).write_text("[GuidanceExecutor] normal log line\n", encoding="utf-8")
    refreshed = summary_mod.refresh_log_sections(str(t_dir))
    assert "gatekeeper" not in refreshed
    on_disk = json.loads((t_dir / "summary.json").read_text(encoding="utf-8"))
    assert "gatekeeper" not in on_disk


def test_guidance_executor_finally_does_not_mask_original_exception():
    """If tracker.sample() raises and tracker.gatekeeper_metrics also raises, original error propagates."""
    clock = {"t": 0.0}
    logs: list[str] = []
    executor = _make_fake_executor(clock, logs)

    class _ExplodingTracker:
        total_duration = 1.0
        last_body_angular = (np.zeros(3), np.zeros(3))

        def sample(self, _t):
            raise RuntimeError("original sample failure")

        @property
        def gatekeeper_metrics(self):
            raise ValueError("broken gatekeeper_metrics getter")

    with pytest.raises(RuntimeError, match="original sample failure"):
        executor._run_trajectory(
            _ExplodingTracker(),
            np.array([1.0, 0.0, 0.0]),
            feedback_cb=lambda *_a: None,
            is_cancel_requested=lambda: False,
        )



def test_replan_log_omits_wrench_use_when_none_and_parses_cleanly():
    """GuidanceExecutor omits wrench_use instead of logging nan; log_scan parses cleanly."""
    clock = {"t": 0.0}
    logs: list[str] = []
    executor = _make_fake_executor(clock, logs)

    class _ReplanTracker(_ScriptedTracker):
        def __init__(self):
            super().__init__(0.25)
            self._count = 0
            self.last_replan_solve_seconds = 0.012
            self.last_replan_lag_seconds = 0.005
            self.last_replan_source = "gcopter"
            self.last_replan_collides = False
            self.last_replan_jump_m = 0.001
            self.last_replan_wrench_use = None

        def sample(self, t):
            self._count += 1
            self.last_replan_occurred = (self._count == 1)
            return super().sample(t)

    tracker = _ReplanTracker()
    executor._run_trajectory(
        tracker,
        np.array([1.0, 0.0, 0.0]),
        feedback_cb=lambda *_a: None,
        is_cancel_requested=lambda: False,
    )
    replan_lines = [l for l in logs if "re-planned trajectory at" in l]
    assert len(replan_lines) == 1
    assert "wrench_use" not in replan_lines[0]
    assert "nan" not in replan_lines[0].lower()

    parsed = parse_replans("\n".join(logs))
    assert parsed["replans"] == 1
    assert parsed["unparsed_replanning_lines"] == 0


def test_audit_log_level_promotions_warn_and_error():
    """replan_failure/stopped re-planning -> WARN; BACKUP_STOP/dwell -> WARN; EMERGENCY_BRAKE -> ERROR."""
    clock = {"t": 0.0}
    logs: list[str] = []
    executor = _make_fake_executor(clock, logs)

    class _FailAndBrakeTracker(_ScriptedTracker):
        def __init__(self):
            super().__init__(
                0.25,
                gk_sequence=[
                    {
                        "state": "BACKUP_STOP",
                        "yield_dwell_s": 0.0,
                        "backup_stop_dwell_s": 0.15,
                        "emergency_brake_dwell_s": 0.0,
                        "transition_count": 1,
                    },
                    {
                        "state": "EMERGENCY_BRAKE",
                        "yield_dwell_s": 0.0,
                        "backup_stop_dwell_s": 0.15,
                        "emergency_brake_dwell_s": 0.10,
                        "transition_count": 2,
                    },
                ],
            )
            self._step = 0
            self.replanning_stopped = False

        def sample(self, t):
            self._step += 1
            if self._step == 1:
                self.replanning_stopped = False
                self.fallback_events.append(("replan_failure", "corridor_infeasible"))
            if self._step == 2:
                self.replanning_stopped = True
                self.fallback_events.append(("replan_failure", "max_consecutive"))
            return super().sample(t)

    tracker = _FailAndBrakeTracker()
    executor._run_trajectory(
        tracker,
        np.array([1.0, 0.0, 0.0]),
        feedback_cb=lambda *_a: None,
        is_cancel_requested=lambda: False,
    )
    assert any(l.startswith("WARN: ") and "replanning: fallback" in l for l in logs)
    assert any(l.startswith("WARN: ") and "stopped re-planning" in l for l in logs)
    assert any(l.startswith("WARN: ") and "state=BACKUP_STOP" in l for l in logs)
    assert any(l.startswith("ERROR: ") and "state=EMERGENCY_BRAKE" in l for l in logs)

    parsed_gk = parse_gatekeeper("\n".join(logs))
    assert parsed_gk is not None
    assert parsed_gk["final_state"] == "EMERGENCY_BRAKE"
    assert parsed_gk["transition_count"] == 2


def test_gatekeeper_nominal_recovery_summary_logs_info_and_includes_reason():
    """Post-recovery NOMINAL summary logs INFO (not WARN) while transition logs WARN with reason."""
    clock = {"t": 0.0}
    logs: list[str] = []
    executor = _make_fake_executor(clock, logs)

    tracker = _ScriptedTracker(
        0.25,
        gk_sequence=[
            {
                "state": "BACKUP_STOP",
                "yield_dwell_s": 0.0,
                "backup_stop_dwell_s": 0.15,
                "emergency_brake_dwell_s": 0.0,
                "transition_count": 1,
                "last_transition_reason": "static_hard_floor (0.040m < 0.050m)",
            },
            {
                "state": "NOMINAL",
                "yield_dwell_s": 0.0,
                "backup_stop_dwell_s": 0.20,
                "emergency_brake_dwell_s": 0.0,
                "transition_count": 2,
                "last_transition_reason": "backup_stop_recovered",
            },
        ],
    )
    executor._run_trajectory(
        tracker,
        np.array([1.0, 0.0, 0.0]),
        feedback_cb=lambda *_a: None,
        is_cancel_requested=lambda: False,
    )
    gk_lines = [l for l in logs if "gatekeeper: summary" in l]
    assert len(gk_lines) >= 3
    # Transition into BACKUP_STOP and transition back to NOMINAL are WARN with reason.
    assert gk_lines[0].startswith("WARN: ") and "[reason=static_hard_floor (0.040m < 0.050m)]" in gk_lines[0]
    assert gk_lines[1].startswith("WARN: ") and "[reason=backup_stop_recovered]" in gk_lines[1]
    # Final summary in finally: (state=NOMINAL, not a transition) is INFO, not WARN.
    assert not gk_lines[-1].startswith(("WARN: ", "ERROR: ")) and "state=NOMINAL" in gk_lines[-1]

    parsed = parse_gatekeeper("\n".join(logs))
    assert parsed is not None
    assert parsed["final_state"] == "NOMINAL"
    assert parsed["backup_stop_dwell_s"] == pytest.approx(0.20)
    assert parsed["transition_count"] == 2


def test_pillar1_scenario_presets_satisfy_clearance_contract_and_da3_source():
    """Pillar 1 Core Major 3: scenario.py GK presets satisfy validate_clearance_contract and DEPTH_SOURCES includes da3."""
    from eval.gazebo.core.scenario import DEPTH_SOURCES, Scenario, method_parameters
    from sobits_intball2_gnc.guidance.safety import (
        SafetyGatekeeperConfig,
        validate_clearance_contract,
    )

    assert "da3" in DEPTH_SOURCES

    for method in ("replan_space_gcopter", "replan_space_gcopter_wls", "replan_gusto_x_wls"):
        sc = Scenario(pattern="h2", method=method, speed_mps=0.24)
        _, ov = method_parameters(sc)
        cfg = SafetyGatekeeperConfig(
            enabled=bool(ov["guidance.safety_gatekeeper_enabled"]),
            robot_radius_m=float(ov.get("guidance.safety_robot_radius_m", 0.10)),
            human_hard_floor_m=float(ov["guidance.safety_human_hard_floor_m"]),
            safe_hold_resume_m=float(ov["guidance.safety_safe_hold_resume_m"]),
            static_hard_floor_m=float(ov["guidance.safety_static_hard_floor_m"]),
            static_resume_margin_m=float(ov.get("guidance.safety_static_resume_margin_m", 0.02)),
            stop_max_duration_s=float(ov["guidance.safety_stop_max_duration_s"]),
            voxel_half_res_m=0.025,
        )
        assert cfg.enabled is True
        assert cfg.stop_max_duration_s >= 12.0
        validate_clearance_contract(
            cfg,
            static_inflation_m=float(ov.get("guidance.obstacle_grid_static_inflation", 0.18)),
            depth_inflation_m=float(ov.get("guidance.obstacle_grid_depth_inflation", 0.25)),
        )

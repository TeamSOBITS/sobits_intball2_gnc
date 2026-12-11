"""Shared trial specification and configuration expansion helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TrialSpec:
    method: str
    pattern: str
    level: int
    seed: int
    attitude_mode: str = "face_travel"
    start: tuple[float, float, float] | None = None
    goal: tuple[float, float, float] | None = None
    look_at_target: tuple[float, float, float] | None = None
    look_at_frame: str | None = None
    max_time_s: float = 120.0
    save_trajectory: bool = True
    pattern_file: str | None = None

    @property
    def trial_id(self) -> str:
        return f"{self.method}__pat_{self.pattern}__L{self.level}__s{self.seed}"

    def output_dir(self, run_dir: Path) -> Path:
        return run_dir / self.trial_id


def expand_trials(cfg: dict[str, Any]) -> list[TrialSpec]:
    """Expand a benchmark YAML config dictionary into concrete TrialSpec entries."""
    methods = list(cfg.get("methods", []))
    patterns = list(cfg.get("patterns", ["a"]))
    levels = [int(x) for x in cfg.get("levels", [3])]
    seeds = [int(x) for x in cfg.get("seeds", [0])]
    attitude_mode = str(cfg.get("attitude_mode", "face_travel"))
    max_time_s = float(cfg.get("max_time_s", 120.0))
    save_traj = bool(cfg.get("save_trajectory", True))
    pattern_file = cfg.get("pattern_file")
    pattern_file_str = str(pattern_file) if pattern_file is not None else None

    raw_start = cfg.get("start")
    start = tuple(float(v) for v in raw_start) if raw_start is not None else None
    raw_goal = cfg.get("goal")
    goal = tuple(float(v) for v in raw_goal) if raw_goal is not None else None
    raw_target = cfg.get("look_at_target")
    look_at_target = (
        tuple(float(v) for v in raw_target) if raw_target is not None else None
    )
    raw_frame = cfg.get("look_at_frame")
    look_at_frame = str(raw_frame).strip() if raw_frame is not None else None
    if look_at_frame == "":
        look_at_frame = None

    trials: list[TrialSpec] = []
    for method in methods:
        for level in levels:
            for pattern in patterns:
                for seed in seeds:
                    trials.append(
                        TrialSpec(
                            method=str(method),
                            pattern=str(pattern),
                            level=level,
                            seed=seed,
                            attitude_mode=attitude_mode,
                            start=start,  # type: ignore[arg-type]
                            goal=goal,  # type: ignore[arg-type]
                            look_at_target=look_at_target,  # type: ignore[arg-type]
                            look_at_frame=look_at_frame,
                            max_time_s=max_time_s,
                            save_trajectory=save_traj,
                            pattern_file=pattern_file_str,
                        )
                    )
    return trials

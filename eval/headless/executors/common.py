"""Shared trial specification and configuration expansion helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval.headless.core.scenarios import (
    PatternDefinition,
    load_pattern_definitions,
    resolve_pattern_file_path,
)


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
    profile: str = "default"
    sfc_backend: str | None = None
    enable_compute_latency: bool | None = None
    latency_override_ms: float | None = None
    max_vel_mps: float | None = None

    def __post_init__(self) -> None:
        from eval.headless.adapters.base import validate_attitude_compatibility

        validate_attitude_compatibility(self.method, self.attitude_mode)

    @property
    def trial_id(self) -> str:
        parts = [f"{self.method}__pat_{self.pattern}__L{self.level}__s{self.seed}"]
        if self.sfc_backend:
            parts.append(f"sfc_{self.sfc_backend}")
        if self.enable_compute_latency is True:
            parts.append("lat_on")
        elif self.enable_compute_latency is False:
            parts.append("lat_off")
        if self.latency_override_ms is not None:
            parts.append(f"lat_{float(self.latency_override_ms):g}ms")
        if self.max_vel_mps is not None:
            parts.append(f"vmax_{float(self.max_vel_mps):g}")
        return "__".join(parts)

    def output_dir(self, run_dir: Path) -> Path:
        return run_dir / self.trial_id


def expand_trials(
    cfg: dict[str, Any],
    *,
    config_dir: Path | None = None,
) -> list[TrialSpec]:
    """Expand a benchmark YAML config dictionary into concrete TrialSpec entries.

    Start/goal precedence:
        1. Per-pattern ``start`` / ``goal`` defined in the resolved pattern YAML.
        2. Top-level ``start`` / ``goal`` in the benchmark YAML ``cfg`` (fallback).
        3. Downstream ``build_scenario()`` defaults (``JAXA_PAPER_START`` / ``GOAL``)
           when both are omitted.
    """
    methods = list(cfg.get("methods", []))
    patterns = list(cfg.get("patterns", ["a"]))
    levels = [int(x) for x in cfg.get("levels", [3])]
    seeds = [int(x) for x in cfg.get("seeds", [0])]
    attitude_mode = str(cfg.get("attitude_mode", "face_travel"))
    max_time_s = float(cfg.get("max_time_s", 120.0))
    save_traj = bool(cfg.get("save_trajectory", True))

    raw_pattern_file = cfg.get("pattern_file")
    if raw_pattern_file is None:
        raw_pattern_file = cfg.get("patterns_file")
    resolved_pattern_path = resolve_pattern_file_path(raw_pattern_file, base_dir=config_dir)
    pattern_file_str = str(resolved_pattern_path) if resolved_pattern_path is not None else None

    pattern_defs: dict[str, PatternDefinition] = {}
    if raw_pattern_file is not None:
        # Explicitly specified pattern_file must surface missing/corrupt file errors.
        pattern_defs = load_pattern_definitions(resolved_pattern_path)
    else:
        try:
            pattern_defs = load_pattern_definitions(None)
        except Exception:
            pattern_defs = {}

    profile = str(cfg.get("profile", "default"))
    raw_sfc = cfg.get("sfc_backend")
    sfc_backend = str(raw_sfc).strip() if raw_sfc is not None else None
    if sfc_backend == "":
        sfc_backend = None
    raw_ecl = cfg.get("enable_compute_latency")
    enable_compute_latency = None if raw_ecl is None else bool(raw_ecl)
    raw_lom = cfg.get("latency_override_ms")
    latency_override_ms = None if raw_lom is None else float(raw_lom)
    raw_mv = cfg.get("max_vel_mps")
    max_vel_mps = None if raw_mv is None else float(raw_mv)

    raw_start = cfg.get("start")
    cfg_start = tuple(float(v) for v in raw_start) if raw_start is not None else None
    raw_goal = cfg.get("goal")
    cfg_goal = tuple(float(v) for v in raw_goal) if raw_goal is not None else None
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
                pat_key = str(pattern).strip().lower()
                defn = pattern_defs.get(pat_key)
                eff_start = (
                    defn.start
                    if (defn is not None and defn.start is not None)
                    else cfg_start
                )
                eff_goal = (
                    defn.goal
                    if (defn is not None and defn.goal is not None)
                    else cfg_goal
                )
                for seed in seeds:
                    trials.append(
                        TrialSpec(
                            method=str(method),
                            pattern=str(pattern),
                            level=level,
                            seed=seed,
                            attitude_mode=attitude_mode,
                            start=eff_start,  # type: ignore[arg-type]
                            goal=eff_goal,  # type: ignore[arg-type]
                            look_at_target=look_at_target,  # type: ignore[arg-type]
                            look_at_frame=look_at_frame,
                            max_time_s=max_time_s,
                            save_trajectory=save_traj,
                            pattern_file=pattern_file_str,
                            profile=profile,
                            sfc_backend=sfc_backend,
                            enable_compute_latency=enable_compute_latency,
                            latency_override_ms=latency_override_ms,
                            max_vel_mps=max_vel_mps,
                        )
                    )
    return trials

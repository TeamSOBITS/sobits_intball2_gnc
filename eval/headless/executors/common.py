"""Shared trial specification and configuration expansion helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval.headless.core.method_presets import validate_attitude_compatibility
from eval.headless.core.scenarios import (
    LEVEL_SPECS,
    PatternDefinition,
    load_pattern_definitions,
    resolve_pattern_file_path,
)


@dataclass(frozen=True)
class TrialSpec:
    method: str
    pattern: str
    level: str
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
        if self.level not in LEVEL_SPECS:
            raise ValueError(
                f"Unsupported level {self.level!r}; expected one of {sorted(LEVEL_SPECS)}"
            )
        validate_attitude_compatibility(self.method, self.attitude_mode)

    @property
    def trial_id(self) -> str:
        parts = [f"{self.method}__pat_{self.pattern}__{self.level}__s{self.seed}"]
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

    Supports both string pattern entries (``["a", "b"]``) and mapping entries
    (``[{"name": "gz_narrow_2h", "pattern_file": "..."}]`` as used in
    ``screening.yaml``).

    Start/goal precedence:
        1. Per-pattern entry ``start`` / ``goal`` (for dict entries).
        2. Per-pattern ``start`` / ``goal`` defined in the resolved pattern YAML.
        3. Top-level ``start`` / ``goal`` in the benchmark YAML ``cfg`` (fallback).
        4. Downstream ``build_scenario()`` defaults (``JAXA_PAPER_START`` / ``GOAL``)
           when both are omitted.
    """
    methods = list(cfg.get("methods", []))
    patterns = list(cfg.get("patterns", ["a"]))
    levels = [str(x).strip() for x in cfg.get("levels", ["nominal"])]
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

    entry_pattern_defs_cache: dict[Path, dict[str, PatternDefinition]] = {}
    if resolved_pattern_path is not None and pattern_defs:
        entry_pattern_defs_cache[resolved_pattern_path.resolve()] = pattern_defs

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

    resolved_patterns: list[
        tuple[str, str | None, tuple[float, float, float] | None, tuple[float, float, float] | None]
    ] = []
    for entry in patterns:
        if isinstance(entry, dict):
            pat_name = str(entry.get("name") or entry.get("pattern") or "").strip()
            if not pat_name:
                raise ValueError(
                    f"Pattern mapping entry requires a non-empty 'name' field, got {entry!r}"
                )
            raw_entry_pf = entry.get("pattern_file")
            if raw_entry_pf is not None:
                entry_path = resolve_pattern_file_path(raw_entry_pf, base_dir=config_dir)
                if entry_path is None:
                    raise FileNotFoundError(
                        f"Referenced pattern_file {raw_entry_pf!r} for pattern {pat_name!r} could not be resolved"
                    )
                entry_path_resolved = entry_path.resolve()
                if entry_path_resolved not in entry_pattern_defs_cache:
                    entry_pattern_defs_cache[entry_path_resolved] = load_pattern_definitions(
                        entry_path_resolved
                    )
                cur_defs = entry_pattern_defs_cache[entry_path_resolved]
                eff_pf_str: str | None = str(entry_path_resolved)
            else:
                cur_defs = pattern_defs
                eff_pf_str = pattern_file_str
            defn = cur_defs.get(pat_name.lower())
            entry_start_raw = entry.get("start")
            entry_goal_raw = entry.get("goal")
            eff_start = (
                tuple(float(v) for v in entry_start_raw)
                if entry_start_raw is not None
                else (defn.start if (defn is not None and defn.start is not None) else cfg_start)
            )
            eff_goal = (
                tuple(float(v) for v in entry_goal_raw)
                if entry_goal_raw is not None
                else (defn.goal if (defn is not None and defn.goal is not None) else cfg_goal)
            )
            resolved_patterns.append((pat_name, eff_pf_str, eff_start, eff_goal))
        else:
            pat_name = str(entry)
            pat_key = pat_name.strip().lower()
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
            resolved_patterns.append((pat_name, pattern_file_str, eff_start, eff_goal))

    trials: list[TrialSpec] = []
    for method in methods:
        for level in levels:
            for pat_name, eff_pf_str, eff_start, eff_goal in resolved_patterns:
                for seed in seeds:
                    trials.append(
                        TrialSpec(
                            method=str(method),
                            pattern=pat_name,
                            level=level,
                            seed=seed,
                            attitude_mode=attitude_mode,
                            start=eff_start,  # type: ignore[arg-type]
                            goal=eff_goal,  # type: ignore[arg-type]
                            look_at_target=look_at_target,  # type: ignore[arg-type]
                            look_at_frame=look_at_frame,
                            max_time_s=max_time_s,
                            save_trajectory=save_traj,
                            pattern_file=eff_pf_str,
                            profile=profile,
                            sfc_backend=sfc_backend,
                            enable_compute_latency=enable_compute_latency,
                            latency_override_ms=latency_override_ms,
                            max_vel_mps=max_vel_mps,
                        )
                    )
    return trials

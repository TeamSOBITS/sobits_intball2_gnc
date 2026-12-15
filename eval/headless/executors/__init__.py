"""Benchmark executors for eval.headless."""

from eval.headless.executors.common import TrialSpec, expand_trials
from eval.headless.executors.local import run_trials_local

__all__ = ["TrialSpec", "expand_trials", "run_trials_local"]

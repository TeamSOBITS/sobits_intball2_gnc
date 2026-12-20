"""Share of the fan wrench envelope the controller's commanded wrench uses (control.csv fx..tz)."""

from __future__ import annotations

import numpy as np

from eval.gazebo.recording import schema

PLANNING_MARGIN = 0.7

_envelope = None


def physical_envelope():
    """(F, g) of achievable wrenches for the default fan geometry (mirrors gnc_params.yaml)."""
    global _envelope
    if _envelope is None:
        from sobits_intball2_gnc.control.allocators.thrust_allocator import ThrustAllocator
        from sobits_intball2_gnc.common.dynamics.wrench_envelope import (
            wrench_envelope_halfspaces,
        )

        allocator = ThrustAllocator()
        _envelope = wrench_envelope_halfspaces(allocator.A, allocator.fj_max)
    return _envelope


def has_wrench(control):
    return all(c in control for c in schema.WRENCH_COLUMNS)


def usage_stats(control, depart, end):
    if depart is None or not has_wrench(control):
        return None
    from sobits_intball2_gnc.common.dynamics.wrench_envelope import wrench_usage

    w = np.column_stack([control[c] for c in schema.WRENCH_COLUMNS])[depart : end + 1]
    F, g = physical_envelope()
    parts = {
        "total": w,
        "force": np.hstack([w[:, :3], np.zeros((len(w), 3))]),
        "torque": np.hstack([np.zeros((len(w), 3)), w[:, 3:]]),
    }
    out = {}
    for name, values in parts.items():
        u = wrench_usage(F, g, values)
        out[name] = {
            "max": float(u.max()),
            "p95": float(np.percentile(u, 95)),
            "over_planning_fraction": float(np.mean(u > PLANNING_MARGIN)),
            "saturated_fraction": float(np.mean(u > 1.0)),
        }
    return out

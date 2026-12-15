"""DirectForce metrics from direct_force.csv / control.csv (/gnc/direct_force_cmd & /gnc/control_status_marker)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


def direct_force_stats(
    df_data: Optional[Dict[str, Any]],
    *,
    t_start: Optional[float] = None,
    t_end: Optional[float] = None,
    control: Optional[Dict[str, np.ndarray]] = None,
    mask: Optional[np.ndarray] = None,
) -> Optional[Dict[str, Any]]:
    """Compute DirectForce mode share, fallback/switch counts, and commanded force norm statistics.

    Returns a dict with:
      - ``direct_force_mode_frac``: fraction of flight samples with ``control_mode == "DIRECT_FORCE"``
      - ``fallback_to_trajectory_count``: count of ``DIRECT_FORCE -> TRAJECTORY`` transitions
      - ``df_traj_switch_count``: total count of ``DIRECT_FORCE <-> TRAJECTORY`` transitions
      - ``force_norm_mean_n``: mean ``||[df_fx, df_fy, df_fz]||`` over valid samples [N]
      - ``force_norm_max_n``: max ``||[df_fx, df_fy, df_fz]||`` over valid samples [N]
    """
    if df_data is not None and len(df_data.get("sim_time", [])) > 0:
        t = np.asarray(df_data["sim_time"], dtype=float)
        keep = np.ones(len(t), dtype=bool)
        if t_start is not None:
            keep &= t >= float(t_start)
        if t_end is not None:
            keep &= t <= float(t_end)

        idx = np.flatnonzero(keep)
        if idx.size == 0:
            return {
                "direct_force_mode_frac": None,
                "fallback_to_trajectory_count": 0,
                "df_traj_switch_count": 0,
                "force_norm_mean_n": None,
                "force_norm_max_n": None,
            }

        modes = [str(df_data["control_mode"][i]).strip().upper() for i in idx]
        non_empty_modes = [m for m in modes if m]
        if non_empty_modes:
            df_mode_frac: Optional[float] = float(
                sum(m == "DIRECT_FORCE" for m in non_empty_modes) / len(non_empty_modes)
            )
            fallback_count = sum(
                1
                for prev, curr in zip(non_empty_modes[:-1], non_empty_modes[1:])
                if prev == "DIRECT_FORCE" and curr == "TRAJECTORY"
            )
            traj_to_df_count = sum(
                1
                for prev, curr in zip(non_empty_modes[:-1], non_empty_modes[1:])
                if prev == "TRAJECTORY" and curr == "DIRECT_FORCE"
            )
            switch_count = fallback_count + traj_to_df_count
        else:
            df_mode_frac = None
            fallback_count = 0
            switch_count = 0

        fx = np.asarray(df_data["df_fx"], dtype=float)[idx]
        fy = np.asarray(df_data["df_fy"], dtype=float)[idx]
        fz = np.asarray(df_data["df_fz"], dtype=float)[idx]
        valid = np.asarray(df_data["df_valid"], dtype=float)[idx] > 0.5
        norms = np.linalg.norm(np.column_stack([fx, fy, fz]), axis=1)
        valid &= np.isfinite(norms)
        if np.any(valid):
            force_mean: Optional[float] = float(np.mean(norms[valid]))
            force_max: Optional[float] = float(np.max(norms[valid]))
        else:
            force_mean = None
            force_max = None

        return {
            "direct_force_mode_frac": df_mode_frac,
            "fallback_to_trajectory_count": int(fallback_count),
            "df_traj_switch_count": int(switch_count),
            "force_norm_mean_n": force_mean,
            "force_norm_max_n": force_max,
        }

    # Fallback: read numeric df_* columns directly from control.csv if present
    if control is not None and all(k in control for k in ("df_fx", "df_fy", "df_fz", "df_valid")):
        keep = np.ones(len(control["sim_time"]), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        if not np.any(keep):
            return {
                "direct_force_mode_frac": None,
                "fallback_to_trajectory_count": 0,
                "df_traj_switch_count": 0,
                "force_norm_mean_n": None,
                "force_norm_max_n": None,
            }
        fx = np.asarray(control["df_fx"], dtype=float)[keep]
        fy = np.asarray(control["df_fy"], dtype=float)[keep]
        fz = np.asarray(control["df_fz"], dtype=float)[keep]
        valid = np.asarray(control["df_valid"], dtype=float)[keep] > 0.5
        norms = np.linalg.norm(np.column_stack([fx, fy, fz]), axis=1)
        valid &= np.isfinite(norms)
        return {
            "direct_force_mode_frac": None,
            "fallback_to_trajectory_count": 0,
            "df_traj_switch_count": 0,
            "force_norm_mean_n": float(np.mean(norms[valid])) if np.any(valid) else None,
            "force_norm_max_n": float(np.max(norms[valid])) if np.any(valid) else None,
        }

    return None

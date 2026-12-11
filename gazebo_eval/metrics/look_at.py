"""Look-at pointing metrics wrapper delegating to sobits_intball2_gnc.guidance.evaluation.look_at_metrics."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

from sobits_intball2_gnc.guidance.evaluation.look_at_metrics import (
    DEFAULT_HALF_FOV_DEG,
    evaluate_look_at,
)

# Body-frame camera forward axes matching gnc_py/config/gnc_params.yaml
BODY_CAMERA_FORWARD_AXES = {
    "main": (1.0, 0.0, 0.0),
    "stereo": (0.0, 1.0, 0.0),
}


def compute_trial_look_at(
    *,
    control: Dict[str, np.ndarray],
    mask: np.ndarray,
    camera: str = "main",
    target_frame: str = "",
    target_pos: Optional[Sequence[float]] = None,
    look_at_csv_data: Optional[Dict[str, np.ndarray]] = None,
    half_fov_deg: float = DEFAULT_HALF_FOV_DEG,
) -> Optional[Dict[str, Any]]:
    """Compute ``summary['look_at']`` using ``guidance.evaluation.look_at_metrics.evaluate_look_at``.

    Uses recorded ``look_at.csv`` (camera-link TF + live target TF) when present, otherwise
    evaluates from ``control.csv`` body pose + ``BODY_CAMERA_FORWARD_AXES[camera]`` and the
    fixed ``target_pos`` over the flight window ``mask``.
    """
    if look_at_csv_data is not None and len(look_at_csv_data.get("sim_time", [])) > 0:
        t_all = np.asarray(look_at_csv_data["sim_time"], dtype=float)
        if np.any(mask):
            flight_t = control["sim_time"][mask]
            keep = (t_all >= float(flight_t[0])) & (t_all <= float(flight_t[-1]))
        else:
            keep = np.ones(len(t_all), dtype=bool)
        if not np.any(keep):
            keep = np.ones(len(t_all), dtype=bool)

        cam_p = np.column_stack(
            [look_at_csv_data["cam_x"], look_at_csv_data["cam_y"], look_at_csv_data["cam_z"]]
        )[keep]
        cam_q = np.column_stack(
            [
                look_at_csv_data["cam_qx"],
                look_at_csv_data["cam_qy"],
                look_at_csv_data["cam_qz"],
                look_at_csv_data["cam_qw"],
            ]
        )[keep]
        tgt_p = np.column_stack(
            [look_at_csv_data["tgt_x"], look_at_csv_data["tgt_y"], look_at_csv_data["tgt_z"]]
        )[keep]
        tgt_valid = np.asarray(look_at_csv_data["tgt_valid"], dtype=float)[keep]
        res = evaluate_look_at(
            t_all[keep],
            cam_p,
            cam_q,
            tgt_p,
            target_valid=tgt_valid,
            camera=camera,
            target_frame=target_frame,
            camera_forward_axis=(1.0, 0.0, 0.0),
            half_fov_deg=half_fov_deg,
        )
        return res["summary"]

    if target_pos is None or len(target_pos) != 3:
        return None

    keep = np.asarray(mask, dtype=bool)
    if not np.any(keep):
        keep = np.ones(len(control["sim_time"]), dtype=bool)
    t = np.asarray(control["sim_time"], dtype=float)[keep]
    pos = np.column_stack([control["x"], control["y"], control["z"]])[keep]
    quat = np.column_stack([control["qx"], control["qy"], control["qz"], control["qw"]])[keep]
    fwd_axis = BODY_CAMERA_FORWARD_AXES.get(camera, (1.0, 0.0, 0.0))
    res = evaluate_look_at(
        t,
        pos,
        quat,
        np.asarray(target_pos, dtype=float).reshape(3),
        camera=camera,
        target_frame=target_frame,
        camera_forward_axis=fwd_axis,
        half_fov_deg=half_fov_deg,
    )
    return res["summary"]

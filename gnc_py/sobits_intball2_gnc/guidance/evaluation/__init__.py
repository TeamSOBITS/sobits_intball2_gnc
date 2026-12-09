"""ROS-independent evaluation utilities for guidance trajectories."""

from sobits_intball2_gnc.guidance.evaluation.look_at_metrics import (
    CAMERA_LINK_FORWARD_AXIS,
    CAMERA_LINK_FRAMES,
    DEFAULT_HALF_FOV_DEG,
    SnapshotTrigger,
    compute_pointing_error_deg,
    evaluate_look_at,
    resolve_camera_link_frame,
)

__all__ = [
    "CAMERA_LINK_FORWARD_AXIS",
    "CAMERA_LINK_FRAMES",
    "DEFAULT_HALF_FOV_DEG",
    "SnapshotTrigger",
    "compute_pointing_error_deg",
    "evaluate_look_at",
    "resolve_camera_link_frame",
]

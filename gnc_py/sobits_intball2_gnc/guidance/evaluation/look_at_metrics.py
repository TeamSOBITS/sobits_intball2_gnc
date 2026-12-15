"""ROS-independent look-at pointing evaluation metrics and snapshot trigger.

Designed to be shared between offline trajectory benchmarks (no Gazebo/ROS)
and Gazebo full-analysis scripts. Uses only NumPy and the Python standard
library.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

CAMERA_LINK_FRAMES: Dict[str, str] = {
    "main": "cameraF_link",
    "stereo": "cameraL_link",
}
DEFAULT_HALF_FOV_DEG: float = 40.0
CAMERA_LINK_FORWARD_AXIS: Tuple[float, float, float] = (1.0, 0.0, 0.0)

_NORM_EPS: float = 1e-12


def resolve_camera_link_frame(camera: str) -> str:
    """Resolve logical camera name (``main`` / ``stereo``) to its TF link frame."""
    if camera not in CAMERA_LINK_FRAMES:
        valid = ", ".join(sorted(CAMERA_LINK_FRAMES))
        raise ValueError(f"Unknown camera '{camera}'. Expected one of: {valid}")
    return CAMERA_LINK_FRAMES[camera]


def _rotate_axis_by_quats(quats_xyzw: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Rotate a unit 3D vector ``axis`` by an ``(N, 4)`` array of ``xyzw`` quaternions.

    Rows with non-finite entries or near-zero norm produce ``NaN`` vectors.
    """
    n = quats_xyzw.shape[0]
    out = np.full((n, 3), np.nan, dtype=np.float64)
    if n == 0:
        return out

    norms = np.linalg.norm(quats_xyzw, axis=1)
    valid = np.all(np.isfinite(quats_xyzw), axis=1) & (norms > _NORM_EPS)
    if not np.any(valid):
        return out

    q = quats_xyzw[valid] / norms[valid, None]
    qv = q[:, :3]
    qw = q[:, 3:4]
    v = np.broadcast_to(axis[None, :], qv.shape)

    t = 2.0 * np.cross(qv, v)
    rotated = v + qw * t + np.cross(qv, t)
    rot_norms = np.linalg.norm(rotated, axis=1, keepdims=True)
    good = (rot_norms[:, 0] > _NORM_EPS) & np.all(np.isfinite(rotated), axis=1)
    valid_indices = np.flatnonzero(valid)
    out[valid_indices[good]] = rotated[good] / rot_norms[good]
    return out


def _quat_geodesic_angle_deg(q_a: np.ndarray, q_b: np.ndarray) -> float:
    """Geodesic angle [deg] between two ``xyzw`` quaternions, or ``NaN`` if invalid."""
    qa = np.asarray(q_a, dtype=np.float64).reshape(-1)
    qb = np.asarray(q_b, dtype=np.float64).reshape(-1)
    if qa.size != 4 or qb.size != 4:
        return math.nan
    if not (np.all(np.isfinite(qa)) and np.all(np.isfinite(qb))):
        return math.nan
    na = float(np.linalg.norm(qa))
    nb = float(np.linalg.norm(qb))
    if na <= _NORM_EPS or nb <= _NORM_EPS:
        return math.nan
    dot = abs(float(np.dot(qa / na, qb / nb)))
    dot = min(1.0, max(0.0, dot))
    return math.degrees(2.0 * math.acos(dot))


def compute_pointing_error_deg(
    cam_pos: Union[Sequence[float], np.ndarray],
    cam_quat: Union[Sequence[float], np.ndarray],
    target_pos: Union[Sequence[float], np.ndarray],
    camera_forward_axis: Sequence[float] = CAMERA_LINK_FORWARD_AXIS,
) -> Union[float, np.ndarray]:
    """Compute line-of-sight pointing error ``arccos(c . u)`` in degrees.

    Supports both single samples (1D inputs -> Python ``float``) and batch
    arrays (2D ``(N, 3)`` / ``(N, 4)`` inputs -> 1D ``np.ndarray`` of length
    ``N``). A single stationary ``target_pos`` of shape ``(3,)`` can be passed
    with batch ``cam_pos`` / ``cam_quat``.

    Zero camera-to-target distance, degenerate quaternions, or ``NaN`` / ``Inf``
    inputs return ``NaN`` without raising.
    """
    cam_p_arr = np.asarray(cam_pos, dtype=np.float64)
    cam_q_arr = np.asarray(cam_quat, dtype=np.float64)
    tgt_p_arr = np.asarray(target_pos, dtype=np.float64)

    is_single = cam_p_arr.ndim == 1 and cam_q_arr.ndim == 1 and tgt_p_arr.ndim == 1

    axis = np.asarray(camera_forward_axis, dtype=np.float64).reshape(-1)
    axis_valid = axis.size == 3 and bool(np.all(np.isfinite(axis)))
    axis_norm = float(np.linalg.norm(axis)) if axis_valid else 0.0
    if not axis_valid or axis_norm <= _NORM_EPS:
        if is_single:
            return math.nan
        n = cam_p_arr.shape[0] if cam_p_arr.ndim >= 2 else 0
        return np.full(n, np.nan, dtype=np.float64)
    axis_unit = axis / axis_norm

    if is_single:
        if cam_p_arr.shape != (3,) or cam_q_arr.shape != (4,) or tgt_p_arr.shape != (3,):
            return math.nan
        cam_p_2d = cam_p_arr.reshape(1, 3)
        cam_q_2d = cam_q_arr.reshape(1, 4)
        tgt_p_2d = tgt_p_arr.reshape(1, 3)
    else:
        cam_p_2d = np.atleast_2d(cam_p_arr)
        cam_q_2d = np.atleast_2d(cam_q_arr)
        tgt_p_2d = np.atleast_2d(tgt_p_arr)
        n = cam_p_2d.shape[0]
        if cam_p_2d.shape == (1, 0) or n == 0:
            return np.empty(0, dtype=np.float64)
        if tgt_p_2d.shape == (1, 3) and n > 1:
            tgt_p_2d = np.broadcast_to(tgt_p_2d, (n, 3))
        if cam_p_2d.shape != (n, 3) or cam_q_2d.shape != (n, 4) or tgt_p_2d.shape != (n, 3):
            raise ValueError(
                f"Incompatible shapes: cam_pos={cam_p_arr.shape}, "
                f"cam_quat={cam_q_arr.shape}, target_pos={tgt_p_arr.shape}"
            )

    n = cam_p_2d.shape[0]
    err_deg = np.full(n, np.nan, dtype=np.float64)

    cam_fwd = _rotate_axis_by_quats(cam_q_2d, axis_unit)
    rel = tgt_p_2d - cam_p_2d
    dist = np.linalg.norm(rel, axis=1)

    valid = (
        np.all(np.isfinite(cam_fwd), axis=1)
        & np.all(np.isfinite(rel), axis=1)
        & np.isfinite(dist)
        & (dist > _NORM_EPS)
    )
    if np.any(valid):
        u = rel[valid] / dist[valid, None]
        cos_theta = np.sum(cam_fwd[valid] * u, axis=1)
        cos_theta = np.clip(cos_theta, -1.0, 1.0)
        err_deg[valid] = np.degrees(np.arccos(cos_theta))

    if is_single:
        return float(err_deg[0])
    return err_deg


def compute_camera_pos_from_body(
    body_pos: Union[Sequence[float], np.ndarray],
    body_quat: Union[Sequence[float], np.ndarray],
    camera_offset_body: Sequence[float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Transform a rigid body-frame camera offset ``t_bc`` into world camera positions.

    Supports both single sample ``(3,)`` / ``(4,)`` and batch ``(N, 3)`` / ``(N, 4)``.
    """
    bp = np.asarray(body_pos, dtype=np.float64)
    bq = np.asarray(body_quat, dtype=np.float64)
    t_bc = np.asarray(camera_offset_body, dtype=np.float64).reshape(-1)
    if t_bc.size != 3 or not np.all(np.isfinite(t_bc)):
        raise ValueError("camera_offset_body must be a finite 3-vector")
    is_single = bp.ndim == 1 and bq.ndim == 1
    if is_single:
        bp_2d = bp.reshape(1, 3)
        bq_2d = bq.reshape(1, 4)
    else:
        bp_2d = np.atleast_2d(bp)
        bq_2d = np.atleast_2d(bq)
        if bp_2d.shape[0] == 0:
            return np.empty((0, 3), dtype=np.float64)
    t_norm = float(np.linalg.norm(t_bc))
    if t_norm <= _NORM_EPS:
        out = bp_2d.copy()
    else:
        rot_dir = _rotate_axis_by_quats(bq_2d, t_bc / t_norm)
        out = bp_2d + t_norm * rot_dir
    return out[0] if is_single else out


def _summarize_theta_stats(
    theta_err: np.ndarray,
    mask: np.ndarray,
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    if not np.any(mask):
        return None, None, None, None
    vals = theta_err[mask]
    return (
        float(np.mean(vals)),
        float(np.median(vals)),
        float(np.percentile(vals, 95)),
        float(np.max(vals)),
    )


def evaluate_look_at(
    t: Union[Sequence[float], np.ndarray],
    cam_pos: Union[Sequence[Sequence[float]], np.ndarray],
    cam_quat: Union[Sequence[Sequence[float]], np.ndarray],
    target_pos: Union[Sequence[float], Sequence[Sequence[float]], np.ndarray],
    *,
    target_valid: Optional[Union[Sequence[Any], np.ndarray]] = None,
    camera: str = "main",
    target_frame: str = "",
    camera_forward_axis: Sequence[float] = CAMERA_LINK_FORWARD_AXIS,
    half_fov_deg: float = DEFAULT_HALF_FOV_DEG,
    body_pos: Optional[Union[Sequence[Sequence[float]], np.ndarray]] = None,
    body_quat: Optional[Union[Sequence[Sequence[float]], np.ndarray]] = None,
    body_forward_axis: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Evaluate look-at pointing accuracy and FOV retention over a time series.

    Samples where ``target_valid == 0`` or where pose/target values are ``NaN``
    are excluded from all summary statistics, ``fov_ratio``, and
    ``fov_drop_count`` (no stale-value reuse).

    Returns a dictionary containing:
      - ``summary``: JSON-serializable summary dict matching ``metrics.json``
      - ``theta_err_deg``: ``(N,)`` float64 array (``NaN`` for invalid samples)
      - ``in_fov``: ``(N,)`` int8 array (``1`` if valid and within half-FOV, else ``0``)
      - ``target_valid``: ``(N,)`` int8 array (``1`` if valid, else ``0``)
    """
    t_arr = np.asarray(t, dtype=np.float64).reshape(-1)
    n = int(t_arr.shape[0])

    if n == 0:
        summary = {
            "camera": str(camera),
            "target_frame": str(target_frame),
            "half_fov_deg": float(half_fov_deg),
            "total_samples": 0,
            "valid_samples": 0,
            "theta_err_mean_deg": None,
            "theta_err_median_deg": None,
            "theta_err_p95_deg": None,
            "theta_err_max_deg": None,
            "fov_ratio": None,
            "fov_drop_count": 0,
        }
        result: Dict[str, Any] = {
            "summary": summary,
            "theta_err_deg": np.empty(0, dtype=np.float64),
            "in_fov": np.empty(0, dtype=np.int8),
            "target_valid": np.empty(0, dtype=np.int8),
        }
        if body_pos is not None and body_quat is not None:
            summary.update({
                "camera_theta_err_mean_deg": None,
                "camera_theta_err_median_deg": None,
                "camera_theta_err_p95_deg": None,
                "camera_theta_err_max_deg": None,
                "body_theta_err_mean_deg": None,
                "body_theta_err_median_deg": None,
                "body_theta_err_p95_deg": None,
                "body_theta_err_max_deg": None,
            })
            result["body_theta_err_deg"] = np.empty(0, dtype=np.float64)
        return result

    cam_p_arr = np.asarray(cam_pos, dtype=np.float64).reshape(n, 3)
    cam_q_arr = np.asarray(cam_quat, dtype=np.float64).reshape(n, 4)
    tgt_p_raw = np.asarray(target_pos, dtype=np.float64)
    if tgt_p_raw.ndim == 1 and tgt_p_raw.shape == (3,):
        tgt_p_arr = np.broadcast_to(tgt_p_raw[None, :], (n, 3))
    else:
        tgt_p_arr = tgt_p_raw.reshape(n, 3)

    theta_err = np.asarray(
        compute_pointing_error_deg(
            cam_p_arr,
            cam_q_arr,
            tgt_p_arr,
            camera_forward_axis=camera_forward_axis,
        ),
        dtype=np.float64,
    ).reshape(n)

    valid_mask = np.isfinite(t_arr) & np.isfinite(theta_err)
    if target_valid is not None:
        tv_arr = np.asarray(target_valid).reshape(n)
        if np.issubdtype(tv_arr.dtype, np.floating):
            tv_bool = np.isfinite(tv_arr) & (tv_arr != 0.0)
        else:
            tv_bool = tv_arr.astype(bool)
        valid_mask = valid_mask & tv_bool

    theta_err_clean = np.where(valid_mask, theta_err, np.nan)
    target_valid_out = valid_mask.astype(np.int8)
    in_fov = np.zeros(n, dtype=np.int8)
    if np.any(valid_mask):
        in_fov[valid_mask] = (theta_err_clean[valid_mask] <= float(half_fov_deg)).astype(np.int8)

    valid_samples = int(np.sum(valid_mask))
    if valid_samples > 0:
        valid_theta = theta_err_clean[valid_mask]
        valid_in_fov = in_fov[valid_mask]
        theta_mean: Optional[float] = float(np.mean(valid_theta))
        theta_median: Optional[float] = float(np.median(valid_theta))
        theta_p95: Optional[float] = float(np.percentile(valid_theta, 95))
        theta_max: Optional[float] = float(np.max(valid_theta))
        fov_ratio: Optional[float] = float(100.0 * np.mean(valid_in_fov))
        if valid_in_fov.size >= 2:
            fov_drop_count = int(np.sum((valid_in_fov[:-1] == 1) & (valid_in_fov[1:] == 0)))
        else:
            fov_drop_count = 0
    else:
        theta_mean = None
        theta_median = None
        theta_p95 = None
        theta_max = None
        fov_ratio = None
        fov_drop_count = 0

    summary = {
        "camera": str(camera),
        "target_frame": str(target_frame),
        "half_fov_deg": float(half_fov_deg),
        "total_samples": n,
        "valid_samples": valid_samples,
        "theta_err_mean_deg": theta_mean,
        "theta_err_median_deg": theta_median,
        "theta_err_p95_deg": theta_p95,
        "theta_err_max_deg": theta_max,
        "fov_ratio": fov_ratio,
        "fov_drop_count": fov_drop_count,
    }
    result: Dict[str, Any] = {
        "summary": summary,
        "theta_err_deg": theta_err_clean,
        "in_fov": in_fov,
        "target_valid": target_valid_out,
    }
    if body_pos is not None and body_quat is not None:
        body_p_arr = np.asarray(body_pos, dtype=np.float64).reshape(n, 3)
        body_q_arr = np.asarray(body_quat, dtype=np.float64).reshape(n, 4)
        b_axis = camera_forward_axis if body_forward_axis is None else body_forward_axis
        body_theta_err = np.asarray(
            compute_pointing_error_deg(
                body_p_arr,
                body_q_arr,
                tgt_p_arr,
                camera_forward_axis=b_axis,
            ),
            dtype=np.float64,
        ).reshape(n)
        body_valid_mask = valid_mask & np.isfinite(body_theta_err)
        body_theta_clean = np.where(body_valid_mask, body_theta_err, np.nan)
        b_mean, b_med, b_p95, b_max = _summarize_theta_stats(body_theta_clean, body_valid_mask)
        summary.update({
            "camera_theta_err_mean_deg": theta_mean,
            "camera_theta_err_median_deg": theta_median,
            "camera_theta_err_p95_deg": theta_p95,
            "camera_theta_err_max_deg": theta_max,
            "body_theta_err_mean_deg": b_mean,
            "body_theta_err_median_deg": b_med,
            "body_theta_err_p95_deg": b_p95,
            "body_theta_err_max_deg": b_max,
        })
        result["body_theta_err_deg"] = body_theta_clean
    return result


def evaluate_look_at_dual(
    t: Union[Sequence[float], np.ndarray],
    body_pos: Union[Sequence[Sequence[float]], np.ndarray],
    body_quat: Union[Sequence[Sequence[float]], np.ndarray],
    target_pos: Union[Sequence[float], Sequence[Sequence[float]], np.ndarray],
    *,
    camera_offset_body: Sequence[float] = (0.0, 0.0, 0.0),
    target_valid: Optional[Union[Sequence[Any], np.ndarray]] = None,
    camera: str = "main",
    target_frame: str = "",
    camera_forward_axis: Sequence[float] = CAMERA_LINK_FORWARD_AXIS,
    body_forward_axis: Optional[Sequence[float]] = None,
    half_fov_deg: float = DEFAULT_HALF_FOV_DEG,
) -> Dict[str, Any]:
    """Evaluate both camera-frame LOS error and body-center pointing error from body pose."""
    t_bc = np.asarray(camera_offset_body, dtype=np.float64).reshape(-1)
    if t_bc.size != 3 or not np.all(np.isfinite(t_bc)):
        raise ValueError("camera_offset_body must be a finite 3-vector")
    t_arr = np.asarray(t, dtype=np.float64).reshape(-1)
    if t_arr.size == 0:
        cam_p = np.empty((0, 3), dtype=np.float64)
        cam_q = np.empty((0, 4), dtype=np.float64)
        bp = np.empty((0, 3), dtype=np.float64)
        bq = np.empty((0, 4), dtype=np.float64)
    else:
        bp = np.asarray(body_pos, dtype=np.float64).reshape(t_arr.size, 3)
        bq = np.asarray(body_quat, dtype=np.float64).reshape(t_arr.size, 4)
        cam_p = compute_camera_pos_from_body(bp, bq, camera_offset_body=camera_offset_body)
        cam_q = bq
    return evaluate_look_at(
        t_arr,
        cam_p,
        cam_q,
        target_pos,
        target_valid=target_valid,
        camera=camera,
        target_frame=target_frame,
        camera_forward_axis=camera_forward_axis,
        half_fov_deg=half_fov_deg,
        body_pos=bp,
        body_quat=bq,
        body_forward_axis=body_forward_axis,
    )


class SnapshotTrigger:
    """Lightweight snapshot trigger based on start/end or distance/angle delta.

    Fires on:
      - start (``is_start=True`` or first valid pose)
      - end (``is_end=True``)
      - translation distance from last captured pose ``>= dist_m`` OR
        geodesic rotation angle from last captured pose ``>= angle_deg``
    """

    def __init__(self, dist_m: float = 0.4, angle_deg: float = 20.0) -> None:
        if dist_m <= 0.0:
            raise ValueError(f"dist_m must be positive, got {dist_m}")
        if angle_deg <= 0.0:
            raise ValueError(f"angle_deg must be positive, got {angle_deg}")
        self.dist_m = float(dist_m)
        self.angle_deg = float(angle_deg)
        self._last_capture_pos: Optional[np.ndarray] = None
        self._last_capture_quat: Optional[np.ndarray] = None
        self._prev_pos: Optional[np.ndarray] = None
        self.cumulative_dist_m: float = 0.0

    def reset(self) -> None:
        """Reset trigger state and cumulative distance."""
        self._last_capture_pos = None
        self._last_capture_quat = None
        self._prev_pos = None
        self.cumulative_dist_m = 0.0

    def should_capture(
        self,
        pos: Sequence[float],
        quat: Sequence[float],
        *,
        is_start: bool = False,
        is_end: bool = False,
    ) -> Optional[str]:
        """Evaluate whether a snapshot should be captured at ``(pos, quat)``.

        Returns the trigger reason string (``"start"``, ``"end"``,
        ``"distance"``, ``"angle"``, or ``"distance+angle"``) when triggered,
        or ``None`` if no snapshot should be taken.
        """
        p = np.asarray(pos, dtype=np.float64).reshape(-1)
        q = np.asarray(quat, dtype=np.float64).reshape(-1)
        pose_valid = (
            p.size == 3
            and q.size == 4
            and bool(np.all(np.isfinite(p)))
            and bool(np.all(np.isfinite(q)))
            and float(np.linalg.norm(q)) > _NORM_EPS
        )

        if pose_valid:
            if self._prev_pos is not None:
                self.cumulative_dist_m += float(np.linalg.norm(p - self._prev_pos))
            self._prev_pos = p.copy()

        if is_end:
            if pose_valid:
                self._last_capture_pos = p.copy()
                self._last_capture_quat = q.copy()
            return "end"

        if not pose_valid:
            return None

        if is_start or self._last_capture_pos is None or self._last_capture_quat is None:
            self._last_capture_pos = p.copy()
            self._last_capture_quat = q.copy()
            return "start"

        delta_dist = float(np.linalg.norm(p - self._last_capture_pos))
        delta_angle = _quat_geodesic_angle_deg(self._last_capture_quat, q)

        dist_hit = delta_dist >= self.dist_m
        angle_hit = math.isfinite(delta_angle) and (delta_angle >= self.angle_deg)
        if not (dist_hit or angle_hit):
            return None

        self._last_capture_pos = p.copy()
        self._last_capture_quat = q.copy()
        if dist_hit and angle_hit:
            return "distance+angle"
        if dist_hit:
            return "distance"
        return "angle"

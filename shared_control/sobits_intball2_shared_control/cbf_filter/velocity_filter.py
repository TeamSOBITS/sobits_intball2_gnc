"""Velocity filter with a control barrier function (CBF): keep the vehicle away from walls.  ROS-free.

Idea
  * h = d - r - m - tau * s_op   is the room left before the safety boundary.
      d      ESDF distance at the vehicle position (iss_body frame)
      r, m   vehicle radius, margin
      s_op   speed at which the operator's command approaches the wall (only if > 0)
      tau    lag between the commanded and the real motion (0 = ignore)
  * n = grad d is the unit vector pointing away from the nearest wall.
  * Allowed approach speed:
        h >= 0 :  s_max = min(alpha * h, sqrt(2 * a * h))      (a = braking acceleration)
        h <  0 :  s_max = alpha * h   (< 0: the command must move AWAY from the wall)
  * If the operator approaches faster than s_max, only the component along n is corrected:
        v = v_op + (s_op - s_max) * n
    Motion along the wall is untouched.
  * A neutral stick (zero translation) stays zero, even inside the boundary: the vehicle never moves
    on its own.

This limits the velocity COMMAND.  The vehicle's own controller produces the (reverse) thrust that
follows it.  It is not a guarantee: it assumes the controller tracks the command (see tau, margin).

Frames: the command is in the body frame (fraction of the speed cap, as in /joycon/intent); the ESDF
gradient is in iss_body.  `r_iss_body` rotates body -> iss_body.
"""
from dataclasses import dataclass, field

import numpy as np

from ..esdf import inside_grid


@dataclass
class CbfParams:
    alpha: float = 0.5                 # [1/s] how fast the room may shrink (initial candidate)
    robot_radius: float = 0.15         # [m] (not measured)
    margin: float = 0.05               # [m] ESDF is centre-to-centre: surface is about res/2 closer
    lag_time: float = 0.0              # [s] tau, see above
    # Max acceleration per body axis at accel_frac = 1 [m/s^2] (docs/teleop_overview.md, section 4).
    axis_accel_max: tuple = (0.0563, 0.0310, 0.0380)


@dataclass
class FilterResult:
    linear: np.ndarray = field(default_factory=lambda: np.zeros(3))  # body frame, fraction of the cap
    assist: float = 0.0                # 0 = no intervention .. 1
    intervened: bool = False
    reason: str = ""                   # "", "invalid_input", "out_of_map", "no_gradient"
    distance: float = float("nan")     # d [m]
    h: float = float("nan")            # room left [m]
    approach_speed: float = 0.0        # s_op [m/s]
    allowed_speed: float = float("nan")  # s_max [m/s]


def braking_acceleration(accel_frac, axis_accel_max):
    """Conservative deceleration [m/s^2]: the weakest axis at the current acceleration level."""
    return float(accel_frac) * float(np.min(np.asarray(axis_accel_max, float)))


def allowed_approach_speed(h, alpha, a):
    """s_max(h) [m/s]: how fast the vehicle may approach a wall with room h left."""
    if h < 0.0:
        return alpha * h
    return min(alpha * h, float(np.sqrt(2.0 * a * h)))


def filter_linear(esdf, p_iss, r_iss_body, linear_cmd, speed_cap, accel_frac, params=None):
    """Return a FilterResult.  On bad input or a missing wall direction the translation is stopped.

    esdf        : object with distance(p), gradient(p), origin, res, shape (EsdfMap)
    p_iss       : vehicle position in iss_body [m]
    r_iss_body  : 3x3 rotation, body -> iss_body
    linear_cmd  : operator's translation, body frame, fraction of the speed cap, each in [-1, 1]
    speed_cap   : speed at fraction 1 [m/s] (state['speed_values'][speed_level])
    accel_frac  : acceleration level as a fraction of the axis maximum (state['accel_values'])
    """
    params = params or CbfParams()
    p = np.asarray(p_iss, float)
    r = np.asarray(r_iss_body, float)
    u = np.asarray(linear_cmd, float)
    if (p.shape != (3,) or r.shape != (3, 3) or u.shape != (3,)
            or not (np.all(np.isfinite(p)) and np.all(np.isfinite(r)) and np.all(np.isfinite(u)))
            or not np.isfinite(speed_cap) or speed_cap <= 0.0
            or not np.isfinite(accel_frac) or accel_frac <= 0.0):
        return FilterResult(reason="invalid_input")
    if not inside_grid(esdf, p):
        return FilterResult(reason="out_of_map")

    d = float(esdf.distance(p))
    g = np.asarray(esdf.gradient(p), float)
    gn = float(np.linalg.norm(g))
    if gn < 1e-6:
        return FilterResult(reason="no_gradient", distance=d)
    n_body = r.T @ (g / gn)             # away from the wall, in the body frame

    v_op = u * speed_cap
    s_op = -float(n_body @ v_op)        # > 0: approaching
    h = d - params.robot_radius - params.margin - params.lag_time * max(s_op, 0.0)
    a = braking_acceleration(accel_frac, params.axis_accel_max)
    s_max = allowed_approach_speed(h, params.alpha, a)

    if s_op <= s_max or not u.any():  # safe as commanded, or neutral stick
        return FilterResult(linear=u.copy(), distance=d, h=h, approach_speed=s_op,
                            allowed_speed=s_max)

    v = v_op + (s_op - s_max) * n_body
    top = float(np.max(np.abs(v))) / speed_cap
    if top > 1.0:                       # keep the direction: scale the whole vector, not each axis
        v = v / top
    out = v / speed_cap
    assist = min(1.0, float(np.linalg.norm(v - v_op)) / speed_cap)
    return FilterResult(linear=out, assist=assist, intervened=True, distance=d, h=h,
                        approach_speed=s_op, allowed_speed=s_max)


def step(enabled, esdf, pose, limits, linear_cmd, params=None):
    """What the node sends for one command: (linear to send, assist, FilterResult for the log).

    pose   : (position, rotation body -> iss_body), or None if unknown
    limits : (speed_cap [m/s], accel_frac), or None if unknown
    enabled = False: the command passes unchanged and assist is 0 (the result is only for the log).
    """
    if pose is None:
        res = FilterResult(reason="no_pose")
    elif limits is None:
        res = FilterResult(reason="no_state")
    else:
        res = filter_linear(esdf, pose[0], pose[1], linear_cmd, limits[0], limits[1], params)
    if not enabled:
        return np.array(linear_cmd, float), 0.0, res
    return res.linear, res.assist, res

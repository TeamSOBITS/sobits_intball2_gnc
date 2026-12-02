"""Read the speed and acceleration limits from /gnc/teleop/state (JSON, version 1).  ROS-free."""
import json
import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class TeleopLimits:
    status: str
    v_body: tuple              # reference velocity, body frame [m/s]
    speed_cap: float           # speed_values[speed_level] [m/s]
    accel_frac: float          # accel_values[accel_level]


def parse_limits(text) -> Optional[TeleopLimits]:
    """Return TeleopLimits, or None if the message is malformed."""
    try:
        o = json.loads(text)
        if o["version"] != 1:
            return None
        v = tuple(float(x) for x in o["v_body"])
        si, ai = int(o["speed_level"]), int(o["accel_level"])
        speeds = [float(x) for x in o["speed_values"]]
        fracs = [float(x) for x in o["accel_values"]]
        if len(v) != 3 or not 0 <= si < len(speeds) or not 0 <= ai < len(fracs):
            return None
        cap, frac = speeds[si], fracs[ai]
        if not all(map(math.isfinite, (*v, cap, frac))) or cap <= 0.0 or frac <= 0.0:
            return None
        return TeleopLimits(str(o["status"]), v, cap, frac)
    except (KeyError, TypeError, ValueError):
        return None

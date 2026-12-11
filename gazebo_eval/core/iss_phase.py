"""Phase of the ISS attitude oscillation, to spawn obstacles at a consistent phase every trial.

The issdyn plugin sets the ISS angular velocity to 2*pi*f*gain*cos(2*pi*f*t) + slope on every axis
(f = 0.02 Hz, gain = 0.1 deg, slope = 0.001 deg/s; t = sim time since the plugin started). The wall
near human_pos_2 swings about 5 cm with it, 7 mm from the astronaut: an obstacle spawned at a random
phase is hit at a random time and speed. Spawning at a fixed phase makes the drift reproducible.
"""

from __future__ import annotations

import math

PERIOD_S = 50.0
OM = 2.0 * math.pi / PERIOD_S
PHASE_OFFSET_RAD = 3.1409
TWIST_X = (6.927e-06, 2.193e-04, 1.756e-05)
TWIST_TOLERANCE = 3.0e-05
DEFAULT_SPAWN_PHASE_DEG = 280.0


def phase_deg(sim_time: float) -> float:
    return math.degrees((OM * sim_time + PHASE_OFFSET_RAD) % (2.0 * math.pi))


def next_time_at_phase(now: float, phase: float, min_lead_s: float = 0.0) -> float:
    """First sim time at or after ``now + min_lead_s`` where ``phase_deg()`` equals ``phase`` [deg]."""
    base = (math.radians(phase) - PHASE_OFFSET_RAD) / OM
    return base + PERIOD_S * math.ceil((now + min_lead_s - base) / PERIOD_S)


def predicted_twist_x(sim_time: float) -> float:
    a, b, s = TWIST_X
    return a * math.sin(OM * sim_time) + b * math.cos(OM * sim_time) + s


def check_twist(sim_time: float, twist_x: float) -> None:
    """Raise when the ISS angular velocity does not match the phase model at ``sim_time``."""
    predicted = predicted_twist_x(sim_time)
    if abs(twist_x - predicted) > TWIST_TOLERANCE:
        raise RuntimeError(
            f"ISS angular velocity x {twist_x:.3e} rad/s, the phase model predicts {predicted:.3e}: "
            "the oscillation does not follow sim time as assumed"
        )

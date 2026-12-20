"""Who is controlling the vehicle right now: the GNC node, JAXA's ctl_only, or nobody.

ROS-free so that diagnostic tools and the Gazebo preflight share one rule.
ROS 2 cannot see who publishes ``/ctl/wrench`` (``ctl_only`` is a ROS 1 node
behind the bridge), so the rule uses what is observable:

* ``/ctl/status`` (bridged from ``ctl_only``): its type says whether
  ``ctl_only`` publishes its own wrench.
* the ``/ctl/wrench`` rate: with ``ctl_only`` idle and no GNC control node,
  nothing publishes it.
* the ``/ctl/duty`` rate (when ``expect_direct_duty=True``): with
  ``optimal_thrust_allocation_enabled: true``, GNC drives the 8 fans directly
  on ``/ctl/duty`` while ``/ctl/wrench`` stays at 0 Hz.
"""
from typing import NamedTuple, Optional

GNC = "gnc"
JAXA = "jaxa"
NONE = "none"
UNKNOWN = "unknown"

GNC_CONTROL_NODE = "jaxa_control_node"
# Observed 2026-12: ~188 Hz while a controller drives the vehicle, 0 Hz after NAV_OFF.
WRENCH_FLOWING_MIN_HZ = 1.0
# Direct 8-fan duty mode publishes at ~42 Hz (TF rate) with a 2 Hz keepalive.
DUTY_FLOWING_MIN_HZ = 1.0

# ctl_only publishes a continuous wrench only at or above this status type
# (Ctl::navinfoCallback, ib2_msgs/CtlStatusType); DOCKING_STAND_BY also does.
KEEP_POSE = 10
DOCKING_STAND_BY = 65


class ControlAuthority(NamedTuple):
    authority: str
    detail: str


def jaxa_ctl_idle_type(status_type: int) -> bool:
    """True if a ``CtlStatusType`` value says ``ctl_only`` publishes no wrench."""
    return status_type < KEEP_POSE and status_type != DOCKING_STAND_BY


def has_control_node(node_names) -> bool:
    """True if ``node_names`` (``name`` or ``/ns/name``) holds the GNC control node."""
    return any(str(n).rstrip("/").rsplit("/", 1)[-1] == GNC_CONTROL_NODE for n in node_names)


def judge_control_authority(
    node_present: bool,
    wrench_rate_hz: Optional[float],
    ctl_status_type: Optional[int],
    duty_hz: float = 0.0,
    expect_direct_duty: bool = False,
) -> ControlAuthority:
    """Decide who controls the vehicle.

    ``wrench_rate_hz`` is the observed ``/ctl/wrench`` rate (None: not observed),
    ``ctl_status_type`` the latest ``/ctl/status`` type seen during the same
    window (None: none arrived), ``duty_hz`` the observed ``/ctl/duty`` rate,
    and ``expect_direct_duty`` whether ``jaxa_control_node`` is configured with
    ``control.optimal_thrust_allocation_enabled: true``.
    """
    if not expect_direct_duty:
        if wrench_rate_hz is None:
            return ControlAuthority(UNKNOWN, "/ctl/wrench を観測できなかった")
        flowing = wrench_rate_hz >= WRENCH_FLOWING_MIN_HZ
        rate = f"/ctl/wrench {wrench_rate_hz:.1f} Hz"
        node = f"{GNC_CONTROL_NODE} {'在り' if node_present else '不在'}"
        seen = f", /ctl/status type={ctl_status_type}" if ctl_status_type is not None else ""

        if ctl_status_type is not None and not jaxa_ctl_idle_type(ctl_status_type):
            held = "（GNC 側の出力は止められている）" if node_present else ""
            return ControlAuthority(
                JAXA, f"/ctl/status type={ctl_status_type} で ctl_only が wrench を出力中{held}, {node}, {rate}")
        if flowing:
            if node_present:
                return ControlAuthority(GNC, f"{node}, {rate}{seen}")
            return ControlAuthority(JAXA, f"{node}, {rate}（/ctl/status では確認できず、wrench の有無から推定）")
        return ControlAuthority(NONE, f"{node}, {rate}{seen}")

    # Direct /ctl/duty mode (optimal_thrust_allocation_enabled: true)
    duty_rate = 0.0 if duty_hz is None else float(duty_hz)
    duty_flowing = duty_rate >= DUTY_FLOWING_MIN_HZ
    wrench_str = f"/ctl/wrench {wrench_rate_hz:.1f} Hz" if wrench_rate_hz is not None else "/ctl/wrench 未観測"
    duty_str = f"/ctl/duty {duty_rate:.1f} Hz"
    node = f"{GNC_CONTROL_NODE} {'在り' if node_present else '不在'}"
    seen = f", /ctl/status type={ctl_status_type}" if ctl_status_type is not None else ""

    if ctl_status_type is not None and not jaxa_ctl_idle_type(ctl_status_type):
        held = "（GNC 側の出力は止められている）" if node_present else ""
        return ControlAuthority(
            JAXA,
            f"/ctl/status type={ctl_status_type} で ctl_only が wrench を出力中{held}, "
            f"{node}, {duty_str}, {wrench_str}",
        )
    if wrench_rate_hz is not None and wrench_rate_hz >= WRENCH_FLOWING_MIN_HZ and not node_present:
        return ControlAuthority(
            JAXA,
            f"{node}, {duty_str}, {wrench_str}（/ctl/status では確認できず、wrench の有無から推定）",
        )
    if node_present and duty_flowing:
        return ControlAuthority(GNC, f"{node}, {duty_str}, {wrench_str}{seen}")
    if wrench_rate_hz is None and not duty_flowing:
        return ControlAuthority(UNKNOWN, "/ctl/duty および /ctl/wrench を観測できなかった")
    return ControlAuthority(NONE, f"{node}, {duty_str}, {wrench_str}{seen}")

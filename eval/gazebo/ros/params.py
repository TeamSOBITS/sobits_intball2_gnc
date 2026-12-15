"""Get / set parameters of another node over its parameter services (sim-time waits)."""

from __future__ import annotations

import weakref

from rcl_interfaces.srv import GetParameters, SetParameters
from rclpy.parameter import Parameter, parameter_value_to_python

from eval.gazebo.ros.spawner import spin_until

WAIT_SIM_S = 10.0
_CLIENTS = weakref.WeakKeyDictionary()
ATTEMPTS = 3


def _client(node, srv_type, service):
    clients = _CLIENTS.setdefault(node, {})
    if service not in clients:
        clients[service] = node.create_client(srv_type, service)
    return clients[service]


def _call(node, srv_type, service, request):
    client = _client(node, srv_type, service)
    if not client.wait_for_service(timeout_sec=5.0):
        raise RuntimeError(f"service {service} unavailable")
    for attempt in range(ATTEMPTS):
        future = client.call_async(request)
        if spin_until(node, WAIT_SIM_S, future.done):
            return future.result()
        node.get_logger().warn(f"{service} timed out ({attempt + 1}/{ATTEMPTS})")
    raise RuntimeError(f"{service} timed out {ATTEMPTS} times")


def get_parameter(node, node_name, name):
    response = _call(
        node, GetParameters, f"{node_name}/get_parameters", GetParameters.Request(names=[name])
    )
    return parameter_value_to_python(response.values[0])


def set_parameters(node, node_name, values):
    request = SetParameters.Request(
        parameters=[Parameter(k, value=v).to_parameter_msg() for k, v in values.items()]
    )
    response = _call(node, SetParameters, f"{node_name}/set_parameters", request)
    for name, result in zip(values, response.results):
        if not result.successful:
            raise RuntimeError(f"{node_name} rejected {name}: {result.reason}")


def get_parameters_best_effort(node, node_name, names):
    """Read parameters from ``node_name`` in one batched service call, returning ``None`` on failure."""
    names_list = list(names)
    result = {name: None for name in names_list}
    if node is None or not names_list:
        return result
    try:
        response = _call(
            node,
            GetParameters,
            f"{node_name}/get_parameters",
            GetParameters.Request(names=names_list),
        )
    except Exception:
        return result
    values = getattr(response, "values", None) or []
    for name, val in zip(names_list, values):
        try:
            result[name] = parameter_value_to_python(val)
        except Exception:
            result[name] = None
    return result

"""stop_nodes.py: exact-token matching, self protection, SIGINT stop."""
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

_TOOL = Path(__file__).resolve().parents[1] / "tools" / "gazebo" / "stop_nodes.py"
_spec = importlib.util.spec_from_file_location("stop_nodes", _TOOL)
stop_nodes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stop_nodes)

NODE = "test_stop_dummy_node"


def test_matches_node_token_and_executable():
    argv = ["/x/lib/pkg/guidance", "--ros-args", "-r", "__node:=guidance_node"]
    assert stop_nodes.matches(argv, "guidance_node", None)
    assert stop_nodes.matches(argv, "other", "guidance")
    assert not stop_nodes.matches(argv, "other", "jaxa_control")


def test_executable_name_looks_through_python():
    argv = ["/usr/bin/python3", "/x/lib/pkg/guidance", "--ros-args"]
    assert stop_nodes.executable_name(argv) == "guidance"
    assert stop_nodes.executable_name(["python3", "-c", "x"]) == "python3"


def test_shell_command_line_containing_pattern_is_not_a_target():
    # What `pkill -f` would hit: one argv token that merely contains the text.
    shell = ["/bin/bash", "-c", f"pgrep -f __node:={NODE}; guidance_node"]
    procs = {100: shell}
    nodes = {NODE: "guidance"}
    assert stop_nodes.find_targets(nodes, procs, set()) == {}


def test_protected_pids_are_skipped():
    argv = ["/x/guidance", "--ros-args", "-r", f"__node:={NODE}"]
    procs = {7: argv, 8: argv}
    found = stop_nodes.find_targets({NODE: None}, procs, {7})
    assert found == {8: NODE}


def test_protected_includes_self_and_parent():
    protected = stop_nodes.protected_pids()
    assert os.getpid() in protected
    if os.getppid() > 1:
        assert os.getppid() in protected


def test_invalid_node_name_is_rejected():
    try:
        stop_nodes.build_nodes(["a b; rm"])
    except SystemExit:
        return
    raise AssertionError("invalid name accepted")


def test_stops_dummy_node_with_sigint_and_leaves_others():
    code = "import time; time.sleep(60)"
    target = subprocess.Popen(
        [sys.executable, "-c", code, "--ros-args", "-r", f"__node:={NODE}"])
    bystander = subprocess.Popen(
        [sys.executable, "-c", code, "--ros-args", "-r", "__node:=bystander_node"])
    try:
        time.sleep(0.5)
        assert stop_nodes.main([NODE, "--timeout", "5"]) == 0
        assert target.wait(timeout=5) is not None
        assert bystander.poll() is None
    finally:
        for p in (target, bystander):
            if p.poll() is None:
                p.kill()
            p.wait()


def test_list_mode_does_not_signal():
    code = "import time; time.sleep(60)"
    p = subprocess.Popen(
        [sys.executable, "-c", code, "--ros-args", "-r", f"__node:={NODE}"])
    try:
        time.sleep(0.5)
        assert stop_nodes.main([NODE, "--list"]) == 0
        assert p.poll() is None
    finally:
        p.kill()
        p.wait()


def test_default_nodes_cover_gnc_bringup_companions_without_matching_unrelated():
    procs = {
        10: ["rviz2", "-d", "gnc.rviz", "--ros-args", "-r", "__node:=gnc_rviz"],
        11: ["rviz2", "-d", "other.rviz", "--ros-args", "-r", "__node:=other_rviz"],
        12: ["python3", "/opt/ws/bin/location_broadcaster", "--ros-args", "-r", "__node:=location_broadcaster"],
        13: ["robot_state_publisher", "--ros-args", "-r", "__node:=iss_state_publisher"],
        14: ["robot_state_publisher", "--ros-args", "-r", "__node:=ib2_state_publisher"],
        15: ["robot_state_publisher", "--ros-args", "-r", "__node:=unrelated_rsp"],
        16: ["python3", "/opt/ws/bin/octomap_marker_publisher"],
    }
    found = stop_nodes.find_targets(stop_nodes.DEFAULT_NODES, procs, set())
    assert found == {
        10: "gnc_rviz",
        12: "location_broadcaster",
        13: "iss_state_publisher",
        14: "ib2_state_publisher",
        16: "octomap_marker_publisher",
    }

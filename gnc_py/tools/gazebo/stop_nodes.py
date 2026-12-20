#!/usr/bin/env python3
"""Stop GNC ROS 2 nodes by sending SIGINT to their processes.

`pkill -f <pattern>` matches the full command line, so it also matches the
caller's own shell (whose command line contains the pattern) and can kill it,
while still missing the real node.  This tool instead compares exact argv
tokens: a process is a target only when it carries ``__node:=<name>`` as a
token (what ``ros2 launch`` passes) or when its executable basename equals the
node's executable.  It never signals itself or its ancestors.

Sending SIGINT to ``ros2 launch`` does not stop its nodes, so the node
processes are signalled directly.  SIGKILL is only sent with ``--force``, and
only to processes that are still alive after the timeout.

Usage:
    python3 gnc_py/tools/gazebo/stop_nodes.py --list
    python3 gnc_py/tools/gazebo/stop_nodes.py                 # default GNC nodes
    python3 gnc_py/tools/gazebo/stop_nodes.py guidance_node   # one node
    python3 gnc_py/tools/gazebo/stop_nodes.py --force --timeout 10
Exit status: 0 if no target is left running, 1 otherwise.
"""
import argparse
import os
import re
import signal
import sys
import time

# node name -> executable basename (None: match the node name only)
DEFAULT_NODES = {
    "jaxa_control_node": "jaxa_control",
    "guidance_node": "guidance",
    "virtual_camera_node": "virtual_camera_node",
    # Companion nodes launched by gnc_bringup.launch.py (prevent duplicate leaks on restart).
    # Generic executables (rviz2, robot_state_publisher) match by __node:= token only.
    "gnc_rviz": None,
    "location_broadcaster": "location_broadcaster",
    "iss_state_publisher": None,
    "ib2_state_publisher": None,
    "octomap_marker_publisher": "octomap_marker_publisher",
}
_NODE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_INTERPRETERS = ("python", "python3")


def read_processes(proc_root="/proc"):
    """Return {pid: argv list} for every readable process."""
    procs = {}
    for entry in os.listdir(proc_root):
        if not entry.isdigit():
            continue
        try:
            with open(os.path.join(proc_root, entry, "cmdline"), "rb") as f:
                raw = f.read()
        except OSError:
            continue
        argv = [a.decode(errors="replace") for a in raw.split(b"\0") if a]
        if argv:
            procs[int(entry)] = argv
    return procs


def read_ppid(pid, proc_root="/proc"):
    try:
        with open(os.path.join(proc_root, str(pid), "stat")) as f:
            stat = f.read()
    except OSError:
        return 0
    # The command name is parenthesised and may contain spaces.
    return int(stat.rsplit(")", 1)[1].split()[1])


def protected_pids(pid=None, proc_root="/proc"):
    """This process and all its ancestors: never signalled."""
    pid = os.getpid() if pid is None else pid
    protected = set()
    while pid > 1 and pid not in protected:
        protected.add(pid)
        pid = read_ppid(pid, proc_root)
    return protected


def executable_name(argv):
    """Basename of the program, looking through a python interpreter."""
    first = os.path.basename(argv[0])
    if first.startswith(_INTERPRETERS) and len(argv) > 1 and not argv[1].startswith("-"):
        return os.path.basename(argv[1])
    return first


def matches(argv, node, executable):
    if f"__node:={node}" in argv:
        return True
    return executable is not None and executable_name(argv) == executable


def find_targets(nodes, procs, protected):
    """Return {pid: node name} of the processes to stop."""
    found = {}
    for pid, argv in procs.items():
        if pid in protected:
            continue
        for node, executable in nodes.items():
            if matches(argv, node, executable):
                found[pid] = node
                break
    return found


def alive(pid, proc_root="/proc"):
    try:
        with open(os.path.join(proc_root, str(pid), "stat")) as f:
            state = f.read().rsplit(")", 1)[1].split()[0]
    except OSError:
        return False
    return state != "Z"


def stop(targets, timeout, force):
    """SIGINT, wait up to timeout, optionally SIGKILL; return the pids left."""
    for pid in targets:
        try:
            os.kill(pid, signal.SIGINT)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + timeout
    remaining = set(targets)
    while remaining and time.monotonic() < deadline:
        remaining = {p for p in remaining if alive(p)}
        if remaining:
            time.sleep(0.1)
    if remaining and force:
        for pid in remaining:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.2)
        remaining = {p for p in remaining if alive(p)}
    return remaining


def build_nodes(names):
    if not names:
        return dict(DEFAULT_NODES)
    nodes = {}
    for name in names:
        if not _NODE_NAME.match(name):
            raise SystemExit(f"invalid node name: {name!r}")
        nodes[name] = DEFAULT_NODES.get(name)
    return nodes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("nodes", nargs="*",
                        help="node names (default: %s)" % ", ".join(DEFAULT_NODES))
    parser.add_argument("--list", action="store_true",
                        help="only list the processes that would be stopped")
    parser.add_argument("--timeout", type=float, default=10.0,
                        help="seconds to wait after SIGINT (default: 10)")
    parser.add_argument("--force", action="store_true",
                        help="SIGKILL the processes still alive after the timeout")
    args = parser.parse_args(argv)

    nodes = build_nodes(args.nodes)
    procs = read_processes()
    targets = find_targets(nodes, procs, protected_pids())
    if not targets:
        print("no matching process")
        return 0
    for pid, node in sorted(targets.items()):
        print(f"{'would stop' if args.list else 'SIGINT'} pid={pid} node={node}: "
              f"{' '.join(procs[pid])[:100]}")
    if args.list:
        return 0
    remaining = stop(targets, args.timeout, args.force)
    if remaining:
        print(f"still running: {sorted(remaining)} (use --force to SIGKILL)")
        return 1
    print("all stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())

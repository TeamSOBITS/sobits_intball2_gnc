"""Architecture guard tests (§10.4) to prevent regression into monolithic code.

Checks implemented with pure Python standard library (``ast`` / ``pathlib``) so
there is zero dependency on ``rclpy`` or C++ extensions and zero ``pytest.skip``.

Categories:
1. Core file line-count ratchets (20 files split in Wave 1 + Wave 2).
2. Layer-boundary and DAG dependency-direction guards (AST import inspection).
3. Non-``self``/``cls`` private-attribute (``._*``) reference ratchets per subdir.
4. SSOT / default-OFF contract guards (``declare_parameter``/``get_parameter``
   in ``guidance/safety/`` and ``guidance.events_jsonl_path == ""`` default).
5. Self-tests confirming the AST guard helpers catch known violation snippets
   without false positives on legitimate patterns.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any, Sequence

import pytest

_GNC_PY_ROOT = Path(__file__).resolve().parents[1]
_GUIDANCE_ROOT = _GNC_PY_ROOT / "sobits_intball2_gnc" / "guidance"
_SAFETY_ROOT = _GUIDANCE_ROOT / "safety"
_GUIDANCE_PARAMS_PATH = _GUIDANCE_ROOT / "guidance_params.py"

# ---------------------------------------------------------------------------
# 1. Core file line-count ratchets (measured -> ceil((measured + 20) / 10) * 10)
# ---------------------------------------------------------------------------
CORE_FILE_LINE_CAPS: dict[str, int] = {
    "safety/gatekeeper.py": 590,                              # measured: 561L
    "safety/risk_signals.py": 770,                            # measured: 746L
    "safety/recovery_actions.py": 420,                        # measured: 393L
    "safety/state_handlers.py": 400,                          # measured: 377L
    "search/obstacle_map.py": 980,                            # measured: 956L
    "search/static_esdf_map.py": 530,                         # measured: 505L
    "search/obstacle_types.py": 190,                          # measured: 170L
    "trajectory_tracking/replan_trajectory_tracker.py": 1090, # measured: 1063L
    "trajectory_tracking/replan_async.py": 490,               # measured: 465L
    "trajectory_tracking/replan_gk_bridge.py": 580,           # measured: 555L
    "executor/tracker_builder.py": 610,                       # measured: 584L
    "executor/planning_context.py": 150,                      # measured: 126L
    "executor/replan_local_builders.py": 500,                 # measured: 473L
    "executor/direct_mpc_builders.py": 290,                   # measured: 264L
    "executor/guidance_executor.py": 1380,                    # measured: 1352L
    "executor/reference_route_runner.py": 380,                # measured: 353L
    "executor/executor_telemetry.py": 270,                    # measured: 246L
    "guidance.py": 940,                                       # measured: 916L
    "ros/depth_pipeline.py": 340,                             # measured: 318L
    "ros/param_updates.py": 290,                              # measured: 267L
}

# ---------------------------------------------------------------------------
# 2. Dependency-direction rules
# ---------------------------------------------------------------------------
SAFETY_FORBIDDEN_EXTERNAL_IMPORTS: tuple[str, ...] = (
    "rclpy",
    "rcl_interfaces",
    "*_msgs",
    "guidance.ros",
    "guidance.guidance",
)

SAFETY_DAG_FORBIDDEN_IMPORTS: dict[str, tuple[str, ...]] = {
    "safety/risk_signals.py": (
        "recovery_actions",
        "state_handlers",
        "gatekeeper",
    ),
    "safety/recovery_actions.py": (
        "state_handlers",
        "gatekeeper",
    ),
    "safety/state_handlers.py": (
        "gatekeeper",
    ),
    "safety/types.py": (
        "backup_generator",
        "risk_signals",
        "recovery_actions",
        "state_handlers",
        "gatekeeper",
    ),
}

# Split-module reverse-import prohibitions.
# Note: search/obstacle_types.py keeps `if TYPE_CHECKING:` imports of
# `obstacle_map.ObstacleMap` and `static_esdf_map.StaticEsdfMap` solely for
# static type annotations; runtime reverse imports remain strictly forbidden.
SPLIT_MODULE_FORBIDDEN_IMPORTS: tuple[tuple[str, tuple[str, ...], bool], ...] = (
    # (relative_path, forbidden_modules, include_type_checking)
    ("search/obstacle_types.py", ("rclpy",), True),
    ("search/obstacle_types.py", ("obstacle_map",), False),
    ("search/static_esdf_map.py", ("obstacle_map", "rclpy"), True),
    (
        "executor/planning_context.py",
        (
            "tracker_builder",
            "replan_local_builders",
            "direct_mpc_builders",
            "guidance_executor",
            "rclpy",
        ),
        True,
    ),
    ("executor/executor_telemetry.py", ("guidance_executor", "rclpy"), True),
    ("ros/depth_pipeline.py", ("guidance.guidance",), True),
    ("ros/param_updates.py", ("guidance.guidance",), True),
    ("trajectory_tracking/replan_async.py", ("replan_trajectory_tracker",), True),
    (
        "trajectory_tracking/replan_gk_bridge.py",
        ("replan_trajectory_tracker",),
        True,
    ),
)

# ---------------------------------------------------------------------------
# 3. Non-self/cls `._*` reference ratchets (+0 over Wave 2 measured counts)
# ---------------------------------------------------------------------------
PRIVATE_ATTR_RATCHETS: dict[str, int] = {
    "safety": 257,              # measured: 257
    "executor": 77,             # measured: 77
    "trajectory_tracking": 383, # measured: 383
    "ros": 61,                  # measured: 61
    "search": 0,                # measured: 0
    "planners": 7,              # measured: 7
    "root": 0,                  # measured: 0
}


# ---------------------------------------------------------------------------
# AST helper functions
# ---------------------------------------------------------------------------
def _line_count(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines())


def _compute_ratchet_cap(measured: int) -> int:
    return int(math.ceil((measured + 20) / 10.0) * 10)


def _is_type_checking_test(test: ast.expr) -> bool:
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if (
        isinstance(test, ast.Attribute)
        and test.attr == "TYPE_CHECKING"
        and isinstance(test.value, ast.Name)
        and test.value.id == "typing"
    ):
        return True
    return False


def _resolve_relative_module(
    source_path: Path | None, level: int, module: str
) -> str:
    """Resolve a relative ``ImportFrom`` module path against ``_GNC_PY_ROOT``."""
    if level <= 0 or source_path is None:
        return module
    try:
        rel_parts = source_path.resolve().relative_to(_GNC_PY_ROOT.resolve()).parts
    except ValueError:
        return module
    # Package parts of the file's directory (drop filename, or keep dir for __init__.py).
    pkg_parts = list(rel_parts[:-1])
    up = level - 1
    if up > 0:
        if up >= len(pkg_parts):
            pkg_parts = []
        else:
            pkg_parts = pkg_parts[:-up]
    if module:
        pkg_parts.extend(module.split("."))
    return ".".join(pkg_parts)


def _collect_imports(
    source: str,
    *,
    include_type_checking: bool = True,
    source_path: Path | None = None,
) -> list[tuple[int, str]]:
    """Collect all ``Import`` and ``ImportFrom`` targets (incl. nested & relative imports)."""
    tree = ast.parse(source)
    collected: list[tuple[int, str]] = []

    def _visit(node: ast.AST, in_type_checking: bool) -> None:
        if isinstance(node, ast.If) and _is_type_checking_test(node.test):
            for stmt in node.body:
                _visit(stmt, True)
            for stmt in node.orelse:
                _visit(stmt, in_type_checking)
            return

        if in_type_checking and not include_type_checking:
            return

        if isinstance(node, ast.Import):
            for alias in node.names:
                collected.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            raw_mod = node.module or ""
            mod = _resolve_relative_module(source_path, node.level, raw_mod)
            if mod:
                collected.append((node.lineno, mod))
            for alias in node.names:
                if alias.name == "*":
                    continue
                if mod:
                    collected.append((node.lineno, f"{mod}.{alias.name}"))
                else:
                    collected.append((node.lineno, alias.name))
            return

        for child in ast.iter_child_nodes(node):
            _visit(child, in_type_checking)

    _visit(tree, False)
    return collected


def _matches_module(imported: str, forbidden: str) -> bool:
    """Return True if ``imported`` matches ``forbidden`` on dot-segment boundaries."""
    if forbidden.startswith("*"):
        suffix = forbidden[1:]
        top_pkg = imported.split(".", 1)[0]
        return top_pkg.endswith(suffix)
    return (
        imported == forbidden
        or imported.startswith(forbidden + ".")
        or imported.endswith("." + forbidden)
        or f".{forbidden}." in imported
    )


def _find_forbidden_imports(
    source: str,
    forbidden: Sequence[str],
    *,
    include_type_checking: bool = True,
    source_path: Path | None = None,
) -> list[tuple[int, str, str]]:
    """Return list of ``(lineno, imported_target, forbidden_rule)`` violations."""
    violations: list[tuple[int, str, str]] = []
    for lineno, target in _collect_imports(
        source,
        include_type_checking=include_type_checking,
        source_path=source_path,
    ):
        for rule in forbidden:
            if _matches_module(target, rule):
                violations.append((lineno, target, rule))
    return violations


def _count_non_self_private_attrs(source: str) -> int:
    """Count AST Attribute accesses to ``._*`` (excluding dunder) not on self/cls."""
    tree = ast.parse(source)
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") and not node.attr.startswith("__"):
                if not (
                    isinstance(node.value, ast.Name)
                    and node.value.id in ("self", "cls")
                ):
                    count += 1
    return count


def _find_parameter_calls(
    source: str,
    names: Sequence[str] = ("declare_parameter", "get_parameter"),
) -> list[tuple[int, str]]:
    """Return list of ``(lineno, func_name)`` for forbidden parameter calls."""
    tree = ast.parse(source)
    target_names = set(names)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = (
                fn.attr
                if isinstance(fn, ast.Attribute)
                else (fn.id if isinstance(fn, ast.Name) else "")
            )
            if name in target_names:
                hits.append((node.lineno, name))
    return hits


def _extract_dict_literal_value(
    source: str, dict_name: str, key: str
) -> tuple[bool, Any]:
    """Extract a literal value for ``key`` from a top-level dict assignment."""
    tree = ast.parse(source)
    for node in tree.body:
        target_value = None
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == dict_name:
                    target_value = node.value
                    break
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == dict_name:
                target_value = node.value
        if isinstance(target_value, ast.Dict):
            for k_node, v_node in zip(target_value.keys, target_value.values):
                if (
                    isinstance(k_node, ast.Constant)
                    and k_node.value == key
                    and v_node is not None
                ):
                    return True, ast.literal_eval(v_node)
    return False, None


# ---------------------------------------------------------------------------
# Tests: 1. Core file line-count ratchets
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rel_path,cap", sorted(CORE_FILE_LINE_CAPS.items()))
def test_core_file_line_count_ratchet(rel_path: str, cap: int) -> None:
    path = _GUIDANCE_ROOT / rel_path
    assert path.is_file(), f"Missing guarded core file: {path}"
    lines = _line_count(path)
    assert lines <= cap, (
        f"{rel_path} grew to {lines} lines (ratchet cap: {cap}). "
        "Refactor/split instead of growing the file, or explicitly update cap with justification."
    )


def test_core_file_ratchet_covers_all_20_files() -> None:
    assert len(CORE_FILE_LINE_CAPS) == 20


# ---------------------------------------------------------------------------
# Tests: 2. Layer-boundary & DAG dependency-direction guards
# ---------------------------------------------------------------------------
def test_safety_forbids_rclpy_and_outer_guidance_imports() -> None:
    py_files = sorted(_SAFETY_ROOT.rglob("*.py"))
    assert py_files, f"No python files found under {_SAFETY_ROOT}"
    violations: list[str] = []
    for path in py_files:
        source = path.read_text(encoding="utf-8")
        for lineno, target, rule in _find_forbidden_imports(
            source,
            SAFETY_FORBIDDEN_EXTERNAL_IMPORTS,
            include_type_checking=True,
            source_path=path,
        ):
            rel = path.relative_to(_GUIDANCE_ROOT)
            violations.append(f"{rel}:L{lineno} imports '{target}' (forbidden: {rule})")
    assert not violations, "Safety layer boundary violation:\n" + "\n".join(violations)


@pytest.mark.parametrize(
    "rel_path,forbidden", sorted(SAFETY_DAG_FORBIDDEN_IMPORTS.items())
)
def test_safety_strict_dag_imports(rel_path: str, forbidden: tuple[str, ...]) -> None:
    path = _GUIDANCE_ROOT / rel_path
    assert path.is_file(), f"Missing safety file: {path}"
    source = path.read_text(encoding="utf-8")
    hits = _find_forbidden_imports(
        source, forbidden, include_type_checking=True, source_path=path
    )
    assert not hits, (
        f"Safety DAG violation in {rel_path}: "
        + ", ".join(f"L{ln} '{tgt}' (rule: {rule})" for ln, tgt, rule in hits)
    )


@pytest.mark.parametrize(
    "rel_path,forbidden,include_tc", SPLIT_MODULE_FORBIDDEN_IMPORTS
)
def test_split_module_no_reverse_imports(
    rel_path: str, forbidden: tuple[str, ...], include_tc: bool
) -> None:
    path = _GUIDANCE_ROOT / rel_path
    assert path.is_file(), f"Missing split module: {path}"
    source = path.read_text(encoding="utf-8")
    hits = _find_forbidden_imports(
        source, forbidden, include_type_checking=include_tc, source_path=path
    )
    assert not hits, (
        f"Reverse/forbidden import in {rel_path} (include_type_checking={include_tc}): "
        + ", ".join(f"L{ln} '{tgt}' (rule: {rule})" for ln, tgt, rule in hits)
    )


# ---------------------------------------------------------------------------
# Tests: 3. Non-self/cls `._*` reference ratchets per subdir
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bucket,cap", sorted(PRIVATE_ATTR_RATCHETS.items()))
def test_non_self_private_attr_ratchet(bucket: str, cap: int) -> None:
    if bucket == "root":
        py_files = sorted(_GUIDANCE_ROOT.glob("*.py"))
    else:
        subdir = _GUIDANCE_ROOT / bucket
        assert subdir.is_dir(), f"Missing guidance subdir: {subdir}"
        py_files = sorted(subdir.rglob("*.py"))
    assert py_files, f"No python files found for bucket '{bucket}'"

    total = sum(
        _count_non_self_private_attrs(p.read_text(encoding="utf-8")) for p in py_files
    )
    assert total <= cap, (
        f"guidance/{bucket}: non-self/cls `._*` attribute count is {total} "
        f"(ratchet cap: {cap}). Avoid adding new cross-object private access."
    )


# ---------------------------------------------------------------------------
# Tests: 4. SSOT / default-OFF contract guards
# ---------------------------------------------------------------------------
def test_safety_has_no_parameter_calls() -> None:
    py_files = sorted(_SAFETY_ROOT.rglob("*.py"))
    assert py_files
    violations: list[str] = []
    for path in py_files:
        source = path.read_text(encoding="utf-8")
        for lineno, name in _find_parameter_calls(source):
            rel = path.relative_to(_GUIDANCE_ROOT)
            violations.append(f"{rel}:L{lineno} calls {name}()")
    assert not violations, (
        "Direct ROS parameter calls found in guidance/safety/:\n"
        + "\n".join(violations)
    )


def test_events_jsonl_path_defaults_off() -> None:
    assert _GUIDANCE_PARAMS_PATH.is_file(), f"Missing {_GUIDANCE_PARAMS_PATH}"
    source = _GUIDANCE_PARAMS_PATH.read_text(encoding="utf-8")
    found, value = _extract_dict_literal_value(
        source, "GUIDANCE_PARAM_DEFAULTS", "guidance.events_jsonl_path"
    )
    assert found, "guidance.events_jsonl_path missing from GUIDANCE_PARAM_DEFAULTS"
    assert value == "", (
        f"guidance.events_jsonl_path must default to '' (OFF), got {value!r}"
    )


# ---------------------------------------------------------------------------
# Tests: 5. Guard self-tests (anti-false-negative / anti-false-positive)
# ---------------------------------------------------------------------------
def test_guard_detects_forbidden_rclpy_and_nested_imports() -> None:
    snippet = (
        "from typing import TYPE_CHECKING\n"
        "def f():\n"
        "    import rclpy.node\n"
        "if TYPE_CHECKING:\n"
        "    from sobits_intball2_gnc.guidance.ros.depth_pipeline import x\n"
        "from sobits_intball2_gnc.guidance.guidance import GuidanceNode\n"
    )
    hits = _find_forbidden_imports(
        snippet, SAFETY_FORBIDDEN_EXTERNAL_IMPORTS, include_type_checking=True
    )
    rules = {rule for _, _, rule in hits}
    assert rules == {"rclpy", "guidance.ros", "guidance.guidance"}


def test_guard_avoids_false_positive_on_guidance_params() -> None:
    snippet = (
        "from sobits_intball2_gnc.guidance.guidance_params import GUIDANCE_PARAM_DEFAULTS\n"
    )
    hits = _find_forbidden_imports(snippet, ("guidance.guidance",))
    assert hits == []


def test_guard_respects_type_checking_toggle_for_reverse_import() -> None:
    snippet = (
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from sobits_intball2_gnc.guidance.search.obstacle_map import ObstacleMap\n"
    )
    assert _find_forbidden_imports(snippet, ("obstacle_map",), include_type_checking=False) == []
    assert len(_find_forbidden_imports(snippet, ("obstacle_map",), include_type_checking=True)) >= 1


def test_guard_counts_only_non_self_cls_private_attrs() -> None:
    snippet = (
        "class A:\n"
        "    def m(self):\n"
        "        return self._ok + cls._also_ok + obj._secret + obj.__dunder__\n"
        "    @classmethod\n"
        "    def cm(cls):\n"
        "        return cls._ok + other._secret2\n"
    )
    assert _count_non_self_private_attrs(snippet) == 2


def test_guard_detects_parameter_calls() -> None:
    snippet = (
        "node.declare_parameter('x', 1)\n"
        "v = node.get_parameter('x')\n"
        "w = get_parameter('y')\n"
    )
    hits = _find_parameter_calls(snippet)
    assert [name for _, name in hits] == [
        "declare_parameter",
        "get_parameter",
        "get_parameter",
    ]


def test_compute_ratchet_cap_rounding() -> None:
    assert _compute_ratchet_cap(580) == 600
    assert _compute_ratchet_cap(573) == 600
    assert _compute_ratchet_cap(415) == 440
    assert _compute_ratchet_cap(126) == 150


def test_guard_detects_parent_relative_and_ros_msg_imports() -> None:
    snippet = (
        "from ..ros.depth_pipeline import x\n"
        "from .. import guidance\n"
        "from rcl_interfaces.msg import ParameterDescriptor\n"
        "from geometry_msgs.msg import PoseStamped\n"
        "from sobits_intball2_gnc_msgs.msg import Custom\n"
    )
    fake_safety_file = _SAFETY_ROOT / "dummy.py"
    hits = _find_forbidden_imports(
        snippet,
        SAFETY_FORBIDDEN_EXTERNAL_IMPORTS,
        include_type_checking=True,
        source_path=fake_safety_file,
    )
    rules = {rule for _, _, rule in hits}
    assert rules == {"guidance.ros", "guidance.guidance", "rcl_interfaces", "*_msgs"}

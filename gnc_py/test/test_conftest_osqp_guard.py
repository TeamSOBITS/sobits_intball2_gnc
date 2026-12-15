"""Unit tests for Pillar 5 pytest conftest feature reporting and GNC_REQUIRE_OSQP=1 guard."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest

_TEST_DIR = Path(__file__).resolve().parent
_GNC_PY_DIR = _TEST_DIR.parent


def _load_gnc_conftest():
    spec = importlib.util.spec_from_file_location("_gnc_py_test_conftest", _TEST_DIR / "conftest.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_no_osqp_cpp_stub(root: Path) -> Path:
    """Create a hermetic sobits_intball2_gnc_cpp stub with all optional flags False."""
    pkg = root / "sobits_intball2_gnc_cpp"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text(
        "HAS_OMPL = False\nHAS_OSQP = False\nHAS_IPC_MPC = False\n",
        encoding="utf-8",
    )
    return root


gnc_conftest = _load_gnc_conftest()


def test_enforce_osqp_requirement_unit_cases():
    ok_flags = {
        "imported": True,
        "import_error": None,
        "HAS_OMPL": False,
        "HAS_OSQP": True,
        "HAS_IPC_MPC": True,
    }
    no_osqp_flags = {
        "imported": True,
        "import_error": None,
        "HAS_OMPL": False,
        "HAS_OSQP": False,
        "HAS_IPC_MPC": False,
    }
    no_import_flags = {
        "imported": False,
        "import_error": "ModuleNotFoundError: nope",
        "HAS_OMPL": False,
        "HAS_OSQP": False,
        "HAS_IPC_MPC": False,
    }

    # Unset or 0 never raises
    gnc_conftest.enforce_osqp_requirement(no_osqp_flags, env={})
    gnc_conftest.enforce_osqp_requirement(no_import_flags, env={"GNC_REQUIRE_OSQP": "0"})

    # GNC_REQUIRE_OSQP=1 passes when imported and HAS_OSQP=True
    gnc_conftest.enforce_osqp_requirement(ok_flags, env={"GNC_REQUIRE_OSQP": "1"})

    # GNC_REQUIRE_OSQP=1 fails explicitly when HAS_OSQP=False or import fails
    with pytest.raises(pytest.UsageError, match="HAS_OSQP=False"):
        gnc_conftest.enforce_osqp_requirement(no_osqp_flags, env={"GNC_REQUIRE_OSQP": "1"})
    with pytest.raises(pytest.UsageError, match="failed to import"):
        gnc_conftest.enforce_osqp_requirement(no_import_flags, env={"GNC_REQUIRE_OSQP": "1"})


def test_conftest_tracks_cpp_feature_flags():
    src = (_TEST_DIR / "conftest.py").read_text(encoding="utf-8")
    assert "HAS_IPC_MPC" in src
    assert gnc_conftest.CPP_FEATURE_FLAGS == ("HAS_OMPL", "HAS_OSQP", "HAS_IPC_MPC")


def test_subprocess_pytest_fails_when_require_osqp_set_without_cpp_binding(tmp_path: Path):
    stub_root = _write_no_osqp_cpp_stub(tmp_path)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{stub_root}{os.pathsep}{_GNC_PY_DIR}"
    env["GNC_REQUIRE_OSQP"] = "1"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(_TEST_DIR / "test_polynomial.py"), "-q"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    combined = proc.stdout + proc.stderr
    assert "GNC_REQUIRE_OSQP=1" in combined
    assert "HAS_OSQP=False" in combined


def test_subprocess_pytest_succeeds_without_cpp_binding_when_require_osqp_unset(tmp_path: Path):
    stub_root = _write_no_osqp_cpp_stub(tmp_path)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{stub_root}{os.pathsep}{_GNC_PY_DIR}"
    env.pop("GNC_REQUIRE_OSQP", None)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(_TEST_DIR / "test_polynomial.py")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "HAS_OMPL=False HAS_OSQP=False HAS_IPC_MPC=False" in proc.stdout

"""gnc_bringup.launch.py launches the unified ``jaxa_control_node`` via ``control.launch.py``."""
import importlib.util
import os

import pytest
from launch import LaunchContext
from launch.actions import IncludeLaunchDescription

LAUNCH = os.path.join(os.path.dirname(__file__), "..", "launch", "gnc_bringup.launch.py")
PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def load():
    spec = importlib.util.spec_from_file_location("gnc_bringup_launch", LAUNCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def included_file(module, controller):
    context = LaunchContext()
    context.launch_configurations.update(
        {"controller": controller, "use_control": "true", "params_file": "/tmp/p.yaml"})
    actions = module._control_launch(context)
    assert len(actions) == 1 and isinstance(actions[0], IncludeLaunchDescription)
    source = actions[0].launch_description_source
    source.get_launch_description(context)  # resolves the path substitution
    return os.path.basename(source.location)


def test_default_controller_is_jaxa(monkeypatch, tmp_path):
    mod = load()
    fake_urdf_dir = tmp_path / "urdf"
    fake_urdf_dir.mkdir()
    (fake_urdf_dir / "iss.urdf").write_text("<robot name='iss'/>", encoding="utf-8")
    (fake_urdf_dir / "ib2.urdf").write_text("<robot name='ib2'/>", encoding="utf-8")

    def fake_share(pkg):
        if pkg == "intball2_programs":
            return str(tmp_path)
        if pkg == "sobits_intball2_gnc":
            return PKG_ROOT
        raise KeyError(pkg)

    monkeypatch.setattr(mod, "get_package_share_directory", fake_share)
    desc = mod.generate_launch_description()
    arg = next(a for a in desc.entities if getattr(a, "name", None) == "controller")
    assert arg.default_value[0].text == "jaxa"


def test_controller_selects_jaxa_launch_file():
    assert included_file(load(), "jaxa") == "control.launch.py"


@pytest.mark.parametrize("controller", ["sobits", "bogus"])
def test_unknown_or_retired_controller_is_an_error(controller):
    with pytest.raises(ValueError):
        included_file(load(), controller)


def test_override_params_file_declared_and_forwarded(monkeypatch, tmp_path):
    mod = load()
    fake_urdf_dir = tmp_path / "urdf"
    fake_urdf_dir.mkdir()
    (fake_urdf_dir / "iss.urdf").write_text("<robot name='iss'/>", encoding="utf-8")
    (fake_urdf_dir / "ib2.urdf").write_text("<robot name='ib2'/>", encoding="utf-8")

    def fake_share(pkg):
        if pkg == "intball2_programs":
            return str(tmp_path)
        if pkg == "sobits_intball2_gnc":
            return PKG_ROOT
        raise KeyError(pkg)

    monkeypatch.setattr(mod, "get_package_share_directory", fake_share)
    desc = mod.generate_launch_description()
    arg = next(a for a in desc.entities if getattr(a, "name", None) == "override_params_file")
    assert arg.default_value[0].text == ""

    context = LaunchContext()
    context.launch_configurations.update({
        "controller": "jaxa",
        "use_control": "true",
        "params_file": "/tmp/p.yaml",
        "override_params_file": "/tmp/ovr.yaml",
    })
    actions = mod._control_launch(context)
    def _eval_sub(item):
        if isinstance(item, str):
            return item
        if hasattr(item, "perform"):
            return item.perform(context)
        return "".join(s.perform(context) if hasattr(s, "perform") else str(s) for s in item)

    forwarded = {_eval_sub(k): _eval_sub(v) for k, v in actions[0].launch_arguments}
    assert forwarded["params_file"] == "/tmp/p.yaml"
    assert forwarded["override_params_file"] == "/tmp/ovr.yaml"


def test_use_octomap_marker_defaults_false_and_opt_in(monkeypatch, tmp_path):
    mod = load()
    fake_urdf_dir = tmp_path / "urdf"
    fake_urdf_dir.mkdir()
    (fake_urdf_dir / "iss.urdf").write_text("<robot name='iss'/>", encoding="utf-8")
    (fake_urdf_dir / "ib2.urdf").write_text("<robot name='ib2'/>", encoding="utf-8")

    def fake_share(pkg):
        if pkg == "intball2_programs":
            return str(tmp_path)
        if pkg == "sobits_intball2_gnc":
            return PKG_ROOT
        raise KeyError(pkg)

    monkeypatch.setattr(mod, "get_package_share_directory", fake_share)
    desc = mod.generate_launch_description()
    arg = next(a for a in desc.entities if getattr(a, "name", None) == "use_octomap_marker")
    assert arg.default_value[0].text == "false"

    node = next(
        a for a in desc.entities
        if getattr(a, "node_executable", None) == "octomap_marker_publisher"
        or getattr(a, "_Node__node_executable", None) == "octomap_marker_publisher"
    )
    assert node.condition is not None

    ctx_default = LaunchContext()
    ctx_default.launch_configurations["use_octomap_marker"] = arg.default_value[0].text
    assert node.condition.evaluate(ctx_default) is False

    ctx_enabled = LaunchContext()
    ctx_enabled.launch_configurations["use_octomap_marker"] = "true"
    assert node.condition.evaluate(ctx_enabled) is True

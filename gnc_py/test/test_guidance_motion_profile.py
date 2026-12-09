"""Unit tests for the goal-scoped Guidance motion-profile resolver."""
from types import SimpleNamespace

import pytest

from sobits_intball2_gnc.guidance.guidance_params import (
    GUIDANCE_PARAM_DEFAULTS,
    goal_motion_profile,
)


class FakeNode:
    def __init__(self, values):
        self._values = values

    def get_parameter(self, name):
        return SimpleNamespace(value=self._values[name])


def _node(profile, **overrides):
    values = dict(GUIDANCE_PARAM_DEFAULTS)
    values["guidance.motion_profile"] = profile
    values.update({"guidance." + key: value for key, value in overrides.items()})
    return FakeNode(values)


def test_fast_profile_overrides_low_level_settings_from_before_selection():
    profile, attitude_mode, kwargs = goal_motion_profile(_node(
        "fast", trajectory_tracking_mode="replan_minco", pre_align=True,
        align_at_arrival=True, minco_obstacle_avoidance=True,
    ))

    assert profile == "fast"
    assert attitude_mode == "fixed"
    assert kwargs["trajectory_tracking_mode"] == "static_toppra"
    assert kwargs["pre_align"] is False
    assert kwargs["align_at_arrival"] is False
    assert kwargs["minco_obstacle_avoidance"] is False


def test_low_level_setting_after_profile_overrides_that_profile_field():
    node = _node("fast", pre_align=True, align_at_arrival=True)
    _profile, attitude_mode, kwargs = goal_motion_profile(
        node, {"pre_align", "align_at_arrival", "attitude_reference_mode"}
    )

    assert attitude_mode == "face_travel"
    assert kwargs["pre_align"] is True
    assert kwargs["align_at_arrival"] is True


def test_avoidance_profile_selects_replanning_and_obstacle_settings():
    profile, attitude_mode, kwargs = goal_motion_profile(_node("avoidance"))

    assert profile == "avoidance"
    assert attitude_mode == "face_travel"
    assert kwargs["trajectory_tracking_mode"] == "replan_minco"
    assert kwargs["pre_align"] is True
    assert kwargs["align_at_arrival"] is True
    assert kwargs["minco_obstacle_avoidance"] is True
    assert kwargs["minco_local_max_vel"] == 0.15


def test_unknown_motion_profile_is_rejected():
    with pytest.raises(ValueError, match="motion_profile"):
        goal_motion_profile(_node("unknown"))


@pytest.mark.parametrize("profile", ["avoidance", "jaxa_baseline"])
def test_the_avoiding_profiles_select_the_shared_astar_global(profile):
    _profile, _mode, kwargs = goal_motion_profile(_node(profile))
    assert kwargs["global_planner"] == "astar"


def test_the_fast_profile_keeps_the_straight_global():
    _profile, _mode, kwargs = goal_motion_profile(_node("fast"))
    assert kwargs["global_planner"] == "straight"


def test_global_planner_set_after_the_profile_overrides_it():
    _profile, _mode, kwargs = goal_motion_profile(
        _node("avoidance", global_planner="straight"), overrides=("global_planner",))
    assert kwargs["global_planner"] == "straight"


def test_reselecting_the_profile_drops_a_global_planner_override():
    _profile, _mode, kwargs = goal_motion_profile(
        _node("avoidance", global_planner="straight"))
    assert kwargs["global_planner"] == "astar"


def test_avoidance_profile_keeps_the_hard_clearance_at_the_binding_default():
    _profile, _mode, kwargs = goal_motion_profile(_node("avoidance"))
    assert kwargs["minco_obstacle_clearance"] == 0.1


def test_the_hard_clearance_can_be_raised_per_goal():
    _profile, _mode, kwargs = goal_motion_profile(
        _node("avoidance", minco_obstacle_clearance=0.15),
        overrides=("minco_obstacle_clearance",))
    assert kwargs["minco_obstacle_clearance"] == 0.15


def test_jaxa_baseline_faces_the_path_unless_the_attitude_mode_is_overridden():
    _profile, _mode, kwargs = goal_motion_profile(_node("jaxa_baseline"))
    assert kwargs["jaxa_attitude_mode"] == "path"
    assert kwargs["jaxa_path_facing_ahead_m"] == 0.5
    assert kwargs["jaxa_path_facing_max_rate_deg"] == 20.0

    node = _node("jaxa_baseline", jaxa_attitude_mode="goal", jaxa_path_facing_max_rate_deg=40.0)
    _profile, _mode, kwargs = goal_motion_profile(
        node, {"jaxa_attitude_mode", "jaxa_path_facing_max_rate_deg"})
    assert kwargs["jaxa_attitude_mode"] == "goal"
    assert kwargs["jaxa_path_facing_max_rate_deg"] == 40.0


def test_envelope_off_parameters_reach_execute():
    import inspect
    from sobits_intball2_gnc.guidance.executor.guidance_executor import GuidanceExecutor
    from sobits_intball2_gnc.guidance.guidance_params import _GOAL_EXECUTE_PARAMS
    accepted = inspect.signature(GuidanceExecutor.execute).parameters
    for name in ("minco_envelope", "minco_accel_limit", "minco_ang_accel_limit"):
        assert name in _GOAL_EXECUTE_PARAMS and name in accepted
        assert "guidance." + name in GUIDANCE_PARAM_DEFAULTS
    assert GUIDANCE_PARAM_DEFAULTS["guidance.minco_envelope"] is True   # the envelope stays on by default
    assert accepted["minco_accel_limit"].default == GUIDANCE_PARAM_DEFAULTS["guidance.minco_accel_limit"]
    assert accepted["minco_ang_accel_limit"].default == GUIDANCE_PARAM_DEFAULTS["guidance.minco_ang_accel_limit"]


def test_obstacle_lbfgs_delta_reaches_execute_and_the_avoidance_profile_sets_it():
    import inspect
    from sobits_intball2_gnc.guidance.executor.guidance_executor import GuidanceExecutor
    from sobits_intball2_gnc.guidance.guidance_params import _GOAL_EXECUTE_PARAMS
    accepted = inspect.signature(GuidanceExecutor.execute).parameters
    assert "minco_obstacle_lbfgs_delta" in _GOAL_EXECUTE_PARAMS
    default = GUIDANCE_PARAM_DEFAULTS["guidance.minco_obstacle_lbfgs_delta"]
    assert accepted["minco_obstacle_lbfgs_delta"].default == default
    _profile, _mode, kwargs = goal_motion_profile(_node("avoidance"))
    assert kwargs["minco_obstacle_lbfgs_delta"] == default
    _profile, _mode, kwargs = goal_motion_profile(
        _node("avoidance", minco_obstacle_lbfgs_delta=1e-4),
        overrides=("minco_obstacle_lbfgs_delta",))
    assert kwargs["minco_obstacle_lbfgs_delta"] == 1e-4


def test_avoidance_profile_brings_the_envelope_back_on_unless_overridden():
    _p, _m, kwargs = goal_motion_profile(_node("avoidance", minco_envelope=False))
    assert kwargs["minco_envelope"] is True
    _p, _m, kwargs = goal_motion_profile(_node("avoidance", minco_envelope=False), overrides=("minco_envelope",))
    assert kwargs["minco_envelope"] is False


def test_min_snap_profile_selects_the_paper_defaults_and_a_fixed_attitude():
    profile, attitude_mode, kwargs = goal_motion_profile(_node(
        "min_snap", trajectory_tracking_mode="replan_minco", pre_align=True,
        align_at_arrival=False, minco_obstacle_avoidance=True, global_planner="astar",
        min_snap_order=2, min_snap_optimize_segment_times=False,
    ))
    assert profile == "min_snap"
    assert attitude_mode == "fixed"
    assert kwargs["trajectory_tracking_mode"] == "static_min_snap"
    assert kwargs["pre_align"] is False
    assert kwargs["align_at_arrival"] is True
    assert kwargs["minco_obstacle_avoidance"] is False
    assert kwargs["global_planner"] == "straight"
    assert kwargs["min_snap_order"] == 4
    assert kwargs["min_snap_optimize_segment_times"] is True


def test_min_snap_options_set_after_the_profile_override_it():
    _profile, _mode, kwargs = goal_motion_profile(
        _node("min_snap", min_snap_order=3, min_snap_optimize_segment_times=False),
        overrides=("min_snap_order", "min_snap_optimize_segment_times"))
    assert kwargs["min_snap_order"] == 3
    assert kwargs["min_snap_optimize_segment_times"] is False


def test_min_snap_parameters_reach_execute_with_matching_defaults():
    import inspect
    from sobits_intball2_gnc.guidance.executor.guidance_executor import GuidanceExecutor
    from sobits_intball2_gnc.guidance.executor.tracker_builder import TRAJECTORY_TRACKING_MODES
    from sobits_intball2_gnc.guidance.guidance_params import MOTION_PROFILES, _GOAL_EXECUTE_PARAMS
    accepted = inspect.signature(GuidanceExecutor.execute).parameters
    for name in ("min_snap_order", "min_snap_optimize_segment_times"):
        assert name in _GOAL_EXECUTE_PARAMS
        assert accepted[name].default == GUIDANCE_PARAM_DEFAULTS["guidance." + name]
        assert MOTION_PROFILES["min_snap"][name] == GUIDANCE_PARAM_DEFAULTS["guidance." + name]
    assert MOTION_PROFILES["min_snap"]["trajectory_tracking_mode"] in TRAJECTORY_TRACKING_MODES


def test_deprecated_face_travel_params_are_removed():
    import inspect
    from sobits_intball2_gnc.guidance.executor.guidance_executor import GuidanceExecutor
    from sobits_intball2_gnc.guidance.guidance_params import MOTION_PROFILES, _GOAL_EXECUTE_PARAMS

    accepted = inspect.signature(GuidanceExecutor.execute).parameters
    for removed in ("minco_replan_face_travel", "face_travel_camera"):
        assert "guidance." + removed not in GUIDANCE_PARAM_DEFAULTS
        assert removed not in _GOAL_EXECUTE_PARAMS
        assert removed not in accepted
        for profile in MOTION_PROFILES.values():
            assert removed not in profile


def test_look_at_parameters_reach_execute_and_default_align_at_arrival_off():
    import inspect
    from sobits_intball2_gnc.guidance.executor.guidance_executor import GuidanceExecutor
    from sobits_intball2_gnc.guidance.guidance_params import _GOAL_EXECUTE_PARAMS

    accepted = inspect.signature(GuidanceExecutor.execute).parameters
    for name in ("look_at_target_frame", "look_at_target_position", "look_at_camera"):
        assert name in _GOAL_EXECUTE_PARAMS
        assert "guidance." + name in GUIDANCE_PARAM_DEFAULTS
        assert name in accepted

    # Selecting look_at turns align_at_arrival off by default (even under avoidance).
    _profile, mode, kwargs = goal_motion_profile(
        _node("avoidance", attitude_reference_mode="look_at", look_at_target_position=[1.0, 2.0, 3.0]),
        overrides=("attitude_reference_mode",),
    )
    assert mode == "look_at"
    assert kwargs["align_at_arrival"] is False
    assert kwargs["look_at_target_position"] == [1.0, 2.0, 3.0]

    # Explicit align_at_arrival override is still respected in look_at mode.
    _profile, mode, kwargs = goal_motion_profile(
        _node("avoidance", attitude_reference_mode="look_at", align_at_arrival=True),
        overrides=("attitude_reference_mode", "align_at_arrival"),
    )
    assert mode == "look_at"
    assert kwargs["align_at_arrival"] is True


def test_build_look_at_target_fn_priority_latch_and_validation():
    from types import SimpleNamespace
    import numpy as np
    from sobits_intball2_gnc.guidance.guidance_params import (
        build_look_at_target_fn,
        validate_look_at_target_position,
    )

    assert validate_look_at_target_position([]) is None
    assert np.allclose(validate_look_at_target_position([1, 2.5, -3]), [1.0, 2.5, -3.0])
    with pytest.raises(ValueError):
        validate_look_at_target_position([1.0, 2.0])
    with pytest.raises(ValueError):
        validate_look_at_target_position([1.0, float("nan"), 0.0])

    # Fixed position is latched (mutating caller list does not affect callback).
    pos = [1.0, 2.0, 3.0]
    fn_pos = build_look_at_target_fn(None, target_frame="", target_position=pos)
    pos[0] = 99.0
    assert np.allclose(fn_pos(), [1.0, 2.0, 3.0])

    # TF frame takes priority over fixed position and tracks live updates / returns None on dropout.
    tf_state = {"val": (4.0, 5.0, 6.0)}

    class _FakeTf:
        reference_frame = "iss_body"

        def get_transform(self, target_frame, source_frame):
            assert target_frame == "iss_body"
            assert source_frame == "target_frame"
            if tf_state["val"] is None:
                return None
            x, y, z = tf_state["val"]
            return SimpleNamespace(transform=SimpleNamespace(translation=SimpleNamespace(x=x, y=y, z=z)))

    fn_tf = build_look_at_target_fn(_FakeTf(), target_frame="target_frame", target_position=[1.0, 2.0, 3.0])
    assert np.allclose(fn_tf(), [4.0, 5.0, 6.0])
    tf_state["val"] = (7.0, 8.0, 9.0)
    assert np.allclose(fn_tf(), [7.0, 8.0, 9.0])
    tf_state["val"] = None
    assert fn_tf() is None

    # Both unset -> ValueError
    with pytest.raises(ValueError, match="look_at_target_frame"):
        build_look_at_target_fn(_FakeTf(), target_frame="", target_position=[])

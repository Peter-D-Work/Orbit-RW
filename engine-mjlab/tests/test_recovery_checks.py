"""CPU tests for the recovery component checks (ORW-59); no torch / mjlab / warp needed.

``backend/tests/fixtures/recovery_component_cases.json`` is the shared boundary table; the
control plane asserts the same expectations in ``backend/tests/test_recovery_components.py``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from orbit_engine_mjlab.recovery_checks import (
    CurriculumStage,
    RECOVERY_COMPONENT_TYPES,
    check_event_param_curriculum,
    check_recovery_task_graph,
    evaluate_event_curriculum,
    parse_event_param_curriculum,
    parse_height_progress,
    parse_orientation_progress,
    parse_push_root_velocity,
    parse_recovery_success_bonus,
    parse_reset_pose_mixture,
    parse_state_condition_penalty,
    parse_upward_velocity,
    rpy_to_quat_wxyz,
)
from orbit_engine_mjlab.smoke_spec import SpecRejected, extract_mjcf_names

CASES: list[dict[str, Any]] = json.loads(
    (
        Path(__file__).resolve().parents[2] / "backend" / "tests" / "fixtures" / "recovery_component_cases.json"
    ).read_text(encoding="utf-8")
)


def _parse(case: dict[str, Any]) -> Any:
    ctype, params = case["component_type"], case["params"]
    field = f"test.{case['id']}"
    if ctype == "reset_pose_mixture":
        return parse_reset_pose_mixture(params, field_name=field)
    if ctype == "push_root_velocity":
        return parse_push_root_velocity(params, field_name=field)
    if ctype == "event_param_curriculum":
        return parse_event_param_curriculum(
            params,
            events=case.get("events", []) + case.get("randomization", []),
            steps_per_iteration=24,
            field_name=field,
        )
    parsers = {
        "orientation_progress": parse_orientation_progress,
        "height_progress": parse_height_progress,
        "upward_velocity": parse_upward_velocity,
        "state_condition_penalty": parse_state_condition_penalty,
        "recovery_success_bonus": parse_recovery_success_bonus,
    }
    return parsers[ctype](params, field_name=field)


def test_engine_cases_cover_every_component() -> None:
    assert {c["component_type"] for c in CASES} == set(RECOVERY_COMPONENT_TYPES)


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_translator_parsers_match_shared_expectation(case: dict[str, Any]) -> None:
    if case["valid"]:
        _parse(case)
    else:
        with pytest.raises(SpecRejected) as excinfo:
            _parse(case)
        assert excinfo.value.target and excinfo.value.code in {
            "UNSUPPORTED_BY_ENGINE",
            "NAME_MISSING",
            "BINDING_INCOMPLETE",
        }


def test_unknown_curriculum_target_is_name_missing() -> None:
    case = next(c for c in CASES if c["id"] == "cur_unknown_target")
    with pytest.raises(SpecRejected) as excinfo:
        _parse(case)
    assert excinfo.value.code == "NAME_MISSING"


def test_rpy_matches_known_quaternions() -> None:
    assert rpy_to_quat_wxyz(0, 0, 0) == (1.0, 0.0, 0.0, 0.0)
    s = math.sqrt(0.5)
    w, x, y, z = rpy_to_quat_wxyz(math.pi / 2, 0, 0)
    assert (w, x, y, z) == pytest.approx((s, s, 0.0, 0.0))
    w, x, y, z = rpy_to_quat_wxyz(0, math.pi / 2, 0)
    assert (w, x, y, z) == pytest.approx((s, 0.0, s, 0.0))
    w, x, y, z = rpy_to_quat_wxyz(0, 0, math.pi / 2)
    assert (w, x, y, z) == pytest.approx((s, 0.0, 0.0, s))


def test_quaternion_mode_is_normalized_across_accepted_scales() -> None:
    for scale in (1e-5, 1.0, 1e150 ** 0.5):
        params = {"modes": [{"name": "m", "weight": 1.0, "root_orientation_quat": {"w": scale, "x": scale}}]}
        quat = parse_reset_pose_mixture(params, field_name="t").modes[0].quat
        assert quat is not None and sum(c * c for c in quat) == pytest.approx(1.0)


@pytest.mark.parametrize("scale", [1e-100, 1e160])
def test_quaternion_scales_whose_norm_underflows_or_overflows_are_rejected(scale: float) -> None:
    params = {"modes": [{"name": "m", "weight": 1.0, "root_orientation_quat": {"w": scale, "x": scale}}]}
    with pytest.raises(SpecRejected):
        parse_reset_pose_mixture(params, field_name="t")


def test_curriculum_stages_convert_iterations_to_steps_and_order_mode_weights() -> None:
    events = [
        {
            "name": "poses",
            "component_type": "reset_pose_mixture",
            "params": {"modes": [{"name": "a", "weight": 1.0}, {"name": "b", "weight": 0.0}]},
        }
    ]
    spec = parse_event_param_curriculum(
        {
            "target_event": "poses",
            "parameter": "mode_weights",
            "stages": [
                {"iteration": 0, "value": {"b": 0.0, "a": 1.0}},
                {"iteration": 10, "value": {"a": 0.25, "b": 0.75}},
            ],
        },
        events=events,
        steps_per_iteration=24,
        field_name="t",
    )
    assert spec.mode_names == ("a", "b")
    assert [s.step for s in spec.stages] == [0, 240]
    assert spec.stages[1].value == (0.25, 0.75)
    assert evaluate_event_curriculum(spec.stages, "linear", 120) == pytest.approx((0.625, 0.375))
    assert evaluate_event_curriculum(spec.stages, "step", 239) == (1.0, 0.0)
    assert evaluate_event_curriculum(spec.stages, "step", 240) == (0.25, 0.75)
    assert evaluate_event_curriculum(spec.stages, "linear", 10_000) == (0.25, 0.75)


def test_curriculum_schedule_clamps_and_interpolates_scalars() -> None:
    stages = (
        CurriculumStage(iteration=1, step=10, value=0.0),
        CurriculumStage(iteration=3, step=30, value=2.0),
        CurriculumStage(iteration=5, step=50, value=1.0),
    )
    assert evaluate_event_curriculum(stages, "linear", 0) == 0.0
    assert evaluate_event_curriculum(stages, "linear", 20) == pytest.approx(1.0)
    assert evaluate_event_curriculum(stages, "linear", 40) == pytest.approx(1.5)
    assert evaluate_event_curriculum(stages, "step", 40) == 2.0
    assert evaluate_event_curriculum(stages, "linear", 99) == 1.0


def test_task_graph_conflicts_are_rejected() -> None:
    mix = {"name": "poses", "component_type": "reset_pose_mixture", "params": {}}
    for other in ("reset_root_state", "reset_joints"):
        with pytest.raises(SpecRejected, match="cannot be combined"):
            check_recovery_task_graph(
                [mix, {"name": "x", "component_type": other, "params": {}}], robot_xy_range_set=False
            )
    with pytest.raises(SpecRejected, match="robot_xy_range"):
        check_recovery_task_graph([mix], robot_xy_range_set=True)
    with pytest.raises(SpecRejected, match="at most one"):
        check_recovery_task_graph([mix, {**mix, "name": "other"}], robot_xy_range_set=False)
    check_recovery_task_graph(
        [{"name": "x", "component_type": "reset_root_state", "params": {}}], robot_xy_range_set=True
    )


def test_event_param_curriculum_without_events_skips_target_resolution() -> None:
    issues = check_event_param_curriculum(
        {"target_event": "x", "parameter": "velocity_scale", "stages": [{"iteration": 0, "value": 1.0}]}
    )
    assert issues == []


def test_catalog_reports_free_joint_and_non_scalar_joints(tmp_path: Path) -> None:
    xml = tmp_path / "m.xml"
    xml.write_text(
        '<mujoco><worldbody><body name="base"><freejoint name="root"/>'
        '<body name="a"><joint name="hip" type="hinge"/></body>'
        '<body name="b"><joint name="ball" type="ball"/></body></body></worldbody></mujoco>',
        encoding="utf-8",
    )
    catalog = extract_mjcf_names(xml)
    assert catalog.free_joint_count == 1 and catalog.free_joint_bodies == ("base",)
    assert catalog.non_scalar_joints == {"root", "ball"}
    fixed = tmp_path / "f.xml"
    fixed.write_text('<mujoco><worldbody><body name="base"><joint name="hip"/></body></worldbody></mujoco>')
    assert extract_mjcf_names(fixed).free_joint_count == 0


@pytest.mark.parametrize(
    "parser",
    [
        parse_reset_pose_mixture,
        parse_push_root_velocity,
        parse_orientation_progress,
        parse_height_progress,
        parse_upward_velocity,
        parse_state_condition_penalty,
        parse_recovery_success_bonus,
    ],
)
@pytest.mark.parametrize("bad", [["bad"], 5, "x", None, 1.5])
def test_parsers_reject_non_object_params_cleanly(parser: Any, bad: Any) -> None:
    with pytest.raises(SpecRejected) as excinfo:
        parser(bad, field_name="t")
    assert excinfo.value.code == "UNSUPPORTED_BY_ENGINE" and "must be an object" in excinfo.value.message


def test_curriculum_parser_rejects_non_object_params_cleanly() -> None:
    with pytest.raises(SpecRejected, match="must be an object"):
        parse_event_param_curriculum(["x"], events=[], steps_per_iteration=24, field_name="t")


def test_curriculum_iteration_cap_and_step_overflow() -> None:
    events = [
        {
            "name": "shove",
            "component_type": "push_root_velocity",
            "params": {"interval_range_s": [1, 2], "velocity_range": {"x": [0, 1]}},
        }
    ]

    def parse(iteration: int, spi: int = 24) -> Any:
        return parse_event_param_curriculum(
            {
                "target_event": "shove",
                "parameter": "velocity_scale",
                "stages": [{"iteration": iteration, "value": 1.0}],
            },
            events=events,
            steps_per_iteration=spi,
            field_name="t",
        )

    assert parse(10**9).stages[0].step == 24 * 10**9
    for bad in (10**9 + 1, 10**400):
        with pytest.raises(SpecRejected):
            parse(bad)
    with pytest.raises(SpecRejected, match="exceeds"):
        parse(10**9, spi=10**10)


def test_evaluate_curriculum_with_huge_step_deltas_does_not_overflow() -> None:
    stages = (
        CurriculumStage(iteration=0, step=0, value=0.0),
        CurriculumStage(iteration=10**9, step=10**9 * 10**10, value=1.0),
    )
    assert evaluate_event_curriculum(stages, "linear", 10**9 * 5 * 10**9) == pytest.approx(0.5)


# ---------------------------------------------- free joint rule and huge ints (engine parity)


def test_free_joint_rule_matches_the_backend_codes() -> None:
    from orbit_engine_mjlab.recovery_checks import check_free_joint_count

    assert check_free_joint_count("reset_pose_mixture", 1) is None
    assert check_free_joint_count("push_root_velocity", 0).code == "fixed_base_unsupported"  # type: ignore[union-attr]
    assert check_free_joint_count("push_root_velocity", 2).code == "multi_free_joint_unsupported"  # type: ignore[union-attr]
    assert check_free_joint_count("orientation_progress", 0) is None


def test_catalog_free_joint_bodies_for_prop_and_multi_free_models(tmp_path: Path) -> None:
    prop = tmp_path / "prop.xml"
    prop.write_text(
        '<mujoco><worldbody><body name="robot"><geom size=".1"/><body name="leg"><joint name="hip"/>'
        '<geom size=".1"/></body></body><body name="prop"><freejoint name="pj"/><geom size=".1"/></body>'
        "</worldbody></mujoco>",
        encoding="utf-8",
    )
    catalog = extract_mjcf_names(prop)
    assert catalog.root_body == "robot"
    assert catalog.free_joint_count == 1 and catalog.free_joint_bodies == ("prop",)
    two = tmp_path / "two.xml"
    two.write_text(
        '<mujoco><worldbody><body name="a"><freejoint/><geom size=".1"/></body>'
        '<body name="b"><joint type="free"/><geom size=".1"/></body></worldbody></mujoco>',
        encoding="utf-8",
    )
    catalog = extract_mjcf_names(two)
    assert catalog.free_joint_count == 2 and catalog.free_joint_bodies == ("a", "b")


_HUGE = 10**400


def test_huge_ints_are_rejected_cleanly_everywhere_the_engine_parses_numbers() -> None:
    from orbit_engine_mjlab.ppo_config import validate_algorithm_profile
    from orbit_engine_mjlab.translate_checks import parse_finite_float, resolve_action_clip

    for bad in (_HUGE, [_HUGE, _HUGE], {"hip": [0, _HUGE]}):
        with pytest.raises(SpecRejected):
            resolve_action_clip(bad, joint_names=["hip"], field_name="c")
    with pytest.raises(SpecRejected):
        parse_finite_float(_HUGE, default=0.0, field_name="x")
    for algorithm in ("rsl_rl_ppo", "distillation"):
        for key in ("clip_param", "learning_rate", "gamma", "entropy_coef", "distill_coef", "bc_coef"):
            if key in ("distill_coef", "bc_coef") and algorithm == "rsl_rl_ppo":
                continue
            with pytest.raises(SpecRejected):
                validate_algorithm_profile({"id": "x", "algorithm": algorithm, "hyperparameters": {key: _HUGE}})
    huge_cases = [
        ("height_progress", {"target_height": _HUGE}),
        ("orientation_progress", {"max_delta": _HUGE}),
        ("upward_velocity", {"max_velocity": _HUGE}),
        ("push_root_velocity", {"interval_range_s": [1, 2], "velocity_range": {"x": [0, _HUGE]}}),
    ]
    from orbit_engine_mjlab.recovery_checks import check_recovery_component

    for ctype, params in huge_cases:
        assert check_recovery_component(ctype, params), ctype

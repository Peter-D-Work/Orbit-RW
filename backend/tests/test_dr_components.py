"""ORW-83 domain randomization: registry defaults, scene fields and capability gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from orbit_backend.tasks import dr_params
from orbit_backend.tasks.registry import BUILTIN_COMPONENTS
from orbit_backend.tasks.scene import SceneActuatorModel, TaskScene

_CASES = json.loads((Path(__file__).parent / "fixtures" / "dr_component_cases.json").read_text())


def _servo(**fields):
    return {
        "name": "servo",
        "target_names_expr": [".*"],
        "kind": "parametric_servo",
        "stiffness": 1.0,
        "damping": 0.1,
        "effort_limit": 1.0,
        **fields,
    }


@pytest.mark.parametrize("case", _CASES["events"], ids=lambda c: c["id"])
def test_event_cases(case) -> None:
    assert (dr_params.check_dr_component(case["type"], case["params"]) is None) == case["ok"]


@pytest.mark.parametrize("case", _CASES["pose_range"], ids=lambda c: c["id"])
def test_pose_range_cases(case) -> None:
    assert (dr_params.check_pose_range(case["value"]) is None) == case["ok"]


@pytest.mark.parametrize("case", _CASES["friction_flags"], ids=lambda c: c["id"])
def test_friction_flag_cases(case) -> None:
    assert (dr_params.check_friction_flags(case["params"]) is None) == case["ok"]


@pytest.mark.parametrize("case", _CASES["supply"], ids=lambda c: c["id"])
def test_supply_cases(case) -> None:
    # "kind" comes from the case when it overrides the servo default.
    entry = {"kind": "parametric_servo", **case["fields"]}
    assert (dr_params.check_supply_fields(entry, model_count=case["count"]) is None) == case["ok"]


def test_registry_defaults_match_the_shared_defaults() -> None:
    for ctype, defaults in dr_params.DR_DEFAULTS.items():
        component = BUILTIN_COMPONENTS[ctype]
        assert component.section == "events"
        assert set(component.params_schema) == set(dr_params.DR_EVENT_PARAMS[ctype])
        for key, value in defaults.items():
            assert component.params_schema[key].default == value, (ctype, key)


def test_unset_supply_fields_are_not_serialized() -> None:
    dumped = SceneActuatorModel.model_validate(_servo()).model_dump()
    assert not set(dr_params.SUPPLY_FIELDS) & set(dumped)
    set_ = SceneActuatorModel.model_validate(_servo(voltage_sag_gain_range=[0.0, 0.2])).model_dump()
    assert set_["voltage_sag_gain_range"] == [0.0, 0.2]


def test_scene_rejects_bus_sum_over_several_models() -> None:
    models = [
        _servo(voltage_sag_gain_range=[0.0, 0.2], target_names_expr=["a"]),
        _servo(name="other", target_names_expr=["b"]),
    ]
    with pytest.raises(ValidationError, match="only actuator model"):
        TaskScene.model_validate({"actuator_models": models})


def test_scene_flag_is_omitted_when_unset() -> None:
    assert "domain_randomization" not in TaskScene().model_dump(mode="json")["randomization"]
    scene = TaskScene.model_validate({"randomization": {"domain_randomization": True}})
    assert scene.model_dump(mode="json")["randomization"]["domain_randomization"] is True


def test_nominal_evaluation_drops_dr_conflicts() -> None:
    task = {
        "events": [{"name": "f", "component_type": "geom_friction_randomize", "params": {}}],
        "scene": {"randomization": {"friction_range": [0.5, 0.5]}},
    }
    nominal = dr_params.nominal_evaluation_task(task)
    assert dr_params.check_dr_conflicts(nominal["events"], [], nominal["scene"]) is None


def test_conflicting_settings() -> None:
    check = dr_params.check_dr_conflicts
    friction = [{"component_type": "geom_friction_randomize", "params": {}}]
    assert check(friction, [], {"randomization": {"friction_range": [0.5, 1.0]}}) is not None
    assert check(friction, [], {}) is None
    reset = [{"component_type": "reset_root_state", "params": {"pose_range": {"x": [0, 1]}}}]
    assert check(reset, [], {"randomization": {"robot_xy_range": [0, 1]}}) is not None
    dr = [{"component_type": "actuator_dynamics_randomize", "params": {"voltage_range": [7.0, 8.0]}}]
    scene = {"actuator_models": [_servo(supply_voltage_range=[7.4, 8.0])]}
    assert check([], dr, scene) is not None
    assert check([], dr, {"actuator_models": [_servo()]}) is None

"""ORW-84 command mix and stepwise curricula: registry, validators and the shared rules."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from orbit_backend.domain import TaskComponentRef, TaskRevision, new_id
from orbit_backend.tasks.curriculum_params import (
    CURRICULUM_TYPES,
    VELOCITY_MIX_PARAMS,
    check_curriculum_set,
    nominal_commands_and_curricula,
)
from orbit_backend.tasks.recovery_params import check_recovery_component
from orbit_backend.tasks.registry import BUILTIN_COMPONENTS
from orbit_backend.tasks.validate import _validate_curriculum_component, validate_task_against_model
from orbit_backend.training.capabilities import _check_curriculum_item, check_task_capabilities

ROOT = Path(__file__).resolve().parents[2]
# engine-mjlab/tests/test_curriculum_params.py asserts the same cases.
TABLE = json.loads(
    (Path(__file__).resolve().parent / "fixtures" / "curriculum_component_cases.json").read_text(encoding="utf-8")
)


def test_engine_rules_are_an_identical_copy() -> None:
    backend = ROOT / "backend" / "src" / "orbit_backend" / "tasks" / "curriculum_params.py"
    engine = ROOT / "engine-mjlab" / "src" / "orbit_engine_mjlab" / "curriculum_params.py"
    assert backend.read_bytes().replace(b"\r\n", b"\n") == engine.read_bytes().replace(b"\r\n", b"\n")


def test_registry_and_engine_capabilities_list_every_component() -> None:
    caps = json.loads((ROOT / "engine-mjlab" / "capabilities.json").read_text(encoding="utf-8"))
    for component_type in CURRICULUM_TYPES:
        assert BUILTIN_COMPONENTS[component_type].section == "curriculum"
        assert component_type in caps["components"]
    assert set(VELOCITY_MIX_PARAMS) <= set(BUILTIN_COMPONENTS["uniform_velocity"].params_schema)
    assert "zero_command_prob" in BUILTIN_COMPONENTS["uniform_vector"].params_schema


@pytest.mark.parametrize("case", TABLE["cases"], ids=[c["id"] for c in TABLE["cases"]])
def test_shared_cases(case) -> None:
    ctype, params = case["component_type"], case["params"]
    rewards = [{"name": name, "component_type": "constant_reward"} for name in TABLE["reward_names"]]

    snapshot = {"commands": TABLE["commands"], "rewards": rewards}
    assert (_check_curriculum_item(ctype, params, task_snapshot=snapshot) is None) == case["valid"]

    class _Task:
        commands = [TaskComponentRef(**item) for item in TABLE["commands"]]

    _Task.rewards = [TaskComponentRef(**item) for item in rewards]
    diagnostics: list = []
    _validate_curriculum_component(_Task(), ctype, params, target="curriculum[0].x", diagnostics=diagnostics)
    assert (not diagnostics) == case["valid"]


def test_event_range_parameter_and_boundary() -> None:
    events = [{"name": "com", "component_type": "body_com_randomize", "params": {}}]

    def issues(**extra) -> list:
        params = {
            "target_event": "com",
            "parameter": "range",
            "interpolation": "step",
            "boundary": "after",
            "stages": [{"iteration": 0, "value": 0.001}, {"iteration": 5, "value": 0.002}],
            **extra,
        }
        return check_recovery_component("event_param_curriculum", params, events=events)

    assert not issues()
    assert issues(interpolation="linear")  # boundary only means something for steps
    assert issues(boundary="later")
    assert issues(stages=[{"iteration": 0, "value": -0.001}])
    assert issues(parameter="velocity_scale")  # wrong event type


def test_evaluation_drops_command_mix_and_stage_curricula_only() -> None:
    task = {
        "commands": [
            {"name": "twist", "component_type": "uniform_velocity", "params": {"lin_vel_x": [-1, 1], "rel_forward_envs": 0.2}},
            {"name": "head", "component_type": "uniform_vector", "params": {"dimension": 1, "zero_command_prob": 0.3}},
        ],
        "curriculum": [
            {"component_type": "reward_weight_stage_curriculum", "params": {}},
            {"component_type": "command_param_curriculum", "params": {}},
            {"component_type": "event_param_curriculum", "params": {"parameter": "range"}},
            {"component_type": "event_param_curriculum", "params": {"parameter": "mode_weights"}},
            {"component_type": "reward_weight_curriculum", "params": {}},
        ],
    }
    nominal = nominal_commands_and_curricula(task)
    assert [c["params"] for c in nominal["commands"]] == [{"lin_vel_x": [-1, 1]}, {"dimension": 1}]
    assert [c["component_type"] for c in nominal["curriculum"]] == ["event_param_curriculum", "reward_weight_curriculum"]
    assert len(task["curriculum"]) == 5  # the input is not mutated


@pytest.mark.parametrize("case", TABLE["sets"], ids=[c["id"] for c in TABLE["sets"]])
def test_curriculum_set(case) -> None:
    assert (check_curriculum_set(case["items"]) is None) == case["valid"]


def test_range_curriculum_on_a_startup_event_is_rejected() -> None:
    events = [{"name": "com", "component_type": "body_com_randomize", "params": {"mode": "startup"}}]
    params = {"target_event": "com", "parameter": "range", "stages": [{"iteration": 0, "value": 0.001}]}
    assert check_recovery_component("event_param_curriculum", params, events=events)


def test_both_backend_validators_reject_a_duplicate_curriculum() -> None:
    params = {"target_name": "alive", "stages": [{"iteration": 0, "value": 1.0}]}
    items = [{"name": n, "component_type": "reward_weight_stage_curriculum", "params": params} for n in "ab"]

    rejection = check_task_capabilities({"curriculum": items})
    assert rejection is not None and rejection.target == "curriculum[1]"

    task = TaskRevision(
        task_id=new_id("tsk"),
        revision_number=1,
        control_dt=0.02,
        decimation=4,
        rewards=[TaskComponentRef(name="alive", component_type="constant_reward")],
        curriculum=[TaskComponentRef(**item) for item in items],
        content_sha256="0" * 64,
    )
    result = validate_task_against_model(task, {})
    assert "duplicate_curriculum" in {d.code for d in result.diagnostics}

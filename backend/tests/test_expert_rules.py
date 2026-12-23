"""CPU tests for expert rule validation against observation contract field names."""

from __future__ import annotations

from pathlib import Path

import mujoco
import pytest

from orbit_backend.domain import (
    ObservationContract,
    ObservationNormalization,
    TaskComponentRef,
    TaskRevision,
)
from orbit_backend.ids import new_id
from orbit_backend.mjcf.structure import extract_structure
from orbit_backend.tasks.expert_rules import FORBIDDEN_INDEX_KEYS, VECTOR_REDUCTIONS
from orbit_backend.tasks.observations import contract_field_names, observation_contract_field_index
from orbit_backend.tasks.validate import (
    bind_walking_template,
    validate_expert_rule_config,
    validate_task_against_model,
    walking_task_template,
)

FIXTURES = Path(__file__).parent / "fixtures" / "mjcf"
PLACEHOLDER_SHA = "0" * 64


def _structure() -> dict:
    path = FIXTURES / "quadruped" / "robot.xml"
    spec = mujoco.MjSpec.from_file(str(path))
    return extract_structure(spec, model=spec.compile())


def _units_frames(fields: list[TaskComponentRef]) -> tuple[dict[str, str], dict[str, str]]:
    units = {
        "joint_pos": "rad",
        "joint_vel": "rad/s",
        "base_lin_vel": "m/s",
        "base_ang_vel": "rad/s",
        "projected_gravity": "1",
        "last_action": "1",
        "contact": "1",
    }
    frames = {
        "joint_pos": "joint",
        "joint_vel": "joint",
        "base_lin_vel": "body",
        "base_ang_vel": "body",
        "projected_gravity": "body",
        "last_action": "action",
        "contact": "body",
    }
    return (
        {item.name: units.get(item.component_type, "1") for item in fields},
        {item.name: frames.get(item.component_type, "body") for item in fields},
    )


def _contract(
    *,
    contract_id: str,
    role: str,
    policy_id: str,
    fields: list[TaskComponentRef],
) -> ObservationContract:
    units, frames = _units_frames(fields)
    return ObservationContract(
        contract_id=contract_id,
        role=role,  # type: ignore[arg-type]
        policy_id=policy_id,
        fields=fields,
        source="robot_state",
        timestep="control_step",
        units=units,
        frames=frames,
        normalization=ObservationNormalization(),
    )


def _legacy_task() -> TaskRevision:
    template = walking_task_template(task_id=new_id("tsk"), content_sha256=PLACEHOLDER_SHA)
    return bind_walking_template(template, base_body="trunk")


def _metric_task() -> TaskRevision:
    base = _legacy_task()
    student_fields = list(base.observations)
    walk_fields = [
        TaskComponentRef(
            name="metric_alpha",
            component_type="base_ang_vel",
            params={"body_name": "trunk"},
        ),
        TaskComponentRef(
            name="flag_ready",
            component_type="contact",
            params={"body_names": ["trunk"]},
        ),
    ]
    recovery_fields = [
        TaskComponentRef(
            name="metric_alpha",
            component_type="base_ang_vel",
            params={"body_name": "trunk"},
        ),
        TaskComponentRef(
            name="metric_beta",
            component_type="base_lin_vel",
            params={"body_name": "trunk"},
        ),
        TaskComponentRef(
            name="flag_ready",
            component_type="contact",
            params={"body_names": ["trunk"]},
        ),
    ]
    contracts = [
        _contract(contract_id="student", role="student", policy_id="student", fields=student_fields),
        _contract(contract_id="critic", role="critic", policy_id="critic", fields=student_fields),
        _contract(
            contract_id="walk_teacher",
            role="teacher",
            policy_id="walk_teacher",
            fields=walk_fields,
        ),
        _contract(
            contract_id="recovery_teacher",
            role="teacher",
            policy_id="recovery_teacher",
            fields=recovery_fields,
        ),
        _contract(
            contract_id="evaluation",
            role="evaluation",
            policy_id="student",
            fields=student_fields,
        ),
    ]
    return TaskRevision(
        task_id=base.task_id,
        revision_number=1,
        control_dt=base.control_dt,
        decimation=base.decimation,
        commands=list(base.commands),
        observations=student_fields,
        observation_contracts=contracts,
        actions=list(base.actions),
        rewards=list(base.rewards),
        terminations=list(base.terminations),
        events=list(base.events),
        content_sha256=PLACEHOLDER_SHA,
    )


def _rule_config() -> dict:
    return {
        "experts": [
            {
                "expert_id": "expert_a",
                "priority": 20,
                "observation_contract_id": "walk_teacher",
                "selection": {
                    "type": "and",
                    "conditions": [
                        {"type": "threshold", "field": "metric_alpha", "op": "lt", "value": 0.4},
                        {"type": "boolean", "field": "flag_ready", "equals": True},
                    ],
                },
                "mask": {"type": "range", "field": "metric_alpha", "min": 0.0, "max": 0.5},
            },
            {
                "expert_id": "expert_b",
                "priority": 10,
                "observation_contract_id": "recovery_teacher",
                "selection": {
                    "type": "or",
                    "conditions": [
                        {"type": "threshold", "field": "metric_alpha", "op": "gte", "value": 0.4},
                        {"type": "boolean", "field": "flag_ready", "equals": False},
                    ],
                },
                "mask": {"type": "threshold", "field": "metric_beta", "op": "gt", "value": 0.2},
            },
        ],
        "no_match_policy": {"strategy": "none"},
    }


def test_rules_read_contract_field_names_not_vector_indices() -> None:
    task = _metric_task()
    index = observation_contract_field_index(task)
    walk = next(item for item in task.observation_contracts if item.contract_id == "walk_teacher")
    assert contract_field_names(walk) == frozenset({"metric_alpha", "flag_ready"})
    assert index["walk_teacher"] == frozenset({"metric_alpha", "flag_ready"})
    diagnostics = validate_expert_rule_config(task, _rule_config())
    assert diagnostics == []


def test_unknown_field_names_the_missing_field_and_contract() -> None:
    task = _metric_task()
    config = _rule_config()
    config["experts"][0]["selection"]["conditions"][0]["field"] = "missing_metric"
    diagnostics = validate_expert_rule_config(task, config)
    unknown = [item for item in diagnostics if item.code == "EXPERT_RULE_UNKNOWN_FIELD"]
    assert unknown
    assert "missing_metric" in unknown[0].message
    assert "walk_teacher" in unknown[0].message
    assert unknown[0].target.endswith(".field")


def test_same_field_name_is_checked_on_the_named_contract() -> None:
    task = _metric_task()
    config = _rule_config()
    config["experts"][0]["mask"] = {
        "type": "threshold",
        "field": "metric_beta",
        "op": "gt",
        "value": 0.1,
        "observation_contract_id": "walk_teacher",
    }
    diagnostics = validate_expert_rule_config(task, config)
    unknown = [item for item in diagnostics if item.code == "EXPERT_RULE_UNKNOWN_FIELD"]
    assert unknown
    assert "metric_beta" in unknown[0].message
    assert "walk_teacher" in unknown[0].message


def test_vector_index_keys_are_rejected() -> None:
    task = _metric_task()
    config = _rule_config()
    config["experts"][0]["selection"] = {
        "type": "threshold",
        "field": "metric_alpha",
        "op": "gt",
        "value": 0.3,
        "index": 2,
    }
    diagnostics = validate_expert_rule_config(task, config)
    assert any(item.code == "EXPERT_RULE_VECTOR_INDEX" for item in diagnostics)


def test_missing_no_match_policy_is_rejected() -> None:
    task = _metric_task()
    config = _rule_config()
    del config["no_match_policy"]
    diagnostics = validate_expert_rule_config(task, config)
    assert any(item.code == "EXPERT_RULE_MISSING_NO_MATCH_POLICY" for item in diagnostics)


def test_legacy_task_without_teacher_contracts_rejects_teacher_rule_fields() -> None:
    diagnostics = validate_expert_rule_config(_legacy_task(), _rule_config())
    assert any(item.code == "EXPERT_RULE_UNKNOWN_CONTRACT" for item in diagnostics)


def test_task_validation_without_rule_config_keeps_observation_contract_behavior() -> None:
    legacy = validate_task_against_model(_legacy_task(), _structure())
    assert legacy.status == "valid", legacy.diagnostics
    with_rules = validate_task_against_model(
        _metric_task(),
        _structure(),
        expert_rule_config=_rule_config(),
    )
    assert with_rules.status == "valid", with_rules.diagnostics


def test_changing_threshold_is_config_only() -> None:
    task = _metric_task()
    first = _rule_config()
    second = _rule_config()
    second["experts"][0]["selection"]["conditions"][0]["value"] = 0.9
    assert validate_expert_rule_config(task, first) == []
    assert validate_expert_rule_config(task, second) == []
    assert (
        first["experts"][0]["selection"]["conditions"][0]["value"]
        != second["experts"][0]["selection"]["conditions"][0]["value"]
    )


@pytest.mark.parametrize("reduction", sorted(VECTOR_REDUCTIONS))
def test_valid_reduce_is_accepted_on_threshold_and_range(reduction: str) -> None:
    task = _metric_task()
    config = _rule_config()
    config["experts"][0]["selection"] = {
        "type": "threshold",
        "field": "metric_alpha",
        "reduce": reduction,
        "op": "lt",
        "value": 0.5,
    }
    config["experts"][0]["mask"] = {
        "type": "range",
        "field": "metric_alpha",
        "reduce": reduction,
        "min": -1.0,
        "max": 1.0,
    }
    assert validate_expert_rule_config(task, config) == []


@pytest.mark.parametrize("bad_reduce", ["unknown", "", None, 0, True, " z "])
def test_invalid_reduce_is_rejected_on_threshold_and_range(bad_reduce: object) -> None:
    task = _metric_task()
    for condition in (
        {"type": "threshold", "field": "metric_alpha", "reduce": bad_reduce, "op": "lt", "value": 0.5},
        {"type": "range", "field": "metric_alpha", "reduce": bad_reduce, "min": 0.0, "max": 1.0},
    ):
        config = _rule_config()
        config["experts"][0]["selection"] = condition
        diagnostics = validate_expert_rule_config(task, config)
        invalid = [item for item in diagnostics if item.code == "EXPERT_RULE_INVALID_CONFIG"]
        assert any(item.target.endswith(".reduce") for item in invalid)


@pytest.mark.parametrize(
    "condition",
    [
        {"type": "boolean", "field": "flag_ready", "equals": True, "reduce": "x"},
        {
            "type": "and",
            "reduce": "norm",
            "conditions": [{"type": "boolean", "field": "flag_ready", "equals": True}],
        },
        {
            "type": "or",
            "reduce": "mean",
            "conditions": [{"type": "boolean", "field": "flag_ready", "equals": False}],
        },
    ],
)
def test_reduce_is_rejected_on_boolean_and_or(condition: dict) -> None:
    task = _metric_task()
    config = _rule_config()
    config["experts"][0]["selection"] = condition
    diagnostics = validate_expert_rule_config(task, config)
    invalid = [item for item in diagnostics if item.code == "EXPERT_RULE_INVALID_CONFIG"]
    assert any(item.target.endswith(".reduce") for item in invalid)


@pytest.mark.parametrize("forbidden_key", sorted(FORBIDDEN_INDEX_KEYS))
def test_forbidden_index_keys_remain_rejected_even_with_reduce(forbidden_key: str) -> None:
    task = _metric_task()
    config = _rule_config()
    config["experts"][0]["selection"] = {
        "type": "threshold",
        "field": "metric_alpha",
        "reduce": "z",
        "op": "lt",
        "value": -0.5,
        forbidden_key: 2,
    }
    diagnostics = validate_expert_rule_config(task, config)
    assert any(item.code == "EXPERT_RULE_VECTOR_INDEX" for item in diagnostics)

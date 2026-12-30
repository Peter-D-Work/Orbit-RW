"""CPU tests for observation contract migration and export input selection."""

from __future__ import annotations

import pytest

from orbit_engine_mjlab.observation_contracts import (
    observation_group_name,
    student_input_contract,
    validate_observation_bundle,
)
from orbit_engine_mjlab.smoke_spec import SpecRejected


def _legacy_task() -> dict:
    return {
        "observations": [
            {"name": "joint_pos", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}},
            {"name": "joint_vel", "component_type": "joint_vel", "params": {"joint_names": ["hip"]}},
        ]
    }


def _hetero_task() -> dict:
    student_fields = [
        {"name": "joint_pos", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}},
        {"name": "last_action", "component_type": "last_action", "params": {}},
    ]
    walk_fields = [
        {"name": "joint_pos", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}},
    ]
    recovery_fields = [
        {"name": "joint_pos", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}},
        {"name": "joint_vel", "component_type": "joint_vel", "params": {"joint_names": ["hip"]}},
        {"name": "teacher_priv", "component_type": "base_lin_vel", "params": {"body_name": "base"}},
    ]

    def contract(contract_id: str, role: str, policy_id: str, fields: list[dict]) -> dict:
        units = {
            "joint_pos": "rad",
            "joint_vel": "rad/s",
            "last_action": "1",
            "base_lin_vel": "m/s",
        }
        frames = {
            "joint_pos": "joint",
            "joint_vel": "joint",
            "last_action": "action",
            "base_lin_vel": "body",
        }
        return {
            "contract_id": contract_id,
            "role": role,
            "policy_id": policy_id,
            "fields": fields,
            "source": "robot_state",
            "timestep": "control_step",
            "units": {item["name"]: units[item["component_type"]] for item in fields},
            "frames": {item["name"]: frames[item["component_type"]] for item in fields},
            "normalization": {"mode": "none", "mean": [], "std": [], "count": 0},
        }

    return {
        "observations": student_fields,
        "observation_contracts": [
            contract("student", "student", "student", student_fields),
            contract("critic", "critic", "critic", student_fields),
            contract("walk_teacher", "teacher", "walk_teacher", walk_fields),
            contract("recovery_teacher", "teacher", "recovery_teacher", recovery_fields),
        ],
    }


def test_legacy_task_migrates_to_actor_compatible_contracts() -> None:
    contracts = validate_observation_bundle(_legacy_task())
    names = {item["role"]: observation_group_name(item) for item in contracts}
    assert names["student"] == "actor"
    assert names["critic"] == "critic"
    student = student_input_contract(_legacy_task())
    assert [item["name"] for item in student["fields"]] == ["joint_pos", "joint_vel"]


def test_student_export_excludes_teacher_fields_and_keeps_policy_contract() -> None:
    task = _hetero_task()
    student = student_input_contract(task)
    names = [item["name"] for item in student["fields"]]
    assert names == ["joint_pos", "last_action"]
    assert "teacher_priv" not in names
    contracts = validate_observation_bundle(task)
    walk = next(item for item in contracts if item["contract_id"] == "walk_teacher")
    recovery = next(item for item in contracts if item["contract_id"] == "recovery_teacher")
    assert len(walk["fields"]) != len(recovery["fields"])
    assert observation_group_name(walk) == "teacher_walk_teacher"


def test_mapping_missing_unit_is_rejected() -> None:
    task = _hetero_task()
    task["observation_mappings"] = [
        {
            "mapping_id": "m1",
            "source_contract_id": "walk_teacher",
            "target_contract_id": "student",
            "source": "robot_state",
            "timestep": "control_step",
            "unit": "",
            "frame": "joint",
            "field_map": [{"source_field": "joint_pos", "target_field": "joint_pos"}],
            "missing": "reject",
        }
    ]
    with pytest.raises(SpecRejected) as excinfo:
        validate_observation_bundle(task)
    assert excinfo.value.code == "OBS_MAPPING_MISSING_UNIT"


@pytest.mark.parametrize(
    "field,value",
    [
        ("action_clip", {".*": [-0.5, 0.5]}),
        ("runtime_scale_range", [0.88, 1.02]),
        ("joint_target_limits", {"hip": [-0.5, 0.5]}),
    ],
)
def test_action_contract_transform_mismatch_is_rejected(field: str, value: object) -> None:
    task = _hetero_task()
    base = {"policy_id": "student", "dimension": 1, "semantic": "joint_position", "joint_actuator_mapping": []}
    task["action_contracts"] = [base, {**base, "policy_id": "teacher", field: value}]
    with pytest.raises(SpecRejected) as excinfo:
        validate_observation_bundle(task)
    assert excinfo.value.code == "ACTION_CONTRACT_MISMATCH"
    assert excinfo.value.target == f"action_contracts[1].{field}"

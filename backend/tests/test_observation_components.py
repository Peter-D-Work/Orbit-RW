"""ORW-80 observation components: validator agreement, teacher dimensions, unchanged hashes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from orbit_backend.domain import ObservationContract, TaskComponentRef, TaskRevision
from orbit_backend.evaluation.manifest import task_revision_contract
from orbit_backend.tasks.observation_params import IMU_COMPONENTS, FOOT_COMPONENTS
from orbit_backend.tasks.registry import BUILTIN_COMPONENTS
from orbit_backend.tasks.scene import TaskScene
from orbit_backend.tasks.validate import validate_task_against_model
from orbit_backend.training.capabilities import _check_observation_corruption, check_task_capabilities
from orbit_backend.training.distillation import _check_mapped_field_semantics

_FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "observation_param_cases.json").read_text())
_JOINTS = [f"j{index}" for index in range(14)]


@pytest.mark.parametrize("case", _FIXTURE["cases"], ids=lambda c: c["id"])
def test_shared_cases(case) -> None:
    snapshot = {"scene": {"sensors": case["sensors"]}}
    rejection = _check_observation_corruption(snapshot, case["contracts"])
    assert (rejection is None) == case["valid"], rejection


def test_legacy_observation_list_cannot_carry_corruption() -> None:
    field = {"name": "v", "component_type": "joint_vel", "params": {"joint_names": ["j0"], "noise": [-1, 1]}}
    rejection = _check_observation_corruption({"observations": [field]}, [])
    assert rejection is not None and "critic" in rejection.message


def test_registry_lists_the_components() -> None:
    for ctype in (*IMU_COMPONENTS, *FOOT_COMPONENTS):
        assert BUILTIN_COMPONENTS[ctype].section == "observations"
    assert {"noise", "delay"} <= set(BUILTIN_COMPONENTS["joint_vel"].params_schema)


def _fields(fields: list) -> list[TaskComponentRef]:
    text = json.dumps(fields).replace('"$JOINTS"', json.dumps(_JOINTS))
    return [TaskComponentRef.model_validate(item) for item in json.loads(text)]


def _contract(role: str, fields: list) -> ObservationContract:
    refs = _fields(fields)
    return ObservationContract(
        contract_id=role,
        role=role,  # type: ignore[arg-type]
        policy_id=role,
        fields=refs,
        source="robot_state",
        timestep="control_step",
        units={f.name: "1" for f in refs},
        frames={f.name: "body" for f in refs},
    )


@pytest.mark.parametrize("critic,dim", [("velocity_critic", 76), ("standup_critic", 74)])
def test_teacher_dimensions_validate(critic: str, dim: int) -> None:
    teacher = _FIXTURE["teacher"]
    task = TaskRevision(
        task_id="tsk_01ARZ3NDEKTSV4RRFFQ69G5FAV",
        revision_number=1,
        control_dt=0.02,
        decimation=4,
        commands=[TaskComponentRef(name="velocity", component_type="uniform_velocity", params={})]
        + [
            TaskComponentRef(
                name=name,
                component_type="uniform_vector",
                params={"dimension": size, "low": [-0.1] * size, "high": [0.1] * size},
            )
            for name, size in (("head_pose", 4), ("body_pose", 6))
        ],
        observations=_fields(teacher["actor"]),
        observation_contracts=[_contract("student", teacher["actor"]), _contract("critic", teacher[critic])],
        actions=[
            TaskComponentRef(name="joint_pos", component_type="joint_position", params={"actuator_names": _JOINTS})
        ],
        content_sha256="0" * 64,
        scene=TaskScene.model_validate(
            {"sensors": _FIXTURE["sensors"], "robot_init": {"joint_positions": {j: 0.0 for j in _JOINTS}}}
        ),
    )
    structure = {
        "bodies": [{"name": "base"}],
        "joints": [{"name": "root", "type": "free"}] + [{"name": j, "type": "hinge"} for j in _JOINTS],
        "actuators": [{"name": j, "joint": j} for j in _JOINTS],
        "geoms": [{"name": n, "visual": False} for n in _FIXTURE["sensors"]["feet_contact"]["geom_names"]],
        "sites": [{"name": n} for n in _FIXTURE["sensors"]["foot_height"]["site_names"]],
        "sensors": [{"name": "imu_gyro", "dim": 3}],
    }
    result = validate_task_against_model(task, structure)
    assert result.status == "valid", result.diagnostics
    assert result.observation_dim == 61
    dims = {c["contract_id"]: c["dimension"] for c in result.observation_contracts}
    assert dims == {"student": 61, "critic": dim}
    snapshot = task.model_dump(mode="json")
    assert check_task_capabilities(snapshot, model_structure=structure) is None


def test_scene_flags_are_omitted_when_unset() -> None:
    flags = {"observation_corruption", "teacher_observation_corruption"}
    assert not flags & set(TaskScene().model_dump(mode="json")["randomization"])
    for flag in flags:
        scene = TaskScene.model_validate({"randomization": {flag: True}})
        assert scene.model_dump(mode="json")["randomization"][flag] is True
        with pytest.raises(ValidationError):
            TaskScene.model_validate({"randomization": {flag: 1}})


@pytest.mark.parametrize(
    "teacher,student,accepted",
    [
        ({}, {"noise": [-0.25, 0.25], "delay": {"min_lag": 1, "max_lag": 1}, "biased": True}, True),
        ({"delay": {"min_lag": 1, "max_lag": 1}}, {}, False),
        ({"delay": {"min_lag": 1, "max_lag": 1}}, {"delay": {"min_lag": 1, "max_lag": 1}}, True),
        ({"biased": True}, {}, False),
    ],
)
def test_warm_start_sensor_error_rule(teacher: dict, student: dict, accepted: bool) -> None:
    def contract(params: dict) -> dict:
        return {"fields": [{"name": "v", "component_type": "joint_vel", "params": params}]}

    rejection = _check_mapped_field_semantics(
        student_contract=contract(student),
        teacher_contract=contract(teacher),
        student_field="v",
        teacher_field="v",
        target="t",
    )
    assert (rejection is None) == accepted, rejection


def test_backend_manifest_has_no_privileged_or_training_only_terms() -> None:
    teacher = _FIXTURE["teacher"]
    student = _contract("student", teacher["actor"]).model_dump(mode="json")
    critic = _contract("critic", teacher["velocity_critic"]).model_dump(mode="json")
    task = {
        "observations": student["fields"],
        "observation_contracts": [student, critic],
        "observation_mappings": [{"source_contract_id": "critic", "target_contract_id": "student"}],
        "scene": {"robot_init": {"joint_positions": {j: 0.0 for j in _JOINTS}}},
    }
    manifest = task_revision_contract(task)
    assert [c["contract_id"] for c in manifest["observation_contracts"]] == ["student"]
    assert manifest["observation_mappings"] == []
    text = json.dumps([manifest[k] for k in ("observations", "observation_input", "observation_contracts")])
    for word in ('"noise"', '"delay"', '"max_misalignment_deg"'):
        assert word not in text

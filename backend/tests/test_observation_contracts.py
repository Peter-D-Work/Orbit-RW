"""CPU tests for heterogeneous observation contracts, mapping failures, and legacy migration."""

from __future__ import annotations

from pathlib import Path

import mujoco
import pytest

from orbit_backend.domain import (
    ActionContract,
    ObservationContract,
    ObservationFieldMap,
    ObservationMapping,
    ObservationNormalization,
    TaskComponentRef,
    TaskRevision,
)
from orbit_backend.ids import new_id
from orbit_backend.mjcf.structure import extract_structure
from orbit_backend.evaluation.manifest import build_manifest, task_revision_contract
from orbit_backend.tasks.hashing import task_content_sha256
from orbit_backend.tasks.observations import (
    apply_observation_mapping,
    migrate_legacy_observation_contracts,
    policy_input_contract,
)
from orbit_backend.tasks.validate import (
    bind_walking_template,
    validate_task_against_model,
    walking_task_template,
)

FIXTURES = Path(__file__).parent / "fixtures" / "mjcf"
PLACEHOLDER_SHA = "0" * 64


def _structure(folder: str = "quadruped") -> dict:
    path = FIXTURES / folder / "robot.xml"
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
        "velocity_commands": "mixed",
    }
    frames = {
        "joint_pos": "joint",
        "joint_vel": "joint",
        "base_lin_vel": "body",
        "base_ang_vel": "body",
        "projected_gravity": "body",
        "last_action": "action",
        "velocity_commands": "command",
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
    normalization: ObservationNormalization | None = None,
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
        normalization=normalization or ObservationNormalization(),
    )


def _legacy_task() -> TaskRevision:
    template = walking_task_template(task_id=new_id("tsk"), content_sha256=PLACEHOLDER_SHA)
    return bind_walking_template(template, base_body="trunk")


def _hetero_task() -> TaskRevision:
    base = _legacy_task()
    student_fields = list(base.observations)
    walk_fields = [
        TaskComponentRef(name="joint_pos", component_type="joint_pos", params={"joint_names": ["*"]}),
    ]
    recovery_fields = [
        TaskComponentRef(name="joint_pos", component_type="joint_pos", params={"joint_names": ["*"]}),
        TaskComponentRef(name="joint_vel", component_type="joint_vel", params={"joint_names": ["*"]}),
    ]
    critic_fields = student_fields + [
        TaskComponentRef(
            name="critic_lin_vel",
            component_type="base_lin_vel",
            params={"body_name": "trunk"},
        )
    ]
    contracts = [
        _contract(contract_id="student", role="student", policy_id="student", fields=student_fields),
        _contract(contract_id="critic", role="critic", policy_id="critic", fields=critic_fields),
        _contract(contract_id="walk_teacher", role="teacher", policy_id="walk_teacher", fields=walk_fields),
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


def test_legacy_single_list_keeps_actor_observation_dimension() -> None:
    task = _legacy_task()
    result = validate_task_against_model(task, _structure())
    assert result.status == "valid", result.diagnostics
    migrated = migrate_legacy_observation_contracts(task.observations)
    assert {item.role for item in migrated} == {"student", "critic", "evaluation"}
    student = next(item for item in result.observation_contracts or [] if item["role"] == "student")
    assert result.observation_dim == student["dimension"]
    digest = task_content_sha256(
        control_dt=task.control_dt,
        decimation=task.decimation,
        commands=list(task.commands),
        observations=list(task.observations),
        actions=list(task.actions),
        rewards=list(task.rewards),
        terminations=list(task.terminations),
        events=list(task.events),
        randomization=list(task.randomization),
        curriculum=list(task.curriculum),
        scene=task.scene,
        role_binding=task.role_binding,
    )
    digest_with_empty = task_content_sha256(
        control_dt=task.control_dt,
        decimation=task.decimation,
        commands=list(task.commands),
        observations=list(task.observations),
        actions=list(task.actions),
        rewards=list(task.rewards),
        terminations=list(task.terminations),
        events=list(task.events),
        randomization=list(task.randomization),
        curriculum=list(task.curriculum),
        scene=task.scene,
        role_binding=task.role_binding,
        observation_contracts=[],
        observation_mappings=[],
        action_contracts=[],
    )
    assert digest == digest_with_empty


def test_two_teachers_and_student_validate_together_with_independent_stats() -> None:
    task = _hetero_task()
    first = validate_task_against_model(task, _structure())
    assert first.status == "valid", first.diagnostics
    dims = {item["contract_id"]: item["dimension"] for item in first.observation_contracts or []}
    assert dims["walk_teacher"] != dims["recovery_teacher"]
    assert dims["student"] != dims["walk_teacher"]
    assert first.observation_dim == dims["student"]

    contracts = []
    for contract in task.observation_contracts:
        dim = int(dims[contract.contract_id])
        stats = ObservationNormalization(
            mode="independent",
            mean=[0.1 * (index + 1) for index in range(dim)],
            std=[1.0 + 0.01 * index for index in range(dim)],
            count=8,
        )
        contracts.append(contract.model_copy(update={"normalization": stats}))
    updated = task.model_copy(update={"observation_contracts": contracts})
    second = validate_task_against_model(updated, _structure())
    assert second.status == "valid", second.diagnostics
    means = {
        item["contract_id"]: item["normalization"]["mean"]
        for item in second.observation_contracts or []
    }
    assert means["student"] != means["walk_teacher"]
    assert means["walk_teacher"] != means["recovery_teacher"]
    assert means["student"] != means["recovery_teacher"]


def test_mapping_missing_declarations_fail() -> None:
    task = _hetero_task()
    mapping = ObservationMapping(
        mapping_id="bad",
        source_contract_id="walk_teacher",
        target_contract_id="student",
        source="",
        timestep="",
        unit="",
        frame="",
        field_map=[ObservationFieldMap(source_field="joint_pos", target_field="joint_pos")],
    )
    broken = task.model_copy(update={"observation_mappings": [mapping]})
    result = validate_task_against_model(broken, _structure())
    assert result.status == "invalid"
    codes = {item.code for item in result.diagnostics}
    assert "OBS_MAPPING_MISSING_SOURCE" in codes
    assert "OBS_MAPPING_MISSING_UNIT" in codes
    assert "OBS_MAPPING_MISSING_FRAME" in codes
    assert "OBS_MAPPING_MISSING_TIMESTEP" in codes


def test_mapping_runtime_failures_name_the_field() -> None:
    source = _contract(
        contract_id="walk_teacher",
        role="teacher",
        policy_id="walk_teacher",
        fields=[TaskComponentRef(name="joint_pos", component_type="joint_pos", params={"joint_names": ["hip"]})],
    )
    target = _contract(
        contract_id="student",
        role="student",
        policy_id="student",
        fields=[TaskComponentRef(name="joint_pos", component_type="joint_pos", params={"joint_names": ["hip"]})],
    )
    mapping = ObservationMapping(
        mapping_id="ok",
        source_contract_id="walk_teacher",
        target_contract_id="student",
        source="robot_state",
        timestep="control_step",
        unit="rad",
        frame="joint",
        field_map=[ObservationFieldMap(source_field="joint_pos", target_field="joint_pos")],
    )
    with pytest.raises(Exception) as missing:
        apply_observation_mapping(
            mapping,
            source_contract=source,
            target_contract=target,
            source_values={},
            source_timestep="control_step",
            target_timestep="control_step",
            field_dims={"joint_pos": 1},
        )
    assert "joint_pos" in str(missing.value) or "joint_pos" in getattr(missing.value, "target", "")

    with pytest.raises(Exception) as invalid:
        apply_observation_mapping(
            mapping,
            source_contract=source,
            target_contract=target,
            source_values={"joint_pos": [float("nan")]},
            source_timestep="control_step",
            target_timestep="control_step",
            field_dims={"joint_pos": 1},
        )
    assert getattr(invalid.value, "code", "") == "OBS_MAPPING_INVALID_VALUE"
    assert "joint_pos" in getattr(invalid.value, "target", "")

    with pytest.raises(Exception) as timestep:
        apply_observation_mapping(
            mapping,
            source_contract=source,
            target_contract=target,
            source_values={"joint_pos": [0.1]},
            source_timestep="control_step",
            target_timestep="physics_step",
            field_dims={"joint_pos": 1},
        )
    assert getattr(timestep.value, "code", "") == "OBS_MAPPING_TIMESTEP_MISMATCH"


def test_action_contract_mismatch_is_rejected() -> None:
    task = _hetero_task().model_copy(
        update={
            "action_contracts": [
                ActionContract(
                    policy_id="student",
                    dimension=8,
                    semantic="joint_position",
                    joint_actuator_mapping=[],
                ),
                ActionContract(
                    policy_id="walk_teacher",
                    dimension=6,
                    semantic="joint_position",
                    joint_actuator_mapping=[],
                ),
            ]
        }
    )
    result = validate_task_against_model(task, _structure())
    assert result.status == "invalid"
    assert any(item.code == "ACTION_CONTRACT_MISMATCH" for item in result.diagnostics)


def test_student_export_contract_excludes_teacher_only_fields() -> None:
    task = _hetero_task()
    payload = task.model_dump(mode="json")
    student = policy_input_contract(payload, policy_id="student")
    teacher = policy_input_contract(payload, policy_id="walk_teacher")
    student_names = {item["name"] for item in student["fields"]}
    teacher_names = {item["name"] for item in teacher["fields"]}
    assert "joint_pos" in teacher_names
    assert student_names != teacher_names
    assert student_names.isdisjoint({"teacher_only"})
    contract = task_revision_contract(payload)
    exported_names = {item["name"] for item in contract["observations"]}
    assert exported_names == student_names
    walk_only = teacher_names - student_names
    assert exported_names.isdisjoint(walk_only)

    manifest = build_manifest(
        checkpoint_id="ckpt_x",
        checkpoint_sha256="b" * 64,
        model_revision_id="mrev_x",
        task_revision=payload,
        observation_dim=12,
        action_dim=8,
        files={
            "policy.onnx": {"sha256": "c" * 64, "size_bytes": 1},
            "policy.pt": {"sha256": "d" * 64, "size_bytes": 1},
        },
        consistency={"max_abs_error": 1e-6, "passed": True, "num_samples": 2},
        export_id="xprt_x",
    )
    exported = {item["name"] for item in manifest["observation_contract"]["fields"]}
    assert exported == student_names
    teacher_contract = policy_input_contract(payload, policy_id="recovery_teacher")
    assert len(teacher_contract["fields"]) != len(manifest["observation_contract"]["fields"])

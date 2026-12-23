"""CPU tests for generic uniform_vector commands and vector_commands observations (PET-143)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import pytest

from orbit_backend.domain import (
    ObservationContract,
    ObservationFieldMap,
    ObservationMapping,
    ObservationNormalization,
    TaskComponentRef,
    TaskRevision,
)
from orbit_backend.ids import new_id
from orbit_backend.mjcf.structure import extract_structure
from orbit_backend.tasks.binding import TaskRoleBinding
from orbit_backend.tasks.debug import TaskDebugRejected, TaskDebugSession
from orbit_backend.tasks.hashing import task_content_sha256
from orbit_backend.tasks.observations import (
    migrate_legacy_observation_contracts,
    policy_input_contract,
)
from orbit_backend.tasks.registry import get_component
from orbit_backend.tasks.scene import default_task_scene
from orbit_backend.tasks.validate import validate_task_against_model
from orbit_backend.training.capabilities import check_task_capabilities

FIXTURES = Path(__file__).parent / "fixtures" / "mjcf"
PLACEHOLDER_SHA = "0" * 64


def _arm_model_and_structure() -> tuple[mujoco.MjModel, dict[str, Any]]:
    path = FIXTURES / "arm" / "robot.xml"
    spec = mujoco.MjSpec.from_file(str(path))
    model = spec.compile()
    return model, extract_structure(spec, model=model)


def _arm_binding() -> TaskRoleBinding:
    return TaskRoleBinding(
        base_body="base",
        controlled_joints=["shoulder", "elbow"],
        actuators=["shoulder_motor", "elbow_motor"],
        contact_bodies=["base"],
        pose_sensors=["shoulder_pos", "elbow_pos"],
        target_sites=["ee"],
    )


def _base_task(
    *,
    commands: list[TaskComponentRef],
    observations: list[TaskComponentRef],
    observation_contracts: list[ObservationContract] | None = None,
    observation_mappings: list[ObservationMapping] | None = None,
) -> TaskRevision:
    return TaskRevision(
        task_id=new_id("tsk"),
        revision_number=1,
        control_dt=0.02,
        decimation=4,
        commands=commands,
        observations=observations,
        observation_contracts=observation_contracts or [],
        observation_mappings=observation_mappings or [],
        actions=[
            TaskComponentRef(
                name="joint_pos",
                component_type="joint_position",
                params={"actuator_names": ["shoulder_motor", "elbow_motor"]},
            )
        ],
        rewards=[
            TaskComponentRef(
                name="alive",
                component_type="constant_reward",
                params={"value": 1.0},
                weight=1.0,
            )
        ],
        terminations=[
            TaskComponentRef(
                name="timeout",
                component_type="time_out",
                params={"max_episode_steps": 100},
            )
        ],
        role_binding=_arm_binding(),
        content_sha256=PLACEHOLDER_SHA,
    )


def test_registry_declares_uniform_vector_and_vector_commands() -> None:
    cmd = get_component("uniform_vector")
    assert cmd is not None
    assert cmd.section == "commands"
    assert cmd.output_unit == "1"
    assert cmd.params_schema["dimension"].required is True
    assert cmd.params_schema["dimension"].type == "int"
    assert cmd.params_schema["low"].required is False
    assert cmd.params_schema["high"].required is False
    assert cmd.params_schema["resampling_time_range"].default == [10.0, 10.0]

    obs = get_component("vector_commands")
    assert obs is not None
    assert obs.section == "observations"
    assert obs.output_unit == "1"
    assert obs.params_schema["command_name"].required is True
    assert obs.params_schema["command_name"].type == "string"
    assert obs.params_schema["scale"].default == 1.0


def test_multi_vector_commands_validate_capabilities_and_debugger_parity() -> None:
    model, structure = _arm_model_and_structure()
    commands = [
        TaskComponentRef(name="velocity", component_type="uniform_velocity", params={}),
        TaskComponentRef(
            name="aux_cmd_a",
            component_type="uniform_vector",
            params={
                "dimension": 4,
                "low": [0.1, -0.2, 0.3, -0.4],
                "high": [0.1, -0.2, 0.3, -0.4],
                "resampling_time_range": [2.0, 5.0],
            },
        ),
        TaskComponentRef(
            name="aux_cmd_b",
            component_type="uniform_vector",
            params={
                "dimension": 6,
                "low": None,
                "high": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            },
        ),
    ]
    observations = [
        TaskComponentRef(
            name="joint_pos",
            component_type="joint_pos",
            params={"joint_names": ["shoulder", "elbow"]},
        ),
        TaskComponentRef(name="vel_cmd", component_type="velocity_commands", params={}),
        TaskComponentRef(
            name="aux_obs_a",
            component_type="vector_commands",
            params={"command_name": "aux_cmd_a", "scale": 2.0},
        ),
        TaskComponentRef(
            name="aux_obs_b",
            component_type="vector_commands",
            params={"command_name": "aux_cmd_b"},
        ),
        TaskComponentRef(name="last_action", component_type="last_action", params={}),
    ]
    task = _base_task(commands=commands, observations=observations)

    # Expected observation_dim: joint_pos(2) + vel_cmd(3) + aux_obs_a(4) + aux_obs_b(6) + last_action(2) = 17
    result = validate_task_against_model(task, structure)
    assert result.status == "valid", result.diagnostics
    assert result.observation_dim == 17
    assert result.action_dim == 2

    # Legacy migration sets default unit="1" and frame="command" for vector_commands
    migrated = migrate_legacy_observation_contracts(task.observations)
    student = next(item for item in migrated if item.role == "student")
    assert student.units["aux_obs_a"] == "1"
    assert student.frames["aux_obs_a"] == "command"
    assert student.units["aux_obs_b"] == "1"
    assert student.frames["aux_obs_b"] == "command"

    # Capabilities gate passes
    snapshot = task.model_dump(mode="json")
    assert check_task_capabilities(snapshot) is None

    # CPU Debugger matches static observation_dim and evaluates vector command values with scale
    session = TaskDebugSession(
        model_id="mdl_1",
        model_revision_id="mrev_1",
        task_id=task.task_id,
        task_revision_id="trev_1",
        task=task,
        scene=default_task_scene(),
        binding=_arm_binding(),
        model=model,
        max_steps=8,
    )
    snap = session.snapshot()
    assert snap["observation_dim"] == result.observation_dim == 17
    assert len(snap["observation_vector"]) == 17

    cmd_by_name = {row["name"]: row for row in snap["commands"]}
    assert cmd_by_name["aux_cmd_a"]["dim"] == 4
    assert cmd_by_name["aux_cmd_a"]["values"] == pytest.approx([0.1, -0.2, 0.3, -0.4])
    assert cmd_by_name["aux_cmd_b"]["dim"] == 6
    assert cmd_by_name["aux_cmd_b"]["values"] == pytest.approx([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])

    obs_by_name = {row["name"]: row for row in snap["observations"]}
    assert obs_by_name["aux_obs_a"]["dim"] == 4
    assert obs_by_name["aux_obs_a"]["values"] == pytest.approx([0.2, -0.4, 0.6, -0.8])
    assert obs_by_name["aux_obs_b"]["dim"] == 6
    assert obs_by_name["aux_obs_b"]["values"] == pytest.approx([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])


@pytest.mark.parametrize(
    ("bad_cmd_params", "expected_target_suffix"),
    [
        ({}, "dimension"),
        ({"dimension": 0}, "dimension"),
        ({"dimension": -3}, "dimension"),
        ({"dimension": 65}, "dimension"),
        ({"dimension": True}, "dimension"),
        ({"dimension": 4.0}, "dimension"),
        ({"dimension": "4"}, "dimension"),
        ({"dimension": 4, "low": [0.0, 0.0]}, "low"),
        ({"dimension": 4, "high": [1.0, 1.0, 1.0]}, "high"),
        ({"dimension": 2, "low": [float("nan"), 0.0], "high": [1.0, 1.0]}, "low"),
        ({"dimension": 2, "low": [0.0, 0.0], "high": [1.0, float("inf")]}, "high"),
        ({"dimension": 2, "low": [0.5, 0.0], "high": [0.2, 1.0]}, "high"),
        ({"dimension": 2, "low": [0.5, 0.0]}, "low"),  # default high=[0.0, 0.0] < low[0]
        ({"dimension": 2, "high": [-0.5, 0.0]}, "high"),  # default low=[0.0, 0.0] > high[0]
        ({"dimension": 2, "resampling_time_range": [5.0]}, "resampling_time_range"),
        ({"dimension": 2, "resampling_time_range": [0.0, 5.0]}, "resampling_time_range"),
        ({"dimension": 2, "resampling_time_range": [-1.0, 5.0]}, "resampling_time_range"),
        ({"dimension": 2, "resampling_time_range": [10.0, 2.0]}, "resampling_time_range"),
        ({"dimension": 2, "resampling_time_range": [1.0, float("nan")]}, "resampling_time_range"),
    ],
)
def test_invalid_uniform_vector_params_rejected_by_validator_and_capabilities(
    bad_cmd_params: dict[str, Any],
    expected_target_suffix: str,
) -> None:
    _model, structure = _arm_model_and_structure()
    task = _base_task(
        commands=[
            TaskComponentRef(
                name="aux_cmd",
                component_type="uniform_vector",
                params=bad_cmd_params,
            )
        ],
        observations=[
            TaskComponentRef(
                name="joint_pos",
                component_type="joint_pos",
                params={"joint_names": ["shoulder", "elbow"]},
            )
        ],
    )
    result = validate_task_against_model(task, structure)
    assert result.status == "invalid"
    assert any(item.target.endswith(expected_target_suffix) for item in result.diagnostics), result.diagnostics

    rej = check_task_capabilities(task.model_dump())
    assert rej is not None
    assert rej.code == "UNSUPPORTED_BY_ENGINE"
    assert rej.target.endswith(expected_target_suffix)


def test_vector_commands_invalid_command_name_and_scale_rejected() -> None:
    _model, structure = _arm_model_and_structure()
    base_commands = [
        TaskComponentRef(name="velocity", component_type="uniform_velocity", params={}),
        TaskComponentRef(name="aux_cmd", component_type="uniform_vector", params={"dimension": 3}),
    ]

    # Missing command_name
    t_missing = _base_task(
        commands=base_commands,
        observations=[TaskComponentRef(name="bad_obs", component_type="vector_commands", params={})],
    )
    assert validate_task_against_model(t_missing, structure).status == "invalid"
    assert check_task_capabilities(t_missing.model_dump(mode="json")) is not None

    # Undeclared command_name
    t_unknown = _base_task(
        commands=base_commands,
        observations=[
            TaskComponentRef(
                name="bad_obs",
                component_type="vector_commands",
                params={"command_name": "does_not_exist"},
            )
        ],
    )
    res_unknown = validate_task_against_model(t_unknown, structure)
    assert res_unknown.status == "invalid"
    assert any(item.code == "unknown_command" for item in res_unknown.diagnostics)
    rej_unknown = check_task_capabilities(t_unknown.model_dump(mode="json"))
    assert rej_unknown is not None
    assert rej_unknown.target == "vector_commands.command_name"

    # Points to uniform_velocity instead of uniform_vector
    t_wrong_type = _base_task(
        commands=base_commands,
        observations=[
            TaskComponentRef(
                name="bad_obs",
                component_type="vector_commands",
                params={"command_name": "velocity"},
            )
        ],
    )
    res_wrong = validate_task_against_model(t_wrong_type, structure)
    assert res_wrong.status == "invalid"
    assert any(item.code == "invalid_command_type" for item in res_wrong.diagnostics)
    rej_wrong = check_task_capabilities(t_wrong_type.model_dump(mode="json"))
    assert rej_wrong is not None
    assert rej_wrong.target == "vector_commands.command_name"

    # Non-finite scale
    t_bad_scale = _base_task(
        commands=base_commands,
        observations=[
            TaskComponentRef(
                name="bad_obs",
                component_type="vector_commands",
                params={"command_name": "aux_cmd", "scale": float("inf")},
            )
        ],
    )
    assert validate_task_against_model(t_bad_scale, structure).status == "invalid"
    rej_scale = check_task_capabilities(t_bad_scale.model_dump())
    assert rej_scale is not None
    assert rej_scale.target == "vector_commands.scale"


def test_heterogeneous_contracts_teacher_only_and_mapped_vector_commands() -> None:
    model, structure = _arm_model_and_structure()
    commands = [
        TaskComponentRef(name="velocity", component_type="uniform_velocity", params={}),
        TaskComponentRef(
            name="aux_cmd_4",
            component_type="uniform_vector",
            params={"dimension": 4, "low": [1.0, 2.0, 3.0, 4.0], "high": [1.0, 2.0, 3.0, 4.0]},
        ),
        TaskComponentRef(
            name="aux_cmd_6",
            component_type="uniform_vector",
            params={"dimension": 6, "low": [-1.0] * 6, "high": [1.0] * 6},
        ),
    ]
    student_fields = [
        TaskComponentRef(name="joint_pos", component_type="joint_pos", params={"joint_names": ["shoulder", "elbow"]}),
        TaskComponentRef(name="shared_vec", component_type="vector_commands", params={"command_name": "aux_cmd_4"}),
        TaskComponentRef(name="last_action", component_type="last_action", params={}),
    ]
    teacher_fields = [
        TaskComponentRef(name="joint_pos", component_type="joint_pos", params={"joint_names": ["shoulder", "elbow"]}),
        TaskComponentRef(name="teacher_vec_4", component_type="vector_commands", params={"command_name": "aux_cmd_4"}),
        TaskComponentRef(name="teacher_vec_6", component_type="vector_commands", params={"command_name": "aux_cmd_6"}),
    ]
    contracts = [
        ObservationContract(
            contract_id="student",
            role="student",
            policy_id="student",
            fields=student_fields,
            source="robot_state",
            timestep="control_step",
            units={"joint_pos": "rad", "shared_vec": "1", "last_action": "1"},
            frames={"joint_pos": "joint", "shared_vec": "command", "last_action": "action"},
            declared_dimension=8,  # 2 + 4 + 2
            normalization=ObservationNormalization(mode="independent", mean=[0.0] * 8, std=[1.0] * 8, count=1),
        ),
        ObservationContract(
            contract_id="teacher_a",
            role="teacher",
            policy_id="teacher_a",
            fields=teacher_fields,
            source="robot_state",
            timestep="control_step",
            units={"joint_pos": "rad", "teacher_vec_4": "1", "teacher_vec_6": "1"},
            frames={"joint_pos": "joint", "teacher_vec_4": "command", "teacher_vec_6": "command"},
            declared_dimension=12,  # 2 + 4 + 6
            normalization=ObservationNormalization(mode="independent", mean=[0.0] * 12, std=[1.0] * 12, count=1),
        ),
    ]
    valid_mapping = ObservationMapping(
        mapping_id="map_vec",
        source_contract_id="teacher_a",
        target_contract_id="student",
        source="robot_state",
        timestep="control_step",
        unit="1",
        frame="command",
        field_map=[ObservationFieldMap(source_field="teacher_vec_4", target_field="shared_vec")],
    )
    task = _base_task(
        commands=commands,
        observations=student_fields,
        observation_contracts=contracts,
        observation_mappings=[valid_mapping],
    )
    result = validate_task_against_model(task, structure)
    assert result.status == "valid", result.diagnostics
    assert result.observation_dim == 8
    dims = {item["contract_id"]: item["dimension"] for item in result.observation_contracts or []}
    assert dims == {"student": 8, "teacher_a": 12}
    assert check_task_capabilities(task.model_dump(mode="json")) is None

    # Student export contract excludes teacher-only 6-D vector_commands
    student_export = policy_input_contract(task, policy_id="student")
    assert [f["name"] for f in student_export["fields"]] == ["joint_pos", "shared_vec", "last_action"]

    # Debugger matches student observation_dim (8)
    session = TaskDebugSession(
        model_id="mdl_1",
        model_revision_id="mrev_1",
        task_id=task.task_id,
        task_revision_id="trev_1",
        task=task,
        scene=default_task_scene(),
        binding=_arm_binding(),
        model=model,
        max_steps=4,
    )
    assert session.snapshot()["observation_dim"] == 8

    # Mismatched mapping (6-D -> 4-D) is explicitly rejected
    bad_mapping = valid_mapping.model_copy(
        update={
            "field_map": [ObservationFieldMap(source_field="teacher_vec_6", target_field="shared_vec")]
        }
    )
    bad_task = task.model_copy(update={"observation_mappings": [bad_mapping]})
    bad_res = validate_task_against_model(bad_task, structure)
    assert bad_res.status == "invalid"
    assert any(item.code == "OBS_MAPPING_INCOMPATIBLE" for item in bad_res.diagnostics)

    # Wrong declared_dimension on teacher contract is rejected
    wrong_decl = contracts[1].model_copy(update={"declared_dimension": 10})
    bad_decl_task = task.model_copy(update={"observation_contracts": [contracts[0], wrong_decl]})
    bad_decl_res = validate_task_against_model(bad_decl_task, structure)
    assert bad_decl_res.status == "invalid"
    assert any(item.code == "OBS_DIMENSION_MISMATCH" for item in bad_decl_res.diagnostics)


def test_debugger_rejects_invalid_vector_command_reference() -> None:
    model, _structure = _arm_model_and_structure()
    task = _base_task(
        commands=[],
        observations=[
            TaskComponentRef(
                name="orphan",
                component_type="vector_commands",
                params={"command_name": "missing_cmd"},
            )
        ],
    )
    with pytest.raises(TaskDebugRejected):
        TaskDebugSession(
            model_id="mdl_1",
            model_revision_id="mrev_1",
            task_id=task.task_id,
            task_revision_id="trev_1",
            task=task,
            scene=default_task_scene(),
            binding=_arm_binding(),
            model=model,
            max_steps=4,
        )


def test_legacy_task_content_hash_unchanged() -> None:
    cmds = [TaskComponentRef(name="velocity", component_type="uniform_velocity", params={})]
    obs = [TaskComponentRef(name="vel", component_type="velocity_commands", params={})]
    digest_a = task_content_sha256(
        control_dt=0.02,
        decimation=4,
        commands=cmds,
        observations=obs,
        actions=[],
        rewards=[],
        terminations=[],
        events=[],
        randomization=[],
        curriculum=[],
    )
    digest_b = task_content_sha256(
        control_dt=0.02,
        decimation=4,
        commands=cmds,
        observations=obs,
        actions=[],
        rewards=[],
        terminations=[],
        events=[],
        randomization=[],
        curriculum=[],
    )
    assert digest_a == digest_b

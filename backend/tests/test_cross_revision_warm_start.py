"""PET-205: cross-task-revision warm start (two-stage training, second stage)."""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import pytest

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import (
    ActionContract,
    ActionJointActuatorMap,
    TaskComponentRef,
    TaskRevision,
)
from orbit_backend.ids import new_id
from orbit_backend.mjcf.structure import extract_structure
from orbit_backend.tasks.validate import validate_task_against_model
from orbit_backend.training.warm_start_compat import (
    WarmStartIncompatible,
    check_warm_start_task_compatibility,
)
from test_training_api import _install_fake_worker, _seed_model_and_task

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="process control tests need Linux")

FIXTURE_ARM = Path(__file__).parent / "fixtures" / "mjcf" / "arm" / "robot.xml"
SHA_A = "a" * 64
SHA_B = "b" * 64


def _structure() -> dict[str, Any]:
    spec = mujoco.MjSpec.from_file(str(FIXTURE_ARM))
    return extract_structure(spec, model=spec.compile())


def _field(name: str, component_type: str, params: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "component_type": component_type,
        "params": params,
        "weight": None,
    }


def _contract(contract_id: str, role: str, fields: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "contract_id": contract_id,
        "role": role,
        "policy_id": contract_id,
        "fields": fields,
        "source": "robot_state",
        "timestep": "control_step",
        "units": {item["name"]: "1" for item in fields},
        "frames": {item["name"]: "joint" for item in fields},
        "normalization": {"mode": "none", "mean": [], "std": [], "count": 0},
        "declared_dimension": None,
    }


def _arm_task(
    *,
    revision: int = 1,
    task_id: str | None = None,
    student_fields: list[dict[str, Any]] | None = None,
    critic_fields: list[dict[str, Any]] | None = None,
    action_params: dict[str, Any] | None = None,
    action_contract: ActionContract | None = None,
    reward_weight: float = 1.0,
    scene: dict[str, Any] | None = None,
    content_sha256: str = SHA_A,
) -> TaskRevision:
    fields = student_fields or [
        _field("q", "joint_pos", {"joint_names": ["shoulder", "elbow"], "scale": 1.0}),
        _field("qd", "joint_vel", {"joint_names": ["shoulder", "elbow"], "scale": 1.0}),
    ]
    critic = critic_fields or copy.deepcopy(fields)
    params: dict[str, Any] = {
        "actuator_names": ["shoulder_motor", "elbow_motor"],
        "scale": 0.5,
        "use_default_offset": True,
    }
    params.update(action_params or {})
    if action_contract is None:
        action_contract = _action_contract()
    return TaskRevision(
        task_id=task_id or new_id("tsk"),
        revision_number=revision,
        control_dt=0.02,
        decimation=4,
        observations=[TaskComponentRef.model_validate(item) for item in fields],
        observation_contracts=[_contract("student", "student", fields), _contract("critic", "critic", critic)],
        observation_mappings=[],
        action_contracts=[action_contract],
        actions=[
            TaskComponentRef(
                name="act",
                component_type="joint_position",
                params=params,
            )
        ],
        rewards=[
            TaskComponentRef(
                name="alive",
                component_type="constant_reward",
                params={"value": 1.0},
                weight=reward_weight,
            )
        ],
        terminations=[
            TaskComponentRef(name="timeout", component_type="time_out", params={"max_episode_steps": 100})
        ],
        events=[],
        randomization=[],
        curriculum=[],
        scene=scene,
        role_binding={
            "base_body": "base",
            "controlled_joints": ["shoulder", "elbow"],
            "actuators": ["shoulder_motor", "elbow_motor"],
            "contact_bodies": [],
            "pose_sensors": [],
            "target_sites": [],
        },
        content_sha256=content_sha256,
    )


def _action_contract(
    *,
    runtime_scale_range: list[float] | None = None,
    joint_target_limits: dict[str, list[float]] | None = None,
    mapping: list[tuple[str, str]] | None = None,
) -> ActionContract:
    pairs = mapping or [("shoulder", "shoulder_motor"), ("elbow", "elbow_motor")]
    return ActionContract(
        policy_id="student",
        dimension=len(pairs),
        semantic="joint_position",
        joint_actuator_mapping=[
            ActionJointActuatorMap(joint=joint, actuator=actuator) for joint, actuator in pairs
        ],
        runtime_scale_range=runtime_scale_range,
        joint_target_limits=joint_target_limits,
    )


def _validate(task: TaskRevision, structure: dict[str, Any] | None = None):
    result = validate_task_against_model(task, structure or _structure())
    assert result.status == "valid", result.diagnostics
    return result


def _compat(
    prior: TaskRevision,
    target: TaskRevision,
    *,
    structure: dict[str, Any] | None = None,
    prior_field_dims: dict[str, dict[str, int]] | None = None,
    target_field_dims: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    shared = structure or _structure()
    prior_result = _validate(prior, shared)
    target_result = _validate(target, shared)
    return check_warm_start_task_compatibility(
        prior_task=prior,
        target_task=target,
        prior_field_dims=prior_field_dims or prior_result.observation_field_dims,
        target_field_dims=target_field_dims or target_result.observation_field_dims,
        prior_action_dim=prior_result.action_dim,
        target_action_dim=target_result.action_dim,
    )


def test_cross_revision_warm_start_accepts_reward_and_action_transform_changes() -> None:
    structure = _structure()
    prior = _arm_task(revision=1, content_sha256=SHA_A)
    target = _arm_task(
        revision=2,
        content_sha256=SHA_B,
        reward_weight=5.0,
        action_params={
            "runtime_scale_range": [0.88, 1.02],
            "joint_target_limits": {"shoulder": [-0.5, 0.5]},
        },
        action_contract=_action_contract(
            runtime_scale_range=[0.88, 1.02],
            joint_target_limits={"shoulder": [-0.5, 0.5]},
        ),
    )
    record = _compat(prior, target, structure=structure)
    assert record["task_revision_changed"] is True
    assert record["source_task_revision_id"] == prior.id
    assert record["target_task_revision_id"] == target.id
    assert record["observation_terms"] == {"actor": ["q", "qd"], "critic": ["q", "qd"]}
    assert record["action_joints"] == ["shoulder", "elbow"]
    differences = {item["field"]: item for item in record["action_transform_differences"]}
    assert set(differences) == {"runtime_scale_range", "joint_target_limits"}
    assert differences["runtime_scale_range"]["source"] is None
    assert differences["runtime_scale_range"]["target"] == [0.88, 1.02]
    assert differences["joint_target_limits"]["target"] == {"shoulder": [-0.5, 0.5]}


def test_cross_revision_warm_start_rejects_observation_term_name_order_and_scale() -> None:
    prior = _arm_task()
    structure = _structure()

    renamed = _arm_task(
        revision=2,
        student_fields=[
            _field("q_renamed", "joint_pos", {"joint_names": ["shoulder", "elbow"], "scale": 1.0}),
            _field("qd", "joint_vel", {"joint_names": ["shoulder", "elbow"], "scale": 1.0}),
        ],
    )
    with pytest.raises(WarmStartIncompatible, match=r"missing fields \['q'\], extra fields \['q_renamed'\]"):
        _compat(prior, renamed, structure=structure)

    reordered = _arm_task(
        revision=2,
        student_fields=[
            _field("qd", "joint_vel", {"joint_names": ["shoulder", "elbow"], "scale": 1.0}),
            _field("q", "joint_pos", {"joint_names": ["shoulder", "elbow"], "scale": 1.0}),
        ],
    )
    with pytest.raises(WarmStartIncompatible, match=r"field order changed.*\['q', 'qd'\] -> \['qd', 'q'\]"):
        _compat(prior, reordered, structure=structure)

    rescaled = _arm_task(
        revision=2,
        student_fields=[
            _field("q", "joint_pos", {"joint_names": ["shoulder", "elbow"], "scale": 2.0}),
            _field("qd", "joint_vel", {"joint_names": ["shoulder", "elbow"], "scale": 1.0}),
        ],
    )
    with pytest.raises(WarmStartIncompatible, match=r"field 'q'.*params differ for scale"):
        _compat(prior, rescaled, structure=structure)

    retyped = _arm_task(
        revision=2,
        student_fields=[
            _field("q", "joint_vel", {"joint_names": ["shoulder", "elbow"], "scale": 1.0}),
            _field("qd", "joint_vel", {"joint_names": ["shoulder", "elbow"], "scale": 1.0}),
        ],
    )
    with pytest.raises(WarmStartIncompatible, match=r"field 'q'.*component_type"):
        _compat(prior, retyped, structure=structure)


def test_cross_revision_warm_start_rejects_observation_dimension_and_history_mismatch() -> None:
    prior = _arm_task()
    structure = _structure()
    prior_result = _validate(prior, structure)
    target = _arm_task(revision=2)
    target_result = _validate(target, structure)

    # Simulate a resolved engine layout whose field width changed without a
    # visible param difference (e.g. wildcard expansion / sensor width).
    changed_dims = copy.deepcopy(prior_result.observation_field_dims)
    assert changed_dims is not None
    changed_dims["student"]["q"] = 3
    with pytest.raises(WarmStartIncompatible, match=r"field 'q'.*dimension 3 vs 2"):
        _compat(
            prior,
            target,
            structure=structure,
            prior_field_dims=changed_dims,
            target_field_dims=target_result.observation_field_dims,
        )

    # A lag/history the weights were trained with cannot silently change.
    delayed_fields = [
        _field("q", "joint_pos", {"joint_names": ["shoulder", "elbow"], "scale": 1.0}),
        _field(
            "qd",
            "joint_vel",
            {
                "joint_names": ["shoulder", "elbow"],
                "scale": 1.0,
                "delay": {"min_lag": 1, "max_lag": 1},
            },
        ),
    ]
    delayed_prior = _arm_task(student_fields=delayed_fields, critic_fields=[
        _field("q", "joint_pos", {"joint_names": ["shoulder", "elbow"], "scale": 1.0}),
        _field("qd", "joint_vel", {"joint_names": ["shoulder", "elbow"], "scale": 1.0}),
    ])
    undelayed_target = _arm_task(revision=2)
    with pytest.raises(WarmStartIncompatible, match=r"field 'qd'.*sensor history/error mismatch.*delay"):
        _compat(delayed_prior, undelayed_target, structure=structure)


def test_cross_revision_warm_start_rejects_action_joint_order_and_semantic_changes() -> None:
    prior = _arm_task()
    structure = _structure()

    reordered = _arm_task(
        revision=2,
        action_params={"actuator_names": ["elbow_motor", "shoulder_motor"]},
        action_contract=_action_contract(
            mapping=[("elbow", "elbow_motor"), ("shoulder", "shoulder_motor")]
        ),
    )
    with pytest.raises(WarmStartIncompatible, match=r"action joints/order.*shoulder.*elbow"):
        _compat(prior, reordered, structure=structure)

    rescaled = _arm_task(revision=2, action_params={"scale": 0.25})
    with pytest.raises(WarmStartIncompatible, match=r"action 'act'.*params differ for scale"):
        _compat(prior, rescaled, structure=structure)

    different_semantic = _arm_task(
        revision=2,
        action_contract=ActionContract(
            policy_id="student",
            dimension=2,
            semantic="joint_velocity",
            joint_actuator_mapping=[
                ActionJointActuatorMap(joint="shoulder", actuator="shoulder_motor"),
                ActionJointActuatorMap(joint="elbow", actuator="elbow_motor"),
            ],
        ),
    )
    with pytest.raises(WarmStartIncompatible, match=r"action semantic"):
        _compat(prior, different_semantic, structure=structure)


def _wait_status(client, run_id: str, wanted: str, attempts: int = 120) -> dict:  # type: ignore[no-untyped-def]
    body: dict = {}
    for _ in range(attempts):
        body = client.get(f"/api/v1/runs/{run_id}").json()
        if body["status"] == wanted:
            return body
        time.sleep(0.05)
    raise AssertionError(f"run {run_id} stayed {body.get('status')} instead of {wanted}")


def _create_experiment(client, ids: dict[str, Any], *, name: str, task_revision_id: str | None = None) -> dict:  # type: ignore[no-untyped-def]
    response = client.post(
        f"/api/v1/projects/{ids['project_id']}/experiments",
        json={
            "name": name,
            "model_revision_id": ids["model_revision_id"],
            "task_revision_id": task_revision_id or ids["task_revision_id"],
            "num_envs": 8,
            "max_iterations": 10,
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def _complete_smoke(client, experiment_id: str, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    _install_fake_worker(tmp_path, hold=False)
    smoke = client.post(f"/api/v1/experiments/{experiment_id}/runs", json={"kind": "smoke"})
    assert smoke.status_code == 201, smoke.text
    _wait_status(client, smoke.json()["id"], "completed")


def _seed_train_checkpoint(client, ids: dict[str, Any], tmp_path: Path):  # type: ignore[no-untyped-def]
    exp1 = _create_experiment(client, ids, name="warm-start-stage1")
    _complete_smoke(client, exp1["id"], tmp_path)
    _install_fake_worker(tmp_path, hold=True)
    train = client.post(f"/api/v1/experiments/{exp1['id']}/runs", json={"kind": "train"})
    assert train.status_code == 201, train.text
    train_body = train.json()
    for _ in range(120):
        metrics = client.get(f"/api/v1/runs/{train_body['id']}/metrics").json()
        if metrics["checkpoints"]:
            break
        time.sleep(0.05)
    client.post(f"/api/v1/runs/{train_body['id']}/stop")
    _wait_status(client, train_body["id"], "stopped")
    checkpoint = client.get(f"/api/v1/runs/{train_body['id']}/checkpoints").json()[0]
    return exp1, train_body, checkpoint


def _add_stage2_revision(
    client,  # type: ignore[no-untyped-def]
    ids: dict[str, Any],
    *,
    observations: list[TaskComponentRef] | None = None,
    actions: list[TaskComponentRef] | None = None,
    action_contracts: list[ActionContract] | None = None,
    reward_weight: float = 3.0,
    revision_number: int = 2,
) -> str:
    with session_scope(client.app.state.session_factory) as session:
        revision = Repository(session, TaskRevision).add(
            TaskRevision(
                task_id=ids["task_id"],
                revision_number=revision_number,
                parent_revision_id=ids["task_revision_id"],
                control_dt=0.02,
                decimation=4,
                observations=observations
                or [
                    TaskComponentRef(
                        name="q",
                        component_type="joint_pos",
                        params={"joint_names": ["hip"]},
                    )
                ],
                actions=actions
                or [
                    TaskComponentRef(
                        name="a",
                        component_type="joint_position",
                        params={
                            "actuator_names": ["hip_motor"],
                            "runtime_scale_range": [0.88, 1.02],
                            "joint_target_limits": {"hip": [-0.5, 0.5]},
                        },
                    )
                ],
                action_contracts=action_contracts or [],
                rewards=[
                    TaskComponentRef(
                        name="alive",
                        component_type="constant_reward",
                        params={"value": 2.0},
                        weight=reward_weight,
                    )
                ],
                terminations=[
                    TaskComponentRef(name="timeout", component_type="time_out", params={"max_episode_steps": 120})
                ],
                content_sha256=("d" if revision_number % 2 == 0 else "e") * 64,
                role_binding={
                    "base_body": "base",
                    "controlled_joints": ["hip"],
                    "actuators": ["hip_motor"],
                    "contact_bodies": [],
                    "pose_sensors": [],
                    "target_sites": [],
                },
            )
        )
        return revision.id


def test_api_cross_revision_warm_start_records_transform_differences(client, settings, tmp_path):  # type: ignore[no-untyped-def]
    from orbit_backend.training import service as training_service

    ids = _seed_model_and_task(client, settings.workspace)
    original = training_service.ExperimentService._build_engine_argv
    try:
        exp1, train1, checkpoint = _seed_train_checkpoint(client, ids, tmp_path)
        stage2_revision_id = _add_stage2_revision(client, ids)
        exp2 = _create_experiment(
            client, ids, name="warm-start-stage2", task_revision_id=stage2_revision_id
        )
        _complete_smoke(client, exp2["id"], tmp_path)
        _install_fake_worker(tmp_path, hold=False)
        warm = client.post(
            f"/api/v1/experiments/{exp2['id']}/runs",
            json={
                "kind": "train",
                "warm_start_checkpoint_id": checkpoint["id"],
                "parent_run_id": train1["id"],
            },
        )
        assert warm.status_code == 201, warm.text
        body = warm.json()
        assert body["spec_snapshot"]["load_mode"] == "warm_start"
        assert body["spec_snapshot"]["warm_start_checkpoint_id"] == checkpoint["id"]
        transfer = body["spec_snapshot"]["warm_start_transfer"]
        assert transfer["source_run_id"] == train1["id"]
        assert transfer["checkpoint_id"] == checkpoint["id"]
        assert transfer["source_task_revision_id"] == ids["task_revision_id"]
        assert transfer["target_task_revision_id"] == stage2_revision_id
        assert transfer["task_revision_changed"] is True
        differences = {item["field"]: item for item in transfer["action_transform_differences"]}
        assert set(differences) == {"runtime_scale_range", "joint_target_limits"}
        assert differences["runtime_scale_range"]["source"] is None
        assert differences["runtime_scale_range"]["target"] == [0.88, 1.02]
        _wait_status(client, body["id"], "completed")
        smoke_spec = Path(body["spec_snapshot"]["output_dir"]) / "smoke_spec.json"
        payload = json.loads(smoke_spec.read_text(encoding="utf-8"))
        assert payload["load_mode"] == "warm_start"
        assert payload["warm_start_checkpoint"]
        assert payload["task_revision"]["id"] == stage2_revision_id
        assert payload["task_revision"]["revision_number"] == 2
        # Resume keeps the strict same-revision requirement.
        resumed = client.post(
            f"/api/v1/experiments/{exp2['id']}/runs",
            json={
                "kind": "train",
                "resume_checkpoint_id": checkpoint["id"],
                "parent_run_id": train1["id"],
            },
        )
        assert resumed.status_code == 409
        assert "task_revision_id" in resumed.json()["error"]["message"]
        _ = exp1
    finally:
        training_service.ExperimentService._build_engine_argv = original  # type: ignore[method-assign]


def test_api_cross_revision_warm_start_rejects_semantic_differences(client, settings, tmp_path):  # type: ignore[no-untyped-def]
    from orbit_backend.training import service as training_service

    ids = _seed_model_and_task(client, settings.workspace)
    original = training_service.ExperimentService._build_engine_argv
    try:
        _exp1, train1, checkpoint = _seed_train_checkpoint(client, ids, tmp_path)
        cases = [
            (
                "rescaled-observation",
                {
                    "observations": [
                        TaskComponentRef(
                            name="q",
                            component_type="joint_pos",
                            params={"joint_names": ["hip"], "scale": 2.0},
                        )
                    ]
                },
                "field 'q' in actor contract: params differ for scale",
                2,
            ),
            (
                "renamed-observation",
                {
                    "observations": [
                        TaskComponentRef(
                            name="q_renamed",
                            component_type="joint_pos",
                            params={"joint_names": ["hip"]},
                        )
                    ]
                },
                "missing fields ['q'], extra fields ['q_renamed']",
                3,
            ),
            (
                "reordered-action",
                {
                    "actions": [
                        TaskComponentRef(
                            name="a",
                            component_type="joint_position",
                            params={"actuator_names": ["hip_motor"]},
                        )
                    ],
                    "action_contracts": [
                        ActionContract(
                            policy_id="student",
                            dimension=1,
                            semantic="joint_velocity",
                            joint_actuator_mapping=[
                                ActionJointActuatorMap(joint="hip", actuator="hip_motor")
                            ],
                        )
                    ],
                },
                "action semantic",
                4,
            ),
        ]
        for name, overrides, pattern, number in cases:
            revision_id = _add_stage2_revision(client, ids, revision_number=number, **overrides)
            experiment = _create_experiment(
                client, ids, name=name, task_revision_id=revision_id
            )
            rejected = client.post(
                f"/api/v1/experiments/{experiment['id']}/runs",
                json={
                    "kind": "smoke",
                    "warm_start_checkpoint_id": checkpoint["id"],
                    "parent_run_id": train1["id"],
                },
            )
            assert rejected.status_code == 409, rejected.text
            message = rejected.json()["error"]["message"]
            assert pattern in message, message
    finally:
        training_service.ExperimentService._build_engine_argv = original  # type: ignore[method-assign]

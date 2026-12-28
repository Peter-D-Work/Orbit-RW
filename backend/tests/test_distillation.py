"""CPU tests for multi-teacher distillation preflight and start fields (PET-113).

Must never import torch, mjlab, warp, or orbit_engine_mjlab.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from orbit_backend.cli import build_parser
from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import (
    ActionContract,
    AlgorithmProfile,
    Artifact,
    Checkpoint,
    ExperimentRun,
    ObservationContract,
    ObservationFieldMap,
    ObservationMapping,
    PolicyArtifact,
    ExperimentSpec,
    TaskRevision,
    TeacherStudentMapping,
)
from orbit_backend.mcp_server import TOOL_DEFINITIONS
from orbit_backend.training.orchestrator import LiveRunState
from orbit_backend.training.service import task_revision_snapshot
from test_ppo_profile import MINIMAL_MJCF, SHA, _seed_experiment

WEIGHTS_A = b"orbit-distill-teacher-a"
WEIGHTS_B = b"orbit-distill-teacher-b"


def _contract(
    *,
    contract_id: str,
    role: str,
    policy_id: str,
    fields: list[dict[str, Any]],
    dimension: int,
    mean: float = 0.0,
) -> dict[str, Any]:
    units = {"joint_pos": "rad", "joint_vel": "rad/s"}
    frames = {"joint_pos": "joint", "joint_vel": "joint"}
    return {
        "contract_id": contract_id,
        "role": role,
        "policy_id": policy_id,
        "fields": fields,
        "source": "robot_state",
        "timestep": "control_step",
        "units": {item["name"]: units[item["component_type"]] for item in fields},
        "frames": {item["name"]: frames[item["component_type"]] for item in fields},
        "declared_dimension": dimension,
        "normalization": {
            "mode": "independent",
            "mean": [mean] * dimension,
            "std": [1.0] * dimension,
            "count": 4,
        },
    }


def _action(policy_id: str, *, dimension: int = 1, semantic: str = "joint_position") -> dict[str, Any]:
    return {
        "policy_id": policy_id,
        "dimension": dimension,
        "semantic": semantic,
        "joint_actuator_mapping": [{"joint": "hip", "actuator": "hip_motor"}],
    }


def _mapping(mapping_id: str, teacher_id: str) -> dict[str, Any]:
    return {
        "mapping_id": mapping_id,
        "source_contract_id": teacher_id,
        "target_contract_id": "student",
        "source": "robot_state",
        "timestep": "control_step",
        "unit": "rad",
        "frame": "joint",
        "field_map": [{"source_field": "q", "target_field": "q"}],
        "normalization": "independent",
        "missing": "reject",
    }


def _rules(*, unknown_field: bool = False) -> dict[str, Any]:
    walk_field = "missing_field" if unknown_field else "q"
    return {
        "experts": [
            {
                "expert_id": "walk_teacher",
                "priority": 20,
                "observation_contract_id": "walk_teacher",
                "selection": {"type": "threshold", "field": walk_field, "op": "lt", "value": 10.0},
                "mask": {"type": "threshold", "field": "q", "op": "lt", "value": 10.0},
            },
            {
                "expert_id": "recovery_teacher",
                "priority": 10,
                "observation_contract_id": "recovery_teacher",
                "selection": {"type": "threshold", "field": "qd", "op": "gt", "value": -10.0},
                "mask": {"type": "threshold", "field": "qd", "op": "gt", "value": -10.0},
            },
        ],
        "no_match_policy": {"strategy": "none"},
    }


def _attach_hetero_task(client, task_revision_id: str, *, mappings: bool = True, timestep: str = "control_step") -> None:
    factory = client.app.state.session_factory
    student_fields = [{"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}}]
    walk_fields = [{"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}}]
    recovery_fields = [
        {"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}},
        {"name": "qd", "component_type": "joint_vel", "params": {"joint_names": ["hip"]}},
    ]
    walk_map = _mapping("map_walk", "walk_teacher")
    recovery_map = _mapping("map_recovery", "recovery_teacher")
    recovery_map["timestep"] = timestep
    with session_scope(factory) as session:
        task = Repository(session, TaskRevision).get(task_revision_id)
        assert task is not None
        Repository(session, TaskRevision).update(
            task_revision_id,
            observation_contracts=[
                ObservationContract.model_validate(
                    _contract(contract_id="student", role="student", policy_id="student", fields=student_fields, dimension=1)
                ).model_dump(mode="json"),
                ObservationContract.model_validate(
                    _contract(contract_id="critic", role="critic", policy_id="critic", fields=student_fields, dimension=1)
                ).model_dump(mode="json"),
                ObservationContract.model_validate(
                    _contract(
                        contract_id="walk_teacher",
                        role="teacher",
                        policy_id="walk_teacher",
                        fields=walk_fields,
                        dimension=1,
                        mean=0.1,
                    )
                ).model_dump(mode="json"),
                ObservationContract.model_validate(
                    _contract(
                        contract_id="recovery_teacher",
                        role="teacher",
                        policy_id="recovery_teacher",
                        fields=recovery_fields,
                        dimension=2,
                        mean=0.2,
                    )
                ).model_dump(mode="json"),
            ],
            observation_mappings=(
                [
                    ObservationMapping.model_validate(walk_map).model_dump(mode="json"),
                    ObservationMapping.model_validate(recovery_map).model_dump(mode="json"),
                ]
                if mappings
                else []
            ),
            action_contracts=[
                ActionContract.model_validate(_action("student")).model_dump(mode="json"),
                ActionContract.model_validate(_action("walk_teacher")).model_dump(mode="json"),
                ActionContract.model_validate(_action("recovery_teacher")).model_dump(mode="json"),
            ],
        )


def _seed_checkpoint(client, ids: dict[str, str], weights: bytes, iteration: int) -> str:
    digest = hashlib.sha256(weights).hexdigest()
    factory = client.app.state.session_factory
    store = client.app.state.artifact_store
    with session_scope(factory) as session:
        task = Repository(session, TaskRevision).get(ids["task_revision_id"])
        assert task is not None
        run = Repository(session, ExperimentRun).add(
            ExperimentRun(
                experiment_spec_id=ids["experiment_id"],
                kind="train",
                status="completed",
                spec_snapshot={
                    "project_id": ids["project_id"],
                    "model_revision_id": ids["model_revision_id"],
                    "task_revision_id": ids["task_revision_id"],
                    "task_revision": task_revision_snapshot(task),
                    "algorithm": {
                        "id": "ppo_default",
                        "algorithm": "rsl_rl_ppo",
                        "hyperparameters": {"learning_rate": 3e-4, "num_steps_per_env": 24, "clip_param": 0.2},
                    },
                },
                dependency_versions={},
                created_by="gui",
            )
        )
        relative = (
            f"{ids['project_id']}/experiments/{ids['experiment_id']}/runs/{run.id}/"
            f"checkpoints/model_{iteration}.pt"
        )
        stored = store.write_bytes_atomic(relative, weights)
        artifact = Repository(session, Artifact).add(
            Artifact(
                kind="checkpoint_pt",
                relative_path=relative,
                size_bytes=stored.size_bytes,
                sha256=stored.sha256,
                owner_type="run",
                owner_id=run.id,
            )
        )
        checkpoint = Repository(session, Checkpoint).add(
            Checkpoint(run_id=run.id, iteration=iteration, artifact_id=artifact.id, verified_finite=True)
        )
    assert stored.sha256 == digest
    return checkpoint.id


def _import_teacher(client, ids: dict[str, str], *, checkpoint_id: str, policy_id: str, contract: dict[str, Any], action: dict[str, Any] | None = None) -> dict[str, Any]:
    response = client.post(
        f"/api/v1/projects/{ids['project_id']}/teachers/import",
        json={
            "checkpoint_id": checkpoint_id,
            "name": policy_id,
            "observation_contract": contract,
            "action_contract": action or _action(policy_id),
            "normalization": contract["normalization"],
            "network_architecture": {
                "actor_hidden_dims": [32, 32],
                "critic_hidden_dims": [32, 32],
                "activation": "elu",
            },
        },
    )
    assert response.status_code == 201, response.text
    teacher = response.json()
    mapping = client.post(
        "/api/v1/teachers/mappings",
        json={
            "project_id": ids["project_id"],
            "teacher_artifact_id": teacher["id"],
            "student_observation_contract": _contract(
                contract_id="student",
                role="student",
                policy_id="student",
                fields=[{"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}}],
                dimension=1,
            ),
            "student_action_contract": _action("student"),
        },
    )
    assert mapping.status_code == 201, mapping.text
    return teacher


def _seed_distillation(client, *, mappings: bool = True, timestep: str = "control_step", teacher_action: dict[str, Any] | None = None, hyperparameters: dict[str, Any] | None = None) -> dict[str, Any]:
    ids = _seed_experiment(
        client,
        algorithm_profile=AlgorithmProfile(
            id=f"distill_{hashlib.sha256(os.urandom(8)).hexdigest()[:8]}",
            algorithm="distillation",
            hyperparameters={"distill_coef": 1.0, "bc_coef": 1.0, "learning_rate": 3e-4, **(hyperparameters or {})},
        ),
    )
    _attach_hetero_task(client, ids["task_revision_id"], mappings=mappings, timestep=timestep)
    walk_contract = _contract(
        contract_id="walk_teacher",
        role="teacher",
        policy_id="walk_teacher",
        fields=[{"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}}],
        dimension=1,
        mean=0.1,
    )
    recovery_contract = _contract(
        contract_id="recovery_teacher",
        role="teacher",
        policy_id="recovery_teacher",
        fields=[
            {"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}},
            {"name": "qd", "component_type": "joint_vel", "params": {"joint_names": ["hip"]}},
        ],
        dimension=2,
        mean=0.2,
    )
    walk_ckpt = _seed_checkpoint(client, ids, WEIGHTS_A, 4)
    walk = _import_teacher(
        client,
        ids,
        checkpoint_id=walk_ckpt,
        policy_id="walk_teacher",
        contract=walk_contract,
        action=teacher_action,
    )
    ids["walk_checkpoint_id"] = walk_ckpt
    recovery = _import_teacher(
        client,
        ids,
        checkpoint_id=_seed_checkpoint(client, ids, WEIGHTS_B, 5),
        policy_id="recovery_teacher",
        contract=recovery_contract,
        action=teacher_action,
    )
    ids["walk_teacher_id"] = walk["id"]
    ids["recovery_teacher_id"] = recovery["id"]
    ids["teachers"] = [
        {"expert_id": "walk_teacher", "policy_artifact_id": walk["id"]},
        {"expert_id": "recovery_teacher", "policy_artifact_id": recovery["id"]},
    ]
    return ids


def _start(client, ids: dict[str, Any], monkeypatch, body: dict[str, Any]) -> tuple[dict[str, Any], list[Any]]:
    started: list[Any] = []
    monkeypatch.setattr(
        client.app.state.training_orchestrator,
        "start_process",
        lambda **kwargs: started.append(kwargs),
    )
    resp = client.post(f"/api/v1/experiments/{ids['experiment_id']}/runs", json=body)
    assert resp.status_code == 201, resp.text
    return resp.json(), started


def test_preflight_modules_do_not_import_gpu_libraries() -> None:
    banned = {"torch", "mjlab", "warp", "orbit_engine_mjlab"}
    assert not (banned & set(sys.modules))


def test_two_hetero_teachers_pass_preflight_and_snapshot_lineage_inputs(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        before = Repository(session, TaskRevision).get(ids["task_revision_id"])
        assert before is not None
        content_hash = before.content_sha256
    run, started = _start(
        client,
        ids,
        monkeypatch,
        {
            "kind": "smoke",
            "created_by": "gui",
            "teachers": ids["teachers"],
            "expert_rule_config": _rules(),
        },
    )
    assert run["status"] != "failed", run["spec_snapshot"]
    assert started
    snapshot = run["spec_snapshot"]
    assert snapshot["expert_rule_config"]["experts"][0]["expert_id"] == "walk_teacher"
    assert {item["policy_artifact_id"] for item in snapshot["teachers"]} == {
        ids["walk_teacher_id"],
        ids["recovery_teacher_id"],
    }
    assert snapshot["teachers"][0]["normalization"]["mean"] != snapshot["teachers"][1]["normalization"]["mean"]
    assert snapshot["teacher_student_mappings"]
    assert snapshot["observation_mappings"]
    assert snapshot["warm_start_checkpoint_id"] is None
    assert snapshot["distillation_lineage_path"].endswith("distillation_lineage.json")
    run_output = Path(snapshot["output_dir"])
    for teacher in snapshot["teachers"]:
        copied = Path(teacher["checkpoint_path"])
        original = client.app.state.artifact_store.resolve(teacher["checkpoint_relative_path"])
        assert copied.is_relative_to(run_output / "teachers")
        assert hashlib.sha256(copied.read_bytes()).hexdigest() == teacher["file_hash"]
        assert hashlib.sha256(original.read_bytes()).hexdigest() == teacher["file_hash"]
    smoke_spec = json.loads((run_output / "smoke_spec.json").read_text(encoding="utf-8"))
    assert smoke_spec["teachers"]
    assert smoke_spec["expert_rule_config"]
    assert smoke_spec["teacher_student_mappings"]
    assert smoke_spec["observation_mappings"]
    assert smoke_spec["student_observation_contract"]["role"] == "student"
    assert smoke_spec["warm_start_checkpoint_id"] is None
    assert smoke_spec["distillation_lineage_path"] == snapshot["distillation_lineage_path"]
    with session_scope(factory) as session:
        after = Repository(session, TaskRevision).get(ids["task_revision_id"])
        assert after is not None
        assert after.content_sha256 == content_hash
        assert "expert_rule_config" not in after.model_dump()


def test_missing_teachers_or_rules_reject_without_launch(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    run, started = _start(client, ids, monkeypatch, {"kind": "smoke", "created_by": "gui"})
    assert run["status"] == "failed"
    assert run["spec_snapshot"]["error"]["code"] == "DISTILLATION_TEACHERS_REQUIRED"
    assert started == []

    run, started = _start(
        client,
        ids,
        monkeypatch,
        {"kind": "smoke", "created_by": "gui", "teachers": ids["teachers"]},
    )
    assert run["spec_snapshot"]["error"]["code"] == "EXPERT_RULE_INVALID_CONFIG"
    assert started == []

    run, started = _start(
        client,
        ids,
        monkeypatch,
        {
            "kind": "smoke",
            "created_by": "gui",
            "teachers": ids["teachers"][:1],
            "expert_rule_config": _rules(),
        },
    )
    assert run["spec_snapshot"]["error"]["code"] == "DISTILLATION_TEACHERS_REQUIRED"
    assert started == []


def test_missing_mapping_timestep_and_unknown_rule_field_reject(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client, mappings=False)
    run, started = _start(
        client,
        ids,
        monkeypatch,
        {"kind": "smoke", "created_by": "gui", "teachers": ids["teachers"], "expert_rule_config": _rules()},
    )
    assert run["status"] == "failed"
    assert run["spec_snapshot"]["error"]["code"] == "OBS_MAPPING_MISSING_FIELD"
    assert started == []

    ids = _seed_distillation(client, timestep="physics_step")
    run, started = _start(
        client,
        ids,
        monkeypatch,
        {"kind": "smoke", "created_by": "gui", "teachers": ids["teachers"], "expert_rule_config": _rules()},
    )
    assert run["status"] == "failed"
    assert run["spec_snapshot"]["error"]["code"] == "TASK_INVALID"
    assert "OBS_MAPPING_TIMESTEP_MISMATCH" in run["spec_snapshot"]["error"]["message"]
    assert started == []

    ids = _seed_distillation(client)
    run, started = _start(
        client,
        ids,
        monkeypatch,
        {
            "kind": "smoke",
            "created_by": "gui",
            "teachers": ids["teachers"],
            "expert_rule_config": _rules(unknown_field=True),
        },
    )
    assert run["status"] == "failed"
    assert run["spec_snapshot"]["error"]["code"] == "EXPERT_RULE_UNKNOWN_FIELD"
    assert started == []


def test_missing_student_mapping_teacher_obs_mismatch_and_unfrozen_teacher_reject(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        mappings = Repository(session, TeacherStudentMapping).find(
            project_id=ids["project_id"],
            teacher_artifact_id=ids["walk_teacher_id"],
        )
        assert mappings
        for row in mappings:
            Repository(session, TeacherStudentMapping).delete(row.id)
    run, started = _start(
        client,
        ids,
        monkeypatch,
        {"kind": "smoke", "created_by": "gui", "teachers": ids["teachers"], "expert_rule_config": _rules()},
    )
    assert run["spec_snapshot"]["error"]["code"] == "TEACHER_MAPPING_MISSING"
    assert started == []

    ids = _seed_distillation(client)
    with session_scope(factory) as session:
        teacher = Repository(session, PolicyArtifact).get(ids["recovery_teacher_id"])
        assert teacher is not None
        broken = dict(teacher.observation_contract)
        broken["fields"] = list(reversed(broken["fields"]))
        Repository(session, PolicyArtifact).update(teacher.id, observation_contract=broken)
    run, started = _start(
        client,
        ids,
        monkeypatch,
        {"kind": "smoke", "created_by": "gui", "teachers": ids["teachers"], "expert_rule_config": _rules()},
    )
    assert run["spec_snapshot"]["error"]["code"] == "OBS_MAPPING_INCOMPATIBLE"
    assert started == []

    ids = _seed_distillation(client)
    with session_scope(factory) as session:
        Repository(session, PolicyArtifact).update(ids["walk_teacher_id"], frozen=False)
    run, started = _start(
        client,
        ids,
        monkeypatch,
        {"kind": "smoke", "created_by": "gui", "teachers": ids["teachers"], "expert_rule_config": _rules()},
    )
    assert run["spec_snapshot"]["error"]["code"] == "TEACHER_NOT_FROZEN"
    assert started == []


@pytest.mark.parametrize("mutation", ["dimension", "semantic", "joint_actuator_mapping"])
def test_action_contract_mismatch_rejects_before_launch(client, monkeypatch, mutation) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        teacher = Repository(session, PolicyArtifact).get(ids["walk_teacher_id"])
        assert teacher is not None
        broken = dict(teacher.action_contract)
        if mutation == "dimension":
            broken["dimension"] = 2
        elif mutation == "semantic":
            broken["semantic"] = "joint_torque"
        else:
            broken["joint_actuator_mapping"] = [{"joint": "hip", "actuator": "other_motor"}]
        Repository(session, PolicyArtifact).update(teacher.id, action_contract=broken)
    run, started = _start(
        client,
        ids,
        monkeypatch,
        {"kind": "smoke", "created_by": "gui", "teachers": ids["teachers"], "expert_rule_config": _rules()},
    )
    assert run["status"] == "failed"
    assert run["spec_snapshot"]["error"]["code"] == "ACTION_CONTRACT_MISMATCH"
    assert started == []


def test_ppo_rejects_distillation_start_fields(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ppo = _seed_experiment(
        client,
        algorithm_profile=AlgorithmProfile(
            id="ppo_with_distill_fields",
            algorithm="rsl_rl_ppo",
            hyperparameters={"learning_rate": 3e-4},
        ),
    )
    run, started = _start(
        client,
        ppo,
        monkeypatch,
        {
            "kind": "smoke",
            "created_by": "gui",
            "teachers": [{"expert_id": "walk_teacher", "policy_artifact_id": "par_x"}],
        },
    )
    assert run["status"] == "failed"
    assert run["spec_snapshot"]["error"]["code"] == "UNSUPPORTED_BY_ENGINE"
    assert started == []


def test_resume_from_non_distillation_run_and_teacher_warm_start_are_rejected(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    student_ckpt = _seed_checkpoint(client, ids, b"student-weights", 6)
    run, started = _start(
        client,
        ids,
        monkeypatch,
        {
            "kind": "smoke",
            "created_by": "gui",
            "teachers": ids["teachers"],
            "expert_rule_config": _rules(),
            "resume_checkpoint_id": student_ckpt,
        },
    )
    assert run["status"] == "failed"
    assert run["spec_snapshot"]["error"]["code"] == "INVALID_CHECKPOINT"
    assert started == []

    started = []
    monkeypatch.setattr(
        client.app.state.training_orchestrator,
        "start_process",
        lambda **kwargs: started.append(kwargs),
    )
    rejected = client.post(
        f"/api/v1/experiments/{ids['experiment_id']}/runs",
        json={
            "kind": "smoke",
            "created_by": "gui",
            "teachers": ids["teachers"],
            "expert_rule_config": _rules(),
            "warm_start_checkpoint_id": ids["walk_checkpoint_id"],
        },
    )
    assert rejected.status_code == 409, rejected.text
    assert rejected.json()["error"]["code"] == "INVALID_TRANSITION"
    assert started == []

    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        checkpoint = Repository(session, Checkpoint).get(student_ckpt)
        assert checkpoint is not None
        Repository(session, ExperimentRun).update(checkpoint.run_id, status="failed")
        source_run_id = checkpoint.run_id
    resumed = client.post(
        f"/api/v1/runs/{source_run_id}/resume",
        json={"created_by": "gui"},
    )
    assert resumed.status_code == 200, resumed.text
    resumed_run = resumed.json()
    assert resumed_run["status"] == "failed"
    assert resumed_run["spec_snapshot"]["error"]["code"] == "INVALID_CHECKPOINT"
    assert started == []


def test_student_warm_start_carries_only_student_weights(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    student_weights = b"student-warm-start-weights"
    student_ckpt = _seed_checkpoint(client, ids, student_weights, 6)
    run, started = _start(
        client,
        ids,
        monkeypatch,
        {
            "kind": "smoke",
            "created_by": "gui",
            "teachers": ids["teachers"],
            "expert_rule_config": _rules(),
            "warm_start_checkpoint_id": student_ckpt,
        },
    )
    assert run["status"] != "failed", run["spec_snapshot"]
    assert started
    snapshot = run["spec_snapshot"]
    assert snapshot["warm_start_checkpoint_id"] == student_ckpt
    assert snapshot["load_mode"] == "warm_start"
    assert "resume_checkpoint_path" not in snapshot
    smoke_spec = json.loads((Path(snapshot["output_dir"]) / "smoke_spec.json").read_text(encoding="utf-8"))
    assert smoke_spec["load_mode"] == "warm_start"
    assert smoke_spec["resume_checkpoint"] is None
    assert smoke_spec["warm_start_checkpoint_id"] == student_ckpt
    assert Path(smoke_spec["warm_start_checkpoint"]).read_bytes() == student_weights


def test_distilled_checkpoint_uses_existing_evaluation_and_export_entries(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from test_evaluation_protocol import _protocol_body

    from orbit_backend.evaluation import service as evaluation_service

    ids = _seed_distillation(client)
    checkpoint_id = _seed_checkpoint(client, ids, b"distilled-student-weights", 5)
    factory = client.app.state.session_factory
    distilled_algorithm = {
        "id": "distillation_default",
        "algorithm": "distillation",
        "hyperparameters": {
            "learning_rate": 3e-4,
            "actor_hidden_dims": [32, 32],
            "distill_coef": 1.0,
            "bc_coef": 0.5,
        },
    }
    inference_algorithm = {
        "id": "distillation_default",
        "algorithm": "rsl_rl_ppo",
        "hyperparameters": {
            "learning_rate": 3e-4,
            "actor_hidden_dims": [32, 32],
        },
    }
    with session_scope(factory) as session:
        checkpoint = Repository(session, Checkpoint).get(checkpoint_id)
        assert checkpoint is not None
        source_run = Repository(session, ExperimentRun).get(checkpoint.run_id)
        assert source_run is not None
        snapshot = dict(source_run.spec_snapshot)
        snapshot["algorithm"] = distilled_algorithm
        Repository(session, ExperimentRun).update(source_run.id, spec_snapshot=snapshot)

    jobs: list[dict[str, Any]] = []
    orchestrator = client.app.state.evaluation_orchestrator
    monkeypatch.setattr(orchestrator, "start_job", lambda **kwargs: jobs.append(kwargs))
    monkeypatch.setattr(
        evaluation_service.EvaluationService,
        "_build_engine_argv",
        lambda self, *, module, spec_path, output_dir: ["true"],
    )

    evaluated = client.post(
        f"/api/v1/checkpoints/{checkpoint_id}/evaluations",
        json={"num_episodes": 1, "seed": 3, "max_steps": 8, "prefer_gpu": False, "record_video": False},
    )
    assert evaluated.status_code == 201, evaluated.text
    assert jobs[-1]["kind"] == "evaluation"
    eval_spec = json.loads((Path(jobs[-1]["output_dir"]) / "eval_spec.json").read_text(encoding="utf-8"))
    assert eval_spec["algorithm"] == inference_algorithm
    assert eval_spec["policy_id"] == "student"
    assert "protocol" not in eval_spec

    exported = client.post(
        f"/api/v1/checkpoints/{checkpoint_id}/exports",
        json={"prefer_gpu": False},
    )
    assert exported.status_code == 201, exported.text
    export_job = next(item for item in reversed(jobs) if item["kind"] == "export")
    export_spec = json.loads((Path(export_job["output_dir"]) / "export_spec.json").read_text(encoding="utf-8"))
    assert export_spec["algorithm"] == inference_algorithm
    assert export_spec["policy_id"] == "student"

    protocol = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(ids),
    )
    assert protocol.status_code == 201, protocol.text
    protocol_eval = client.post(
        f"/api/v1/evaluation-protocols/{protocol.json()['id']}/evaluations",
        json={"checkpoint_id": checkpoint_id, "prefer_gpu": False},
    )
    assert protocol_eval.status_code == 201, protocol_eval.text
    protocol_job = jobs[-1]
    protocol_spec = json.loads((Path(protocol_job["output_dir"]) / "eval_spec.json").read_text(encoding="utf-8"))
    assert protocol_spec["algorithm"] == inference_algorithm
    assert protocol_spec["policy_id"] == "student"
    assert protocol_spec["observation_group"] == "actor"
    assert protocol_spec["protocol"]["id"] == protocol.json()["id"]


def test_mcp_high_cost_distillation_stays_pending_until_human_approval(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        spec = Repository(session, ExperimentSpec).get(ids["experiment_id"])
        assert spec is not None
        Repository(session, ExperimentSpec).update(spec.id, num_envs=128, max_iterations=64)
        Repository(session, ExperimentRun).add(
            ExperimentRun(
                experiment_spec_id=ids["experiment_id"],
                kind="smoke",
                status="completed",
                spec_snapshot={"project_id": ids["project_id"]},
                dependency_versions={},
                created_by="mcp",
            )
        )
    started: list[dict[str, Any]] = []
    monkeypatch.setattr(
        client.app.state.training_orchestrator,
        "start_process",
        lambda **kwargs: started.append(kwargs),
    )
    response = client.post(
        f"/api/v1/experiments/{ids['experiment_id']}/runs",
        headers={"X-Orbit-Actor": "mcp"},
        json={
            "kind": "train",
            "created_by": "mcp",
            "teachers": ids["teachers"],
            "expert_rule_config": _rules(),
        },
    )
    assert response.status_code == 201, response.text
    pending = response.json()
    assert pending["status"] == "pending_approval"
    assert pending["created_by"] == "mcp"
    assert pending["spec_snapshot"]["teacher_student_mappings"]
    assert pending["spec_snapshot"]["observation_mappings"]
    assert pending["spec_snapshot"]["expert_rule_config"]["experts"]
    assert started == []

    with session_scope(factory) as session:
        stored = Repository(session, ExperimentRun).get(pending["id"])
        assert stored is not None
        token = stored.spec_snapshot["_approval"]["token"]

    denied = client.post(
        f"/api/v1/runs/{pending['id']}/approve",
        headers={"X-Orbit-Actor": "mcp"},
        json={"actor": "mcp", "approval_token": token},
    )
    assert denied.status_code == 403
    assert denied.json()["error"]["code"] == "APPROVAL_FORBIDDEN"
    assert started == []

    approved = client.post(
        f"/api/v1/runs/{pending['id']}/approve",
        json={"actor": "gui", "approval_token": token, "comment": "approved"},
    )
    assert approved.status_code == 200, approved.text
    body = approved.json()
    assert body["status"] in {"starting", "running", "completed"}
    assert started
    smoke_spec = json.loads((Path(body["spec_snapshot"]["output_dir"]) / "smoke_spec.json").read_text(encoding="utf-8"))
    assert smoke_spec["teachers"]
    assert smoke_spec["expert_rule_config"]["experts"]
    assert smoke_spec["teacher_student_mappings"]


def test_orchestrator_enriches_lineage_with_student_checkpoint_id_and_weight_hash(client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    checkpoint_id = _seed_checkpoint(client, ids, b"distilled-lineage-weights", 5)
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        checkpoint = Repository(session, Checkpoint).get(checkpoint_id)
        assert checkpoint is not None
        artifact = Repository(session, Artifact).get(checkpoint.artifact_id)
        assert artifact is not None
        run_id = checkpoint.run_id
        expected_sha = artifact.sha256
        artifact_path = client.app.state.artifact_store.resolve(artifact.relative_path)
    lineage_path = tmp_path / "distillation_lineage.json"
    lineage_path.write_text(
        json.dumps({"student_checkpoint_id": None, "student_checkpoint_sha256": "pending"}),
        encoding="utf-8",
    )
    state = LiveRunState(run_id=run_id, status="completed", output_dir=tmp_path)
    client.app.state.training_orchestrator._enrich_distillation_lineage(run_id, state)
    enriched = json.loads(lineage_path.read_text(encoding="utf-8"))
    assert enriched["student_checkpoint_id"] == checkpoint_id
    assert enriched["student_checkpoint_sha256"] == expected_sha
    assert Path(enriched["student_checkpoint_path"]) == artifact_path
    assert hashlib.sha256(artifact_path.read_bytes()).hexdigest() == expected_sha


def test_cli_mcp_and_seed_share_distillation_start_fields(client) -> None:  # type: ignore[no-untyped-def]
    profiles = client.get("/api/v1/algorithm-profiles").json()["profiles"]
    distill = next(item for item in profiles if item["id"] == "distillation_default")
    assert distill["algorithm"] == "distillation"
    assert distill["hyperparameters"]["distill_coef"] > 0
    parser = build_parser()
    smoke = parser.parse_args(
        [
            "run-smoke-test",
            "--experiment-id",
            "exp_x",
            "--teachers",
            "[]",
            "--expert-rule-config",
            "{}",
            "--warm-start-checkpoint-id",
            "ckpt_x",
        ]
    )
    assert smoke.teachers == "[]"
    assert smoke.expert_rule_config == "{}"
    assert smoke.warm_start_checkpoint_id == "ckpt_x"
    smoke_with_resume = parser.parse_args(
        [
            "run-smoke-test",
            "--experiment-id",
            "exp_x",
            "--resume-checkpoint-id",
            "ckpt_resume",
            "--teachers",
            "[]",
            "--expert-rule-config",
            "{}",
        ]
    )
    assert smoke_with_resume.resume_checkpoint_id == "ckpt_resume"
    train = parser.parse_args(
        [
            "start-training",
            "--experiment-id",
            "exp_x",
            "--warm-start-checkpoint-id",
            "ckpt_x",
            "--teachers",
            "[]",
            "--expert-rule-config",
            "{}",
        ]
    )
    assert train.warm_start_checkpoint_id == "ckpt_x"
    tools = {item["name"]: item for item in TOOL_DEFINITIONS}
    for name in ("run_smoke_test", "start_training"):
        props = tools[name]["inputSchema"]["properties"]
        assert "teachers" in props
        assert "expert_rule_config" in props
        assert "warm_start_checkpoint_id" in props
        assert "resume_checkpoint_id" in props

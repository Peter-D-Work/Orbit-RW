"""CPU tests: ORW-67 teacher_fold warm start preflight (control plane only).

Must never import torch, mjlab, warp, or orbit_engine_mjlab.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import (
    ActionContract,
    AlgorithmProfile,
    ObservationContract,
    ObservationMapping,
    PolicyArtifact,
    TaskComponentRef,
    TaskRevision,
)
from test_distillation import WEIGHTS_A, WEIGHTS_B, _action, _rules, _seed_checkpoint, _start
from test_ppo_profile import _seed_experiment


def _field(name: str, component_type: str, params: dict[str, Any]) -> dict[str, Any]:
    return {"name": name, "component_type": component_type, "params": dict(params)}


def _normalization(mode: str, *, dimension: int, mean: float = 0.0) -> dict[str, Any]:
    if mode == "none":
        return {"mode": "none", "mean": [], "std": [], "count": 0}
    return {"mode": "independent", "mean": [mean] * dimension, "std": [1.0] * dimension, "count": 4}


def _contract(
    contract_id: str,
    role: str,
    policy_id: str,
    fields: list[dict[str, Any]],
    dimension: int,
    *,
    normalization: dict[str, Any],
    timestep: str = "control_step",
) -> dict[str, Any]:
    names = [item["name"] for item in fields]
    payload = {
        "contract_id": contract_id,
        "role": role,
        "policy_id": policy_id,
        "fields": fields,
        "source": "robot_state",
        "timestep": timestep,
        "units": {name: "1" for name in names},
        "frames": {name: "body" for name in names},
        "normalization": dict(normalization),
        "declared_dimension": dimension,
    }
    return ObservationContract.model_validate(payload).model_dump(mode="json")


def _mapping(
    mapping_id: str,
    teacher_id: str,
    field_map: list[dict[str, str]],
) -> dict[str, Any]:
    payload = {
        "mapping_id": mapping_id,
        "source_contract_id": teacher_id,
        "target_contract_id": "student",
        "source": "robot_state",
        "timestep": "control_step",
        "unit": "per_field",
        "frame": "per_field",
        "field_map": field_map,
        "normalization": "independent",
        "missing": "reject",
    }
    return ObservationMapping.model_validate(payload).model_dump(mode="json")


def _import_teacher(
    client,  # type: ignore[no-untyped-def]
    ids: dict[str, Any],
    *,
    checkpoint_id: str,
    policy_id: str,
    contract: dict[str, Any],
    student_contract: dict[str, Any],
) -> dict[str, Any]:
    response = client.post(
        f"/api/v1/projects/{ids['project_id']}/teachers/import",
        json={
            "checkpoint_id": checkpoint_id,
            "name": policy_id,
            "observation_contract": contract,
            "action_contract": _action(policy_id),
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
            "student_observation_contract": student_contract,
            "student_action_contract": _action("student"),
        },
    )
    assert mapping.status_code == 201, mapping.text
    return teacher


def _seed_fold(
    client,  # type: ignore[no-untyped-def]
    *,
    warm_start: str | None = "teacher_fold",
    extra_hyperparameters: dict[str, Any] | None = None,
    student_normalization_mode: str = "none",
    aux_component_type: str = "vector_commands",
    aux_params: dict[str, Any] | None = None,
    aux_width: int = 3,
    command_params: dict[str, Any] | None = None,
    mapping_field_map: list[dict[str, str]] | None = None,
    include_aux: bool = True,
) -> dict[str, Any]:
    hyperparameters: dict[str, Any] = {
        "distill_coef": 1.0,
        "bc_coef": 1.0,
        "learning_rate": 3e-4,
        "actor_hidden_dims": [32, 32],
        "critic_hidden_dims": [32, 32],
        "activation": "elu",
    }
    if warm_start is not None:
        hyperparameters["warm_start"] = warm_start
    if extra_hyperparameters:
        hyperparameters.update(extra_hyperparameters)
    ids = _seed_experiment(
        client,
        algorithm_profile=AlgorithmProfile(
            id=f"distill_fold_{hashlib.sha256(os.urandom(8)).hexdigest()[:8]}",
            algorithm="distillation",
            hyperparameters=hyperparameters,
        ),
    )
    q = _field("q", "joint_pos", {"joint_names": ["hip"]})
    qd = _field("qd", "joint_vel", {"joint_names": ["hip"]})
    aux_entry = _field(
        "aux_a",
        aux_component_type,
        aux_params if aux_params is not None else {"command_name": "aux_a"},
    )
    student_fields = [q, qd]
    walk_fields = [q, qd] + ([aux_entry] if include_aux else [])
    recovery_fields = [q, qd]
    student_contract = _contract(
        "student",
        "student",
        "student",
        student_fields,
        2,
        normalization=_normalization(student_normalization_mode, dimension=2),
    )
    critic_contract = _contract(
        "critic",
        "critic",
        "critic",
        student_fields,
        2,
        normalization=_normalization("none", dimension=2),
    )
    walk_contract = _contract(
        "walk_teacher",
        "teacher",
        "walk_teacher",
        walk_fields,
        2 + (aux_width if include_aux else 0),
        normalization=_normalization("independent", dimension=2 + (aux_width if include_aux else 0), mean=0.1),
    )
    recovery_contract = _contract(
        "recovery_teacher",
        "teacher",
        "recovery_teacher",
        recovery_fields,
        2,
        normalization=_normalization("independent", dimension=2, mean=0.2),
    )
    default_field_map = [
        {"source_field": "q", "target_field": "q"},
        {"source_field": "qd", "target_field": "qd"},
    ]
    walk_map = _mapping("map_walk", "walk_teacher", mapping_field_map or default_field_map)
    recovery_map = _mapping("map_recovery", "recovery_teacher", default_field_map)
    command = TaskComponentRef(
        name="aux_a",
        component_type="uniform_vector",
        params=command_params
        if command_params is not None
        else {"dimension": aux_width, "low": [0.0] * aux_width, "high": [0.0] * aux_width},
    )
    action_student = ActionContract.model_validate(_action("student"))
    action_walk = ActionContract.model_validate(_action("walk_teacher"))
    action_recovery = ActionContract.model_validate(_action("recovery_teacher"))
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        Repository(session, TaskRevision).update(
            ids["task_revision_id"],
            observations=[item.model_dump(mode="json") for item in (TaskComponentRef.model_validate(q), TaskComponentRef.model_validate(qd))],
            commands=[command.model_dump(mode="json")],
            observation_contracts=[
                student_contract,
                critic_contract,
                walk_contract,
                recovery_contract,
            ],
            observation_mappings=[walk_map, recovery_map],
            action_contracts=[
                action_student.model_dump(mode="json"),
                action_walk.model_dump(mode="json"),
                action_recovery.model_dump(mode="json"),
            ],
        )

    walk_ckpt = _seed_checkpoint(client, ids, WEIGHTS_A, 4)
    recovery_ckpt = _seed_checkpoint(client, ids, WEIGHTS_B, 5)
    walk = _import_teacher(
        client,
        ids,
        checkpoint_id=walk_ckpt,
        policy_id="walk_teacher",
        contract=walk_contract,
        student_contract=student_contract,
    )
    recovery = _import_teacher(
        client,
        ids,
        checkpoint_id=recovery_ckpt,
        policy_id="recovery_teacher",
        contract=recovery_contract,
        student_contract=student_contract,
    )
    ids.update(
        {
            "walk_checkpoint_id": walk_ckpt,
            "recovery_checkpoint_id": recovery_ckpt,
            "walk_teacher_id": walk["id"],
            "recovery_teacher_id": recovery["id"],
            "teachers": [
                {"expert_id": "walk_teacher", "policy_artifact_id": walk["id"]},
                {"expert_id": "recovery_teacher", "policy_artifact_id": recovery["id"]},
            ],
        }
    )
    return ids


def _body(ids: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "kind": "smoke",
        "created_by": "gui",
        "teachers": ids["teachers"],
        "expert_rule_config": _rules(),
        **extra,
    }


def test_teacher_fold_passes_preflight_and_freezes_mapping_metadata(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_fold(client)
    store = client.app.state.artifact_store
    with session_scope(client.app.state.session_factory) as session:
        artifact = Repository(session, PolicyArtifact).get(ids["walk_teacher_id"])
        assert artifact is not None
        source = store.resolve(artifact.checkpoint_relative_path)
    before = hashlib.sha256(source.read_bytes()).hexdigest()

    run, started = _start(
        client,
        ids,
        monkeypatch,
        _body(ids, warm_start_teacher_artifact_id=ids["walk_teacher_id"]),
    )
    assert run["status"] != "failed", run["spec_snapshot"]
    assert started
    snapshot = run["spec_snapshot"]
    assert snapshot["load_mode"] == "warm_start"
    assert snapshot["algorithm"]["hyperparameters"]["warm_start"] == "teacher_fold"
    warm = snapshot["warm_start_teacher"]
    assert warm["policy_artifact_id"] == ids["walk_teacher_id"]
    assert warm["observation_contract"]["contract_id"] == "walk_teacher"
    assert warm["normalization"]["mode"] == "independent"
    assert len(warm["normalization"]["mean"]) == 5
    assert warm["network_architecture"]["actor_hidden_dims"] == [32, 32]
    assert warm["policy_id"] == "walk_teacher"
    output_dir = Path(snapshot["output_dir"])
    copied = Path(warm["checkpoint_path"])
    assert copied.is_relative_to(output_dir / "warm_start_teacher")
    assert copied.read_bytes() == WEIGHTS_A
    smoke_spec = json.loads((output_dir / "smoke_spec.json").read_text(encoding="utf-8"))
    assert smoke_spec["algorithm"]["hyperparameters"]["warm_start"] == "teacher_fold"
    for key in ("observation_contract", "normalization", "network_architecture", "policy_id"):
        assert smoke_spec["warm_start_teacher"][key] == warm[key]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    assert hashlib.sha256(copied.read_bytes()).hexdigest() == before


def test_legacy_warm_start_without_flag_still_rejects_dimension_mismatch(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_fold(client, warm_start=None)
    run, started = _start(client, ids, monkeypatch, _body(ids, warm_start_teacher_artifact_id=ids["walk_teacher_id"]))
    assert run["status"] == "failed"
    assert started == []
    error = run["spec_snapshot"]["error"]
    assert error["code"] == "WARM_START_TEACHER_INCOMPATIBLE"
    assert "observation dimension" in error["message"]
    assert "warm_start" not in run["spec_snapshot"]["algorithm"]["hyperparameters"]


def test_teacher_fold_requires_warm_start_teacher_artifact_id(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_fold(client)
    run, started = _start(client, ids, monkeypatch, _body(ids))
    assert run["status"] == "failed"
    assert started == []
    error = run["spec_snapshot"]["error"]
    assert error["code"] == "WARM_START_TEACHER_INCOMPATIBLE"
    assert error["target"] == "warm_start_teacher_artifact_id"


def test_teacher_fold_rejects_active_student_normalization(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_fold(client, student_normalization_mode="independent")
    run, started = _start(client, ids, monkeypatch, _body(ids, warm_start_teacher_artifact_id=ids["walk_teacher_id"]))
    assert run["status"] == "failed"
    assert started == []
    error = run["spec_snapshot"]["error"]
    assert error["code"] == "WARM_START_NORMALIZATION_UNSUPPORTED"
    assert error["target"] == "observation_contracts.student.normalization.mode"


def test_teacher_fold_rejects_student_obs_normalization(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_fold(client, extra_hyperparameters={"obs_normalization": True})
    run, started = _start(client, ids, monkeypatch, _body(ids, warm_start_teacher_artifact_id=ids["walk_teacher_id"]))
    assert run["status"] == "failed"
    assert started == []
    error = run["spec_snapshot"]["error"]
    assert error["code"] == "WARM_START_NORMALIZATION_UNSUPPORTED"
    assert error["target"] == "algorithm.hyperparameters.obs_normalization"


def test_teacher_fold_rejects_non_constant_zero_aux(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_fold(
        client,
        command_params={"dimension": 3, "low": [0.0, 0.0, 0.0], "high": [0.5, 0.0, 0.0]},
    )
    run, started = _start(client, ids, monkeypatch, _body(ids, warm_start_teacher_artifact_id=ids["walk_teacher_id"]))
    assert run["status"] == "failed"
    assert started == []
    error = run["spec_snapshot"]["error"]
    assert error["code"] == "WARM_START_AUX_NOT_CONSTANT"
    assert "aux_a" in error["message"]


def test_teacher_fold_rejects_non_vector_aux_field(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_fold(
        client,
        aux_component_type="joint_vel",
        aux_params={"joint_names": ["hip"]},
        aux_width=1,
    )
    run, started = _start(client, ids, monkeypatch, _body(ids, warm_start_teacher_artifact_id=ids["walk_teacher_id"]))
    assert run["status"] == "failed" and started == []
    error = run["spec_snapshot"]["error"]
    assert error["code"] == "WARM_START_AUX_NOT_CONSTANT"
    assert "aux_a" in error["message"]


def test_teacher_fold_rejects_incomplete_mapping_and_network_mismatch(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_fold(client, mapping_field_map=[{"source_field": "q", "target_field": "q"}])
    run, started = _start(client, ids, monkeypatch, _body(ids, warm_start_teacher_artifact_id=ids["walk_teacher_id"]))
    assert run["status"] == "failed" and started == []
    error = run["spec_snapshot"]["error"]
    assert error["code"] == "WARM_START_TEACHER_INCOMPATIBLE"
    assert "incomplete" in error["message"]

    ids = _seed_fold(client)
    with session_scope(client.app.state.session_factory) as session:
        Repository(session, PolicyArtifact).update(
            ids["walk_teacher_id"],
            network_architecture={
                "actor_hidden_dims": [64, 64],
                "critic_hidden_dims": [64, 64],
                "activation": "elu",
            },
        )
    run, started = _start(client, ids, monkeypatch, _body(ids, warm_start_teacher_artifact_id=ids["walk_teacher_id"]))
    assert run["status"] == "failed" and started == []
    error = run["spec_snapshot"]["error"]
    assert error["code"] == "WARM_START_TEACHER_INCOMPATIBLE"
    assert "network" in error["message"]

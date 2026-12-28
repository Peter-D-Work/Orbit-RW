"""CPU tests: ORW-67 teacher_fold warm start preflight (control plane only).

Must never import torch, mjlab, warp, or orbit_engine_mjlab.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

import test_ppo_profile
from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import (
    ActionContract,
    AlgorithmProfile,
    ExperimentSpec,
    ObservationContract,
    ObservationMapping,
    PolicyArtifact,
    TaskComponentRef,
    TaskRevision,
)
from orbit_backend.tasks.scene import TaskScene, default_task_scene
from orbit_backend.training.distillation import _check_warm_start_fold_contracts, _check_warm_start_teacher
from test_joint_pos_relative import E2E_MJCF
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
    teacher_q_component_type: str = "joint_pos",
    teacher_q_params: dict[str, Any] | None = None,
    duplicate_teacher_contract: bool = False,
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
    teacher_q = _field(
        "q",
        teacher_q_component_type,
        teacher_q_params if teacher_q_params is not None else {"joint_names": ["hip"]},
    )
    qd = _field("qd", "joint_vel", {"joint_names": ["hip"]})
    aux_entry = _field(
        "aux_a",
        aux_component_type,
        aux_params if aux_params is not None else {"command_name": "aux_a"},
    )
    student_fields = [q, qd]
    walk_fields = [teacher_q, qd] + ([aux_entry] if include_aux else [])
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
    teacher_contracts = [walk_contract, recovery_contract]
    if duplicate_teacher_contract:
        teacher_contracts.insert(
            0,
            _contract(
                "alias_teacher",
                "teacher",
                "alias_teacher",
                walk_fields,
                2 + (aux_width if include_aux else 0),
                normalization=_normalization(
                    "independent", dimension=2 + (aux_width if include_aux else 0), mean=0.1
                ),
            ),
        )
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        Repository(session, TaskRevision).update(
            ids["task_revision_id"],
            observations=[item.model_dump(mode="json") for item in (TaskComponentRef.model_validate(q), TaskComponentRef.model_validate(qd))],
            commands=[command.model_dump(mode="json")],
            observation_contracts=[
                student_contract,
                critic_contract,
                *teacher_contracts,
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


def _body(
    ids: dict[str, Any], *, rules: dict[str, Any] | None = None, **extra: Any
) -> dict[str, Any]:
    return {
        "kind": "smoke",
        "created_by": "gui",
        "teachers": ids["teachers"],
        "expert_rule_config": _rules() if rules is None else rules,
        **extra,
    }


def _rules_with_transforms(*transforms: dict[str, Any]) -> dict[str, Any]:
    rules = _rules()
    rules["teacher_input_transforms"] = list(transforms)
    return rules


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


def test_teacher_fold_rejects_mapped_field_param_and_component_type_mismatch(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_fold(
        client,
        teacher_q_params={"joint_names": ["hip"], "scale": 2.0},
    )
    run, started = _start(client, ids, monkeypatch, _body(ids, warm_start_teacher_artifact_id=ids["walk_teacher_id"]))
    assert run["status"] == "failed" and started == []
    error = run["spec_snapshot"]["error"]
    assert error["code"] == "WARM_START_TEACHER_INCOMPATIBLE"
    assert "incompatible params" in error["message"]

    ids = _seed_fold(client, teacher_q_component_type="joint_vel")
    run, started = _start(client, ids, monkeypatch, _body(ids, warm_start_teacher_artifact_id=ids["walk_teacher_id"]))
    assert run["status"] == "failed" and started == []
    error = run["spec_snapshot"]["error"]
    assert error["code"] == "WARM_START_TEACHER_INCOMPATIBLE"
    assert "component_type" in error["message"]


def test_teacher_fold_transforms_on_warm_start_expert(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_fold(client)
    aux_zero = {
        "expert_id": "walk_teacher",
        "when": {"type": "threshold", "field": "q", "op": "gt", "value": 0.5},
        "fields": ["aux_a"],
        "op": "zero",
        "stage": "pre_norm",
    }
    other_expert = {
        "expert_id": "recovery_teacher",
        "fields": ["q"],
        "op": "zero",
        "stage": "post_norm",
    }
    run, started = _start(
        client,
        ids,
        monkeypatch,
        _body(
            ids,
            rules=_rules_with_transforms(aux_zero, other_expert),
            warm_start_teacher_artifact_id=ids["walk_teacher_id"],
        ),
    )
    assert run["status"] != "failed", run["spec_snapshot"]
    assert started

    for bad in (
        {**aux_zero, "fields": ["q"]},
        {**aux_zero, "stage": "post_norm"},
        {**aux_zero, "op": "constant", "value": 0.0},
    ):
        run, started = _start(
            client,
            ids,
            monkeypatch,
            _body(
                ids,
                rules=_rules_with_transforms(bad),
                warm_start_teacher_artifact_id=ids["walk_teacher_id"],
            ),
        )
        assert run["status"] == "failed" and started == []
        error = run["spec_snapshot"]["error"]
        assert error["code"] == "WARM_START_TRANSFORMS_UNSUPPORTED"
        assert error["target"] == "expert_rule_config.teacher_input_transforms[0]"


def test_teacher_fold_rejects_normalization_length_mismatch(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_fold(client)
    with session_scope(client.app.state.session_factory) as session:
        artifact = Repository(session, PolicyArtifact).get(ids["walk_teacher_id"])
        assert artifact is not None
        normalization = dict(artifact.normalization or {})
        normalization["mean"] = normalization["mean"][:4]
        normalization["std"] = normalization["std"][:4]
        Repository(session, PolicyArtifact).update(ids["walk_teacher_id"], normalization=normalization)
    run, started = _start(client, ids, monkeypatch, _body(ids, warm_start_teacher_artifact_id=ids["walk_teacher_id"]))
    assert run["status"] == "failed" and started == []
    error = run["spec_snapshot"]["error"]
    assert error["code"] == "WARM_START_NORMALIZATION_UNSUPPORTED"
    assert error["target"] == "warm_start_teacher.normalization"


def test_teacher_fold_selects_teacher_contract_by_id_not_first_aligned(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_fold(client, duplicate_teacher_contract=True)
    run, started = _start(client, ids, monkeypatch, _body(ids, warm_start_teacher_artifact_id=ids["walk_teacher_id"]))
    assert run["status"] != "failed", run["spec_snapshot"]
    assert started
    assert run["spec_snapshot"]["warm_start_teacher"]["observation_contract"]["contract_id"] == "walk_teacher"


@pytest.mark.parametrize("eps, accepted", [(None, True), (0.01, True), (-1.0, False), ("0.1", False)])
def test_teacher_fold_eps_follows_the_teacher_loader(client, monkeypatch, eps, accepted) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_fold(client)
    with session_scope(client.app.state.session_factory) as session:
        repository = Repository(session, PolicyArtifact)
        artifact = repository.get(ids["walk_teacher_id"])
        assert artifact is not None
        repository.update(artifact.id, normalization={**artifact.normalization, "eps": eps})
    run, started = _start(client, ids, monkeypatch, _body(ids, warm_start_teacher_artifact_id=ids["walk_teacher_id"]))
    if accepted:
        assert run["status"] != "failed", run["spec_snapshot"]
        assert started
        return
    error = run["spec_snapshot"]["error"]
    assert error["code"] == "WARM_START_NORMALIZATION_UNSUPPORTED"
    assert error["target"] == "warm_start_teacher.normalization.eps"


def test_relative_teacher_fold_end_to_end_through_the_api(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Relative task -> revision response -> import -> mapping -> teacher_fold preflight."""
    monkeypatch.setattr(test_ppo_profile, "MINIMAL_MJCF", E2E_MJCF)
    ids = _seed_experiment(
        client,
        algorithm_profile=AlgorithmProfile(
            id="distill_fold_rel",
            algorithm="distillation",
            hyperparameters={
                "distill_coef": 1.0,
                "bc_coef": 1.0,
                "learning_rate": 3e-4,
                "warm_start": "teacher_fold",
                "actor_hidden_dims": [32, 32],
                "critic_hidden_dims": [32, 32],
                "activation": "elu",
            },
        ),
    )
    joints = ["knee", "hip"]
    q = _field("q", "joint_pos", {"joint_names": joints, "relative_to": "default"})
    qd = _field("qd", "joint_vel", {"joint_names": joints})
    aux = [_field(name, "vector_commands", {"command_name": name}) for name in ("aux_cmd_a", "aux_cmd_b")]
    teacher_dim, student_dim = 14, 4

    def _declared(contract_id: str, role: str, fields: list[dict[str, Any]], dimension: int) -> dict[str, Any]:
        normalization = _normalization("none", dimension=dimension)
        if role == "teacher":
            normalization = {**_normalization("independent", dimension=dimension, mean=0.1), "eps": 0.01}
        return _contract(contract_id, role, contract_id, fields, dimension, normalization=normalization)

    def _body_for(home: dict[str, float], student_q: dict[str, Any]) -> dict[str, Any]:
        scene = default_task_scene().model_dump(mode="json")
        scene["robot_init"]["joint_positions"] = home
        field_map = [{"source_field": name, "target_field": name} for name in ("q", "qd")]
        return {
            "control_dt": 0.02,
            "decimation": 4,
            "commands": [
                {"name": name, "component_type": "uniform_vector", "params": {"dimension": size, "low": [0.0] * size, "high": [0.0] * size}}
                for name, size in (("aux_cmd_a", 4), ("aux_cmd_b", 6))
            ],
            "observations": [student_q, qd],
            "observation_contracts": [
                _declared("student", "student", [student_q, qd], student_dim),
                _declared("critic", "critic", [student_q, qd], student_dim),
                _declared("walk_teacher", "teacher", [q, qd, *aux], teacher_dim),
                _declared("recovery_teacher", "teacher", [q, qd, *aux], teacher_dim),
            ],
            "observation_mappings": [_mapping(f"map_{name}", name, field_map) for name in ("walk_teacher", "recovery_teacher")],
            "action_contracts": [_action(name) for name in ("student", "walk_teacher", "recovery_teacher")],
            "actions": [{"name": "a", "component_type": "joint_position", "params": {"actuator_names": ["hip_motor"]}}],
            "rewards": [{"name": "alive", "component_type": "constant_reward", "params": {"value": 1.0}, "weight": 1.0}],
            "terminations": [{"name": "timeout", "component_type": "time_out", "params": {"max_episode_steps": 100}}],
            "scene": scene,
            "role_binding": {
                "model_revision_id": ids["model_revision_id"],
                "base_body": "base",
                "controlled_joints": ["hip"],
                "actuators": ["hip_motor"],
                "contact_bodies": [],
                "pose_sensors": [],
                "target_sites": [],
            },
        }

    home = {"hip": 0.5, "knee": -0.3}
    created = client.post(f"/api/v1/projects/{ids['project_id']}/tasks", json={"name": "rel_fold", **_body_for(home, q)})
    assert created.status_code == 201, created.text
    revision = created.json()
    fetched = client.get(f"/api/v1/tasks/{revision['task_id']}/revisions/{revision['revision_id']}").json()
    assert fetched["resolved_observation_contracts"] == revision["resolved_observation_contracts"]
    assert fetched["content_sha256"] == revision["content_sha256"]
    assert all("joint_pos_semantics" not in item for item in fetched["observation_contracts"])
    exported = {item["contract_id"]: item for item in fetched["resolved_observation_contracts"]}
    assert exported["walk_teacher"]["joint_pos_semantics"]["q"]["joint_names"] == joints

    def _import(contract: dict[str, Any], name: str, iteration: int):  # type: ignore[no-untyped-def]
        return client.post(
            f"/api/v1/projects/{ids['project_id']}/teachers/import",
            json={
                "checkpoint_id": _seed_checkpoint(client, ids, f"{name}-{iteration}".encode(), iteration),
                "name": name,
                "observation_contract": contract,
                "action_contract": _action(name),
                "normalization": contract["normalization"],
                "network_architecture": {"actor_hidden_dims": [32, 32], "critic_hidden_dims": [32, 32], "activation": "elu"},
            },
        )

    # A relative contract without semantics fails at import, naming the field.
    stripped = {key: value for key, value in exported["walk_teacher"].items() if key != "joint_pos_semantics"}
    rejected = _import(stripped, "walk_teacher", 1)
    assert rejected.status_code < 500 and rejected.status_code != 201, rejected.text
    assert "observation_contract.joint_pos_semantics.q" in rejected.text

    # The validate response contract (``dimension``) imports as is.
    validated = client.post(
        f"/api/v1/tasks/{revision['task_id']}/revisions/{revision['revision_id']}/validate",
        json={"model_revision_id": ids["model_revision_id"]},
    ).json()
    summaries = {item["contract_id"]: item for item in validated["observation_contracts"]}
    assert summaries, validated["diagnostics"]
    from_validate = _import(summaries["recovery_teacher"], "recovery_teacher", 2)
    assert from_validate.status_code == 201, from_validate.text
    assert from_validate.json()["observation_contract"]["declared_dimension"] == teacher_dim

    walk = _import(exported["walk_teacher"], "walk_teacher", 3)
    assert walk.status_code == 201, walk.text
    teachers = [
        {"expert_id": "walk_teacher", "policy_artifact_id": walk.json()["id"]},
        {"expert_id": "recovery_teacher", "policy_artifact_id": from_validate.json()["id"]},
    ]
    for teacher in teachers:
        mapped = client.post(
            "/api/v1/teachers/mappings",
            json={
                "project_id": ids["project_id"],
                "teacher_artifact_id": teacher["policy_artifact_id"],
                "student_observation_contract": exported["student"],
                "student_action_contract": _action("student"),
            },
        )
        assert mapped.status_code == 201, mapped.text

    def _run(revision_id: str, *, warm_start_teacher: str = teachers[0]["policy_artifact_id"]) -> dict[str, Any]:
        experiment = client.post(
            f"/api/v1/projects/{ids['project_id']}/experiments",
            json={
                "name": f"exp-{revision_id}",
                "model_revision_id": ids["model_revision_id"],
                "task_revision_id": revision_id,
                "algorithm_profile_id": "distill_fold_rel",
                "num_envs": 32,
                "max_iterations": 2,
                "save_interval": 1,
            },
        )
        assert experiment.status_code == 201, experiment.text
        rules = _rules()
        for expert in rules["experts"]:
            expert["selection"]["field"] = expert["mask"]["field"] = "qd"
        run, _ = _start(
            client,
            {**ids, "experiment_id": experiment.json()["id"]},
            monkeypatch,
            _body({"teachers": teachers}, rules=rules, warm_start_teacher_artifact_id=warm_start_teacher),
        )
        return run

    run = _run(revision["revision_id"])
    assert run["status"] != "failed", run["spec_snapshot"]
    assert run["spec_snapshot"]["warm_start_teacher"]["normalization"]["eps"] == 0.01

    reordered = _field("q", "joint_pos", {"joint_names": ["hip", "knee"], "relative_to": "default"})
    for name, changed in (("home", _body_for({**home, "knee": -0.2}, q)), ("order", _body_for(home, reordered))):
        if name == "order":
            for contract in changed["observation_contracts"]:
                contract["fields"][0] = reordered
        next_revision = client.post(
            f"/api/v1/tasks/{revision['task_id']}/revisions",
            json={"parent_revision_id": revision["revision_id"], "model_revision_id": ids["model_revision_id"], **changed},
        )
        assert next_revision.status_code == 201, next_revision.text
        error = _run(next_revision.json()["revision_id"])["spec_snapshot"]["error"]
        assert error["code"] == "OBS_MAPPING_INCOMPATIBLE", (name, error)


@pytest.mark.parametrize("relative", [False, True])
def test_legacy_warm_start_rejects_joint_pos_semantics_mismatch(client, monkeypatch, relative) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_fold(client, warm_start=None, include_aux=False)
    run_body = _body(ids, warm_start_teacher_artifact_id=ids["walk_teacher_id"])
    if relative:
        # The task becomes relative while the warm-start artifact stays absolute-q.
        with session_scope(client.app.state.session_factory) as session:
            repository = Repository(session, TaskRevision)
            task = repository.get(ids["task_revision_id"])
            scene = TaskScene.model_validate(task.scene).model_dump(mode="json")
            scene["robot_init"]["joint_positions"] = {"hip": 0.5}
            contracts = [item.model_dump(mode="json") for item in task.observation_contracts]
            for contract in contracts:
                if contract["role"] in ("student", "critic"):
                    contract["fields"][0]["params"]["relative_to"] = "default"
            student = next(item for item in contracts if item["role"] == "student")
            repository.update(task.id, scene=scene, observation_contracts=contracts, observations=student["fields"])
    with session_scope(client.app.state.session_factory) as session:
        task = Repository(session, TaskRevision).get(ids["task_revision_id"])
        rejection, _ = _check_warm_start_teacher(
            session=session,
            store=client.app.state.artifact_store,
            spec=Repository(session, ExperimentSpec).get(ids["experiment_id"]),
            artifact_id=ids["walk_teacher_id"],
            student=next(item for item in task.observation_contracts if item.role == "student"),
            student_action_dim=1,
            action_dim=1,
            algo_snap={"hyperparameters": {"actor_hidden_dims": [32, 32], "activation": "elu"}},
            task=task,
        )
    if relative:
        assert rejection is not None and rejection.code == "WARM_START_TEACHER_INCOMPATIBLE"
        assert "joint_pos semantics" in rejection.message
    else:
        assert rejection is None, rejection
        run, started = _start(client, ids, monkeypatch, run_body)
        assert run["status"] != "failed", run["spec_snapshot"]
        assert started


def test_teacher_fold_rejects_artifact_params_that_differ_from_task_teacher(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_fold(client)
    with session_scope(client.app.state.session_factory) as session:
        repository = Repository(session, PolicyArtifact)
        contract = json.loads(json.dumps(repository.get(ids["walk_teacher_id"]).observation_contract))
        contract["fields"][1]["params"]["scale"] = 0.05
        repository.update(ids["walk_teacher_id"], observation_contract=contract)
        task = Repository(session, TaskRevision).get(ids["task_revision_id"])
        artifact = repository.get(ids["walk_teacher_id"])
        rejection, _ = _check_warm_start_fold_contracts(
            task=task,
            artifact=artifact,
            student=next(item for item in task.observation_contracts if item.role == "student"),
            algo_snap={"hyperparameters": {}},
        )
    assert rejection is not None and rejection.code == "WARM_START_TEACHER_INCOMPATIBLE"
    assert rejection.target == "warm_start_teacher.observation_contract.fields.qd"

"""Resolve evaluation targets and reject snapshot mismatches before engine start.

Control-plane only: no torch, mjlab, or warp.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from orbit_backend.db.repository import Repository
from orbit_backend.domain import (
    AlgorithmProfile,
    Artifact,
    Checkpoint,
    EvaluationProtocol,
    ExperimentRun,
    ExperimentSpec,
    ModelRevision,
    PolicyArtifact,
    TaskRevision,
)
from orbit_backend.evaluation.errors import (
    CheckpointNotFound,
    EvaluationConfigError,
    EvaluationSnapshotMismatch,
    PolicyArtifactNotFound,
)
from orbit_backend.tasks.joint_pos import JointPosSemanticsMissing, contract_joint_pos_semantics
from orbit_backend.tasks.observations import observation_group_name, policy_input_contract
from orbit_backend.training.algorithms import inference_algorithm_profile
from orbit_backend.training.service import task_revision_snapshot

CONTRACT_KEYS = (
    "contract_id",
    "role",
    "policy_id",
    "declared_dimension",
    "normalization",
)
_VALID_ACTIVATIONS = frozenset({"elu", "relu", "tanh", "selu", "sigmoid"})


def _field_names(contract: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for field in contract.get("fields") or []:
        if isinstance(field, dict):
            names.append(str(field.get("name") or ""))
        else:
            names.append(str(getattr(field, "name", "") or ""))
    return names


def _canonical_normalization(value: Any) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        data = value.model_dump(mode="json")
    elif isinstance(value, dict):
        data = dict(value)
    else:
        return {"_raw": value}
    if not data:
        return {"mode": "none", "mean": [], "std": [], "count": 0}
    canonical = {
        "mode": data.get("mode", "none"),
        "mean": data.get("mean", []),
        "std": data.get("std", []),
        "count": data.get("count", 0),
    }
    raw_eps = data.get("eps")
    if isinstance(raw_eps, (int, float)) and not isinstance(raw_eps, bool) and float(raw_eps) != 0.0:
        canonical["eps"] = float(raw_eps)
    return canonical


def _normalization(contract: dict[str, Any]) -> dict[str, Any]:
    return _canonical_normalization(contract.get("normalization") or {})


def _valid_hidden_dims(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(type(item) is int and item > 0 for item in value)
    )


def _frozen_policy_artifact_algorithm(
    *,
    artifact_id: str,
    network_architecture: dict[str, Any],
    normalization: dict[str, Any],
) -> dict[str, Any] | None:
    """Build a read-only inference algorithm snapshot from a frozen PolicyArtifact."""
    if not isinstance(network_architecture, dict) or not network_architecture:
        return None
    actor_dims = network_architecture.get("actor_hidden_dims")
    if not _valid_hidden_dims(actor_dims):
        return None
    raw_critic_dims = network_architecture.get("critic_hidden_dims")
    if raw_critic_dims is None or raw_critic_dims == []:
        critic_dims = list(actor_dims)
    elif _valid_hidden_dims(raw_critic_dims):
        critic_dims = list(raw_critic_dims)
    else:
        return None
    activation = network_architecture.get("activation", "elu")
    if activation not in _VALID_ACTIVATIONS:
        return None
    norm = _canonical_normalization(normalization)
    obs_normalization = norm.get("mode") == "independent"
    return {
        "id": f"policy_artifact:{artifact_id}",
        "algorithm": "rsl_rl_ppo",
        "hyperparameters": {
            "actor_hidden_dims": list(actor_dims),
            "critic_hidden_dims": critic_dims,
            "activation": activation,
            "obs_normalization": obs_normalization,
        },
    }


def contracts_match(left: dict[str, Any], right: dict[str, Any]) -> bool:
    if any(left.get(key) != right.get(key) for key in ("contract_id", "role", "policy_id")):
        return False
    if left.get("declared_dimension") != right.get("declared_dimension"):
        return False
    if _field_names(left) != _field_names(right):
        return False
    try:
        left_semantics = contract_joint_pos_semantics(left)
        right_semantics = contract_joint_pos_semantics(right)
    except JointPosSemanticsMissing:
        return False
    if left_semantics != right_semantics:
        return False
    return _normalization(left) == _normalization(right)


def _require_contract_shape(contract: dict[str, Any] | None, *, label: str) -> dict[str, Any]:
    if not isinstance(contract, dict):
        raise EvaluationSnapshotMismatch(f"Observation Contract mismatch: {label} is missing")
    missing = [key for key in CONTRACT_KEYS if key not in contract]
    if missing:
        raise EvaluationSnapshotMismatch(
            "Observation Contract mismatch: missing " + ", ".join(missing)
        )
    if not _field_names(contract) or any(not name for name in _field_names(contract)):
        raise EvaluationSnapshotMismatch(
            "Observation Contract mismatch: fields[].name is incomplete"
        )
    return contract


def _checkpoint_bundle(session: Session, checkpoint_id: str) -> dict[str, Any]:
    checkpoint = Repository(session, Checkpoint).get(checkpoint_id)
    if checkpoint is None:
        raise CheckpointNotFound(f"checkpoint not found: {checkpoint_id}")
    artifact = Repository(session, Artifact).get(checkpoint.artifact_id)
    if artifact is None:
        raise CheckpointNotFound("checkpoint artifact missing")
    run = Repository(session, ExperimentRun).get(checkpoint.run_id)
    if run is None:
        raise EvaluationConfigError("checkpoint run missing")
    spec = Repository(session, ExperimentSpec).get(run.experiment_spec_id)
    if spec is None:
        raise EvaluationConfigError("experiment missing")
    return {
        "checkpoint": checkpoint,
        "artifact": artifact,
        "run": run,
        "spec": spec,
    }


def resolve_checkpoint_target(session: Session, checkpoint_id: str) -> dict[str, Any]:
    bundle = _checkpoint_bundle(session, checkpoint_id)
    spec = bundle["spec"]
    run = bundle["run"]
    task = Repository(session, TaskRevision).get(spec.task_revision_id)
    if task is None:
        raise EvaluationConfigError("task revision missing")
    raw_algorithm = run.spec_snapshot.get("algorithm")
    algorithm = (
        inference_algorithm_profile(raw_algorithm)
        if isinstance(raw_algorithm, dict)
        else None
    )
    try:
        contract = policy_input_contract(task, policy_id="student")
    except ValueError as exc:
        raise EvaluationSnapshotMismatch(
            f"Observation Contract mismatch: {exc}"
        ) from exc
    contract = _require_contract_shape(contract, label="checkpoint student contract")
    return {
        "kind": "checkpoint",
        "id": checkpoint_id,
        "model_revision_id": spec.model_revision_id,
        "task_revision_id": spec.task_revision_id,
        "project_id": spec.project_id,
        "observation_contract": contract,
        "observation_group": observation_group_name(contract),
        "policy_id": str(contract.get("policy_id") or "student"),
        "algorithm": algorithm if isinstance(algorithm, dict) else None,
        "weight_artifact": bundle["artifact"],
        "task_revision": task_revision_snapshot(task),
    }


def resolve_policy_artifact_target(session: Session, artifact_id: str) -> dict[str, Any]:
    artifact = Repository(session, PolicyArtifact).get(artifact_id)
    if artifact is None:
        raise PolicyArtifactNotFound(f"policy artifact not found: {artifact_id}")
    contract = _require_contract_shape(
        dict(artifact.observation_contract),
        label="policy artifact observation_contract",
    )
    network_architecture = (
        dict(artifact.network_architecture)
        if isinstance(artifact.network_architecture, dict)
        else {}
    )
    normalization = (
        dict(artifact.normalization)
        if isinstance(artifact.normalization, dict)
        else {}
    )
    algorithm = None
    task_revision_id = None
    task_snapshot = None
    if artifact.source_checkpoint_id:
        bundle = _checkpoint_bundle(session, artifact.source_checkpoint_id)
        spec = bundle["spec"]
        run = bundle["run"]
        task_revision_id = spec.task_revision_id
        raw_algorithm = run.spec_snapshot.get("algorithm")
        algorithm = (
            inference_algorithm_profile(raw_algorithm)
            if isinstance(raw_algorithm, dict) and raw_algorithm
            else None
        )
        task = Repository(session, TaskRevision).get(spec.task_revision_id)
        if task is not None:
            task_snapshot = task_revision_snapshot(task)
    if algorithm is None and artifact.frozen:
        algorithm = _frozen_policy_artifact_algorithm(
            artifact_id=artifact.id,
            network_architecture=network_architecture,
            normalization=normalization,
        )
    weight = Repository(session, Artifact).get(artifact.checkpoint_artifact_id)
    if weight is None:
        raise EvaluationConfigError("policy artifact weight missing")
    return {
        "kind": "policy_artifact",
        "id": artifact.id,
        "model_revision_id": artifact.model_revision_id,
        "task_revision_id": task_revision_id,
        "project_id": artifact.project_id,
        "observation_contract": contract,
        "observation_group": observation_group_name(contract),
        "policy_id": str(contract.get("policy_id") or artifact.id),
        "algorithm": algorithm,
        "network_architecture": network_architecture,
        "normalization": normalization,
        "weight_artifact": weight,
        "task_revision": task_snapshot,
        "source_checkpoint_id": artifact.source_checkpoint_id,
        "frozen": artifact.frozen,
        "file_hash": artifact.file_hash,
    }


def check_protocol_snapshots(
    session: Session,
    *,
    protocol: EvaluationProtocol,
    target: dict[str, Any],
) -> dict[str, Any]:
    target_kind = target.get("kind")
    if target_kind == "policy_artifact" and target.get("frozen") is not True:
        raise EvaluationSnapshotMismatch(
            "Policy Artifact mismatch: target policy artifact must be frozen"
        )
    if target.get("model_revision_id") != protocol.model_revision_id:
        raise EvaluationSnapshotMismatch("Model mismatch: target model_revision_id does not match protocol")
    if target_kind != "policy_artifact" and target.get("task_revision_id") != protocol.task_revision_id:
        raise EvaluationSnapshotMismatch("Task mismatch: target task_revision_id does not match protocol")

    protocol_task = Repository(session, TaskRevision).get(protocol.task_revision_id)
    if protocol_task is None:
        raise EvaluationSnapshotMismatch("Task mismatch: protocol task revision is missing")
    model = Repository(session, ModelRevision).get(protocol.model_revision_id)
    if model is None:
        raise EvaluationSnapshotMismatch("Model mismatch: protocol model revision is missing")

    policy_id = str(target.get("policy_id") or "student")
    try:
        expected = policy_input_contract(protocol_task, policy_id=policy_id)
    except ValueError as exc:
        raise EvaluationSnapshotMismatch(
            f"Observation Contract mismatch: {exc}"
        ) from exc
    actual = _require_contract_shape(
        target.get("observation_contract"),
        label="target observation contract",
    )
    expected = _require_contract_shape(expected, label="task observation contract")
    if not contracts_match(actual, expected):
        raise EvaluationSnapshotMismatch(
            "Observation Contract mismatch: target contract does not match the protocol task contract"
        )
    if target_kind == "policy_artifact" and isinstance(target.get("normalization"), dict) and target["normalization"]:
        if _canonical_normalization(target["normalization"]) != _normalization(expected):
            raise EvaluationSnapshotMismatch(
                "Observation Contract mismatch: policy artifact normalization does not match the protocol task contract"
            )

    algorithm = inference_algorithm_profile(target.get("algorithm"))
    if not isinstance(algorithm, dict) or not algorithm:
        raise EvaluationSnapshotMismatch(
            "Algorithm Snapshot mismatch: frozen algorithm snapshot is missing"
        )
    # Protocol evaluation must not fall back to the live AlgorithmProfile table.
    _ = AlgorithmProfile
    return {
        "observation_contract": actual,
        "observation_group": observation_group_name(actual),
        "algorithm": algorithm,
        "task_revision": task_revision_snapshot(protocol_task),
        "model_revision_id": protocol.model_revision_id,
        "task_revision_id": protocol.task_revision_id,
    }

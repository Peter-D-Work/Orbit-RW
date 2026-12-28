"""Control-plane distillation start checks.

Must never import torch, mjlab, warp, or orbit_engine_mjlab.
Training Service calls this module; loss math stays in the engine adapter.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from sqlalchemy.orm import Session

from orbit_backend.db.repository import Repository
from orbit_backend.domain import (
    ActionContract,
    ExperimentSpec,
    ObservationContract,
    ObservationMapping,
    PolicyArtifact,
    TaskRevision,
    TeacherStudentMapping,
)
from orbit_backend.storage.artifacts import ArtifactStore
from orbit_backend.tasks.joint_pos import (
    JointPosParamError,
    JointPosSemanticsMissing,
    contract_joint_pos_semantics,
    with_task_semantics,
)
from orbit_backend.tasks.observations import (
    derive_action_contract,
    policy_input_contract,
    resolve_observation_contracts,
    validate_action_contracts,
    validate_observation_contracts,
)
from orbit_backend.tasks.validate import ValidationItem, validate_expert_rule_config
from orbit_backend.training.algorithms import DISTILLATION_ALGORITHM_KIND, PPO_ALGORITHM_KIND
from orbit_backend.training.capabilities import (
    CapabilityRejection,
    check_distillation_expert_weight_ids,
)

DISTILLATION_START_KEYS = ("teachers", "expert_rule_config")


def algorithm_kind(algorithm_payload: dict[str, Any] | None) -> str:
    if not isinstance(algorithm_payload, dict):
        return PPO_ALGORITHM_KIND
    raw = algorithm_payload.get("algorithm")
    if raw is None:
        return PPO_ALGORITHM_KIND
    return str(raw)


def distillation_fields_present(
    *,
    teachers: Any,
    expert_rule_config: Any,
) -> bool:
    return teachers is not None or expert_rule_config is not None


def _reject(code: str, message: str, target: str) -> CapabilityRejection:
    return CapabilityRejection(code=code, message=message, target=target)


def _contract_names(contract: dict[str, Any] | ObservationContract) -> tuple[str, ...]:
    fields = contract.fields if isinstance(contract, ObservationContract) else contract.get("fields") or []
    names: list[str] = []
    for item in fields:
        if isinstance(item, dict):
            names.append(str(item.get("name") or ""))
        else:
            names.append(str(getattr(item, "name", "") or ""))
    return tuple(names)


def _as_action(payload: dict[str, Any], *, policy_id: str) -> ActionContract:
    data = dict(payload)
    data.setdefault("policy_id", policy_id)
    return ActionContract.model_validate(data)


def _task_action(task: TaskRevision, *, policy_id: str, action_dim: int) -> ActionContract:
    for item in task.action_contracts:
        if item.policy_id == policy_id:
            return item
    return derive_action_contract(policy_id=policy_id, actions=list(task.actions), dimension=action_dim)


def _student_contract(task: TaskRevision) -> ObservationContract | None:
    for contract in resolve_observation_contracts(task):
        if contract.role == "student":
            return contract
    return None


def _teacher_contract(task: TaskRevision, *, policy_id: str) -> ObservationContract | None:
    for contract in resolve_observation_contracts(task):
        if contract.role == "teacher" and contract.policy_id == policy_id:
            return contract
    return None


def _mapping_between(
    mappings: list[ObservationMapping],
    left_id: str,
    right_id: str,
) -> ObservationMapping | None:
    wanted = {left_id, right_id}
    for mapping in mappings:
        if {mapping.source_contract_id, mapping.target_contract_id} == wanted:
            return mapping
    return None


def _payloads_align(left: dict[str, Any], right: dict[str, Any]) -> str | None:
    if _contract_names(left) != _contract_names(right):
        return "fields[].name"
    if left.get("declared_dimension") != right.get("declared_dimension"):
        return "declared_dimension"
    try:
        left_semantics = contract_joint_pos_semantics(left)
        right_semantics = contract_joint_pos_semantics(right)
    except JointPosSemanticsMissing:
        return "joint_pos_semantics"
    if left_semantics != right_semantics:
        return "joint_pos_semantics"
    left_timestep = str(left.get("timestep") or "")
    right_timestep = str(right.get("timestep") or "")
    if not left_timestep or left_timestep != right_timestep:
        return "timestep"
    return None


def check_distillation_start(
    *,
    session: Session,
    store: ArtifactStore,
    spec: ExperimentSpec,
    task_snap: dict[str, Any],
    algo_snap: dict[str, Any] | None,
    teachers: Any,
    expert_rule_config: Any,
    resume_checkpoint_id: str | None,
    warm_start_checkpoint_id: str | None,
    action_dim: int | None = None,
    warm_start_teacher_artifact_id: str | None = None,
) -> tuple[CapabilityRejection | None, dict[str, Any] | None]:
    """Validate distillation start fields and freeze lineage inputs.

    Returns ``(rejection, frozen_payload)``. ``frozen_payload`` is written into
    the run snapshot when checks pass.
    """
    kind = algorithm_kind(algo_snap)
    fields_present = distillation_fields_present(
        teachers=teachers,
        expert_rule_config=expert_rule_config,
    )
    if kind != DISTILLATION_ALGORITHM_KIND:
        if warm_start_teacher_artifact_id:
            return (
                _reject(
                    "UNSUPPORTED_BY_ENGINE",
                    "frozen teacher warm start is only available for distillation runs",
                    "warm_start_teacher_artifact_id",
                ),
                None,
            )
        if fields_present:
            return (
                _reject(
                    "UNSUPPORTED_BY_ENGINE",
                    "PPO start must not include distillation teachers or expert_rule_config",
                    "teachers" if teachers is not None else "expert_rule_config",
                ),
                None,
            )
        return None, None

    if resume_checkpoint_id:
        return (
            _reject(
                "INVALID_CHECKPOINT",
                "distillation runs reject resume; student initialization uses warm start",
                "resume_checkpoint_id",
            ),
            None,
        )

    if warm_start_teacher_artifact_id and warm_start_checkpoint_id:
        return (
            _reject(
                "INVALID_CHECKPOINT",
                "warm_start_teacher_artifact_id and warm_start_checkpoint_id cannot both be set",
                "warm_start_teacher_artifact_id",
            ),
            None,
        )

    if not isinstance(teachers, list) or len(teachers) < 2:
        return (
            _reject(
                "DISTILLATION_TEACHERS_REQUIRED",
                "distillation requires at least two frozen teachers",
                "teachers",
            ),
            None,
        )
    if not isinstance(expert_rule_config, dict):
        return (
            _reject(
                "EXPERT_RULE_INVALID_CONFIG",
                "expert_rule_config is required for distillation",
                "expert_rule_config",
            ),
            None,
        )

    try:
        task = TaskRevision.model_validate(task_snap)
    except ValidationError as exc:
        first = exc.errors()[0] if exc.errors() else {"msg": str(exc)}
        return _reject("TASK_INVALID", f"task snapshot invalid: {first.get('msg', exc)}", "task_revision"), None

    rule_diagnostics = validate_expert_rule_config(task, expert_rule_config)
    if rule_diagnostics:
        first = rule_diagnostics[0]
        return _reject(first.code, first.message, first.target), None

    experts = expert_rule_config.get("experts") or []
    rule_ids = {str(item.get("expert_id") or "") for item in experts if isinstance(item, dict)}
    # Same ids and rejection as the engine: expert_weights may only name selected teachers.
    unknown_weight = check_distillation_expert_weight_ids(
        dict((algo_snap or {}).get("hyperparameters") or {}),
        [str(item.get("expert_id") or "") for item in teachers if isinstance(item, dict)],
    )
    if unknown_weight is not None:
        return unknown_weight, None
    student = _student_contract(task)
    if student is None:
        return _reject("OBS_CONTRACT_MISSING_STUDENT", "student observation contract is required", "observation_contracts"), None

    frozen_teachers: list[dict[str, Any]] = []
    mappings_out: list[dict[str, Any]] = []
    observation_mappings_out: list[dict[str, Any]] = []
    seen_artifacts: set[str] = set()
    seen_experts: set[str] = set()
    try:
        student_payload = policy_input_contract(task, policy_id="student")
    except JointPosParamError as exc:
        return _reject("TASK_INVALID", exc.message, "observation_contracts"), None
    student_action = _task_action(task, policy_id=str(student.policy_id or "student"), action_dim=int(action_dim or 0))
    if action_dim is not None and int(action_dim) > 0 and student_action.dimension != int(action_dim):
        return (
            _reject(
                "ACTION_CONTRACT_MISMATCH",
                "student action contract dimension must match the task action dimension",
                "action_contracts.student.dimension",
            ),
            None,
        )

    for index, raw in enumerate(teachers):
        target = f"teachers[{index}]"
        if not isinstance(raw, dict):
            return _reject("DISTILLATION_TEACHERS_REQUIRED", "each teacher must be an object", target), None
        expert_id = str(raw.get("expert_id") or "").strip()
        artifact_id = str(raw.get("policy_artifact_id") or "").strip()
        if not expert_id or not artifact_id:
            return (
                _reject(
                    "DISTILLATION_TEACHERS_REQUIRED",
                    "each teacher requires expert_id and policy_artifact_id",
                    target,
                ),
                None,
            )
        if expert_id in seen_experts or artifact_id in seen_artifacts:
            return _reject("DISTILLATION_TEACHERS_REQUIRED", "teacher expert_id and policy_artifact_id must be unique", target), None
        seen_experts.add(expert_id)
        seen_artifacts.add(artifact_id)
        if expert_id not in rule_ids:
            return (
                _reject(
                    "EXPERT_RULE_INVALID_CONFIG",
                    f"expert_id {expert_id!r} is not declared in expert_rule_config",
                    f"{target}.expert_id",
                ),
                None,
            )

        artifact = Repository(session, PolicyArtifact).get(artifact_id)
        if artifact is None:
            return _reject("TEACHER_NOT_FOUND", f"teacher artifact not found: {artifact_id}", f"{target}.policy_artifact_id"), None
        if artifact.project_id != spec.project_id:
            return _reject("TEACHER_NOT_FOUND", "teacher artifact belongs to another project", f"{target}.policy_artifact_id"), None
        if not artifact.frozen:
            return _reject("TEACHER_NOT_FROZEN", "distillation teachers must be frozen", f"{target}.policy_artifact_id"), None
        if artifact.compatibility_status == "incompatible":
            return (
                _reject(
                    "TEACHER_INCOMPATIBLE",
                    "incompatible teacher cannot be used for distillation",
                    f"{target}.policy_artifact_id",
                ),
                None,
            )
        if artifact.model_revision_id != spec.model_revision_id:
            return (
                _reject(
                    "TEACHER_MODEL_MISMATCH",
                    "teacher model_revision_id must equal the experiment model revision",
                    f"{target}.policy_artifact_id",
                ),
                None,
            )

        teacher_task_contract = _teacher_contract(task, policy_id=expert_id)
        if teacher_task_contract is None:
            return (
                _reject(
                    "OBS_CONTRACT_MISSING_TEACHER",
                    f"task revision does not declare a teacher observation contract for {expert_id!r}",
                    f"{target}.expert_id",
                ),
                None,
            )
        artifact_obs = dict(artifact.observation_contract or {})
        try:
            teacher_payload = with_task_semantics(teacher_task_contract.model_dump(mode="json"), task.scene)
        except JointPosParamError as exc:
            return _reject("TASK_INVALID", exc.message, f"observation_contracts.{expert_id}"), None
        mismatch = _payloads_align(artifact_obs, teacher_payload)
        if mismatch is not None:
            return (
                _reject(
                    "OBS_MAPPING_INCOMPATIBLE",
                    (
                        f"teacher artifact observation contract does not match task teacher "
                        f"contract on {mismatch}"
                    ),
                    f"{target}.observation_contract.{mismatch}",
                ),
                None,
            )

        mapping_rows = Repository(session, TeacherStudentMapping).find(
            project_id=spec.project_id,
            teacher_artifact_id=artifact.id,
            limit=10_000,
        )
        matching_map = None
        for row in mapping_rows:
            if row.compatibility_status != "compatible":
                continue
            mapped_student = dict(row.student_observation_contract or {})
            mapped_teacher = dict(row.teacher_observation_contract or {})
            # The mapped student contract describes the task's student; derive what it omits.
            if not mapped_student.get("joint_pos_semantics"):
                try:
                    mapped_student = with_task_semantics(mapped_student, task.scene)
                except JointPosParamError:
                    continue
            if _payloads_align(mapped_student, student_payload) is not None:
                continue
            if _payloads_align(mapped_teacher, teacher_payload) is not None:
                continue
            matching_map = row
            break
        if matching_map is None:
            return (
                _reject(
                    "TEACHER_MAPPING_MISSING",
                    f"teacher {artifact.id} has no Teacher-Student Mapping for this student contract",
                    f"{target}.policy_artifact_id",
                ),
                None,
            )

        teacher_action = _as_action(dict(artifact.action_contract or {}), policy_id=expert_id)
        task_teacher_action = _task_action(task, policy_id=expert_id, action_dim=int(action_dim or teacher_action.dimension))
        mapped_student_action = _as_action(
            dict(matching_map.student_action_contract or {}),
            policy_id="student",
        )
        mapped_teacher_action = _as_action(
            dict(matching_map.teacher_action_contract or {}),
            policy_id=expert_id,
        )
        diagnostics: list[ValidationItem] = []
        validate_action_contracts(
            [
                student_action,
                teacher_action,
                task_teacher_action,
                mapped_student_action,
                mapped_teacher_action,
            ],
            diagnostics=diagnostics,
        )
        if diagnostics:
            first = diagnostics[0]
            return _reject(first.code, first.message, first.target), None

        obs_mapping = _mapping_between(
            list(task.observation_mappings),
            student.contract_id,
            teacher_task_contract.contract_id,
        )
        if obs_mapping is None:
            return (
                _reject(
                    "OBS_MAPPING_MISSING_FIELD",
                    (
                        f"observation mapping between student and teacher {expert_id!r} is missing"
                    ),
                    "observation_mappings",
                ),
                None,
            )
        map_diagnostics: list[ValidationItem] = []
        validate_observation_contracts(
            resolve_observation_contracts(task),
            [obs_mapping],
            diagnostics=map_diagnostics,
        )
        errors = [item for item in map_diagnostics if item.level == "ERROR"]
        if errors:
            first = errors[0]
            return _reject(first.code, first.message, first.target), None
        if str(obs_mapping.timestep or "") != str(student.timestep or "") or str(teacher_task_contract.timestep or "") != str(student.timestep or ""):
            return (
                _reject(
                    "OBS_MAPPING_TIMESTEP_MISMATCH",
                    "student and teacher observation contracts must share the same physical timestep",
                    f"observation_mappings.{obs_mapping.mapping_id}.timestep",
                ),
                None,
            )

        weight_path = store.resolve(artifact.checkpoint_relative_path)
        if not weight_path.is_file():
            return _reject("TEACHER_NOT_FOUND", "teacher weight file is missing", f"{target}.policy_artifact_id"), None
        digest = hashlib.sha256(weight_path.read_bytes()).hexdigest()
        if digest != artifact.file_hash:
            return _reject("TEACHER_HASH_MISMATCH", "teacher weight hash does not match the frozen artifact", f"{target}.policy_artifact_id"), None

        frozen_teachers.append(
            {
                "expert_id": expert_id,
                "policy_artifact_id": artifact.id,
                "policy_id": expert_id,
                "version": artifact.version,
                "file_hash": artifact.file_hash,
                "observation_contract": artifact_obs,
                "action_contract": dict(artifact.action_contract or {}),
                "normalization": dict(artifact.normalization or {}),
                "network_architecture": dict(artifact.network_architecture or {}),
                "checkpoint_relative_path": artifact.checkpoint_relative_path,
                "observation_group": f"teacher_{''.join(ch if ch.isalnum() or ch in {'_', '-'} else '_' for ch in expert_id) or 'teacher'}",
            }
        )
        mappings_out.append(matching_map.model_dump(mode="json"))
        observation_mappings_out.append(obs_mapping.model_dump(mode="json"))

    if seen_experts != rule_ids:
        missing = sorted(rule_ids - seen_experts)
        return (
            _reject(
                "EXPERT_RULE_INVALID_CONFIG",
                f"expert_rule_config references experts that are not selected teachers: {missing}",
                "expert_rule_config.experts",
            ),
            None,
        )

    # `post_norm` on a teacher that normalizes inside its model is rejected by the engine at
    # startup (EXPERT_RULE_POST_NORM_INTERNAL_NORMALIZATION). The artifact does not record
    # whether the checkpoint carries obs_normalizer.* state, and the control plane does not
    # read checkpoint tensors, so this check is deferred to the engine.

    # Student-only warm start (including teacher-artifact rejection) is enforced
    # by the existing checkpoint validator before any process can be launched.
    _ = warm_start_checkpoint_id

    frozen: dict[str, Any] = {
        "teachers": frozen_teachers,
        "expert_rule_config": dict(expert_rule_config),
        "teacher_student_mappings": mappings_out,
        "observation_mappings": observation_mappings_out,
        "student_observation_contract": policy_input_contract(task, policy_id="student"),
    }
    if warm_start_teacher_artifact_id:
        rejection, warm_teacher = _check_warm_start_teacher(
            session=session,
            store=store,
            spec=spec,
            artifact_id=warm_start_teacher_artifact_id,
            student=student,
            student_action_dim=student_action.dimension,
            action_dim=action_dim,
            algo_snap=algo_snap,
        )
        if rejection is not None:
            return rejection, None
        frozen["warm_start_teacher"] = warm_teacher
    return None, frozen


def _actor_network(hyperparameters: dict[str, Any]) -> tuple[list[int], str]:
    hidden = hyperparameters.get("actor_hidden_dims") or [64, 64]
    return [int(item) for item in hidden], str(hyperparameters.get("activation") or "elu")


def _check_warm_start_teacher(
    *,
    session: Session,
    store: ArtifactStore,
    spec: ExperimentSpec,
    artifact_id: str,
    student: ObservationContract,
    student_action_dim: int,
    action_dim: int | None,
    algo_snap: dict[str, Any] | None,
) -> tuple[CapabilityRejection | None, dict[str, Any] | None]:
    """Gate the explicit frozen-teacher warm start. The teacher file is only read."""
    target = "warm_start_teacher_artifact_id"
    artifact = Repository(session, PolicyArtifact).get(artifact_id)
    if artifact is None or artifact.project_id != spec.project_id:
        return _reject("TEACHER_NOT_FOUND", f"warm start teacher artifact not found: {artifact_id}", target), None
    if not artifact.frozen:
        return _reject("TEACHER_NOT_FROZEN", "warm start teacher must be a frozen policy artifact", target), None
    if artifact.compatibility_status == "incompatible":
        return _reject("TEACHER_INCOMPATIBLE", "incompatible teacher cannot warm start a student", target), None
    if artifact.model_revision_id != spec.model_revision_id:
        return (
            _reject(
                "TEACHER_MODEL_MISMATCH",
                "warm start teacher model_revision_id must equal the experiment model revision",
                target,
            ),
            None,
        )
    teacher_dim = dict(artifact.observation_contract or {}).get("declared_dimension")
    if teacher_dim is None or student.declared_dimension is None or int(teacher_dim) != int(student.declared_dimension):
        return (
            _reject(
                "WARM_START_TEACHER_INCOMPATIBLE",
                (
                    f"teacher observation dimension {teacher_dim} does not match student "
                    f"observation dimension {student.declared_dimension}"
                ),
                target,
            ),
            None,
        )
    teacher_action_dim = _as_action(dict(artifact.action_contract or {}), policy_id="warm_start_teacher").dimension
    expected_action_dim = int(action_dim) if action_dim else int(student_action_dim)
    if int(teacher_action_dim) != expected_action_dim:
        return (
            _reject(
                "WARM_START_TEACHER_INCOMPATIBLE",
                f"teacher action dimension {teacher_action_dim} does not match student action dimension {expected_action_dim}",
                target,
            ),
            None,
        )
    student_hparams = dict((algo_snap or {}).get("hyperparameters") or {})
    student_net = _actor_network(student_hparams)
    teacher_net = _actor_network(dict(artifact.network_architecture or {}))
    if student_net != teacher_net:
        return (
            _reject(
                "WARM_START_TEACHER_INCOMPATIBLE",
                f"teacher actor network {teacher_net} does not match student actor network {student_net}",
                target,
            ),
            None,
        )
    weight_path = store.resolve(artifact.checkpoint_relative_path)
    if not weight_path.is_file():
        return _reject("TEACHER_NOT_FOUND", "warm start teacher weight file is missing", target), None
    if hashlib.sha256(weight_path.read_bytes()).hexdigest() != artifact.file_hash:
        return (
            _reject("TEACHER_HASH_MISMATCH", "warm start teacher weight hash does not match the frozen artifact", target),
            None,
        )
    return None, {
        "policy_artifact_id": artifact.id,
        "version": artifact.version,
        "file_hash": artifact.file_hash,
        "checkpoint_relative_path": artifact.checkpoint_relative_path,
        "normalization_mode": str(dict(artifact.normalization or {}).get("mode") or "none"),
    }


def copy_teacher_weights(
    *,
    store: ArtifactStore,
    output_dir: Path,
    teachers: list[dict[str, Any]],
    subdir: str = "teachers",
) -> list[dict[str, Any]]:
    """Copy frozen teacher weights into the run directory and re-check hashes."""
    copied: list[dict[str, Any]] = []
    teacher_dir = output_dir / subdir
    teacher_dir.mkdir(parents=True, exist_ok=True)
    for item in teachers:
        source = store.resolve(str(item["checkpoint_relative_path"]))
        before = hashlib.sha256(source.read_bytes()).hexdigest()
        if before != item["file_hash"]:
            raise ValueError("teacher weight hash changed before copy")
        destination = teacher_dir / f"{item['policy_artifact_id']}.pt"
        destination.write_bytes(source.read_bytes())
        after_source = hashlib.sha256(source.read_bytes()).hexdigest()
        after_copy = hashlib.sha256(destination.read_bytes()).hexdigest()
        if after_source != before or after_copy != before:
            raise ValueError("teacher weight hash changed during copy")
        payload = dict(item)
        payload["checkpoint_path"] = str(destination)
        payload["file_hash_before"] = before
        payload["file_hash_after_copy"] = after_source
        copied.append(payload)
    return copied

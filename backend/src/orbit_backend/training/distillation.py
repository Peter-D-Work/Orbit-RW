"""Control-plane distillation start checks.

Must never import torch, mjlab, warp, or orbit_engine_mjlab.
Training Service calls this module; loss math stays in the engine adapter.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from sqlalchemy.orm import Session

from orbit_backend.tasks.observation_params import semantic_params, semantic_type, sensor_mismatch
from orbit_backend.db.repository import Repository
from orbit_backend.domain import (
    ActionContract,
    Checkpoint,
    ExperimentRun,
    ExperimentSpec,
    ObservationContract,
    ObservationMapping,
    ObservationNormalization,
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
    action_contract_transform_mismatches,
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
WARM_START_TEACHER_FOLD = "teacher_fold"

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


def _same_joint_pos_semantics(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """Compare relative joint_pos semantics in field order; absolute contracts compare equal."""
    try:
        return list(contract_joint_pos_semantics(left).values()) == list(
            contract_joint_pos_semantics(right).values()
        )
    except JointPosSemanticsMissing:
        return False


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


def distillation_resume_source(session: Session, checkpoint_id: str) -> ExperimentRun | None:
    """The distillation run that wrote ``checkpoint_id``, or None."""
    checkpoint = Repository(session, Checkpoint).get(checkpoint_id)
    if checkpoint is None:
        return None
    run = Repository(session, ExperimentRun).get(checkpoint.run_id)
    if run is None or algorithm_kind(run.spec_snapshot.get("algorithm")) != DISTILLATION_ALGORITHM_KIND:
        return None
    return run


_RESUME_TEACHER_KEYS = (
    "file_hash",
    "normalization",
    "observation_contract",
    "action_contract",
    "network_architecture",
)
_RESUME_MAPPING_KEYS = (
    "student_observation_contract",
    "teacher_observation_contract",
    "student_action_contract",
    "teacher_action_contract",
)


def _resume_difference(prior: dict[str, Any], frozen: dict[str, Any], algo_snap: dict[str, Any]) -> str | None:
    """Name the first training input that differs from the source run."""
    before = {item["expert_id"]: item for item in prior.get("teachers") or []}
    after = {item["expert_id"]: item for item in frozen["teachers"]}
    if set(before) != set(after):
        return "teachers"
    for expert_id, teacher in after.items():
        for key in _RESUME_TEACHER_KEYS:
            if before[expert_id].get(key) != teacher.get(key):
                return f"teachers.{expert_id}.{key}"

    def mappings(rows: Any) -> list[str]:
        return sorted(
            json.dumps({key: row.get(key) for key in _RESUME_MAPPING_KEYS}, sort_keys=True)
            for row in rows or []
        )

    if mappings(prior.get("teacher_student_mappings")) != mappings(frozen["teacher_student_mappings"]):
        return "teacher_student_mappings"
    def unordered(rows: Any) -> list[str]:
        # Built in the order teachers were listed, which carries no meaning.
        return sorted(json.dumps(row, sort_keys=True) for row in rows or [])

    if unordered(prior.get("observation_mappings")) != unordered(frozen["observation_mappings"]):
        return "observation_mappings"
    for key in ("expert_rule_config", "student_observation_contract"):
        if prior.get(key) != frozen[key]:
            return key
    if (prior.get("algorithm") or {}).get("hyperparameters") != algo_snap.get("hyperparameters"):
        return "algorithm.hyperparameters"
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
    max_iterations: int | None = None,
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

    resume_source: ExperimentRun | None = None
    if resume_checkpoint_id:
        resume_source = distillation_resume_source(session, resume_checkpoint_id)
        if resume_source is None:
            return (
                _reject(
                    "INVALID_CHECKPOINT",
                    "distillation resume requires a checkpoint written by a distillation run",
                    "resume_checkpoint_id",
                ),
                None,
            )
        completed = Repository(session, Checkpoint).get(resume_checkpoint_id).iteration + 1
        if max_iterations is not None and completed >= max_iterations:
            return (
                _reject(
                    "INVALID_CHECKPOINT",
                    f"checkpoint already completed {completed} of {max_iterations} iterations; nothing to resume",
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

    warm_start_mode = ((algo_snap or {}).get("hyperparameters") or {}).get("warm_start")
    if (
        warm_start_mode == WARM_START_TEACHER_FOLD
        and not warm_start_teacher_artifact_id
        and not resume_checkpoint_id
    ):
        return (
            _reject(
                "WARM_START_TEACHER_INCOMPATIBLE",
                "warm_start 'teacher_fold' requires warm_start_teacher_artifact_id",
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
    if resume_source is not None:
        difference = _resume_difference(resume_source.spec_snapshot, frozen, algo_snap or {})
        if difference is not None:
            return (
                _reject(
                    "INVALID_CHECKPOINT",
                    f"cannot resume: {difference} differs from source run {resume_source.id}",
                    difference,
                ),
                None,
            )
    if warm_start_teacher_artifact_id:
        warm_start_expert_id: str | None = None
        for item in teachers:
            if (
                isinstance(item, dict)
                and str(item.get("policy_artifact_id") or "") == str(warm_start_teacher_artifact_id)
            ):
                warm_start_expert_id = str(item.get("expert_id") or "") or None
                break
        rejection, warm_teacher = _check_warm_start_teacher(
            session=session,
            store=store,
            spec=spec,
            artifact_id=warm_start_teacher_artifact_id,
            student=student,
            student_action_dim=student_action.dimension,
            action_dim=action_dim,
            algo_snap=algo_snap,
            task=task,
            warm_start_mode=str(warm_start_mode or ""),
            expert_rule_config=expert_rule_config,
            warm_start_expert_id=warm_start_expert_id,
        )
        if rejection is not None:
            return rejection, None
        frozen["warm_start_teacher"] = warm_teacher
    return None, frozen


def _actor_network(hyperparameters: dict[str, Any]) -> tuple[list[int], str]:
    hidden = hyperparameters.get("actor_hidden_dims") or [64, 64]
    return [int(item) for item in hidden], str(hyperparameters.get("activation") or "elu")


def _check_constant_zero_aux_field(field: Any, task: TaskRevision) -> CapabilityRejection | None:
    name = str(field.name or "")
    target = f"warm_start_teacher.observation_contract.fields.{name}"
    if str(field.component_type or "") != "vector_commands":
        return _reject(
            "WARM_START_AUX_NOT_CONSTANT",
            (
                f"teacher-only field {name!r} is not a vector_commands field; "
                "only constant-zero uniform_vector commands can be folded"
            ),
            target,
        )
    params = dict(field.params or {})
    command_name = str(params.get("command_name") or "")
    commands = {str(cmd.name or cmd.component_type or ""): cmd for cmd in (task.commands or [])}
    command = commands.get(command_name)
    if not command_name or command is None or str(command.component_type or "") != "uniform_vector":
        return _reject(
            "WARM_START_AUX_NOT_CONSTANT",
            (
                f"teacher-only field {name!r} references command {command_name!r}, "
                "which is not a declared uniform_vector command"
            ),
            target,
        )
    raw_params = dict(command.params or {})
    dimension = raw_params.get("dimension")
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
        return _reject(
            "WARM_START_AUX_NOT_CONSTANT",
            f"teacher-only field {name!r} command {command_name!r} has an invalid dimension",
            target,
        )

    def _bound(key: str) -> list[float] | None:
        raw = raw_params.get(key)
        if raw is None:
            return [0.0] * dimension
        if not isinstance(raw, (list, tuple)) or len(raw) != dimension:
            return None
        values: list[float] = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
                return None
            values.append(float(item))
        return values

    low = _bound("low")
    high = _bound("high")
    if low is None or high is None:
        return _reject(
            "WARM_START_AUX_NOT_CONSTANT",
            f"teacher-only field {name!r} command {command_name!r} has invalid bounds",
            target,
        )
    if any(value != 0.0 for value in low) or any(value != 0.0 for value in high):
        return _reject(
            "WARM_START_AUX_NOT_CONSTANT",
            (
                f"teacher-only field {name!r} command {command_name!r} is not constant zero "
                f"(low={low}, high={high}); dropped columns cannot be folded"
            ),
            target,
        )
    return None


def _canonical_params(value: Any) -> Any:
    """Canonical form for field params comparison (drop None, unify numeric types)."""
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key in sorted(value, key=str):
            item = value[key]
            if item is None:
                continue
            result[str(key)] = _canonical_params(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_canonical_params(item) for item in value]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        try:
            numeric = float(value)
        except OverflowError:
            return value
        if math.isfinite(numeric) and numeric.is_integer():
            return int(numeric)
        return value
    return value


def _contract_dict(contract: Any) -> dict[str, Any]:
    if isinstance(contract, dict):
        return contract
    dump = getattr(contract, "model_dump", None)
    if callable(dump):
        return dict(dump(mode="json"))
    return {}


def _field_declarations(contract: Any) -> dict[str, dict[str, Any]]:
    payload = _contract_dict(contract)
    return {
        str(field.get("name") or ""): field
        for field in (payload.get("fields") or [])
        if isinstance(field, dict)
    }


def _joint_pos_semantics_for(contract: Any, field_name: str) -> Any:
    field = _field_declarations(contract).get(field_name)
    if field is None or str(field.get("component_type") or "") != "joint_pos":
        return None
    payload = _contract_dict(contract)
    stored = payload.get("joint_pos_semantics")
    if isinstance(stored, dict) and field_name in stored:
        return _canonical_params(stored[field_name])
    params = field.get("params") or {}
    raw_relative = params.get("relative_to") if isinstance(params, dict) else None
    if raw_relative is None:
        return {"mode": "absolute"}
    return {"mode": "relative", "relative_to": str(raw_relative)}


def _check_mapped_field_semantics(
    *,
    student_contract: Any,
    teacher_contract: Any,
    student_field: str,
    teacher_field: str,
    target: str,
) -> CapabilityRejection | None:
    student_decl = _field_declarations(student_contract).get(student_field)
    teacher_decl = _field_declarations(teacher_contract).get(teacher_field)
    if student_decl is None or teacher_decl is None:
        return _reject(
            "WARM_START_TEACHER_INCOMPATIBLE",
            f"field declaration missing for mapped pair teacher {teacher_field!r} -> student {student_field!r}",
            target,
        )
    student_type = semantic_type(str(student_decl.get("component_type") or ""))
    teacher_type = semantic_type(str(teacher_decl.get("component_type") or ""))
    if student_type != teacher_type:
        return _reject(
            "WARM_START_TEACHER_INCOMPATIBLE",
            (
                f"mapped fields have different component_type: teacher {teacher_field!r} is "
                f"{teacher_type!r} vs student {student_field!r} is {student_type!r}"
            ),
            target,
        )
    student_params = _canonical_params(semantic_params(student_decl.get("params")))
    teacher_params = _canonical_params(semantic_params(teacher_decl.get("params")))
    if student_params != teacher_params:
        return _reject(
            "WARM_START_TEACHER_INCOMPATIBLE",
            (
                f"mapped fields have incompatible params: teacher {teacher_field!r} "
                f"{teacher_params!r} vs student {student_field!r} {student_params!r}"
            ),
            target,
        )
    problem = sensor_mismatch(teacher_decl, student_decl)
    if problem is not None:
        return _reject(
            "WARM_START_TEACHER_INCOMPATIBLE",
            f"student field {student_field!r} lacks the sensor error teacher {teacher_field!r} "
            f"was trained with: {problem}",
            target,
        )
    if student_type == "joint_pos":
        student_semantics = _joint_pos_semantics_for(student_contract, student_field)
        teacher_semantics = _joint_pos_semantics_for(teacher_contract, teacher_field)
        if student_semantics != teacher_semantics:
            return _reject(
                "WARM_START_TEACHER_INCOMPATIBLE",
                (
                    f"mapped joint_pos fields have incompatible semantics: teacher {teacher_field!r} "
                    f"{teacher_semantics!r} vs student {student_field!r} {student_semantics!r}"
                ),
                target,
            )
    return None


def _check_warm_start_transforms(
    expert_rule_config: dict[str, Any] | None,
    *,
    expert_ids: set[str],
    dropped_field_names: set[str],
) -> CapabilityRejection | None:
    """Mirror orbit_engine_mjlab.warm_start.check_teacher_input_transforms."""
    if not isinstance(expert_rule_config, dict):
        return None
    transforms = expert_rule_config.get("teacher_input_transforms") or []
    if not isinstance(transforms, list):
        return None
    for index, entry in enumerate(transforms):
        if not isinstance(entry, dict):
            continue
        if str(entry.get("expert_id") or "") not in expert_ids:
            continue
        fields = entry.get("fields") or []
        if (
            str(entry.get("op") or "") == "zero"
            and str(entry.get("stage") or "") == "pre_norm"
            and isinstance(fields, list)
            and bool(fields)
            and all(isinstance(name, str) and name in dropped_field_names for name in fields)
        ):
            continue
        return _reject(
            "WARM_START_TRANSFORMS_UNSUPPORTED",
            (
                f"teacher_input_transforms[{index}] targets warm-start expert "
                f"{entry.get('expert_id')!r} and cannot be folded into warm start weights; "
                "only a pre_norm zero on dropped constant-zero aux fields is exact"
            ),
            f"expert_rule_config.teacher_input_transforms[{index}]",
        )
    return None


def _check_warm_start_fold_contracts(
    *,
    task: TaskRevision,
    artifact: PolicyArtifact,
    student: ObservationContract,
    algo_snap: dict[str, Any] | None,
    expert_rule_config: dict[str, Any] | None = None,
    warm_start_expert_id: str | None = None,
) -> tuple[CapabilityRejection | None, dict[str, Any] | None]:
    """Preflight a teacher_fold warm start from declared contracts and commands."""
    target = "warm_start_teacher_artifact_id"
    teacher_obs = dict(artifact.observation_contract or {})
    teacher_normalization = dict(artifact.normalization or {})
    student_mode = str(student.normalization.mode or "none")
    if student_mode != "none":
        return (
            _reject(
                "WARM_START_NORMALIZATION_UNSUPPORTED",
                (
                    "teacher_fold warm start requires the student observation contract normalization "
                    f"mode 'none' (got {student_mode!r})"
                ),
                f"observation_contracts.{student.contract_id}.normalization.mode",
            ),
            None,
        )
    hparams = dict((algo_snap or {}).get("hyperparameters") or {})
    if bool(hparams.get("obs_normalization", False)):
        return (
            _reject(
                "WARM_START_NORMALIZATION_UNSUPPORTED",
                "teacher_fold warm start requires obs_normalization disabled",
                "algorithm.hyperparameters.obs_normalization",
            ),
            None,
        )
    try:
        # Same eps rule as the engine teacher loader: (x - mean) / (std + eps).
        ObservationNormalization.model_validate({"eps": teacher_normalization.get("eps")})
    except (ValidationError, OverflowError):
        return (
            _reject(
                "WARM_START_NORMALIZATION_UNSUPPORTED",
                "teacher normalization eps must be a finite number >= 0",
                "warm_start_teacher.normalization.eps",
            ),
            None,
        )
    teacher_mode = str(teacher_normalization.get("mode") or "none")
    if teacher_mode not in ("none", "independent"):
        return (
            _reject(
                "OBS_MAPPING_INCOMPATIBLE",
                f"unsupported teacher normalization mode {teacher_mode!r}",
                "warm_start_teacher.normalization.mode",
            ),
            None,
        )
    if teacher_mode == "independent":
        mean = teacher_normalization.get("mean")
        std = teacher_normalization.get("std")
        if not isinstance(mean, list) or not isinstance(std, list) or not mean or len(mean) != len(std):
            return (
                _reject(
                    "OBS_MAPPING_INCOMPATIBLE",
                    "teacher normalization mean and std must be non-empty lists of equal length",
                    "warm_start_teacher.normalization",
                ),
                None,
            )
        for label, values in (("mean", mean), ("std", std)):
            for value_index, value in enumerate(values):
                valid = not isinstance(value, bool) and isinstance(value, (int, float))
                if valid:
                    try:
                        valid = math.isfinite(float(value))
                    except OverflowError:
                        valid = False
                if not valid:
                    return (
                        _reject(
                            "OBS_MAPPING_INCOMPATIBLE",
                            f"teacher normalization {label} contains an invalid value",
                            f"warm_start_teacher.normalization.{label}[{value_index}]",
                        ),
                        None,
                    )
                if label == "std" and float(value) <= 0.0:
                    return (
                        _reject(
                            "OBS_MAPPING_INCOMPATIBLE",
                            "teacher normalization std must be positive",
                            f"warm_start_teacher.normalization.std[{value_index}]",
                        ),
                        None,
                    )

    contracts = resolve_observation_contracts(task)
    teacher_contract: ObservationContract | None = None
    artifact_contract_id = str(teacher_obs.get("contract_id") or "")
    if artifact_contract_id:
        for contract in contracts:
            if contract.role == "teacher" and str(contract.contract_id) == artifact_contract_id:
                teacher_contract = contract
                break
    if teacher_contract is None:
        artifact_policy_id = str(teacher_obs.get("policy_id") or "")
        if artifact_policy_id:
            for contract in contracts:
                if contract.role == "teacher" and str(contract.policy_id) == artifact_policy_id:
                    teacher_contract = contract
                    break
    if teacher_contract is None:
        return (
            _reject(
                "WARM_START_TEACHER_INCOMPATIBLE",
                "task revision does not declare a teacher observation contract matching the warm start teacher",
                target,
            ),
            None,
        )
    task_teacher_payload = teacher_contract.model_dump(mode="json")
    if _contract_names(teacher_obs) != _contract_names(task_teacher_payload):
        return (
            _reject(
                "WARM_START_TEACHER_INCOMPATIBLE",
                "warm start teacher observation contract fields do not match the task teacher contract",
                "warm_start_teacher.observation_contract.fields",
            ),
            None,
        )
    artifact_fields = _field_declarations(teacher_obs)
    for name, task_field in _field_declarations(task_teacher_payload).items():
        artifact_field = artifact_fields.get(name) or {}
        if semantic_type(str(artifact_field.get("component_type") or "")) != semantic_type(
            str(task_field.get("component_type") or "")
        ) or _canonical_params(semantic_params(artifact_field.get("params"))) != _canonical_params(
            semantic_params(task_field.get("params"))
        ) or sensor_mismatch(artifact_field, task_field) is not None:
            return (
                _reject(
                    "WARM_START_TEACHER_INCOMPATIBLE",
                    (
                        f"warm start teacher artifact field {name!r} does not match the task teacher "
                        "contract component_type/params"
                    ),
                    f"warm_start_teacher.observation_contract.fields.{name}",
                ),
                None,
            )
    try:
        task_semantics = with_task_semantics(task_teacher_payload, task.scene)
    except JointPosParamError as exc:
        return _reject("TASK_INVALID", exc.message, "observation_contracts"), None
    if not _same_joint_pos_semantics(teacher_obs, task_semantics):
        return (
            _reject(
                "WARM_START_TEACHER_INCOMPATIBLE",
                "warm start teacher joint_pos semantics (HOME) do not match the task teacher contract",
                "warm_start_teacher.observation_contract.joint_pos_semantics",
            ),
            None,
        )
    declared_artifact = teacher_obs.get("declared_dimension")
    declared_teacher = task_teacher_payload.get("declared_dimension")
    if (
        declared_artifact is not None
        and declared_teacher is not None
        and int(declared_artifact) != int(declared_teacher)
    ):
        return (
            _reject(
                "WARM_START_TEACHER_INCOMPATIBLE",
                (
                    f"warm start teacher declared dimension {declared_artifact} does not match "
                    f"task teacher contract dimension {declared_teacher}"
                ),
                "warm_start_teacher.observation_contract.declared_dimension",
            ),
            None,
        )
    teacher_dimension = declared_artifact if declared_artifact is not None else declared_teacher
    student_dimension = student.declared_dimension
    if (
        teacher_dimension is not None
        and student_dimension is not None
        and int(teacher_dimension) < int(student_dimension)
    ):
        return (
            _reject(
                "WARM_START_TEACHER_INCOMPATIBLE",
                (
                    f"teacher observation dimension {int(teacher_dimension)} is smaller than "
                    f"student dimension {int(student_dimension)}"
                ),
                "warm_start_teacher",
            ),
            None,
        )
    if teacher_mode == "independent" and teacher_dimension is not None:
        mean = teacher_normalization.get("mean") or []
        std = teacher_normalization.get("std") or []
        if len(mean) != int(teacher_dimension) or len(std) != int(teacher_dimension):
            return (
                _reject(
                    "WARM_START_NORMALIZATION_UNSUPPORTED",
                    (
                        f"teacher normalization dimension ({len(mean)}/{len(std)}) does not match "
                        f"teacher observation dimension {int(teacher_dimension)}"
                    ),
                    "warm_start_teacher.normalization",
                ),
                None,
            )

    mapping: ObservationMapping | None = None
    wanted = {student.contract_id, teacher_contract.contract_id}
    for item in task.observation_mappings:
        if {item.source_contract_id, item.target_contract_id} == wanted:
            mapping = item
            break
    if mapping is None:
        return (
            _reject(
                "WARM_START_TEACHER_INCOMPATIBLE",
                (
                    "observation mapping between student contract "
                    f"{student.contract_id!r} and warm start teacher contract "
                    f"{teacher_contract.contract_id!r} is missing"
                ),
                "observation_mappings",
            ),
            None,
        )
    mapping_target = f"observation_mappings.{mapping.mapping_id}"
    diagnostics: list[ValidationItem] = []
    validate_observation_contracts(contracts, [mapping], diagnostics=diagnostics)
    errors = [item for item in diagnostics if item.level == "ERROR"]
    if errors:
        first = errors[0]
        return (
            _reject(
                "WARM_START_TEACHER_INCOMPATIBLE",
                f"warm start teacher observation mapping is invalid: {first.message}",
                first.target,
            ),
            None,
        )
    if (
        str(mapping.timestep or "") != str(student.timestep or "")
        or str(teacher_contract.timestep or "") != str(student.timestep or "")
    ):
        return (
            _reject(
                "OBS_MAPPING_TIMESTEP_MISMATCH",
                "student and warm start teacher observation contracts must share the same physical timestep",
                f"{mapping_target}.timestep",
            ),
            None,
        )

    student_names = [field.name for field in student.fields]
    teacher_names = [field.name for field in teacher_contract.fields]
    invert = (
        mapping.source_contract_id == student.contract_id
        and mapping.target_contract_id == teacher_contract.contract_id
    )
    teacher_to_student: dict[str, str] = {}
    student_to_teacher: dict[str, str] = {}
    for item in mapping.field_map:
        source_field = str(item.source_field or "")
        target_field = str(item.target_field or "")
        teacher_field, student_field = (
            (target_field, source_field) if invert else (source_field, target_field)
        )
        if teacher_field not in teacher_names:
            return (
                _reject(
                    "WARM_START_TEACHER_INCOMPATIBLE",
                    f"observation mapping references unknown teacher field {teacher_field!r}",
                    f"{mapping_target}.field_map",
                ),
                None,
            )
        if student_field not in student_names:
            return (
                _reject(
                    "WARM_START_TEACHER_INCOMPATIBLE",
                    f"observation mapping references unknown student field {student_field!r}",
                    f"{mapping_target}.field_map",
                ),
                None,
            )
        if teacher_field in teacher_to_student or student_field in student_to_teacher:
            return (
                _reject(
                    "WARM_START_TEACHER_INCOMPATIBLE",
                    f"observation mapping duplicates field {teacher_field!r} -> {student_field!r}",
                    f"{mapping_target}.field_map",
                ),
                None,
            )
        semantics_rejection = _check_mapped_field_semantics(
            student_contract=student,
            teacher_contract=teacher_contract,
            student_field=student_field,
            teacher_field=teacher_field,
            target=f"{mapping_target}.field_map",
        )
        if semantics_rejection is not None:
            return semantics_rejection, None
        teacher_to_student[teacher_field] = student_field
        student_to_teacher[student_field] = teacher_field
    uncovered = [name for name in student_names if name not in student_to_teacher]
    if uncovered:
        return (
            _reject(
                "WARM_START_TEACHER_INCOMPATIBLE",
                (
                    "observation mapping is incomplete; student fields without a teacher source: "
                    + ", ".join(repr(name) for name in uncovered)
                ),
                f"{mapping_target}.field_map",
            ),
            None,
        )
    for field in teacher_contract.fields:
        if field.name in teacher_to_student:
            continue
        rejection = _check_constant_zero_aux_field(field, task)
        if rejection is not None:
            return rejection, None
    dropped_field_names = {field.name for field in teacher_contract.fields if field.name not in teacher_to_student}
    candidate_expert_ids = {
        value
        for value in (
            warm_start_expert_id,
            str(teacher_contract.policy_id or ""),
            str(teacher_obs.get("policy_id") or ""),
        )
        if value
    }
    transform_rejection = _check_warm_start_transforms(
        expert_rule_config,
        expert_ids=candidate_expert_ids,
        dropped_field_names=dropped_field_names,
    )
    if transform_rejection is not None:
        return transform_rejection, None

    return None, {
        "observation_contract": teacher_obs,
        "normalization": teacher_normalization,
        "network_architecture": dict(artifact.network_architecture or {}),
        "policy_id": str(teacher_obs.get("policy_id") or ""),
    }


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
    task: TaskRevision | None = None,
    warm_start_mode: str = "",
    expert_rule_config: dict[str, Any] | None = None,
    warm_start_expert_id: str | None = None,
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
    fold_metadata: dict[str, Any] | None = None
    if warm_start_mode == WARM_START_TEACHER_FOLD:
        if task is None:
            return (
                _reject(
                    "WARM_START_TEACHER_INCOMPATIBLE",
                    "teacher_fold warm start requires the task revision contracts",
                    target,
                ),
                None,
            )
        fold_rejection, fold_metadata = _check_warm_start_fold_contracts(
            task=task,
            artifact=artifact,
            student=student,
            algo_snap=algo_snap,
            expert_rule_config=expert_rule_config,
            warm_start_expert_id=warm_start_expert_id,
        )
        if fold_rejection is not None:
            return fold_rejection, None
    else:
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
        try:
            student_payload = (
                policy_input_contract(task, policy_id="student")
                if task is not None
                else student.model_dump(mode="json")
            )
        except JointPosParamError as exc:
            return _reject("TASK_INVALID", exc.message, "observation_contracts"), None
        if not _same_joint_pos_semantics(dict(artifact.observation_contract or {}), student_payload):
            return (
                _reject(
                    "WARM_START_TEACHER_INCOMPATIBLE",
                    "teacher joint_pos semantics do not match the student observation contract",
                    target,
                ),
                None,
            )
    teacher_action = _as_action(dict(artifact.action_contract or {}), policy_id="warm_start_teacher")
    teacher_action_dim = teacher_action.dimension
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
    if task is not None:
        student_action = _task_action(
            task, policy_id="student", action_dim=int(expected_action_dim)
        )
        mismatched_fields = action_contract_transform_mismatches(student_action, teacher_action)
        if mismatched_fields:
            return (
                _reject(
                    "WARM_START_TEACHER_INCOMPATIBLE",
                    (
                        "teacher action "
                        + ", ".join(mismatched_fields)
                        + " does not match the student task action contract"
                    ),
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
    payload = {
        "policy_artifact_id": artifact.id,
        "version": artifact.version,
        "file_hash": artifact.file_hash,
        "checkpoint_relative_path": artifact.checkpoint_relative_path,
        "normalization_mode": str(dict(artifact.normalization or {}).get("mode") or "none"),
    }
    if fold_metadata is not None:
        payload.update(fold_metadata)
    return None, payload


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

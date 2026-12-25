"""Control-plane distillation start checks.

Must never import torch, mjlab, warp, or orbit_engine_mjlab.
Training Service calls this module; loss math stays in the engine adapter.
"""

from __future__ import annotations

import hashlib
import math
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


def _payloads_align(left: dict[str, Any], right: dict[str, Any]) -> str | None:
    if _contract_names(left) != _contract_names(right):
        return "fields[].name"
    if left.get("declared_dimension") != right.get("declared_dimension"):
        return "declared_dimension"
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

    warm_start_mode = ((algo_snap or {}).get("hyperparameters") or {}).get("warm_start")
    if warm_start_mode == WARM_START_TEACHER_FOLD and not warm_start_teacher_artifact_id:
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
    student_payload = policy_input_contract(task, policy_id="student")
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
        mismatch = _payloads_align(artifact_obs, teacher_task_contract.model_dump(mode="json"))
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
            if _payloads_align(mapped_student, student_payload) is not None:
                continue
            if _payloads_align(mapped_teacher, teacher_task_contract.model_dump(mode="json")) is not None:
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
            task=task,
            warm_start_mode=str(warm_start_mode or ""),
        )
        if rejection is not None:
            return rejection, None
        frozen["warm_start_teacher"] = warm_teacher
    return None, frozen


def _actor_network(hyperparameters: dict[str, Any]) -> tuple[list[int], str]:
    hidden = hyperparameters.get("actor_hidden_dims") or [64, 64]
    return [int(item) for item in hidden], str(hyperparameters.get("activation") or "elu")


def _warm_start_normalization_eps(
    normalization: dict[str, Any],
) -> tuple[CapabilityRejection | None, float]:
    """Mirror orbit_engine_mjlab.warm_start.warm_start_normalization_eps (ORW-71 hook)."""
    if "eps" not in normalization:
        return None, 0.0
    raw = normalization["eps"]
    if raw is None:
        # Optional field serialized as null means legacy /std (ORW-71).
        return None, 0.0
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return (
            _reject(
                "WARM_START_NORMALIZATION_UNSUPPORTED",
                "teacher normalization eps must be a finite non-negative number",
                "warm_start_teacher.normalization.eps",
            ),
            None,
        )
    try:
        value = float(raw)
    except OverflowError:
        value = math.inf
    if not math.isfinite(value) or value < 0.0:
        return (
            _reject(
                "WARM_START_NORMALIZATION_UNSUPPORTED",
                "teacher normalization eps must be a finite non-negative number",
                "warm_start_teacher.normalization.eps",
            ),
            None,
        )
    return None, value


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


def _check_warm_start_fold_contracts(
    *,
    task: TaskRevision,
    artifact: PolicyArtifact,
    student: ObservationContract,
    algo_snap: dict[str, Any] | None,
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
    eps_rejection, _ = _warm_start_normalization_eps(teacher_normalization)
    if eps_rejection is not None:
        return eps_rejection, None

    contracts = resolve_observation_contracts(task)
    teacher_contract: ObservationContract | None = None
    for contract in contracts:
        if contract.role != "teacher":
            continue
        if _payloads_align(teacher_obs, contract.model_dump(mode="json")) is None:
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

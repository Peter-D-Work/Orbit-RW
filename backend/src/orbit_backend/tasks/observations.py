"""Heterogeneous observation contracts, mappings, and legacy list migration.

Control-plane only: no torch, mjlab, or warp. Validation fails closed and never
pads zeros or truncates vectors.
"""

from __future__ import annotations

import math
from typing import Any

from orbit_backend.domain import (
    ActionContract,
    ActionJointActuatorMap,
    ObservationContract,
    ObservationFieldMap,
    ObservationMapping,
    ObservationNormalization,
    TaskComponentRef,
    TaskRevision,
)
from orbit_backend.tasks.action_clip import ActionClipError, parse_action_clip
from orbit_backend.tasks.joint_pos import JointPosParamError, with_task_semantics
from orbit_backend.tasks.registry import get_component


def _item(level: str, code: str, message: str, target: str) -> Any:
    from orbit_backend.tasks.validate import ValidationItem

    return ValidationItem(level, code, message, target)  # type: ignore[arg-type]


LEGACY_SOURCE = "robot_state"
LEGACY_TIMESTEP = "control_step"
STUDENT_CONTRACT_ID = "student"
CRITIC_CONTRACT_ID = "critic"
EVALUATION_CONTRACT_ID = "evaluation"

_DEFAULT_FRAMES: dict[str, str] = {
    "base_lin_vel": "body",
    "base_ang_vel": "body",
    "projected_gravity": "body",
    "joint_pos": "joint",
    "joint_vel": "joint",
    "last_action": "action",
    "velocity_commands": "command",
    "vector_commands": "command",
    "contact": "body",
    "sensor_reading": "sensor",
    "imu_ang_vel": "body",
    "imu_projected_gravity": "body",
    "foot_height": "world",
    "foot_air_time": "body",
    "foot_contact": "body",
    "foot_contact_forces": "world",
}


def component_payload(item: TaskComponentRef | dict[str, Any]) -> dict[str, Any]:
    if isinstance(item, TaskComponentRef):
        return {
            "name": item.name,
            "component_type": item.component_type,
            "params": dict(item.params),
            "weight": item.weight,
        }
    return {
        "name": str(item.get("name") or item.get("component_type") or ""),
        "component_type": str(item.get("component_type") or ""),
        "params": dict(item.get("params") or {}),
        "weight": item.get("weight"),
    }


def _field_unit(component_type: str) -> str:
    builtin = get_component(component_type)
    if builtin is not None and builtin.output_unit:
        return builtin.output_unit
    return "1"


def _field_frame(component_type: str) -> str:
    return _DEFAULT_FRAMES.get(component_type, "body")


def migrate_legacy_observation_contracts(
    observations: list[TaskComponentRef] | list[dict[str, Any]],
) -> list[ObservationContract]:
    """Turn a single observations list into compatible student/critic/evaluation contracts."""
    fields = [
        item if isinstance(item, TaskComponentRef) else TaskComponentRef.model_validate(item)
        for item in observations
    ]
    units = {item.name: _field_unit(item.component_type) for item in fields}
    frames = {item.name: _field_frame(item.component_type) for item in fields}
    def _contract(contract_id: str, role: str, policy_id: str) -> ObservationContract:
        return ObservationContract(
            contract_id=contract_id,
            role=role,  # type: ignore[arg-type]
            policy_id=policy_id,
            fields=list(fields),
            source=LEGACY_SOURCE,
            timestep=LEGACY_TIMESTEP,
            units=dict(units),
            frames=dict(frames),
            normalization=ObservationNormalization(),
        )

    return [
        _contract(STUDENT_CONTRACT_ID, "student", STUDENT_CONTRACT_ID),
        _contract(CRITIC_CONTRACT_ID, "critic", CRITIC_CONTRACT_ID),
        _contract(EVALUATION_CONTRACT_ID, "evaluation", STUDENT_CONTRACT_ID),
    ]


def resolve_observation_contracts(task: TaskRevision) -> list[ObservationContract]:
    if task.observation_contracts:
        return list(task.observation_contracts)
    if not task.observations:
        return []
    return migrate_legacy_observation_contracts(task.observations)


def resolved_contract_payloads(task: TaskRevision) -> list[dict[str, Any]]:
    """Resolved contracts for API responses; relative joint_pos ones carry their semantics.

    Absolute contracts are returned unchanged, so legacy responses gain no keys.
    """
    payloads: list[dict[str, Any]] = []
    for contract in resolve_observation_contracts(task):
        payload = contract.model_dump(mode="json")
        try:
            derived = with_task_semantics(payload, task.scene)
        except JointPosParamError:
            derived = payload  # task validation reports the invalid params / HOME
        payloads.append(derived if "joint_pos_semantics" in derived else payload)
    return payloads


def student_observation_fields(task: TaskRevision) -> list[TaskComponentRef]:
    for contract in resolve_observation_contracts(task):
        if contract.role == "student":
            return list(contract.fields)
    return list(task.observations)


def contract_field_names(contract: ObservationContract) -> frozenset[str]:
    """Return ObservationContract.fields[].name values. Never vector indices."""
    return frozenset(field.name for field in contract.fields if field.name)


def observation_contract_field_index(task: TaskRevision) -> dict[str, frozenset[str]]:
    """Map contract_id to the field names declared on that contract."""
    return {
        contract.contract_id: contract_field_names(contract)
        for contract in resolve_observation_contracts(task)
        if contract.contract_id
    }


def policy_input_contract(
    task: TaskRevision | dict[str, Any],
    *,
    policy_id: str = STUDENT_CONTRACT_ID,
) -> dict[str, Any]:
    """Return the input contract for one policy. Student export never includes teacher fields."""
    if isinstance(task, TaskRevision):
        contracts = resolve_observation_contracts(task)
        payload_contracts = [item.model_dump(mode="json") for item in contracts]
    else:
        raw_contracts = task.get("observation_contracts") or []
        if raw_contracts:
            payload_contracts = [dict(item) for item in raw_contracts if isinstance(item, dict)]
        else:
            migrated = migrate_legacy_observation_contracts(task.get("observations") or [])
            payload_contracts = [item.model_dump(mode="json") for item in migrated]
    selected: dict[str, Any] | None = None
    for contract in payload_contracts:
        if str(contract.get("contract_id") or "") == policy_id:
            selected = contract
            break
    if selected is None:
        for contract in payload_contracts:
            if str(contract.get("role") or "") == policy_id:
                selected = contract
                break
    if selected is None:
        for contract in payload_contracts:
            if str(contract.get("policy_id") or "") == policy_id:
                selected = contract
                break
    if selected is None and policy_id == STUDENT_CONTRACT_ID:
        for contract in payload_contracts:
            if contract.get("role") == "student":
                selected = contract
                break
    if selected is None:
        raise ValueError(f"observation contract not found for policy {policy_id!r}")

    selected_fields = [
        component_payload(field)
        for field in (selected.get("fields") or [])
        if isinstance(field, (dict, TaskComponentRef))
    ]
    if selected.get("role") == "student":
        teacher_only = {
            str(field.get("name") or "")
            for contract in payload_contracts
            if contract.get("role") == "teacher"
            for field in (contract.get("fields") or [])
            if isinstance(field, dict)
        } - {item["name"] for item in selected_fields}
        selected_fields = [item for item in selected_fields if item["name"] not in teacher_only]
    result = {
        "contract_id": selected.get("contract_id"),
        "role": selected.get("role"),
        "policy_id": selected.get("policy_id"),
        "fields": selected_fields,
        "source": selected.get("source"),
        "timestep": selected.get("timestep"),
        "units": dict(selected.get("units") or {}),
        "frames": dict(selected.get("frames") or {}),
        "normalization": dict(selected.get("normalization") or {}),
        "declared_dimension": selected.get("declared_dimension"),
    }
    scene = task.scene if isinstance(task, TaskRevision) else task.get("scene")
    return with_task_semantics(result, scene)


def observation_group_name(contract: ObservationContract | dict[str, Any]) -> str:
    role = contract.role if isinstance(contract, ObservationContract) else str(contract.get("role") or "")
    policy_id = (
        contract.policy_id if isinstance(contract, ObservationContract) else str(contract.get("policy_id") or "")
    )
    if role == "student":
        return "actor"
    if role == "critic":
        return "critic"
    if role == "teacher":
        safe = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in policy_id) or "teacher"
        return f"teacher_{safe}"
    if role == "privileged":
        return "privileged"
    if role == "evaluation":
        return "evaluation"
    return policy_id or role or "observation"


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_observation_contracts(
    contracts: list[ObservationContract],
    mappings: list[ObservationMapping],
    *,
    diagnostics: list[Any],
) -> None:
    seen_ids: set[str] = set()
    by_id: dict[str, ObservationContract] = {}
    student_count = 0
    for index, contract in enumerate(contracts):
        target = f"observation_contracts[{index}]"
        if not _nonempty(contract.contract_id):
            diagnostics.append(
                _item("ERROR", "OBS_CONTRACT_MISSING_ID", "contract_id is required", f"{target}.contract_id")
            )
        elif contract.contract_id in seen_ids:
            diagnostics.append(
                _item(
                    "ERROR",
                    "OBS_CONTRACT_DUPLICATE_ID",
                    f"duplicate contract_id {contract.contract_id!r}",
                    f"{target}.contract_id",
                )
            )
        else:
            seen_ids.add(contract.contract_id)
            by_id[contract.contract_id] = contract
        if not _nonempty(contract.policy_id):
            diagnostics.append(
                _item("ERROR", "OBS_CONTRACT_MISSING_POLICY", "policy_id is required", f"{target}.policy_id")
            )
        if contract.role == "student":
            student_count += 1
        if not _nonempty(contract.source):
            diagnostics.append(
                _item(
                    "ERROR",
                    "OBS_CONTRACT_MISSING_SOURCE",
                    "observation contract is missing source declaration",
                    f"{target}.source",
                )
            )
        if not _nonempty(contract.timestep):
            diagnostics.append(
                _item(
                    "ERROR",
                    "OBS_CONTRACT_MISSING_TIMESTEP",
                    "observation contract is missing timestep declaration",
                    f"{target}.timestep",
                )
            )
        if not contract.fields:
            diagnostics.append(
                _item(
                    "ERROR",
                    "OBS_CONTRACT_EMPTY_FIELDS",
                    "observation contract fields must not be empty",
                    f"{target}.fields",
                )
            )
        field_names: set[str] = set()
        for field_index, field in enumerate(contract.fields):
            field_target = f"{target}.fields[{field_index}].{field.name}"
            if field.name in field_names:
                diagnostics.append(
                    _item(
                        "ERROR",
                        "OBS_CONTRACT_DUPLICATE_FIELD",
                        f"duplicate observation field {field.name!r}",
                        field_target,
                    )
                )
            field_names.add(field.name)
            unit = contract.units.get(field.name)
            frame = contract.frames.get(field.name)
            if not _nonempty(unit):
                diagnostics.append(
                    _item(
                        "ERROR",
                        "OBS_CONTRACT_MISSING_UNIT",
                        f"observation field {field.name!r} is missing unit declaration",
                        f"{target}.units.{field.name}",
                    )
                )
            if not _nonempty(frame):
                diagnostics.append(
                    _item(
                        "ERROR",
                        "OBS_CONTRACT_MISSING_FRAME",
                        f"observation field {field.name!r} is missing coordinate frame declaration",
                        f"{target}.frames.{field.name}",
                    )
                )
        stats = contract.normalization
        if stats.mean or stats.std:
            if stats.mean and stats.std and len(stats.mean) != len(stats.std):
                diagnostics.append(
                    _item(
                        "ERROR",
                        "OBS_NORMALIZATION_DIM_MISMATCH",
                        "normalization mean and std lengths must match",
                        f"{target}.normalization",
                    )
                )
            for label, values in (("mean", stats.mean), ("std", stats.std)):
                for value_index, value in enumerate(values):
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                        diagnostics.append(
                            _item(
                                "ERROR",
                                "OBS_MAPPING_INVALID_VALUE",
                                f"normalization {label} contains an invalid value",
                                f"{target}.normalization.{label}[{value_index}]",
                            )
                        )
                    elif label == "std" and float(value) <= 0.0:
                        diagnostics.append(
                            _item(
                                "ERROR",
                                "OBS_MAPPING_INVALID_VALUE",
                                "normalization std must be positive",
                                f"{target}.normalization.std[{value_index}]",
                            )
                        )

    if contracts and student_count == 0:
        diagnostics.append(
            _item(
                "ERROR",
                "OBS_CONTRACT_MISSING_STUDENT",
                "heterogeneous observation contracts require a student contract",
                "observation_contracts",
            )
        )

    for index, mapping in enumerate(mappings):
        target = f"observation_mappings[{index}]"
        if not _nonempty(mapping.source):
            diagnostics.append(
                _item(
                    "ERROR",
                    "OBS_MAPPING_MISSING_SOURCE",
                    "observation mapping is missing source declaration",
                    f"{target}.source",
                )
            )
        if not _nonempty(mapping.unit):
            diagnostics.append(
                _item(
                    "ERROR",
                    "OBS_MAPPING_MISSING_UNIT",
                    "observation mapping is missing unit declaration",
                    f"{target}.unit",
                )
            )
        if not _nonempty(mapping.frame):
            diagnostics.append(
                _item(
                    "ERROR",
                    "OBS_MAPPING_MISSING_FRAME",
                    "observation mapping is missing coordinate frame declaration",
                    f"{target}.frame",
                )
            )
        if not _nonempty(mapping.timestep):
            diagnostics.append(
                _item(
                    "ERROR",
                    "OBS_MAPPING_MISSING_TIMESTEP",
                    "observation mapping is missing timestep declaration",
                    f"{target}.timestep",
                )
            )
        if mapping.missing != "reject":
            diagnostics.append(
                _item(
                    "ERROR",
                    "OBS_MAPPING_INCOMPATIBLE",
                    "missing observation values must be rejected; silent fill is not allowed",
                    f"{target}.missing",
                )
            )
        source_contract = by_id.get(mapping.source_contract_id)
        dest_contract = by_id.get(mapping.target_contract_id)
        if source_contract is None:
            diagnostics.append(
                _item(
                    "ERROR",
                    "OBS_MAPPING_INCOMPATIBLE",
                    f"source contract {mapping.source_contract_id!r} does not exist",
                    f"{target}.source_contract_id",
                )
            )
        if dest_contract is None:
            diagnostics.append(
                _item(
                    "ERROR",
                    "OBS_MAPPING_INCOMPATIBLE",
                    f"target contract {mapping.target_contract_id!r} does not exist",
                    f"{target}.target_contract_id",
                )
            )
        if source_contract is not None and dest_contract is not None:
            if _nonempty(mapping.timestep) and (
                mapping.timestep != source_contract.timestep or mapping.timestep != dest_contract.timestep
            ):
                diagnostics.append(
                    _item(
                        "ERROR",
                        "OBS_MAPPING_TIMESTEP_MISMATCH",
                        (
                            f"mapping timestep {mapping.timestep!r} does not match "
                            f"source {source_contract.timestep!r} and target {dest_contract.timestep!r}"
                        ),
                        f"{target}.timestep",
                    )
                )
            source_fields = {field.name: field for field in source_contract.fields}
            dest_fields = {field.name: field for field in dest_contract.fields}
            if not mapping.field_map:
                diagnostics.append(
                    _item(
                        "ERROR",
                        "OBS_MAPPING_MISSING_FIELD",
                        "observation mapping field_map must not be empty",
                        f"{target}.field_map",
                    )
                )
            for field_index, item in enumerate(mapping.field_map):
                field_target = f"{target}.field_map[{field_index}]"
                if item.source_field not in source_fields:
                    diagnostics.append(
                        _item(
                            "ERROR",
                            "OBS_MAPPING_MISSING_FIELD",
                            f"source field {item.source_field!r} is missing from contract {source_contract.contract_id}",
                            f"{field_target}.source_field",
                        )
                    )
                if item.target_field not in dest_fields:
                    diagnostics.append(
                        _item(
                            "ERROR",
                            "OBS_MAPPING_MISSING_FIELD",
                            f"target field {item.target_field!r} is missing from contract {dest_contract.contract_id}",
                            f"{field_target}.target_field",
                        )
                    )
                if item.source_field in source_fields and item.target_field in dest_fields:
                    source_unit = source_contract.units.get(item.source_field)
                    dest_unit = dest_contract.units.get(item.target_field)
                    source_frame = source_contract.frames.get(item.source_field)
                    dest_frame = dest_contract.frames.get(item.target_field)
                    if source_unit != dest_unit or (
                        _nonempty(mapping.unit) and mapping.unit not in {source_unit, "per_field"}
                    ):
                        diagnostics.append(
                            _item(
                                "ERROR",
                                "OBS_MAPPING_INCOMPATIBLE",
                                (
                                    f"unit mismatch for field {item.source_field!r} -> {item.target_field!r}: "
                                    f"{source_unit!r} vs {dest_unit!r}"
                                ),
                                f"{field_target}.unit",
                            )
                        )
                    if source_frame != dest_frame or (
                        _nonempty(mapping.frame) and mapping.frame not in {source_frame, "per_field"}
                    ):
                        diagnostics.append(
                            _item(
                                "ERROR",
                                "OBS_MAPPING_INCOMPATIBLE",
                                (
                                    f"coordinate frame mismatch for field {item.source_field!r} -> "
                                    f"{item.target_field!r}: {source_frame!r} vs {dest_frame!r}"
                                ),
                                f"{field_target}.frame",
                            )
                        )


def apply_observation_mapping(
    mapping: ObservationMapping,
    *,
    source_contract: ObservationContract,
    target_contract: ObservationContract,
    source_values: dict[str, list[float]],
    source_timestep: str,
    target_timestep: str,
    field_dims: dict[str, int] | None = None,
) -> dict[str, list[float]]:
    """Apply a mapping. Missing, invalid, or unsynchronized values are rejected."""
    diagnostics: list[Any] = []
    validate_observation_contracts(
        [source_contract, target_contract],
        [mapping],
        diagnostics=diagnostics,
    )
    if source_timestep != target_timestep or source_timestep != mapping.timestep:
        diagnostics.append(
            _item(
                "ERROR",
                "OBS_MAPPING_TIMESTEP_MISMATCH",
                (
                    f"timestep mismatch: source {source_timestep!r}, target {target_timestep!r}, "
                    f"mapping {mapping.timestep!r}"
                ),
                f"observation_mappings.{mapping.mapping_id}.timestep",
            )
        )
    output: dict[str, list[float]] = {}
    dims = field_dims or {}
    for item in mapping.field_map:
        if item.source_field not in source_values:
            diagnostics.append(
                _item(
                    "ERROR",
                    "OBS_MAPPING_MISSING_FIELD",
                    f"source field {item.source_field!r} is missing",
                    f"observation_mappings.{mapping.mapping_id}.{item.source_field}",
                )
            )
            continue
        raw = source_values[item.source_field]
        if not isinstance(raw, list) or not raw:
            diagnostics.append(
                _item(
                    "ERROR",
                    "OBS_MAPPING_INVALID_VALUE",
                    f"field {item.source_field!r} has invalid observation values",
                    f"observation_mappings.{mapping.mapping_id}.{item.source_field}",
                )
            )
            continue
        cleaned: list[float] = []
        invalid = False
        for value in raw:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                invalid = True
                break
            cleaned.append(float(value))
        expected = dims.get(item.source_field)
        if invalid:
            diagnostics.append(
                _item(
                    "ERROR",
                    "OBS_MAPPING_INVALID_VALUE",
                    f"field {item.source_field!r} contains a non-finite or non-numeric value",
                    f"observation_mappings.{mapping.mapping_id}.{item.source_field}",
                )
            )
            continue
        if expected is not None and len(cleaned) != expected:
            diagnostics.append(
                _item(
                    "ERROR",
                    "OBS_MAPPING_INCOMPATIBLE",
                    (
                        f"field {item.source_field!r} dimension {len(cleaned)} does not match "
                        f"declared dimension {expected}; truncation is not allowed"
                    ),
                    f"observation_mappings.{mapping.mapping_id}.{item.source_field}",
                )
            )
            continue
        output[item.target_field] = cleaned
    errors = [item for item in diagnostics if item.level == "ERROR"]
    if errors:
        first = errors[0]
        raise ObservationContractError(first.code, first.message, first.target, diagnostics=errors)
    return output


class ObservationContractError(ValueError):
    def __init__(
        self,
        code: str,
        message: str,
        target: str,
        *,
        diagnostics: list[Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.target = target
        self.diagnostics = diagnostics or []


def _parse_runtime_scale_range(raw: Any) -> list[float] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    values: list[float] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        try:
            numeric = float(item)
        except OverflowError:
            return None
        if not math.isfinite(numeric):
            return None
        values.append(numeric)
    if values[0] <= 0.0 or values[0] > values[1]:
        return None
    return values


def _canonical_bound_map(mapping: Any) -> Any:
    if not isinstance(mapping, dict):
        return mapping
    return {
        str(key): (
            [float(value[0]), float(value[1])]
            if isinstance(value, (list, tuple))
            and len(value) == 2
            and all(
                isinstance(item, (int, float))
                and not isinstance(item, bool)
                and math.isfinite(float(item))
                for item in value
            )
            else value
        )
        for key, value in mapping.items()
    }


def action_contract_transform_mismatches(left: ActionContract, right: ActionContract) -> list[str]:
    """Action-transform fields (clip, runtime scale range, hardware limits) that differ."""
    mismatches: list[str] = []
    if _canonical_bound_map(left.action_clip) != _canonical_bound_map(right.action_clip):
        mismatches.append("action_clip")
    if _parse_runtime_scale_range(left.runtime_scale_range) != _parse_runtime_scale_range(
        right.runtime_scale_range
    ):
        mismatches.append("runtime_scale_range")
    if _canonical_bound_map(left.joint_target_limits) != _canonical_bound_map(
        right.joint_target_limits
    ):
        mismatches.append("joint_target_limits")
    return mismatches


def derive_action_contract(
    *,
    policy_id: str,
    actions: list[TaskComponentRef],
    dimension: int,
) -> ActionContract:
    semantic = actions[0].component_type if actions else "joint_position"
    mapping: list[ActionJointActuatorMap] = []
    for item in actions:
        actuators = item.params.get("actuator_names")
        if isinstance(actuators, list):
            for name in actuators:
                if isinstance(name, str) and name:
                    mapping.append(ActionJointActuatorMap(joint=name, actuator=name))
    action_clip: dict[str, list[float]] = {}
    runtime_scale_range: list[float] | None = None
    joint_target_limits: dict[str, list[float]] = {}
    for item in actions:
        raw_clip = item.params.get("clip")
        if raw_clip is not None:
            try:
                action_clip.update(parse_action_clip(raw_clip))
            except ActionClipError:
                pass  # invalid clip is rejected by task validation, not by contract derivation
        if item.component_type != "joint_position":
            continue
        raw_runtime = item.params.get("runtime_scale_range")
        if raw_runtime is not None:
            parsed_runtime = _parse_runtime_scale_range(raw_runtime)
            if parsed_runtime is not None:
                runtime_scale_range = parsed_runtime
        raw_limits = item.params.get("joint_target_limits")
        if raw_limits is not None:
            try:
                parsed_limits = parse_action_clip(raw_limits)
            except ActionClipError:
                continue
            joint_target_limits.update(parsed_limits)
    return ActionContract(
        policy_id=policy_id,
        dimension=dimension,
        semantic=semantic,
        joint_actuator_mapping=mapping,
        action_clip=action_clip or None,
        runtime_scale_range=runtime_scale_range,
        joint_target_limits=joint_target_limits or None,
    )


def validate_action_contracts(
    contracts: list[ActionContract],
    *,
    diagnostics: list[Any],
) -> None:
    if len(contracts) < 2:
        return
    baseline = contracts[0]
    for index, contract in enumerate(contracts[1:], start=1):
        target = f"action_contracts[{index}]"
        if contract.dimension != baseline.dimension:
            diagnostics.append(
                _item(
                    "ERROR",
                    "ACTION_CONTRACT_MISMATCH",
                    (
                        f"action dimension {contract.dimension} for policy {contract.policy_id!r} "
                        f"does not match {baseline.dimension} for policy {baseline.policy_id!r}; "
                        "conversion is not supported"
                    ),
                    f"{target}.dimension",
                )
            )
        if contract.semantic != baseline.semantic:
            diagnostics.append(
                _item(
                    "ERROR",
                    "ACTION_CONTRACT_MISMATCH",
                    (
                        f"action semantic {contract.semantic!r} for policy {contract.policy_id!r} "
                        f"does not match {baseline.semantic!r}; conversion is not supported"
                    ),
                    f"{target}.semantic",
                )
            )
        left = [(item.joint, item.actuator) for item in baseline.joint_actuator_mapping]
        right = [(item.joint, item.actuator) for item in contract.joint_actuator_mapping]
        if left != right:
            diagnostics.append(
                _item(
                    "ERROR",
                    "ACTION_CONTRACT_MISMATCH",
                    (
                        f"joint/actuator mapping for policy {contract.policy_id!r} "
                        f"does not match policy {baseline.policy_id!r}; conversion is not supported"
                    ),
                    f"{target}.joint_actuator_mapping",
                )
            )
        for field in action_contract_transform_mismatches(baseline, contract):
            diagnostics.append(
                _item(
                    "ERROR",
                    "ACTION_CONTRACT_MISMATCH",
                    (
                        f"action {field} for policy {contract.policy_id!r} "
                        f"does not match policy {baseline.policy_id!r}; conversion is not supported"
                    ),
                    f"{target}.{field}",
                )
            )


def check_normalization_independence(contracts: list[ObservationContract]) -> None:
    """Raise if two contracts share the same normalization object identity."""
    seen: dict[int, str] = {}
    for contract in contracts:
        ident = id(contract.normalization)
        previous = seen.get(ident)
        if previous is not None:
            raise ObservationContractError(
                "OBS_NORMALIZATION_SHARED",
                (
                    f"normalization statistics for {contract.contract_id!r} "
                    f"are shared with {previous!r}"
                ),
                f"observation_contracts.{contract.contract_id}.normalization",
            )
        seen[ident] = contract.contract_id


def contract_summaries(
    contracts: list[ObservationContract],
    dimensions: dict[str, int],
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for contract in contracts:
        summaries.append(
            {
                "contract_id": contract.contract_id,
                "role": contract.role,
                "policy_id": contract.policy_id,
                "dimension": dimensions.get(contract.contract_id),
                "source": contract.source,
                "timestep": contract.timestep,
                "normalization": contract.normalization.model_dump(mode="json"),
                "fields": [component_payload(field) for field in contract.fields],
            }
        )
    return summaries

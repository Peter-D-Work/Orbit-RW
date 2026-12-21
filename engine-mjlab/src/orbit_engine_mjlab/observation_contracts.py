"""CPU-safe observation contract resolution for mjlab translation and export.

Must never import torch, mjlab, or warp.
"""

from __future__ import annotations

from typing import Any

from orbit_engine_mjlab.smoke_spec import SpecRejected

LEGACY_SOURCE = "robot_state"
LEGACY_TIMESTEP = "control_step"

_DEFAULT_UNITS: dict[str, str] = {
    "base_lin_vel": "m/s",
    "base_ang_vel": "rad/s",
    "projected_gravity": "1",
    "joint_pos": "rad",
    "joint_vel": "rad/s",
    "last_action": "1",
    "velocity_commands": "mixed",
    "contact": "1",
    "sensor_reading": "sensor",
}
_DEFAULT_FRAMES: dict[str, str] = {
    "base_lin_vel": "body",
    "base_ang_vel": "body",
    "projected_gravity": "body",
    "joint_pos": "joint",
    "joint_vel": "joint",
    "last_action": "action",
    "velocity_commands": "command",
    "contact": "body",
    "sensor_reading": "sensor",
}


def _fields_from_observations(observations: list[Any]) -> list[dict[str, Any]]:
    fields: list[dict[str, Any]] = []
    for item in observations:
        if isinstance(item, dict):
            fields.append(
                {
                    "name": str(item.get("name") or item.get("component_type") or ""),
                    "component_type": str(item.get("component_type") or ""),
                    "params": dict(item.get("params") or {}),
                    "weight": item.get("weight"),
                }
            )
    return fields


def migrate_legacy_observation_contracts(task_revision: dict[str, Any]) -> list[dict[str, Any]]:
    fields = _fields_from_observations(task_revision.get("observations") or [])
    units = {
        item["name"]: _DEFAULT_UNITS.get(item["component_type"], "1")
        for item in fields
    }
    frames = {
        item["name"]: _DEFAULT_FRAMES.get(item["component_type"], "body")
        for item in fields
    }

    def _contract(contract_id: str, role: str, policy_id: str) -> dict[str, Any]:
        return {
            "contract_id": contract_id,
            "role": role,
            "policy_id": policy_id,
            "fields": [dict(item) for item in fields],
            "source": LEGACY_SOURCE,
            "timestep": LEGACY_TIMESTEP,
            "units": dict(units),
            "frames": dict(frames),
            "normalization": {"mode": "none", "mean": [], "std": [], "count": 0},
            "declared_dimension": None,
        }

    return [
        _contract("student", "student", "student"),
        _contract("critic", "critic", "critic"),
        _contract("evaluation", "evaluation", "student"),
    ]


def resolve_observation_contracts(task_revision: dict[str, Any]) -> list[dict[str, Any]]:
    raw = task_revision.get("observation_contracts") or []
    if raw:
        if not isinstance(raw, list):
            raise SpecRejected(
                "OBS_MAPPING_INCOMPATIBLE",
                "observation_contracts must be a list",
                "observation_contracts",
            )
        return [dict(item) for item in raw if isinstance(item, dict)]
    if not (task_revision.get("observations") or []):
        return []
    return migrate_legacy_observation_contracts(task_revision)


def observation_group_name(contract: dict[str, Any]) -> str:
    role = str(contract.get("role") or "")
    policy_id = str(contract.get("policy_id") or "")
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


def _require_text(value: Any, *, code: str, target: str, message: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise SpecRejected(code, message, target)


def validate_observation_bundle(task_revision: dict[str, Any]) -> list[dict[str, Any]]:
    contracts = resolve_observation_contracts(task_revision)
    if not contracts:
        raise SpecRejected("UNKNOWN_COMPONENT", "observations must not be empty", "observations")
    by_id: dict[str, dict[str, Any]] = {}
    student_count = 0
    for index, contract in enumerate(contracts):
        target = f"observation_contracts[{index}]"
        contract_id = str(contract.get("contract_id") or "")
        _require_text(
            contract_id,
            code="OBS_CONTRACT_MISSING_ID",
            target=f"{target}.contract_id",
            message="contract_id is required",
        )
        if contract_id in by_id:
            raise SpecRejected(
                "OBS_CONTRACT_DUPLICATE_ID",
                f"duplicate contract_id {contract_id!r}",
                f"{target}.contract_id",
            )
        by_id[contract_id] = contract
        if str(contract.get("role") or "") == "student":
            student_count += 1
        _require_text(
            contract.get("source"),
            code="OBS_CONTRACT_MISSING_SOURCE",
            target=f"{target}.source",
            message="observation contract is missing source declaration",
        )
        _require_text(
            contract.get("timestep"),
            code="OBS_CONTRACT_MISSING_TIMESTEP",
            target=f"{target}.timestep",
            message="observation contract is missing timestep declaration",
        )
        fields = contract.get("fields") or []
        if not isinstance(fields, list) or not fields:
            raise SpecRejected(
                "OBS_CONTRACT_EMPTY_FIELDS",
                "observation contract fields must not be empty",
                f"{target}.fields",
            )
        units = contract.get("units") or {}
        frames = contract.get("frames") or {}
        for field in fields:
            if not isinstance(field, dict):
                raise SpecRejected("UNKNOWN_COMPONENT", "observation field must be an object", target)
            name = str(field.get("name") or "")
            if not isinstance(units, dict) or not str(units.get(name) or "").strip():
                raise SpecRejected(
                    "OBS_CONTRACT_MISSING_UNIT",
                    f"observation field {name!r} is missing unit declaration",
                    f"{target}.units.{name}",
                )
            if not isinstance(frames, dict) or not str(frames.get(name) or "").strip():
                raise SpecRejected(
                    "OBS_CONTRACT_MISSING_FRAME",
                    f"observation field {name!r} is missing coordinate frame declaration",
                    f"{target}.frames.{name}",
                )
    if student_count == 0:
        raise SpecRejected(
            "OBS_CONTRACT_MISSING_STUDENT",
            "heterogeneous observation contracts require a student contract",
            "observation_contracts",
        )

    mappings = task_revision.get("observation_mappings") or []
    if mappings and not isinstance(mappings, list):
        raise SpecRejected(
            "OBS_MAPPING_INCOMPATIBLE",
            "observation_mappings must be a list",
            "observation_mappings",
        )
    for index, mapping in enumerate(mappings or []):
        if not isinstance(mapping, dict):
            raise SpecRejected("OBS_MAPPING_INCOMPATIBLE", "observation mapping must be an object", "observation_mappings")
        target = f"observation_mappings[{index}]"
        _require_text(
            mapping.get("source"),
            code="OBS_MAPPING_MISSING_SOURCE",
            target=f"{target}.source",
            message="observation mapping is missing source declaration",
        )
        _require_text(
            mapping.get("unit"),
            code="OBS_MAPPING_MISSING_UNIT",
            target=f"{target}.unit",
            message="observation mapping is missing unit declaration",
        )
        _require_text(
            mapping.get("frame"),
            code="OBS_MAPPING_MISSING_FRAME",
            target=f"{target}.frame",
            message="observation mapping is missing coordinate frame declaration",
        )
        _require_text(
            mapping.get("timestep"),
            code="OBS_MAPPING_MISSING_TIMESTEP",
            target=f"{target}.timestep",
            message="observation mapping is missing timestep declaration",
        )
        source = by_id.get(str(mapping.get("source_contract_id") or ""))
        dest = by_id.get(str(mapping.get("target_contract_id") or ""))
        if source is None or dest is None:
            raise SpecRejected(
                "OBS_MAPPING_INCOMPATIBLE",
                "observation mapping references an unknown contract",
                target,
            )
        if mapping.get("timestep") not in {source.get("timestep"), dest.get("timestep")} or source.get(
            "timestep"
        ) != dest.get("timestep"):
            raise SpecRejected(
                "OBS_MAPPING_TIMESTEP_MISMATCH",
                "observation mapping timestep does not match both contracts",
                f"{target}.timestep",
            )
        field_map = mapping.get("field_map") or []
        if not isinstance(field_map, list) or not field_map:
            raise SpecRejected(
                "OBS_MAPPING_MISSING_FIELD",
                "observation mapping field_map must not be empty",
                f"{target}.field_map",
            )
        source_names = {str(item.get("name") or "") for item in (source.get("fields") or []) if isinstance(item, dict)}
        dest_names = {str(item.get("name") or "") for item in (dest.get("fields") or []) if isinstance(item, dict)}
        for field_index, item in enumerate(field_map):
            if not isinstance(item, dict):
                raise SpecRejected("OBS_MAPPING_INCOMPATIBLE", "field_map entry must be an object", target)
            source_field = str(item.get("source_field") or "")
            target_field = str(item.get("target_field") or "")
            if source_field not in source_names:
                raise SpecRejected(
                    "OBS_MAPPING_MISSING_FIELD",
                    f"source field {source_field!r} is missing",
                    f"{target}.field_map[{field_index}].source_field",
                )
            if target_field not in dest_names:
                raise SpecRejected(
                    "OBS_MAPPING_MISSING_FIELD",
                    f"target field {target_field!r} is missing",
                    f"{target}.field_map[{field_index}].target_field",
                )

    action_contracts = task_revision.get("action_contracts") or []
    if isinstance(action_contracts, list) and len(action_contracts) >= 2:
        baseline = action_contracts[0] if isinstance(action_contracts[0], dict) else {}
        for index, contract in enumerate(action_contracts[1:], start=1):
            if not isinstance(contract, dict):
                raise SpecRejected("ACTION_CONTRACT_MISMATCH", "action contract must be an object", "action_contracts")
            if contract.get("dimension") != baseline.get("dimension") or contract.get("semantic") != baseline.get(
                "semantic"
            ):
                raise SpecRejected(
                    "ACTION_CONTRACT_MISMATCH",
                    "action contracts differ; conversion is not supported",
                    f"action_contracts[{index}]",
                )
            if (contract.get("joint_actuator_mapping") or []) != (baseline.get("joint_actuator_mapping") or []):
                raise SpecRejected(
                    "ACTION_CONTRACT_MISMATCH",
                    "joint/actuator mapping differs; conversion is not supported",
                    f"action_contracts[{index}].joint_actuator_mapping",
                )
    return contracts


def student_input_contract(task_revision: dict[str, Any]) -> dict[str, Any]:
    contracts = validate_observation_bundle(task_revision)
    student = next(item for item in contracts if item.get("role") == "student")
    teacher_only = {
        str(field.get("name") or "")
        for contract in contracts
        if contract.get("role") == "teacher"
        for field in (contract.get("fields") or [])
        if isinstance(field, dict)
    } - {str(field.get("name") or "") for field in (student.get("fields") or []) if isinstance(field, dict)}
    fields = [
        dict(field)
        for field in (student.get("fields") or [])
        if isinstance(field, dict) and str(field.get("name") or "") not in teacher_only
    ]
    payload = dict(student)
    payload["fields"] = fields
    return payload


def contract_field_names(contract: dict[str, Any]) -> frozenset[str]:
    """Return ObservationContract fields[].name values. Never vector indices."""
    names: set[str] = set()
    for field in contract.get("fields") or []:
        if isinstance(field, dict):
            name = str(field.get("name") or "").strip()
            if name:
                names.add(name)
    return frozenset(names)


def observation_contract_field_index(task_revision: dict[str, Any]) -> dict[str, frozenset[str]]:
    """Map contract_id to the field names declared on that contract."""
    index: dict[str, frozenset[str]] = {}
    for contract in resolve_observation_contracts(task_revision):
        contract_id = str(contract.get("contract_id") or "").strip()
        if contract_id:
            index[contract_id] = contract_field_names(contract)
    return index


def policy_input_contract(task_revision: dict[str, Any], *, policy_id: str) -> dict[str, Any]:
    contracts = validate_observation_bundle(task_revision)
    for contract in contracts:
        if str(contract.get("contract_id") or "") == policy_id or str(contract.get("role") or "") == policy_id:
            return dict(contract)
    for contract in contracts:
        if str(contract.get("policy_id") or "") == policy_id:
            return dict(contract)
    raise SpecRejected(
        "OBS_MAPPING_INCOMPATIBLE",
        f"observation contract not found for policy {policy_id!r}",
        "observation_contracts",
    )

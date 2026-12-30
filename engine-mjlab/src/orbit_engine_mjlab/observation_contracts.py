"""CPU-safe observation contract resolution for mjlab translation and export.

Must never import torch, mjlab, or warp.
"""

from __future__ import annotations

from typing import Any

from orbit_engine_mjlab.observation_params import check_observation_contracts
from orbit_engine_mjlab.smoke_spec import SpecRejected
from orbit_engine_mjlab.translate_checks import (
    joint_pos_semantics,
    parse_uniform_vector_params,
    resolve_vector_command_name,
    semantics_has_relative,
    validate_joint_pos_params,
)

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
    "vector_commands": "1",
    "contact": "1",
    "sensor_reading": "sensor",
    "imu_ang_vel": "rad/s",
    "imu_projected_gravity": "1",
    "foot_height": "m",
    "foot_air_time": "s",
    "foot_contact": "1",
    "foot_contact_forces": "1",
}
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


def _scene_robot_init_joint_positions(task_revision: dict[str, Any]) -> Any:
    scene = task_revision.get("scene") or {}
    if not isinstance(scene, dict):
        return {}
    robot_init = scene.get("robot_init") or {}
    if not isinstance(robot_init, dict):
        return {}
    return robot_init.get("joint_positions") or {}


def _attach_joint_pos_semantics(
    payload: dict[str, Any],
    task_revision: dict[str, Any],
) -> dict[str, Any]:
    fields = [item for item in (payload.get("fields") or []) if isinstance(item, dict)]
    semantics = joint_pos_semantics(
        fields,
        robot_init_joint_positions=_scene_robot_init_joint_positions(task_revision),
    )
    payload.pop("joint_pos_semantics", None)
    if semantics_has_relative(semantics):
        payload["joint_pos_semantics"] = semantics
    return payload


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


def _action_transform_signature(value: Any) -> Any:
    """Normalize an action transform field (bounds mapping or range pair) for equality."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            if all(
                isinstance(item, (int, float)) and not isinstance(item, bool)
                for item in value
            ):
                return (float(value[0]), float(value[1]))
        except (TypeError, ValueError, OverflowError):
            return value
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            out[str(key)] = _action_transform_signature(item)
        return out
    return value


def validate_observation_bundle(task_revision: dict[str, Any]) -> list[dict[str, Any]]:
    contracts = resolve_observation_contracts(task_revision)
    if not contracts:
        raise SpecRejected("UNKNOWN_COMPONENT", "observations must not be empty", "observations")
    scene = task_revision.get("scene")
    problem = check_observation_contracts(
        contracts, sensors=scene.get("sensors") if isinstance(scene, dict) else None
    )
    if problem is not None:
        raise SpecRejected("UNSUPPORTED_BY_ENGINE", problem[1], problem[0])
    command_types: dict[str, str] = {}
    vector_command_dims: dict[str, int] = {}
    for cmd in task_revision.get("commands") or []:
        if not isinstance(cmd, dict):
            continue
        ctype = str(cmd.get("component_type") or "")
        name = str(cmd.get("name") or ctype)
        if not name or not ctype:
            continue
        command_types[name] = ctype
        if ctype == "uniform_vector":
            vec_params = parse_uniform_vector_params(
                cmd.get("params") or {},
                field_prefix=f"commands.{name}",
            )
            vector_command_dims[name] = vec_params.dimension

    by_id: dict[str, dict[str, Any]] = {}
    contract_vector_dims: dict[str, dict[str, int]] = {}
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
        field_vector_dims: dict[str, int] = {}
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
        for field_index, field in enumerate(fields):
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
            if str(field.get("component_type") or "") == "joint_pos":
                validate_joint_pos_params(
                    field.get("params") or {},
                    robot_init_joint_positions=_scene_robot_init_joint_positions(task_revision),
                    field_prefix=f"{target}.fields[{field_index}]",
                )
            if str(field.get("component_type") or "") == "vector_commands":
                cmd_name = resolve_vector_command_name(
                    field.get("params") or {},
                    command_types=command_types,
                    field_prefix=f"{target}.fields[{field_index}]",
                )
                if cmd_name in vector_command_dims:
                    field_vector_dims[name] = vector_command_dims[cmd_name]
        contract_vector_dims[contract_id] = field_vector_dims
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
            src_dim = contract_vector_dims.get(str(source.get("contract_id") or ""), {}).get(source_field)
            dst_dim = contract_vector_dims.get(str(dest.get("contract_id") or ""), {}).get(target_field)
            if src_dim is not None and dst_dim is not None and src_dim != dst_dim:
                raise SpecRejected(
                    "OBS_MAPPING_INCOMPATIBLE",
                    (
                        f"vector_commands dimension mismatch for {source_field!r} ({src_dim}) -> "
                        f"{target_field!r} ({dst_dim})"
                    ),
                    f"{target}.field_map[{field_index}]",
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
            for field in ("action_clip", "runtime_scale_range", "joint_target_limits"):
                if _action_transform_signature(contract.get(field)) != _action_transform_signature(
                    baseline.get(field)
                ):
                    raise SpecRejected(
                        "ACTION_CONTRACT_MISMATCH",
                        f"action {field} differs; conversion is not supported",
                        f"action_contracts[{index}].{field}",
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
    return _attach_joint_pos_semantics(payload, task_revision)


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
            return _attach_joint_pos_semantics(dict(contract), task_revision)
    for contract in contracts:
        if str(contract.get("policy_id") or "") == policy_id:
            return _attach_joint_pos_semantics(dict(contract), task_revision)
    raise SpecRejected(
        "OBS_MAPPING_INCOMPATIBLE",
        f"observation contract not found for policy {policy_id!r}",
        "observation_contracts",
    )

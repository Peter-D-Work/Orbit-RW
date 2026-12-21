"""Validate Policy Artifact contracts. Never convert mismatched actions."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from orbit_backend.domain import (
    ActionContract,
    NetworkArchitecture,
    ObservationContract,
    ObservationNormalization,
)
from orbit_backend.teachers.errors import TeacherConfigError, TeacherIncompatible


def _require_mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not value:
        raise TeacherConfigError(f"{field} is required")
    return value


def parse_observation_contract(value: Any) -> ObservationContract:
    payload = _require_mapping(value, "observation_contract")
    try:
        contract = ObservationContract.model_validate(payload)
    except ValidationError as exc:
        raise TeacherConfigError(f"observation_contract is invalid: {exc}") from exc
    if not contract.fields:
        raise TeacherConfigError("observation_contract.fields is required")
    if contract.declared_dimension is None or contract.declared_dimension < 1:
        raise TeacherConfigError("observation_contract.declared_dimension is required")
    return contract


def parse_action_contract(value: Any) -> ActionContract:
    payload = _require_mapping(value, "action_contract")
    try:
        contract = ActionContract.model_validate(payload)
    except ValidationError as exc:
        raise TeacherConfigError(f"action_contract is invalid: {exc}") from exc
    if contract.dimension < 1:
        raise TeacherConfigError("action_contract.dimension must be >= 1")
    if not contract.semantic.strip():
        raise TeacherConfigError("action_contract.semantic is required")
    if not contract.joint_actuator_mapping:
        raise TeacherConfigError("action_contract.joint_actuator_mapping is required")
    return contract


def parse_normalization(value: Any, *, dimension: int) -> ObservationNormalization:
    if value is None:
        raise TeacherConfigError("normalization is required")
    try:
        stats = ObservationNormalization.model_validate(value)
    except ValidationError as exc:
        raise TeacherConfigError(f"normalization is invalid: {exc}") from exc
    if stats.mode == "independent":
        if len(stats.mean) != dimension or len(stats.std) != dimension:
            raise TeacherConfigError("normalization statistics length must match observation dimension")
    return stats


def parse_network_architecture(value: Any) -> NetworkArchitecture:
    payload = _require_mapping(value, "network_architecture")
    try:
        architecture = NetworkArchitecture.model_validate(payload)
    except ValidationError as exc:
        raise TeacherConfigError(f"network_architecture is invalid: {exc}") from exc
    if any(width < 1 for width in architecture.actor_hidden_dims):
        raise TeacherConfigError("network_architecture.actor_hidden_dims must be positive")
    return architecture


def action_contracts_match(left: ActionContract, right: ActionContract) -> bool:
    left_map = [(item.joint, item.actuator) for item in left.joint_actuator_mapping]
    right_map = [(item.joint, item.actuator) for item in right.joint_actuator_mapping]
    return (
        left.dimension == right.dimension
        and left.semantic == right.semantic
        and left_map == right_map
    )


def require_matching_actions(teacher: ActionContract, student: ActionContract) -> None:
    if action_contracts_match(teacher, student):
        return
    raise TeacherIncompatible(
        "teacher and student Action Dimension, Action Semantic, and Joint / Actuator Mapping "
        "must match; conversion is not supported"
    )

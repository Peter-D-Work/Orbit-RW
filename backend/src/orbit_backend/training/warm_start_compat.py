"""Cross-task-revision warm-start compatibility checks (PET-205).

A warm start (two-stage training, second stage) may load a checkpoint written by
a run on a different task revision when the actor and critic networks can consume
the new task directly:

* same project and model revision (checked by the caller);
* actor and critic observation terms have the same names, order, dimensions,
  scales, joint_pos semantics/history and sensor semantics;
* action joints/order, action dimension and action semantic are identical;
* the network architecture and observation-normalization setting match (checked
  by the caller).

Rewards, events, curricula, terminations and domain randomization may differ.
Action target transforms (clip, runtime scale range, hardware joint limits) may
differ too; their source/target values are returned so the caller records them in
the run snapshot.

Pure control-plane module: no torch, mjlab, or warp imports.
"""

from __future__ import annotations

import math
from typing import Any

from orbit_backend.domain import ActionContract, TaskRevision
from orbit_backend.tasks.joint_pos import JointPosParamError, joint_pos_semantics
from orbit_backend.tasks.observation_params import (
    privileged_fields,
    semantic_params,
    semantic_type,
    sensor_mismatch,
)
from orbit_backend.tasks.observations import (
    action_contract_transform_mismatches,
    derive_action_contract,
    resolve_observation_contracts,
)

ACTION_TRANSFORM_FIELDS = ("action_clip", "runtime_scale_range", "joint_target_limits")
_ACTION_TRANSFORM_PARAM_KEYS = ("clip", "runtime_scale_range", "joint_target_limits")


class WarmStartIncompatible(ValueError):
    """The checkpoint cannot be warm-started into the target task revision."""


def _canonical_params(value: Any) -> Any:
    """Canonical form for semantic comparison (drop None, unify numeric types)."""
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


def _contract_payload(contract: Any, scene: Any) -> dict[str, Any]:
    payload = contract.model_dump(mode="json")
    fields = [dict(field) for field in (payload.get("fields") or []) if isinstance(field, dict)]
    payload["fields"] = fields
    try:
        payload["_joint_pos_semantics"] = joint_pos_semantics(fields, scene=scene)
    except JointPosParamError as exc:
        raise WarmStartIncompatible(
            f"incompatible checkpoint observation contract {contract.contract_id!r}: {exc.message}"
        ) from exc
    return payload


def _network_observation_contracts(task: TaskRevision) -> dict[str, dict[str, Any]]:
    """Effective actor/critic contracts as the engine builds them for PPO."""
    by_role: dict[str, Any] = {}
    for contract in resolve_observation_contracts(task):
        by_role.setdefault(contract.role, contract)
    actor = by_role.get("student")
    if actor is None:
        raise WarmStartIncompatible(
            f"task revision {task.id!r} has no student observation contract"
        )
    actor_payload = _contract_payload(actor, task.scene)
    critic = by_role.get("critic")
    if critic is not None:
        critic_payload = _contract_payload(critic, task.scene)
    else:
        # The engine derives the critic group from the actor fields when no critic
        # contract is declared (privileged_fields strips training-only corruption).
        fields = privileged_fields([dict(field) for field in actor_payload["fields"]])
        try:
            semantics = joint_pos_semantics(fields, scene=task.scene)
        except JointPosParamError as exc:
            raise WarmStartIncompatible(
                f"incompatible checkpoint critic observation contract: {exc.message}"
            ) from exc
        critic_payload = {
            "contract_id": "critic",
            "role": "critic",
            "policy_id": actor_payload.get("policy_id") or "critic",
            "fields": fields,
            "_joint_pos_semantics": semantics,
        }
    return {"actor": actor_payload, "critic": critic_payload}


def _dims_for(
    role_key: str,
    contract: dict[str, Any],
    field_dims: dict[str, dict[str, int]] | None,
    actor_contract: dict[str, Any],
) -> dict[str, int] | None:
    if field_dims is None:
        return None
    dims = field_dims.get(str(contract.get("contract_id") or ""))
    if dims is None and role_key == "critic":
        # Derived critic shares the actor layout.
        dims = field_dims.get(str(actor_contract.get("contract_id") or ""))
    return dims


def _compare_observation_contract(
    role_key: str,
    prior_contract: dict[str, Any],
    target_contract: dict[str, Any],
    *,
    prior_dims: dict[str, int] | None,
    target_dims: dict[str, int] | None,
) -> None:
    prior_fields = [
        field for field in (prior_contract.get("fields") or []) if isinstance(field, dict)
    ]
    target_fields = [
        field for field in (target_contract.get("fields") or []) if isinstance(field, dict)
    ]
    prior_names = [str(field.get("name") or field.get("component_type") or "") for field in prior_fields]
    target_names = [str(field.get("name") or field.get("component_type") or "") for field in target_fields]
    if prior_names != target_names:
        missing = [name for name in prior_names if name not in target_names]
        extra = [name for name in target_names if name not in prior_names]
        if missing or extra:
            raise WarmStartIncompatible(
                f"incompatible checkpoint observation terms in {role_key} contract: "
                f"missing fields {missing}, extra fields {extra}"
            )
        raise WarmStartIncompatible(
            f"incompatible checkpoint observation terms in {role_key} contract: "
            f"field order changed {prior_names} -> {target_names}"
        )

    prior_semantics = prior_contract.get("_joint_pos_semantics") or {}
    target_semantics = target_contract.get("_joint_pos_semantics") or {}
    for index, name in enumerate(prior_names):
        prior_field = prior_fields[index]
        target_field = target_fields[index]
        prior_type = semantic_type(str(prior_field.get("component_type") or ""))
        target_type = semantic_type(str(target_field.get("component_type") or ""))
        if prior_type != target_type:
            raise WarmStartIncompatible(
                f"incompatible checkpoint observation field {name!r} in {role_key} contract: "
                f"component_type {prior_type!r} vs {target_type!r}"
            )
        prior_params = _canonical_params(semantic_params(prior_field.get("params")))
        target_params = _canonical_params(semantic_params(target_field.get("params")))
        if prior_params != target_params:
            keys = sorted(set(prior_params) | set(target_params))
            differing = [key for key in keys if prior_params.get(key) != target_params.get(key)]
            raise WarmStartIncompatible(
                f"incompatible checkpoint observation field {name!r} in {role_key} contract: "
                f"params differ for {', '.join(differing) or 'params'} "
                f"(source={prior_params!r}, target={target_params!r})"
            )
        problem = sensor_mismatch(prior_field, target_field)
        if problem is not None:
            raise WarmStartIncompatible(
                f"incompatible checkpoint observation field {name!r} in {role_key} contract: "
                f"sensor history/error mismatch ({problem})"
            )
        if prior_type == "joint_pos":
            prior_field_semantics = _canonical_params(prior_semantics.get(name))
            target_field_semantics = _canonical_params(target_semantics.get(name))
            if prior_field_semantics != target_field_semantics:
                raise WarmStartIncompatible(
                    f"incompatible checkpoint observation field {name!r} in {role_key} contract: "
                    "joint_pos semantics/HOME differ "
                    f"(source={prior_field_semantics!r}, target={target_field_semantics!r})"
                )
        if prior_dims is not None and target_dims is not None:
            prior_dim = prior_dims.get(name)
            target_dim = target_dims.get(name)
            if prior_dim is not None and target_dim is not None and prior_dim != target_dim:
                raise WarmStartIncompatible(
                    f"incompatible checkpoint observation field {name!r} in {role_key} contract: "
                    f"dimension {prior_dim} vs {target_dim}"
                )


def _compare_observation_contracts(
    prior_contracts: dict[str, dict[str, Any]],
    target_contracts: dict[str, dict[str, Any]],
    *,
    prior_field_dims: dict[str, dict[str, int]] | None,
    target_field_dims: dict[str, dict[str, int]] | None,
) -> None:
    for role_key in ("actor", "critic"):
        prior_contract = prior_contracts[role_key]
        target_contract = target_contracts.get(role_key)
        if target_contract is None:
            raise WarmStartIncompatible(
                f"incompatible checkpoint observation contract {role_key!r}: missing on target task"
            )
        _compare_observation_contract(
            role_key,
            prior_contract,
            target_contract,
            prior_dims=_dims_for(
                role_key, prior_contract, prior_field_dims, prior_contracts["actor"]
            ),
            target_dims=_dims_for(
                role_key, target_contract, target_field_dims, target_contracts["actor"]
            ),
        )


def _task_action_contract(task: TaskRevision, action_dim: int | None) -> ActionContract:
    for item in task.action_contracts:
        if item.policy_id == "student":
            return item
    if len(task.action_contracts) == 1:
        return task.action_contracts[0]
    return derive_action_contract(
        policy_id="student",
        actions=list(task.actions),
        dimension=int(action_dim or 0),
    )


def _action_semantic_params(params: dict[str, Any]) -> Any:
    cleaned = {
        key: value
        for key, value in params.items()
        if key not in _ACTION_TRANSFORM_PARAM_KEYS
    }
    return _canonical_params(cleaned)


def _compare_action_structure(
    prior_task: TaskRevision,
    target_task: TaskRevision,
    prior_action: ActionContract,
    target_action: ActionContract,
) -> None:
    if prior_action.dimension != target_action.dimension:
        raise WarmStartIncompatible(
            "incompatible checkpoint action dimension: "
            f"{prior_action.dimension} vs {target_action.dimension} (action_dim)"
        )
    if prior_action.semantic != target_action.semantic:
        raise WarmStartIncompatible(
            "incompatible checkpoint action semantic: "
            f"{prior_action.semantic!r} vs {target_action.semantic!r}"
        )
    prior_mapping = [(item.joint, item.actuator) for item in prior_action.joint_actuator_mapping]
    target_mapping = [(item.joint, item.actuator) for item in target_action.joint_actuator_mapping]
    if prior_mapping != target_mapping:
        if sorted(prior_mapping) == sorted(target_mapping):
            raise WarmStartIncompatible(
                "incompatible checkpoint action joints/order: mapping order changed "
                f"{[joint for joint, _ in prior_mapping]} -> "
                f"{[joint for joint, _ in target_mapping]}"
            )
        missing = [pair for pair in prior_mapping if pair not in target_mapping]
        extra = [pair for pair in target_mapping if pair not in prior_mapping]
        raise WarmStartIncompatible(
            "incompatible checkpoint action joints/order: "
            f"missing {missing}, extra {extra}"
        )
    prior_actions = list(prior_task.actions)
    target_actions = list(target_task.actions)
    if len(prior_actions) != len(target_actions):
        raise WarmStartIncompatible(
            "incompatible checkpoint actions: action count "
            f"{len(prior_actions)} vs {len(target_actions)}"
        )
    for index, (old_action, new_action) in enumerate(zip(prior_actions, target_actions)):
        label = old_action.name or new_action.name or f"actions[{index}]"
        if old_action.component_type != new_action.component_type:
            raise WarmStartIncompatible(
                f"incompatible checkpoint action {label!r} (actions[{index}]): component_type "
                f"{old_action.component_type!r} vs {new_action.component_type!r}"
            )
        old_params = _action_semantic_params(old_action.params)
        new_params = _action_semantic_params(new_action.params)
        if old_params != new_params:
            keys = sorted(set(old_params) | set(new_params))
            differing = [key for key in keys if old_params.get(key) != new_params.get(key)]
            raise WarmStartIncompatible(
                f"incompatible checkpoint action {label!r} (actions[{index}]): params differ for "
                f"{', '.join(differing) or 'params'}"
            )


def _action_transform_differences(
    prior_action: ActionContract,
    target_action: ActionContract,
) -> list[dict[str, Any]]:
    mismatched = set(action_contract_transform_mismatches(prior_action, target_action))
    differences: list[dict[str, Any]] = []
    recorded: set[str] = set()
    for field in ACTION_TRANSFORM_FIELDS:
        old_value = getattr(prior_action, field)
        new_value = getattr(target_action, field)
        if _canonical_params(old_value) == _canonical_params(new_value):
            continue
        if mismatched and field not in mismatched:
            continue
        differences.append({"field": field, "source": old_value, "target": new_value})
        recorded.add(field)
    for field in sorted(mismatched - recorded):
        differences.append(
            {
                "field": field,
                "source": getattr(prior_action, field),
                "target": getattr(target_action, field),
            }
        )
    return differences


def check_warm_start_task_compatibility(
    *,
    prior_task: TaskRevision,
    target_task: TaskRevision,
    prior_field_dims: dict[str, dict[str, int]] | None,
    target_field_dims: dict[str, dict[str, int]] | None,
    prior_action_dim: int | None,
    target_action_dim: int | None,
) -> dict[str, Any]:
    """Validate cross-revision transfer and return the compatibility record."""
    prior_contracts = _network_observation_contracts(prior_task)
    target_contracts = _network_observation_contracts(target_task)
    _compare_observation_contracts(
        prior_contracts,
        target_contracts,
        prior_field_dims=prior_field_dims,
        target_field_dims=target_field_dims,
    )
    prior_action = _task_action_contract(prior_task, prior_action_dim)
    target_action = _task_action_contract(target_task, target_action_dim)
    _compare_action_structure(prior_task, target_task, prior_action, target_action)
    differences = _action_transform_differences(prior_action, target_action)
    return {
        "source_task_revision_id": prior_task.id,
        "target_task_revision_id": target_task.id,
        "task_revision_changed": prior_task.id != target_task.id,
        "observation_terms": {
            "actor": [
                str(field.get("name") or "")
                for field in prior_contracts["actor"].get("fields") or []
            ],
            "critic": [
                str(field.get("name") or "")
                for field in prior_contracts["critic"].get("fields") or []
            ],
        },
        "action_joints": [item.joint for item in prior_action.joint_actuator_mapping],
        "action_transform_differences": differences,
    }

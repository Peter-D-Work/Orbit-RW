"""Fail-closed cross-task-revision warm-start compatibility (PET-205).

A warm start (two-stage training, second stage) may load a checkpoint written by
a run on a different task revision. The check is deliberately fail-closed: the
two frozen task revision snapshots must be identical except for an explicit
allowlist:

* rewards, terminations, events, randomization and curriculum may differ;
* on ``joint_position`` action params only ``clip``, ``runtime_scale_range`` and
  ``joint_target_limits`` may differ (these are what the engine uses). Their
  source/target values are recorded; explicit ``action_contracts`` must agree
  with the derived contract for each revision (stale/mismatched contracts are
  rejected);
* inside ``scene.actuator_models`` only the supply-voltage DR settings
  (``supply_voltage_range``, ``voltage_sag_gain_range``, ``voltage_floor``) may
  differ.

Everything else - observations (including order, params, biased/delay and
component types), observation_contracts, observation_mappings, commands
(including order), role_binding (including list order), scene sensors and all
other scene fields, network inputs, control_dt and decimation, task_id - must be
byte-for-byte equal after JSON normalization. Revision metadata (``id``,
``revision_number``) differs by definition.

Pure control-plane module: no torch, mjlab, or warp imports.
"""

from __future__ import annotations

import copy
import math
from typing import Any

from orbit_backend.domain import ActionContract, TaskRevision
from orbit_backend.tasks.observations import (
    action_contract_transform_mismatches,
    derive_action_contract,
)

ALLOWED_DIFF_SECTIONS = ("rewards", "terminations", "events", "randomization", "curriculum")
ALLOWED_ACTION_TRANSFER_PARAMS = ("clip", "runtime_scale_range", "joint_target_limits")
ALLOWED_ACTION_CONTRACT_TRANSFORM_FIELDS = (
    "action_clip",
    "runtime_scale_range",
    "joint_target_limits",
)
ALLOWED_SCENE_ACTUATOR_MODEL_KEYS = (
    "supply_voltage_range",
    "voltage_sag_gain_range",
    "voltage_floor",
)
_REVISION_METADATA_KEYS = ("id", "revision_number", "content_sha256")


class WarmStartIncompatible(ValueError):
    """The checkpoint cannot be warm-started into the target task revision."""


def _json_canonical(value: Any) -> Any:
    """JSON-compatible canonical form for equality comparisons."""
    if isinstance(value, dict):
        return {
            str(key): _json_canonical(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            if item is not None
        }
    if isinstance(value, (list, tuple)):
        return [_json_canonical(item) for item in value]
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


def _short(value: Any, limit: int = 160) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _first_difference(left: Any, right: Any, path: str) -> str | None:
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right), key=str):
            child = f"{path}.{key}" if path else str(key)
            if key not in left:
                return f"{child}: missing in source (target={_short(right[key])})"
            if key not in right:
                return f"{child}: missing in target (source={_short(left[key])})"
            diff = _first_difference(left[key], right[key], child)
            if diff is not None:
                return diff
        return None
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return f"{path}: length {len(left)} vs {len(right)}"
        for index, (old_item, new_item) in enumerate(zip(left, right)):
            diff = _first_difference(old_item, new_item, f"{path}[{index}]")
            if diff is not None:
                return diff
        return None
    equal = left == right
    if isinstance(left, bool) or isinstance(right, bool):
        equal = type(left) is type(right) and left == right
    if not equal:
        return f"{path}: {_short(left)} vs {_short(right)}"
    return None


def _validate_explicit_action_contracts(
    snapshot: dict[str, Any],
    task: TaskRevision,
    action_dim: int | None,
    *,
    label: str,
) -> list[dict[str, Any]]:
    """Return explicit action contracts with transform fields verified against actions."""
    raw_contracts = snapshot.get("action_contracts") or []
    if not isinstance(raw_contracts, list):
        raise WarmStartIncompatible(f"{label} task revision action_contracts must be a list")
    validated: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_contracts):
        if not isinstance(raw, dict):
            raise WarmStartIncompatible(
                f"{label} task revision action_contracts[{index}] must be an object"
            )
        try:
            declared = ActionContract.model_validate(raw)
        except Exception as exc:  # pydantic ValidationError
            raise WarmStartIncompatible(
                f"{label} task revision action_contracts[{index}] is invalid: {exc}"
            ) from exc
        expected = derive_action_contract(
            policy_id=declared.policy_id,
            actions=list(task.actions),
            dimension=int(action_dim or 0),
        )
        problems: list[str] = []
        if declared.dimension != expected.dimension:
            problems.append(f"dimension {declared.dimension} vs actions {expected.dimension}")
        if declared.semantic != expected.semantic:
            problems.append(f"semantic {declared.semantic!r} vs actions {expected.semantic!r}")
        declared_map = [(item.joint, item.actuator) for item in declared.joint_actuator_mapping]
        expected_map = [(item.joint, item.actuator) for item in expected.joint_actuator_mapping]
        if declared_map != expected_map:
            problems.append("joint_actuator_mapping disagrees with actions")
        mismatched = action_contract_transform_mismatches(declared, expected)
        if mismatched:
            problems.append("transform(s) disagree with actions: " + ", ".join(mismatched))
        if problems:
            raise WarmStartIncompatible(
                f"stale/mismatched explicit action_contracts[{index}] in {label} task revision "
                f"(policy {declared.policy_id!r}): {'; '.join(problems)}"
            )
        cleaned = dict(raw)
        for field in ALLOWED_ACTION_CONTRACT_TRANSFORM_FIELDS:
            cleaned.pop(field, None)
        validated.append(cleaned)
    return validated


def _strip_actions(
    prior_snapshot: dict[str, Any],
    target_snapshot: dict[str, Any],
    *,
    prior_task: TaskRevision,
    target_task: TaskRevision,
    prior_action_dim: int | None,
    target_action_dim: int | None,
) -> list[dict[str, Any]]:
    prior_actions = prior_snapshot.get("actions")
    target_actions = target_snapshot.get("actions")
    if not isinstance(prior_actions, list) or not isinstance(target_actions, list):
        raise WarmStartIncompatible("incompatible checkpoint actions: actions must be lists")
    if len(prior_actions) != len(target_actions):
        raise WarmStartIncompatible(
            "incompatible checkpoint actions: action count "
            f"{len(prior_actions)} vs {len(target_actions)}"
        )
    differences: list[dict[str, Any]] = []
    prior_cleaned: list[Any] = []
    target_cleaned: list[Any] = []
    for index, (old_action, new_action) in enumerate(zip(prior_actions, target_actions)):
        if not isinstance(old_action, dict) or not isinstance(new_action, dict):
            raise WarmStartIncompatible(
                f"incompatible checkpoint actions[{index}]: action entries must be objects"
            )
        old_type = str(old_action.get("component_type") or "")
        new_type = str(new_action.get("component_type") or "")
        if old_type != new_type:
            raise WarmStartIncompatible(
                f"incompatible checkpoint action {old_action.get('name') or f'actions[{index}]'!r} "
                f"(actions[{index}]): component_type {old_type!r} vs {new_type!r}"
            )
        old_copy = copy.deepcopy(old_action)
        new_copy = copy.deepcopy(new_action)
        if old_type == "joint_position":
            old_params = dict(old_copy.get("params") or {})
            new_params = dict(new_copy.get("params") or {})
            for key in ALLOWED_ACTION_TRANSFER_PARAMS:
                old_value = old_params.pop(key, None)
                new_value = new_params.pop(key, None)
                if _json_canonical(old_value) != _json_canonical(new_value):
                    differences.append(
                        {
                            "action": str(
                                old_action.get("name")
                                or new_action.get("name")
                                or f"actions[{index}]"
                            ),
                            "field": key,
                            "source": old_value,
                            "target": new_value,
                        }
                    )
            old_copy["params"] = old_params
            new_copy["params"] = new_params
        prior_cleaned.append(old_copy)
        target_cleaned.append(new_copy)
    prior_snapshot["actions"] = prior_cleaned
    target_snapshot["actions"] = target_cleaned
    prior_snapshot["action_contracts"] = _validate_explicit_action_contracts(
        prior_snapshot, prior_task, prior_action_dim, label="source"
    )
    target_snapshot["action_contracts"] = _validate_explicit_action_contracts(
        target_snapshot, target_task, target_action_dim, label="target"
    )
    return differences


def _strip_scene_actuator_dr(
    prior_snapshot: dict[str, Any],
    target_snapshot: dict[str, Any],
) -> None:
    prior_scene = prior_snapshot.get("scene")
    target_scene = target_snapshot.get("scene")
    if not isinstance(prior_scene, dict) or not isinstance(target_scene, dict):
        return
    prior_models = prior_scene.get("actuator_models")
    target_models = target_scene.get("actuator_models")
    if not isinstance(prior_models, list) or not isinstance(target_models, list):
        return
    if len(prior_models) != len(target_models):
        return
    if not all(isinstance(item, dict) for item in prior_models + target_models):
        return
    for old_model, new_model in zip(prior_models, target_models):
        for key in ALLOWED_SCENE_ACTUATOR_MODEL_KEYS:
            old_model.pop(key, None)
            new_model.pop(key, None)


def check_warm_start_task_compatibility(
    *,
    prior_snapshot: dict[str, Any],
    target_snapshot: dict[str, Any],
    prior_task: TaskRevision,
    target_task: TaskRevision,
    prior_action_dim: int | None,
    target_action_dim: int | None,
) -> dict[str, Any]:
    """Fail-closed snapshot comparison; returns the compatibility record."""
    source = copy.deepcopy(prior_snapshot)
    target = copy.deepcopy(target_snapshot)
    action_differences = _strip_actions(
        source,
        target,
        prior_task=prior_task,
        target_task=target_task,
        prior_action_dim=prior_action_dim,
        target_action_dim=target_action_dim,
    )
    _strip_scene_actuator_dr(source, target)
    for snapshot in (source, target):
        for key in _REVISION_METADATA_KEYS:
            snapshot.pop(key, None)
        for section in ALLOWED_DIFF_SECTIONS:
            snapshot.pop(section, None)
    difference = _first_difference(source, target, "")
    if difference is not None:
        raise WarmStartIncompatible(
            f"incompatible checkpoint task revision snapshot at {difference}"
        )
    return {
        "source_task_revision_id": prior_snapshot.get("id"),
        "target_task_revision_id": target_snapshot.get("id"),
        "task_revision_changed": prior_snapshot != target_snapshot,
        "action_transform_differences": action_differences,
    }

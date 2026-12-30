"""Canonical content hashing for TaskRevision payloads."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from orbit_backend.domain import (
    ActionContract,
    ObservationContract,
    ObservationMapping,
    TaskComponentRef,
)
from orbit_backend.tasks.binding import (
    TaskRoleBinding,
    binding_to_hash_dict,
    default_task_role_binding,
)
from orbit_backend.tasks.scene import TaskScene, default_task_scene, scene_to_hash_dict


def task_content_sha256(
    *,
    control_dt: float,
    decimation: int,
    commands: list[TaskComponentRef],
    observations: list[TaskComponentRef],
    actions: list[TaskComponentRef],
    rewards: list[TaskComponentRef],
    terminations: list[TaskComponentRef],
    events: list[TaskComponentRef],
    randomization: list[TaskComponentRef],
    curriculum: list[TaskComponentRef],
    scene: TaskScene | None = None,
    role_binding: TaskRoleBinding | None = None,
    observation_contracts: list[ObservationContract] | None = None,
    observation_mappings: list[ObservationMapping] | None = None,
    action_contracts: list[ActionContract] | None = None,
) -> str:
    payload = {
        "control_dt": control_dt,
        "decimation": decimation,
        "commands": [_component_dict(item) for item in commands],
        "observations": [_component_dict(item) for item in observations],
        "actions": [_component_dict(item) for item in actions],
        "rewards": [_component_dict(item) for item in rewards],
        "terminations": [_component_dict(item) for item in terminations],
        "events": [_component_dict(item) for item in events],
        "randomization": [_component_dict(item) for item in randomization],
        "curriculum": [_component_dict(item) for item in curriculum],
        "scene": scene_to_hash_dict(scene if scene is not None else default_task_scene()),
        "role_binding": binding_to_hash_dict(
            role_binding if role_binding is not None else default_task_role_binding()
        ),
    }
    # Empty heterogeneous fields stay out of the digest so legacy revisions keep their hashes.
    if observation_contracts:
        payload["observation_contracts"] = [
            item.model_dump(mode="json") for item in observation_contracts
        ]
    if observation_mappings:
        payload["observation_mappings"] = [
            item.model_dump(mode="json") for item in observation_mappings
        ]
    if action_contracts:
        payload["action_contracts"] = [
            _action_contract_hash_dict(item) for item in action_contracts
        ]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _action_contract_hash_dict(item: ActionContract) -> dict[str, Any]:
    """Optional action-transform fields stay out of the digest while unset."""
    exclude = {
        name
        for name in ("action_clip", "runtime_scale_range", "joint_target_limits")
        if getattr(item, name) is None
    }
    return item.model_dump(mode="json", exclude=exclude or None)


def _component_dict(item: TaskComponentRef) -> dict[str, Any]:
    return {
        "name": item.name,
        "component_type": item.component_type,
        "params": item.params,
        "weight": item.weight,
    }

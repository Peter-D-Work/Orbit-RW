"""Canonical content hashing for TaskRevision payloads."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from orbit_backend.domain import TaskComponentRef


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
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _component_dict(item: TaskComponentRef) -> dict[str, Any]:
    return {
        "name": item.name,
        "component_type": item.component_type,
        "params": item.params,
        "weight": item.weight,
    }

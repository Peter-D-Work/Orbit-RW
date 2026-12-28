"""Scene foundations (PET-197): schema, capability gate, and unchanged legacy payloads."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from orbit_backend.tasks.scene import TaskScene, default_task_scene, scene_to_hash_dict
from orbit_backend.training.capabilities import _check_scene_foundation

# engine-mjlab/tests/test_scene_foundation_checks.py asserts the same cases.
CASES = json.loads(
    (Path(__file__).resolve().parent / "fixtures" / "scene_foundation_cases.json").read_text(encoding="utf-8")
)
KEYS = {"sensors", "collisions", "solver", "soft_joint_pos_limit_factor"}


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_shared_cases(case) -> None:
    rejections = [
        _check_scene_foundation(key, value) for key, value in case["scene"].items() if value is not None
    ]
    if case["valid"]:
        TaskScene.model_validate(case["scene"])
        assert not any(rejections)
    else:
        with pytest.raises(ValidationError):
            TaskScene.model_validate(case["scene"])
        assert any(rejections)


def test_unset_foundations_are_omitted_from_payload() -> None:
    assert not KEYS & set(scene_to_hash_dict(default_task_scene()))
    configured = scene_to_hash_dict(TaskScene(soft_joint_pos_limit_factor=0.9))
    assert configured["soft_joint_pos_limit_factor"] == 0.9

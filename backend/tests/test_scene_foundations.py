"""Scene foundations (PET-197): schema, capability gate, and unchanged legacy payloads."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from orbit_backend.tasks.scene import (
    TaskScene,
    check_scene_collision_geoms,
    default_task_scene,
    scene_to_hash_dict,
)
from orbit_backend.tasks.validate import _validate_scene_collision_geoms
from orbit_backend.training.capabilities import _check_scene_foundation

# engine-mjlab/tests/test_scene_foundation_checks.py asserts the same cases.
CASES = json.loads(
    (Path(__file__).resolve().parent / "fixtures" / "scene_foundation_cases.json").read_text(encoding="utf-8")
)
KEYS = {"sensors", "collisions", "solver", "soft_joint_pos_limit_factor"}


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_shared_cases(case) -> None:
    rejection = _check_scene_foundation({k: v for k, v in case["scene"].items() if v is not None})
    if case["valid"]:
        TaskScene.model_validate(case["scene"])
        assert rejection is None
    else:
        with pytest.raises(ValidationError):
            TaskScene.model_validate(case["scene"])
        assert rejection is not None


GEOM_CASES = json.loads(
    (Path(__file__).resolve().parent / "fixtures" / "scene_collision_geom_cases.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", GEOM_CASES, ids=[c["id"] for c in GEOM_CASES])
def test_shared_geom_cases(case) -> None:
    problem = check_scene_collision_geoms(TaskScene.model_validate(case["scene"]), case["geoms"])
    assert (problem is None) == case["valid"], problem


def test_task_validation_reports_disabled_feet() -> None:
    task = SimpleNamespace(
        scene={
            "sensors": {"feet_contact": {"geom_names": ["foot"]}},
            "collisions": {"geom_names": ["torso"], "disable_other_geoms": False},
        }
    )
    diagnostics: list = []
    structure = {"geoms": [{"name": "torso", "visual": False}, {"name": "foot", "visual": True}]}
    _validate_scene_collision_geoms(task, structure, diagnostics=diagnostics)
    assert [d.target for d in diagnostics] == ["scene.sensors.feet_contact.geom_names"]


def test_unset_foundations_are_omitted_from_payload() -> None:
    assert not KEYS & set(scene_to_hash_dict(default_task_scene()))
    configured = scene_to_hash_dict(TaskScene(soft_joint_pos_limit_factor=0.9))
    assert configured["soft_joint_pos_limit_factor"] == 0.9

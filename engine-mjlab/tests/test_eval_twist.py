"""CPU-only tests for evaluation twist override rules (PET-200)."""

from __future__ import annotations

import pytest

from orbit_engine_mjlab.eval_twist import (
    command_record_targets,
    find_twist_command_name,
    normalize_twist_override,
    validate_twist_override,
)


def test_presets_and_custom_values() -> None:
    assert normalize_twist_override({"preset": "straight"}) == {
        "preset": "straight",
        "vx": 0.2,
        "vy": 0.0,
        "wz": 0.0,
    }
    assert normalize_twist_override({"preset": "turn_in_place"}) == {
        "preset": "turn_in_place",
        "vx": 0.0,
        "vy": 0.0,
        "wz": 0.5,
    }
    custom = normalize_twist_override({"vx": 0.1, "vy": 0.2, "wz": -0.3})
    assert custom == {
        "preset": "custom",
        "vx": 0.1,
        "vy": 0.2,
        "wz": -0.3,
    }
    assert normalize_twist_override(custom) == custom
    assert normalize_twist_override(normalize_twist_override({"preset": "turn_in_place"})) == normalize_twist_override({"preset": "turn_in_place"})
    assert normalize_twist_override(None) is None


def test_rejects_invalid_values() -> None:
    for bad in (
        {"preset": "turn"},
        {"vx": 0.2, "vy": 0.0},
        {"vx": float("inf"), "vy": 0.0, "wz": 0.0},
        {"vx": 99.0, "vy": 0.0, "wz": 0.0},
        {"preset": "straight", "wz": 1.0},
        {"preset": "custom", "vx": 0.1},
        {"vx": 0.2, "vy": 0.0, "wz": 0.0, "foo": 1},
    ):
        with pytest.raises(ValueError):
            normalize_twist_override(bad)


def test_find_twist_command_uses_declaration_order_like_translator() -> None:
    assert find_twist_command_name({"commands": []}) is None
    assert find_twist_command_name({
        "commands": [{"name": "aux", "component_type": "uniform_vector"}]
    }) is None
    assert find_twist_command_name({
        "commands": [
            {"name": "velocity", "component_type": "uniform_velocity"},
            {"name": "twist", "component_type": "uniform_velocity"},
        ]
    }) == "velocity"
    assert find_twist_command_name({
        "commands": [
            {"name": "twist", "component_type": "uniform_velocity"},
            {"name": "velocity", "component_type": "uniform_velocity"},
        ]
    }) == "twist"
    assert find_twist_command_name({
        "commands": [{"name": "velocity", "component_type": "uniform_velocity"}]
    }) == "velocity"
    with pytest.raises(ValueError, match="twist"):
        validate_twist_override({"preset": "straight"}, task={"commands": []})


def test_command_record_targets_only_declared_commands() -> None:
    assert command_record_targets({"commands": []}) == {}
    task = {
        "commands": [
            {"name": "twist", "component_type": "uniform_velocity"},
            {"name": "head_pose", "component_type": "uniform_vector"},
            {"name": "other", "component_type": "uniform_vector"},
        ]
    }
    assert command_record_targets(task) == {"twist": "twist", "head_pose": "head_pose"}
    task["commands"].append({"name": "body_pose", "component_type": "uniform_vector"})
    assert command_record_targets(task) == {
        "twist": "twist",
        "head_pose": "head_pose",
        "body_pose": "body_pose",
    }

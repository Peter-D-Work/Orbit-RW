"""Builtin MDP component registry coverage."""

from __future__ import annotations

from orbit_backend.tasks.registry import TASK_SECTIONS, get_component, list_components


def test_registry_covers_all_eight_sections() -> None:
    items = list_components()
    sections = {item.section for item in items}
    assert sections == set(TASK_SECTIONS)
    assert len(TASK_SECTIONS) == 8


def test_common_locomotion_components_registered() -> None:
    expected = {
        "uniform_velocity",
        "joint_pos",
        "joint_position",
        "track_lin_vel_xy",
        "flat_orientation_l2",
        "action_rate_l2",
        "contact",
        "bad_orientation",
        "reset_joints",
        "joint_friction_randomize",
        "reward_weight_curriculum",
    }
    for component_type in expected:
        item = get_component(component_type)
        assert item is not None, component_type
        assert item.component_type == component_type


def test_list_components_filters_by_section() -> None:
    rewards = list_components(section="rewards")
    assert rewards
    assert all(item.section == "rewards" for item in rewards)


def test_registry_endpoint(client) -> None:  # type: ignore[no-untyped-def]
    response = client.get("/api/v1/task-components")
    assert response.status_code == 200
    body = response.json()
    assert len(body) >= 10
    types = {item["component_type"] for item in body}
    assert "uniform_velocity" in types
    assert "joint_position" in types

    sections = client.get("/api/v1/task-sections")
    assert sections.status_code == 200
    assert sections.json()["sections"] == list(TASK_SECTIONS)

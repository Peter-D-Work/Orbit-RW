"""Single-environment CPU task debugger (PET-56)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Project

FIXTURES = Path(__file__).parent / "fixtures" / "mjcf"


def _project(client: TestClient) -> str:
    with session_scope(client.app.state.session_factory) as session:
        return Repository(session, Project).add(Project(name="task-debug")).id


def _import_arm(client: TestClient, project_id: str) -> str:
    response = client.post(
        f"/api/v1/projects/{project_id}/models",
        data={"created_by": "gui", "name": "arm"},
        files={
            "file": (
                "robot.xml",
                (FIXTURES / "arm" / "robot.xml").read_bytes(),
                "application/octet-stream",
            )
        },
    )
    assert response.status_code == 201, response.text
    return response.json()["revision_id"]


def _create_bound_task(
    client: TestClient,
    project_id: str,
    model_revision_id: str,
    *,
    max_episode_steps: int = 100,
    rewards: list[dict] | None = None,
) -> dict:
    created = client.post(
        f"/api/v1/projects/{project_id}/tasks",
        json={
            "name": "debug-task",
            "control_dt": 0.02,
            "decimation": 4,
            "commands": [
                {"name": "velocity", "component_type": "uniform_velocity", "params": {}}
            ],
            "observations": [
                {
                    "name": "joint_pos",
                    "component_type": "joint_pos",
                    "params": {"joint_names": ["*"]},
                }
            ],
            "actions": [
                {
                    "name": "joint_pos",
                    "component_type": "joint_position",
                    "params": {"actuator_names": ["*"]},
                }
            ],
            "rewards": rewards
            or [
                {
                    "name": "alive",
                    "component_type": "constant_reward",
                    "params": {"value": 1.0},
                    "weight": 1.0,
                }
            ],
            "terminations": [
                {
                    "name": "timeout",
                    "component_type": "time_out",
                    "params": {"max_episode_steps": max_episode_steps},
                }
            ],
        },
    )
    assert created.status_code == 201, created.text
    body = created.json()
    bound = client.post(
        f"/api/v1/tasks/{body['task_id']}/revisions",
        json={
            "parent_revision_id": body["revision_id"],
            "model_revision_id": model_revision_id,
            "role_binding": {
                "base_body": "base",
                "controlled_joints": ["shoulder", "elbow"],
                "actuators": ["shoulder_motor", "elbow_motor"],
                "contact_bodies": ["base"],
                "pose_sensors": ["shoulder_pos", "elbow_pos"],
                "target_sites": ["ee"],
            },
        },
    )
    assert bound.status_code == 201, bound.text
    return bound.json()


def test_debug_reports_termination_reason_and_observation_dim(client: TestClient) -> None:
    project_id = _project(client)
    model_revision_id = _import_arm(client, project_id)
    task = _create_bound_task(client, project_id, model_revision_id, max_episode_steps=2)

    opened = client.post(
        f"/api/v1/tasks/{task['task_id']}/revisions/{task['revision_id']}/debug/sessions",
        json={"model_revision_id": model_revision_id, "max_steps": 16},
    )
    assert opened.status_code == 201, opened.text
    session = opened.json()
    assert session["status"] == "running"
    assert session["observation_dim"] >= 2
    assert len(session["observation_vector"]) == session["observation_dim"]

    stepped = None
    for _ in range(3):
        stepped = client.post(
            f"/api/v1/task-debug/sessions/{session['session_id']}/step",
            json={"steps": 1, "actions": [0.0, 0.0]},
        )
        assert stepped.status_code == 200, stepped.text
        body = stepped.json()
        if body["terminated"]:
            break

    assert stepped is not None
    final = stepped.json()
    assert final["terminated"] is True
    assert final["status"] == "terminated"
    assert final["observation_dim"] == len(final["observation_vector"])
    assert any(item["triggered"] and item["name"] == "timeout" for item in final["terminations"])
    assert final["stop_reason"] and "timeout" in final["stop_reason"]


def test_debug_stops_on_non_finite_reward_and_names_component(client: TestClient) -> None:
    project_id = _project(client)
    model_revision_id = _import_arm(client, project_id)
    task = _create_bound_task(
        client,
        project_id,
        model_revision_id,
        rewards=[
            {
                "name": "bad_term",
                "component_type": "constant_reward",
                "params": {"value": 0.0, "inject_non_finite": True},
                "weight": 1.0,
            }
        ],
    )

    opened = client.post(
        f"/api/v1/tasks/{task['task_id']}/revisions/{task['revision_id']}/debug/sessions",
        json={"model_revision_id": model_revision_id},
    )
    assert opened.status_code == 201, opened.text
    session = opened.json()
    # Non-finite reward is detected when the snapshot evaluates rewards (reset/step).
    assert session["status"] == "stopped"
    assert session["non_finite_field"] is not None
    assert "bad_term" in session["non_finite_field"]
    assert session["stop_reason"] and "non_finite" in session["stop_reason"]


def test_debug_requires_role_binding(client: TestClient) -> None:
    project_id = _project(client)
    model_revision_id = _import_arm(client, project_id)
    created = client.post(
        f"/api/v1/projects/{project_id}/tasks",
        json={
            "name": "unbound",
            "control_dt": 0.02,
            "decimation": 4,
            "terminations": [
                {
                    "name": "timeout",
                    "component_type": "time_out",
                    "params": {"max_episode_steps": 10},
                }
            ],
        },
    )
    assert created.status_code == 201, created.text
    body = created.json()
    opened = client.post(
        f"/api/v1/tasks/{body['task_id']}/revisions/{body['revision_id']}/debug/sessions",
        json={"model_revision_id": model_revision_id},
    )
    assert opened.status_code == 422, opened.text
    assert opened.json()["error"]["code"] == "TASK_DEBUG_REJECTED"


def test_debug_consumes_scene_reset_max_episode_steps_and_rejects_conflict(client: TestClient) -> None:
    project_id = _project(client)
    model_revision_id = _import_arm(client, project_id)

    # Case 1: Only scene.reset.max_episode_steps=3 is set (no time_out termination term at all).
    created = client.post(
        f"/api/v1/projects/{project_id}/tasks",
        json={
            "name": "scene-timeout-only",
            "control_dt": 0.02,
            "decimation": 4,
            "observations": [
                {"name": "joint_pos", "component_type": "joint_pos", "params": {"joint_names": ["*"]}}
            ],
            "actions": [
                {"name": "joint_pos", "component_type": "joint_position", "params": {"actuator_names": ["*"]}}
            ],
            "rewards": [
                {"name": "alive", "component_type": "constant_reward", "params": {"value": 1.0}, "weight": 1.0}
            ],
            "terminations": [],
            "scene": {"reset": {"fall_height": -0.5, "max_episode_steps": 3}},
            "role_binding": {
                "base_body": "base",
                "controlled_joints": ["shoulder", "elbow"],
                "actuators": ["shoulder_motor", "elbow_motor"],
                "contact_bodies": ["base"],
                "pose_sensors": ["shoulder_pos", "elbow_pos"],
                "target_sites": ["ee"],
            },
        },
    )
    assert created.status_code == 201, created.text
    task = created.json()

    opened = client.post(
        f"/api/v1/tasks/{task['task_id']}/revisions/{task['revision_id']}/debug/sessions",
        json={"model_revision_id": model_revision_id, "max_steps": 16},
    )
    assert opened.status_code == 201, opened.text
    session_id = opened.json()["session_id"]

    for step_idx in range(1, 4):
        stepped = client.post(
            f"/api/v1/task-debug/sessions/{session_id}/step",
            json={"steps": 1, "actions": [0.0, 0.0]},
        )
        assert stepped.status_code == 200, stepped.text
        snap = stepped.json()
        if step_idx < 3:
            assert snap["terminated"] is False
        else:
            assert snap["terminated"] is True
            assert snap["step"] == 3
            assert any(item["triggered"] and item["component_type"] == "time_out" for item in snap["terminations"])

    # Case 2: Conflicting scene.reset.max_episode_steps=5 vs time_out.params.max_episode_steps=2 -> 422.
    conflict = client.post(
        f"/api/v1/projects/{project_id}/tasks",
        json={
            "name": "conflict-timeout",
            "control_dt": 0.02,
            "decimation": 4,
            "observations": [
                {"name": "joint_pos", "component_type": "joint_pos", "params": {"joint_names": ["*"]}}
            ],
            "actions": [
                {"name": "joint_pos", "component_type": "joint_position", "params": {"actuator_names": ["*"]}}
            ],
            "rewards": [
                {"name": "alive", "component_type": "constant_reward", "params": {"value": 1.0}, "weight": 1.0}
            ],
            "terminations": [
                {"name": "timeout", "component_type": "time_out", "params": {"max_episode_steps": 2}}
            ],
            "scene": {"reset": {"fall_height": -0.5, "max_episode_steps": 5}},
            "role_binding": {
                "base_body": "base",
                "controlled_joints": ["shoulder", "elbow"],
                "actuators": ["shoulder_motor", "elbow_motor"],
                "contact_bodies": ["base"],
                "pose_sensors": ["shoulder_pos", "elbow_pos"],
                "target_sites": ["ee"],
            },
        },
    )
    assert conflict.status_code == 201, conflict.text
    conflict_task = conflict.json()
    opened_conflict = client.post(
        f"/api/v1/tasks/{conflict_task['task_id']}/revisions/{conflict_task['revision_id']}/debug/sessions",
        json={"model_revision_id": model_revision_id},
    )
    assert opened_conflict.status_code == 422, opened_conflict.text
    assert opened_conflict.json()["error"]["code"] == "TASK_DEBUG_REJECTED"


def test_debug_evaluates_scene_reset_fall_height(client: TestClient) -> None:
    project_id = _project(client)
    model_revision_id = _import_arm(client, project_id)

    # In arm/robot.xml, base is at z=0.0, so fall_height=0.1 must trigger fall_height termination on step 1.
    created = client.post(
        f"/api/v1/projects/{project_id}/tasks",
        json={
            "name": "fall-height-debug",
            "control_dt": 0.02,
            "decimation": 4,
            "observations": [
                {"name": "joint_pos", "component_type": "joint_pos", "params": {"joint_names": ["*"]}}
            ],
            "actions": [
                {"name": "joint_pos", "component_type": "joint_position", "params": {"actuator_names": ["*"]}}
            ],
            "rewards": [
                {"name": "alive", "component_type": "constant_reward", "params": {"value": 1.0}, "weight": 1.0}
            ],
            "terminations": [],
            "scene": {"reset": {"fall_height": 0.1, "max_episode_steps": 10}},
            "role_binding": {
                "base_body": "base",
                "controlled_joints": ["shoulder", "elbow"],
                "actuators": ["shoulder_motor", "elbow_motor"],
                "contact_bodies": ["base"],
                "pose_sensors": ["shoulder_pos", "elbow_pos"],
                "target_sites": ["ee"],
            },
        },
    )
    assert created.status_code == 201, created.text
    task = created.json()

    opened = client.post(
        f"/api/v1/tasks/{task['task_id']}/revisions/{task['revision_id']}/debug/sessions",
        json={"model_revision_id": model_revision_id, "max_steps": 16},
    )
    assert opened.status_code == 201, opened.text
    session_id = opened.json()["session_id"]

    stepped = client.post(
        f"/api/v1/task-debug/sessions/{session_id}/step",
        json={"steps": 1, "actions": [0.0, 0.0]},
    )
    assert stepped.status_code == 200, stepped.text
    body = stepped.json()
    assert body["terminated"] is True
    assert body["status"] == "terminated"
    assert any(item["triggered"] and item["name"] == "fall_height" for item in body["terminations"])
    assert body["stop_reason"] and "fall_height" in body["stop_reason"]

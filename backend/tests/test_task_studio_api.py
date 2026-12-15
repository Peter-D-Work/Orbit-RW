"""Task Studio APIs: templates, validation dims, and CPU smoke (PET-41)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Project

FIXTURES = Path(__file__).parent / "fixtures" / "mjcf"


def _project(client: TestClient) -> str:
    with session_scope(client.app.state.session_factory) as session:
        return Repository(session, Project).add(Project(name="task-studio")).id


def _import_quad(client: TestClient, project_id: str) -> str:
    xml = (FIXTURES / "quadruped" / "robot.xml").read_bytes()
    imported = client.post(
        f"/api/v1/projects/{project_id}/models",
        data={"created_by": "gui", "name": "quad"},
        files={"file": ("robot.xml", xml, "application/octet-stream")},
    )
    assert imported.status_code == 201, imported.text
    return imported.json()["revision_id"]


def test_list_task_templates(client: TestClient) -> None:
    response = client.get("/api/v1/task-templates")
    assert response.status_code == 200
    body = response.json()
    assert any(item["id"] == "walking" for item in body)


def test_create_from_walking_template_validate_and_smoke(client: TestClient) -> None:
    project_id = _project(client)
    model_revision_id = _import_quad(client, project_id)

    created = client.post(
        f"/api/v1/projects/{project_id}/tasks/from-template",
        json={"name": "walk-studio", "template": "walking", "base_body": "trunk"},
    )
    assert created.status_code == 201, created.text
    task = created.json()
    assert task["name"] == "walk-studio"
    assert len(task["rewards"]) >= 1
    assert task["rewards"][0]["weight"] is not None

    # Tune a reward weight via new revision.
    rewards = list(task["rewards"])
    rewards[0] = {**rewards[0], "weight": 2.5}
    revised = client.post(
        f"/api/v1/tasks/{task['task_id']}/revisions",
        json={
            "parent_revision_id": task["revision_id"],
            "rewards": rewards,
        },
    )
    assert revised.status_code == 201, revised.text
    revision = revised.json()
    assert revision["rewards"][0]["weight"] == 2.5

    validated = client.post(
        f"/api/v1/tasks/{revision['task_id']}/revisions/{revision['revision_id']}/validate",
        json={"model_revision_id": model_revision_id},
    )
    assert validated.status_code == 200, validated.text
    report = validated.json()
    assert report["status"] == "valid"
    assert report["action_dim"] == 5
    assert report["observation_dim"] > 5

    smoked = client.post(
        f"/api/v1/tasks/{revision['task_id']}/revisions/{revision['revision_id']}/smoke",
        json={"model_revision_id": model_revision_id, "steps": 8},
    )
    assert smoked.status_code == 200, smoked.text
    smoke = smoked.json()
    assert smoke["status"] == "passed"
    assert smoke["steps_run"] == 8
    assert smoke["sim_time"] is not None and smoke["sim_time"] > 0
    assert smoke["validation"]["status"] == "valid"


def test_smoke_fails_when_validation_invalid(client: TestClient) -> None:
    project_id = _project(client)
    model_revision_id = _import_quad(client, project_id)

    created = client.post(
        f"/api/v1/projects/{project_id}/tasks",
        json={
            "name": "bad-task",
            "control_dt": 0.02,
            "decimation": 4,
            "observations": [
                {
                    "name": "bad",
                    "component_type": "joint_pos",
                    "params": {"joint_names": ["missing_joint"]},
                }
            ],
            "actions": [
                {
                    "name": "act",
                    "component_type": "joint_position",
                    "params": {"actuator_names": ["*"]},
                }
            ],
        },
    )
    assert created.status_code == 201, created.text
    task = created.json()

    smoked = client.post(
        f"/api/v1/tasks/{task['task_id']}/revisions/{task['revision_id']}/smoke",
        json={"model_revision_id": model_revision_id},
    )
    assert smoked.status_code == 200, smoked.text
    body = smoked.json()
    assert body["status"] == "failed"
    assert body["error"] == "validation_failed"
    assert body["validation"]["status"] == "invalid"

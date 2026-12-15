"""Task role binding against model structure (PET-55)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Project
from orbit_backend.mjcf.structure import extract_structure
from orbit_backend.tasks.binding import (
    TaskRoleBinding,
    evaluate_role_binding,
    suggest_role_binding,
)
from orbit_backend.tasks.hashing import task_content_sha256
from orbit_backend.tasks.scene import default_task_scene

FIXTURES = Path(__file__).parent / "fixtures" / "mjcf"


def _structure(folder: str) -> dict:
    import mujoco

    xml = (FIXTURES / folder / "robot.xml").read_text(encoding="utf-8")
    spec = mujoco.MjSpec.from_string(xml)
    return extract_structure(spec)


def _import_model(client: TestClient, project_id: str, folder: str, name: str) -> str:
    response = client.post(
        f"/api/v1/projects/{project_id}/models",
        data={"created_by": "gui", "name": name},
        files={
            "file": (
                "robot.xml",
                (FIXTURES / folder / "robot.xml").read_bytes(),
                "application/octet-stream",
            )
        },
    )
    assert response.status_code == 201, response.text
    return response.json()["revision_id"]


def _create_task(client: TestClient, project_id: str) -> dict:
    response = client.post(
        f"/api/v1/projects/{project_id}/tasks",
        json={
            "name": "binding-task",
            "control_dt": 0.02,
            "decimation": 4,
            "actions": [
                {
                    "name": "joint_pos",
                    "component_type": "joint_position",
                    "params": {"actuator_names": ["*"]},
                }
            ],
            "terminations": [
                {
                    "name": "timeout",
                    "component_type": "time_out",
                    "params": {"max_episode_steps": 100},
                }
            ],
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_suggestions_differ_for_arm_and_biped() -> None:
    arm = suggest_role_binding(_structure("arm"))
    biped = suggest_role_binding(_structure("biped"))
    assert arm["base_body"] == "base"
    assert "shoulder" in arm["controlled_joints"]
    assert "elbow" in arm["controlled_joints"]
    assert biped["base_body"] == "pelvis"
    assert "left_hip" in biped["controlled_joints"]
    assert arm["controlled_joints"] != biped["controlled_joints"]


def test_same_binding_shape_valid_on_arm_and_biped_when_names_exist() -> None:
    """Portable roles: each fixture binds its own names into the same fields."""
    for folder, base, joints, actuators in (
        ("arm", "base", ["shoulder", "elbow"], ["shoulder_motor", "elbow_motor"]),
        ("biped", "pelvis", ["left_hip", "right_hip"], ["left_hip_motor", "right_hip_motor"]),
    ):
        binding = TaskRoleBinding(
            base_body=base,
            controlled_joints=joints,
            actuators=actuators,
            contact_bodies=[base],
            pose_sensors=[],
            target_sites=[],
        )
        result = evaluate_role_binding(binding, _structure(folder), action_dim=2)
        assert result.status == "valid", result.diagnostics


def test_missing_sensor_is_explicit() -> None:
    binding = TaskRoleBinding(
        base_body="base",
        controlled_joints=["shoulder"],
        actuators=["shoulder_motor"],
        pose_sensors=["missing_imu"],
    )
    result = evaluate_role_binding(binding, _structure("arm"), action_dim=1)
    assert result.status == "invalid"
    assert any("missing_imu" in item.message for item in result.diagnostics)


def test_binding_changes_content_hash() -> None:
    base = task_content_sha256(
        control_dt=0.02,
        decimation=4,
        commands=[],
        observations=[],
        actions=[],
        rewards=[],
        terminations=[],
        events=[],
        randomization=[],
        curriculum=[],
        scene=default_task_scene(),
        role_binding=TaskRoleBinding(),
    )
    changed = task_content_sha256(
        control_dt=0.02,
        decimation=4,
        commands=[],
        observations=[],
        actions=[],
        rewards=[],
        terminations=[],
        events=[],
        randomization=[],
        curriculum=[],
        scene=default_task_scene(),
        role_binding=TaskRoleBinding(base_body="base", controlled_joints=["shoulder"]),
    )
    assert base != changed


def test_save_arm_binding_and_reread_joint_names(client: TestClient) -> None:
    with session_scope(client.app.state.session_factory) as session:
        project = Repository(session, Project).add(Project(name="bind-arm"))
        project_id = project.id

    arm_revision = _import_model(client, project_id, "arm", "arm")
    created = _create_task(client, project_id)
    assert created["role_binding"]["controlled_joints"] == []

    binding = {
        "base_body": "base",
        "controlled_joints": ["shoulder", "elbow"],
        "actuators": ["shoulder_motor", "elbow_motor"],
        "contact_bodies": ["base", "link1"],
        "pose_sensors": ["shoulder_pos", "elbow_pos"],
        "target_sites": ["ee"],
    }
    saved = client.post(
        f"/api/v1/tasks/{created['task_id']}/revisions",
        json={
            "parent_revision_id": created["revision_id"],
            "role_binding": binding,
            "model_revision_id": arm_revision,
        },
    )
    assert saved.status_code == 201, saved.text
    body = saved.json()
    assert body["role_binding"]["controlled_joints"] == ["shoulder", "elbow"]
    assert body["role_binding"]["model_revision_id"] == arm_revision

    reread = client.get(f"/api/v1/tasks/{body['task_id']}/revisions/{body['revision_id']}")
    assert reread.status_code == 200, reread.text
    again = reread.json()
    assert again["role_binding"]["controlled_joints"] == ["shoulder", "elbow"]
    assert again["role_binding"]["actuators"] == ["shoulder_motor", "elbow_motor"]
    assert again["role_binding"]["target_sites"] == ["ee"]


def test_save_rejects_unknown_joint_with_name(client: TestClient) -> None:
    with session_scope(client.app.state.session_factory) as session:
        project = Repository(session, Project).add(Project(name="bind-miss"))
        project_id = project.id

    arm_revision = _import_model(client, project_id, "arm", "arm")
    created = _create_task(client, project_id)

    saved = client.post(
        f"/api/v1/tasks/{created['task_id']}/revisions",
        json={
            "parent_revision_id": created["revision_id"],
            "role_binding": {
                "base_body": "base",
                "controlled_joints": ["no_such_joint"],
                "actuators": ["shoulder_motor", "elbow_motor"],
            },
            "model_revision_id": arm_revision,
        },
    )
    assert saved.status_code == 422, saved.text
    error = saved.json()["error"]
    assert error["code"] == "ROLE_BINDING_INVALID"
    assert "no_such_joint" in error["message"]
    assert any("no_such_joint" in item["message"] for item in error["details"])


def test_binding_invalid_against_model_missing_joint(client: TestClient) -> None:
    with session_scope(client.app.state.session_factory) as session:
        project = Repository(session, Project).add(Project(name="bind-invalid"))
        project_id = project.id

    arm_revision = _import_model(client, project_id, "arm", "arm")
    biped_revision = _import_model(client, project_id, "biped", "biped")
    created = _create_task(client, project_id)

    saved = client.post(
        f"/api/v1/tasks/{created['task_id']}/revisions",
        json={
            "parent_revision_id": created["revision_id"],
            "role_binding": {
                "base_body": "base",
                "controlled_joints": ["shoulder", "elbow"],
                "actuators": ["shoulder_motor", "elbow_motor"],
            },
            "model_revision_id": arm_revision,
        },
    )
    assert saved.status_code == 201, saved.text
    body = saved.json()

    status = client.post(
        f"/api/v1/tasks/{body['task_id']}/revisions/{body['revision_id']}/role-binding/status",
        json={"model_revision_id": biped_revision},
    )
    assert status.status_code == 200, status.text
    report = status.json()
    assert report["status"] == "invalid"
    assert any("shoulder" in item["message"] for item in report["diagnostics"])

"""TaskRevision scene: defaults, round-trip, and content hash (PET-54)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Project
from orbit_backend.tasks.hashing import task_content_sha256
from orbit_backend.tasks.scene import (
    SceneBoxObstacle,
    SceneGround,
    ScenePhysics,
    SceneRobotInit,
    SceneVec3,
    TaskScene,
    default_task_scene,
)


def _create_task(client: TestClient, project_id: str) -> dict:
    response = client.post(
        f"/api/v1/projects/{project_id}/tasks",
        json={
            "name": "scene-task",
            "control_dt": 0.02,
            "decimation": 4,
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


def test_default_scene_is_ground_plus_default_pose() -> None:
    scene = default_task_scene()
    assert scene.ground.friction == 1.0
    assert scene.ground.size_x == 10.0
    assert scene.robot_init.position.z == 0.0
    assert scene.obstacles == []
    assert scene.physics.gravity.z == -9.81


def test_scene_changes_content_hash() -> None:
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
    )
    custom = TaskScene(
        ground=SceneGround(friction=1.2),
        robot_init=SceneRobotInit(position=SceneVec3(z=0.35)),
        obstacles=[
            SceneBoxObstacle(
                name="box_a",
                position=SceneVec3(x=1.0, y=0.0, z=0.25),
                half_extents=SceneVec3(x=0.2, y=0.2, z=0.25),
            )
        ],
        physics=ScenePhysics(gravity=SceneVec3(z=-9.81)),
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
        scene=custom,
    )
    assert base != changed


def test_save_and_reread_scene_round_trip(client: TestClient) -> None:
    with session_scope(client.app.state.session_factory) as session:
        project = Repository(session, Project).add(Project(name="scene-api"))
        project_id = project.id

    created = _create_task(client, project_id)
    assert "scene" in created
    assert created["scene"]["ground"]["friction"] == 1.0
    original_hash = created["content_sha256"]

    scene_payload = {
        "ground": {"size_x": 8.0, "size_y": 8.0, "friction": 1.15},
        "robot_init": {
            "position": {"x": 0.0, "y": 0.0, "z": 0.42},
            "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
            "joint_positions": {},
        },
        "obstacles": [
            {
                "name": "crate",
                "position": {"x": 1.5, "y": -0.5, "z": 0.3},
                "half_extents": {"x": 0.3, "y": 0.2, "z": 0.3},
                "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
            }
        ],
        "target": None,
        "reset": {"fall_height": -0.5, "max_episode_steps": None},
        "physics": {
            "gravity": {"x": 0.0, "y": 0.0, "z": -11.0},
            "timestep": 0.005,
        },
        "randomization": {
            "friction_range": [0.6, 1.4],
            "gravity_z_range": None,
            "robot_xy_range": None,
        },
    }

    saved = client.post(
        f"/api/v1/tasks/{created['task_id']}/revisions",
        json={
            "parent_revision_id": created["revision_id"],
            "scene": scene_payload,
        },
    )
    assert saved.status_code == 201, saved.text
    body = saved.json()
    assert body["content_sha256"] != original_hash
    assert body["parent_revision_id"] == created["revision_id"]
    assert body["revision_number"] == 2
    assert body["scene"]["ground"]["friction"] == 1.15
    assert body["scene"]["robot_init"]["position"]["z"] == 0.42
    assert body["scene"]["obstacles"][0]["name"] == "crate"
    assert body["scene"]["physics"]["gravity"]["z"] == -11.0

    reread = client.get(
        f"/api/v1/tasks/{body['task_id']}/revisions/{body['revision_id']}"
    )
    assert reread.status_code == 200, reread.text
    again = reread.json()
    assert again["content_sha256"] == body["content_sha256"]
    assert again["scene"] == body["scene"]
    assert again["scene"]["ground"]["friction"] == 1.15
    assert again["scene"]["robot_init"]["position"]["z"] == 0.42
    assert again["scene"]["obstacles"][0]["half_extents"]["x"] == 0.3
    assert again["scene"]["physics"]["gravity"]["z"] == -11.0


def test_list_project_tasks_includes_latest_revision(client: TestClient) -> None:
    with session_scope(client.app.state.session_factory) as session:
        project = Repository(session, Project).add(Project(name="scene-list"))
        project_id = project.id

    created = _create_task(client, project_id)
    listed = client.get(f"/api/v1/projects/{project_id}/tasks")
    assert listed.status_code == 200, listed.text
    items = listed.json()
    assert len(items) == 1
    assert items[0]["task_id"] == created["task_id"]
    assert items[0]["latest_revision_id"] == created["revision_id"]

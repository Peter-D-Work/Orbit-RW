"""Workspace project list, overview, rename, and archive API."""

from __future__ import annotations

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.db.seed import seed_simulation_backends
from orbit_backend.domain import (
    AlgorithmProfile,
    ExperimentRun,
    ExperimentSpec,
    ModelRevision,
    Project,
    RobotModel,
    TaskDefinition,
    TaskRevision,
)

SHA = "c" * 64


def test_create_list_rename_archive_roundtrip(client) -> None:  # type: ignore[no-untyped-def]
    assert client.get("/api/v1/projects").json() == []

    created = client.post("/api/v1/projects", json={"name": "alpha", "description": "first"}).json()
    assert created["name"] == "alpha"
    assert created["archived_at"] is None
    project_id = created["id"]

    listed = client.get("/api/v1/projects").json()
    assert [item["id"] for item in listed] == [project_id]

    conflict = client.post("/api/v1/projects", json={"name": "alpha"})
    assert conflict.status_code == 409

    renamed = client.patch(f"/api/v1/projects/{project_id}", json={"name": "beta"}).json()
    assert renamed["name"] == "beta"
    assert client.get("/api/v1/projects").json()[0]["name"] == "beta"

    overview = client.get(f"/api/v1/projects/{project_id}").json()
    assert overview["project"]["id"] == project_id
    assert overview["counts"] == {"models": 0, "tasks": 0, "experiments": 0}
    assert overview["running_experiments"] == 0

    archived = client.post(f"/api/v1/projects/{project_id}/archive").json()
    assert archived["archived_at"] is not None
    assert client.get("/api/v1/projects").json() == []

    # Soft archive: row remains readable only as not-found for active workspace ops.
    assert client.get(f"/api/v1/projects/{project_id}").status_code == 404

    # Name can be reused after archive; previous row is still in the database.
    reused = client.post("/api/v1/projects", json={"name": "beta"}).json()
    assert reused["id"] != project_id
    with session_scope(client.app.state.session_factory) as session:
        assert Repository(session, Project).get(project_id) is not None
        assert Repository(session, Project).get(project_id).archived_at is not None


def test_unknown_project_returns_404(client) -> None:  # type: ignore[no-untyped-def]
    response = client.get("/api/v1/projects/prj_00000000000000000000000000")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"


def test_opening_overview_does_not_stop_running_experiments(client) -> None:  # type: ignore[no-untyped-def]
    factory = client.app.state.session_factory

    with session_scope(factory) as session:
        seed_simulation_backends(session)
        project_a = Repository(session, Project).add(Project(name="proj-a"))
        project_b = Repository(session, Project).add(Project(name="proj-b"))
        robot = Repository(session, RobotModel).add(RobotModel(project_id=project_a.id, name="arm"))
        mrev = Repository(session, ModelRevision).add(
            ModelRevision(
                model_id=robot.id,
                revision_number=1,
                content_sha256=SHA,
                created_by="gui",
            )
        )
        task = Repository(session, TaskDefinition).add(TaskDefinition(project_id=project_a.id, name="walk"))
        trev = Repository(session, TaskRevision).add(
            TaskRevision(
                task_id=task.id,
                revision_number=1,
                control_dt=0.02,
                decimation=4,
                content_sha256=SHA,
            )
        )
        algo = Repository(session, AlgorithmProfile).add(
            AlgorithmProfile(id="ppo_workspace", algorithm="rsl_rl_ppo", hyperparameters={})
        )
        spec = Repository(session, ExperimentSpec).add(
            ExperimentSpec(
                project_id=project_a.id,
                name="train",
                model_revision_id=mrev.id,
                task_revision_id=trev.id,
                backend_id="mujoco_cpu",
                algorithm_profile_id=algo.id,
                num_envs=8,
                max_iterations=10,
                save_interval=5,
            )
        )
        run = Repository(session, ExperimentRun).add(
            ExperimentRun(
                experiment_spec_id=spec.id,
                kind="train",
                status="running",
                spec_snapshot={"num_envs": 8},
                dependency_versions={"python": "3.12"},
                created_by="gui",
            )
        )
        run_id = run.id
        project_a_id = project_a.id
        project_b_id = project_b.id

    overview_a = client.get(f"/api/v1/projects/{project_a_id}").json()
    assert overview_a["running_experiments"] == 1
    overview_b = client.get(f"/api/v1/projects/{project_b_id}").json()
    assert overview_b["counts"]["experiments"] == 0

    with session_scope(factory) as session:
        still_running = Repository(session, ExperimentRun).get(run_id)
        assert still_running is not None
        assert still_running.status == "running"

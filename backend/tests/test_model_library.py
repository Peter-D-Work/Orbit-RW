"""Model library list, archive, rename, and re-import isolation."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Artifact, Project, RobotModel

FIXTURES = Path(__file__).parent / "fixtures" / "mjcf"


def _project_id(client: TestClient) -> str:
    with session_scope(client.app.state.session_factory) as session:
        return Repository(session, Project).add(Project(name="model-library")).id


def _zip_mesh_bundle() -> bytes:
    bundle_dir = FIXTURES / "mesh_bundle"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path in bundle_dir.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(bundle_dir).as_posix())
    return buffer.getvalue()


def _import(client: TestClient, project_id: str, *, name: str | None = None, data: bytes | None = None):
    form: dict[str, object] = {"created_by": "gui"}
    if name is not None:
        form["name"] = name
    return client.post(
        f"/api/v1/projects/{project_id}/models",
        data=form,
        files={"file": ("mesh_bundle.zip", data or _zip_mesh_bundle(), "application/zip")},
    )


def test_list_import_statuses_reimport_and_archive(client: TestClient) -> None:
    project_id = _project_id(client)

    assert client.get(f"/api/v1/projects/{project_id}/models").json() == []

    first = _import(client, project_id, name="walker")
    assert first.status_code == 201, first.text
    first_body = first.json()
    first_model_id = first_body["model_id"]
    first_revision_id = first_body["revision_id"]
    first_sha = first_body["content_sha256"]

    listed = client.get(f"/api/v1/projects/{project_id}/models").json()
    assert len(listed) == 1
    item = listed[0]
    assert item["id"] == first_model_id
    assert item["original_sha256"] == first_sha
    assert item["revisions"][0]["id"] == first_revision_id
    readiness = item["readiness"]
    assert readiness["files_archived"] is True
    assert readiness["mujoco_compile_ok"] is True
    assert readiness["cpu_simulation_ready"] is True
    assert readiness["mjlab_warp_compatible"] is True
    assert readiness["task_configured"] is False

    conflict = _import(client, project_id, name="walker")
    assert conflict.status_code == 409

    second = _import(client, project_id, name="walker-2")
    assert second.status_code == 201, second.text
    listed = client.get(f"/api/v1/projects/{project_id}/models").json()
    assert len(listed) == 2
    first_again = next(row for row in listed if row["id"] == first_model_id)
    assert first_again["original_sha256"] == first_sha

    with session_scope(client.app.state.session_factory) as session:
        model = Repository(session, RobotModel).get(first_model_id)
        assert model is not None
        bundle = Repository(session, Artifact).get(model.base_asset_bundle_id)
        assert bundle is not None
        on_disk = client.app.state.artifact_store.root / bundle.relative_path
        assert hashlib.sha256(on_disk.read_bytes()).hexdigest() == first_sha

    archived = client.post(f"/api/v1/projects/{project_id}/models/{first_model_id}/archive")
    assert archived.status_code == 200, archived.text
    remaining = client.get(f"/api/v1/projects/{project_id}/models").json()
    assert [row["id"] for row in remaining] == [second.json()["model_id"]]

    with session_scope(client.app.state.session_factory) as session:
        still = Repository(session, RobotModel).get(first_model_id)
        assert still is not None
        assert still.archived_at is not None
        bundle = Repository(session, Artifact).get(still.base_asset_bundle_id)
        assert bundle is not None
        assert (client.app.state.artifact_store.root / bundle.relative_path).exists()


def test_compile_failure_still_lists_with_invalid_status(client: TestClient) -> None:
    project_id = _project_id(client)
    xml = (FIXTURES / "compile_fail" / "robot.xml").read_bytes()
    response = client.post(
        f"/api/v1/projects/{project_id}/models",
        data={"created_by": "gui", "name": "broken"},
        files={"file": ("robot.xml", xml, "application/xml")},
    )
    assert response.status_code == 201, response.text
    listed = client.get(f"/api/v1/projects/{project_id}/models").json()
    assert len(listed) == 1
    item = listed[0]
    assert item["revisions"][0]["validation_status"] == "invalid"
    assert item["readiness"]["files_archived"] is True
    assert item["readiness"]["mujoco_compile_ok"] is False
    assert item["readiness"]["cpu_simulation_ready"] is False
    assert item["readiness"]["task_configured"] is False


def test_rename_model(client: TestClient) -> None:
    project_id = _project_id(client)
    created = _import(client, project_id, name="alpha").json()
    model_id = created["model_id"]
    renamed = client.patch(
        f"/api/v1/projects/{project_id}/models/{model_id}",
        json={"name": "beta"},
    )
    assert renamed.status_code == 200, renamed.text
    assert renamed.json()["name"] == "beta"
    assert client.get(f"/api/v1/projects/{project_id}/models").json()[0]["name"] == "beta"

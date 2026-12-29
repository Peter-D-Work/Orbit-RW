"""Tests for Model Studio scene geometry and scoped file reads."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Project

FIXTURES = Path(__file__).parent / "fixtures" / "mjcf"


@pytest.fixture
def project_id(client: TestClient) -> str:
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        project = Repository(session, Project).add(Project(name="model-studio"))
        return project.id


def _post_model(
    client: TestClient,
    project_id: str,
    *,
    filename: str,
    data: bytes,
    name: str | None = None,
):  # type: ignore[no-untyped-def]
    form: dict[str, object] = {"created_by": "gui"}
    if name is not None:
        form["name"] = name
    return client.post(
        f"/api/v1/projects/{project_id}/models",
        data=form,
        files={"file": (filename, data, "application/octet-stream")},
    )


def test_arm_scene_matches_structure_visual_flags(client: TestClient, project_id: str) -> None:
    data = (FIXTURES / "arm" / "robot.xml").read_bytes()
    imported = _post_model(client, project_id, filename="robot.xml", data=data, name="arm")
    assert imported.status_code == 201, imported.text
    body = imported.json()
    model_id = body["model_id"]
    revision_id = body["revision_id"]

    revision = client.get(f"/api/v1/models/{model_id}/revisions/{revision_id}")
    assert revision.status_code == 200
    structure_geoms = {g["name"]: g["visual"] for g in revision.json()["structure"]["geoms"]}

    scene = client.get(f"/api/v1/models/{model_id}/revisions/{revision_id}/scene")
    assert scene.status_code == 200, scene.text
    payload = scene.json()
    assert payload["geoms"], "arm fixture should produce geoms"
    for geom in payload["geoms"]:
        assert len(geom["size"]) == 3
        assert len(geom["pos"]) == 3
        assert len(geom["quat"]) == 4
        assert len(geom["rgba"]) == 4
        assert geom["name"] in structure_geoms
        assert geom["visual"] is structure_geoms[geom["name"]]
        assert geom["scale"] == [1.0, 1.0, 1.0]
    assert payload["bodies"]
    assert any(item["parent"] is None for item in payload["bodies"])
    for body in payload["bodies"]:
        assert len(body["pos"]) == 3
        assert len(body["quat"]) == 4
    link2 = next(item for item in payload["bodies"] if item["name"] == "link2")
    assert link2["parent"] == "link1"
    assert link2["pos"][2] == pytest.approx(0.2)


@pytest.mark.parametrize("use_meshdir", [False, True])
def test_mesh_bundle_scene_and_file_bytes(client: TestClient, project_id: str, use_meshdir: bool) -> None:
    bundle_dir = FIXTURES / "mesh_bundle"
    expected_stl = (bundle_dir / "assets" / "link.stl").read_bytes()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path in bundle_dir.rglob("*"):
            if use_meshdir and path.name == "robot.xml":
                xml = path.read_text().replace("<asset>", '<compiler meshdir="assets"/><asset>')
                archive.writestr("robot.xml", xml.replace("assets/link.stl", "link.stl"))
            elif path.is_file():
                archive.write(path, path.relative_to(bundle_dir).as_posix())
    imported = _post_model(client, project_id, filename="mesh_bundle.zip", data=buffer.getvalue())
    assert imported.status_code == 201, imported.text
    body = imported.json()
    model_id = body["model_id"]
    revision_id = body["revision_id"]

    scene = client.get(f"/api/v1/models/{model_id}/revisions/{revision_id}/scene")
    assert scene.status_code == 200, scene.text
    payload = scene.json()
    mesh_geoms = [g for g in payload["geoms"] if g["mesh"]]
    assert mesh_geoms, "mesh_bundle should expose at least one STL mesh path"
    mesh_rel = mesh_geoms[0]["mesh"]
    assert mesh_rel.endswith(".stl")
    assert not mesh_rel.startswith("/")
    assert mesh_geoms[0]["scale"] == [1.0, 1.0, 1.0]

    short = client.get(
        f"/api/v1/models/{model_id}/revisions/{revision_id}/files",
        params={"path": mesh_rel},
    )
    assert short.status_code == 200
    assert short.content == expected_stl

    full_path = f"{payload['original_prefix']}/{mesh_rel}"
    full = client.get(
        f"/api/v1/models/{model_id}/revisions/{revision_id}/files",
        params={"path": full_path},
    )
    assert full.status_code == 200
    assert full.content == expected_stl

    compiled = client.get(
        f"/api/v1/models/{model_id}/revisions/{revision_id}/files",
        params={"path": "compiled.xml"},
    )
    assert compiled.status_code == 200
    assert b"<mujoco" in compiled.content


def test_file_api_rejects_traversal_and_other_model(client: TestClient, project_id: str) -> None:
    arm = _post_model(
        client,
        project_id,
        filename="robot.xml",
        data=(FIXTURES / "arm" / "robot.xml").read_bytes(),
        name="arm-a",
    )
    other = _post_model(
        client,
        project_id,
        filename="robot.xml",
        data=(FIXTURES / "arm" / "robot.xml").read_bytes(),
        name="arm-b",
    )
    assert arm.status_code == 201 and other.status_code == 201
    model_a = arm.json()["model_id"]
    rev_a = arm.json()["revision_id"]
    other_scene = client.get(
        f"/api/v1/models/{other.json()['model_id']}/revisions/{other.json()['revision_id']}/scene"
    )
    assert other_scene.status_code == 200
    other_prefix = other_scene.json()["original_prefix"]
    other_file = f"{other_prefix}/robot.xml"

    traversal = client.get(
        f"/api/v1/models/{model_a}/revisions/{rev_a}/files",
        params={"path": "../escape.txt"},
    )
    assert traversal.status_code in (400, 403)
    assert b"<mujoco" not in traversal.content

    foreign = client.get(
        f"/api/v1/models/{model_a}/revisions/{rev_a}/files",
        params={"path": other_file},
    )
    assert foreign.status_code in (400, 403)
    assert b"<mujoco" not in foreign.content


def test_scene_missing_revision_404_and_compile_fail_empty(client: TestClient, project_id: str) -> None:
    missing = client.get("/api/v1/models/mdl_missing/revisions/mrev_missing/scene")
    assert missing.status_code == 404

    data = (FIXTURES / "compile_fail" / "robot.xml").read_bytes()
    imported = _post_model(client, project_id, filename="robot.xml", data=data, name="compile-fail")
    assert imported.status_code == 201, imported.text
    body = imported.json()
    scene = client.get(f"/api/v1/models/{body['model_id']}/revisions/{body['revision_id']}/scene")
    assert scene.status_code == 200, scene.text
    payload = scene.json()
    assert payload["geoms"] == []
    assert payload["bodies"] == []

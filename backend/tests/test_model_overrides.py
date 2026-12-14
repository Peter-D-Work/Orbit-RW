"""Versioned ParameterOverride apply, diff, and rollback."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Project

FIXTURES = Path(__file__).parent / "fixtures" / "mjcf"


def _project_and_model(client: TestClient) -> tuple[str, str, str]:
    with session_scope(client.app.state.session_factory) as session:
        project = Repository(session, Project).add(Project(name="overrides"))
        project_id = project.id
    xml = (FIXTURES / "arm" / "robot.xml").read_bytes()
    response = client.post(
        f"/api/v1/projects/{project_id}/models",
        data={"created_by": "gui", "name": "arm"},
        files={"file": ("robot.xml", xml, "application/xml")},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    return project_id, body["model_id"], body["revision_id"]


def test_override_mass_damping_gear_and_readback(client: TestClient) -> None:
    _project_id, model_id, base_revision = _project_and_model(client)

    dry = client.post(
        f"/api/v1/models/{model_id}/revisions",
        json={
            "parent_revision_id": base_revision,
            "dry_run": True,
            "overrides": [
                {"target_type": "body", "target_name": "link1", "attribute": "mass", "value": 0.9},
            ],
        },
    )
    assert dry.status_code == 200, dry.text
    assert dry.json()["dry_run"] is True
    assert dry.json()["structure"]["bodies"]
    link1 = next(item for item in dry.json()["structure"]["bodies"] if item["name"] == "link1")
    assert link1["mass"] == 0.9

    created = client.post(
        f"/api/v1/models/{model_id}/revisions",
        json={
            "parent_revision_id": base_revision,
            "overrides": [
                {"target_type": "body", "target_name": "link1", "attribute": "mass", "value": 0.9},
                {"target_type": "joint", "target_name": "shoulder", "attribute": "damping", "value": 0.25},
                {
                    "target_type": "actuator",
                    "target_name": "shoulder_motor",
                    "attribute": "gear",
                    "value": 3.0,
                },
            ],
        },
    )
    assert created.status_code == 200, created.text
    body = created.json()
    assert body["revision_id"] != base_revision
    assert body["revision_number"] == 2
    assert len(body["overrides"]) == 3

    loaded = client.get(f"/api/v1/models/{model_id}/revisions/{body['revision_id']}").json()
    link1 = next(item for item in loaded["structure"]["bodies"] if item["name"] == "link1")
    shoulder = next(item for item in loaded["structure"]["joints"] if item["name"] == "shoulder")
    motor = next(item for item in loaded["structure"]["actuators"] if item["name"] == "shoulder_motor")
    assert link1["mass"] == 0.9
    assert shoulder["damping"] == 0.25
    assert motor["gear"] == 3.0

    # Original archive must remain unchanged.
    scene = client.get(f"/api/v1/models/{model_id}/revisions/{body['revision_id']}/scene").json()
    original = client.get(
        f"/api/v1/models/{model_id}/revisions/{body['revision_id']}/files",
        params={"path": f"{scene['original_prefix']}/robot.xml"},
    )
    assert original.status_code == 200
    assert b'mass="0.4"' in original.content


def test_illegal_override_rejected(client: TestClient) -> None:
    _project_id, model_id, base_revision = _project_and_model(client)
    response = client.post(
        f"/api/v1/models/{model_id}/revisions",
        json={
            "parent_revision_id": base_revision,
            "overrides": [
                {"target_type": "body", "target_name": "missing", "attribute": "mass", "value": 1.0},
            ],
        },
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] in {"INVALID_OVERRIDE", "INVALID_MJCF_PACKAGE", "HTTP_ERROR"}


def test_diff_and_rollback(client: TestClient) -> None:
    _project_id, model_id, base_revision = _project_and_model(client)
    first = client.post(
        f"/api/v1/models/{model_id}/revisions",
        json={
            "parent_revision_id": base_revision,
            "overrides": [
                {"target_type": "body", "target_name": "link1", "attribute": "mass", "value": 0.8},
            ],
        },
    ).json()
    second = client.post(
        f"/api/v1/models/{model_id}/revisions",
        json={
            "parent_revision_id": first["revision_id"],
            "overrides": [
                {"target_type": "joint", "target_name": "elbow", "attribute": "damping", "value": 0.4},
                {"target_type": "body", "target_name": "link1", "attribute": "mass", "value": 1.1},
            ],
        },
    ).json()

    diff = client.get(
        f"/api/v1/models/{model_id}/revisions/{first['revision_id']}/diff/{second['revision_id']}"
    ).json()
    assert any(item["attribute"] == "damping" for item in diff["added"])
    assert any(item["attribute"] == "mass" and item["to_value"] == 1.1 for item in diff["changed"])

    rolled = client.post(
        f"/api/v1/models/{model_id}/revisions/{second['revision_id']}/rollback",
        json={"target_revision_id": first["revision_id"]},
    )
    assert rolled.status_code == 200, rolled.text
    body = rolled.json()
    assert body["revision_id"] not in {first["revision_id"], second["revision_id"]}
    loaded = client.get(f"/api/v1/models/{model_id}/revisions/{body['revision_id']}").json()
    link1 = next(item for item in loaded["structure"]["bodies"] if item["name"] == "link1")
    assert link1["mass"] == 0.8
    assert len(loaded["overrides"]) == 1

    listed = client.get(f"/api/v1/models/{model_id}/revisions").json()
    assert len(listed) >= 4

"""Integration tests for POST .../geometry-patch (ORW-76 / PET-187)."""

from __future__ import annotations

import hashlib
import io
import json
import math
import struct
import zipfile
from pathlib import Path
from typing import Any

import mujoco
import pytest
from fastapi.testclient import TestClient

from orbit_backend.blender.patch import _check_kinematic_invariants, _check_mass_inertia

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import AuditLog, ModelRevision, Project, TaskDefinition, TaskRevision
from orbit_backend.mjcf.package import MjcfPackage
from orbit_backend.mjcf.service import ModelImportService
from orbit_backend.tasks.binding import TaskRoleBinding
from orbit_backend.tasks.scene import (
    SceneAngularMomentum,
    SceneFootHeight,
    SceneSelfCollision,
    SceneSensors,
    TaskScene,
)
from orbit_blender import workspace as workspace_schema

FIXTURES = Path(__file__).parent / "fixtures" / "mjcf"
LINK_STL = (FIXTURES / "mesh_bundle" / "assets" / "link.stl").read_bytes()

BUNDLE_XML = """<mujoco model="patch-arm">
  <compiler meshdir="assets"/>
  <!-- root comment must survive -->
  <default>
    <geom contype="0" conaffinity="0"/>
    <default class="coll"><geom contype="1" conaffinity="1"/></default>
    <default class="selfc"><geom contype="2" conaffinity="2"/></default>
  </default>
  <asset>
    <material name="grey" rgba="0.8 0.2 0.1 1"/>
    <mesh name="link_mesh" file="link.stl" scale="0.001 0.001 0.001" refpos="0.005 0 0" refquat="1 0 0 0"/>
  </asset>
  <worldbody>
    <body name="base" pos="0 0 0.1">
      <inertial pos="0 0 0.05" mass="2.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="base_vis" type="mesh" mesh="link_mesh" material="grey"/>
      <geom name="base_col" type="box" size="0.1 0.1 0.05" class="coll"/>
      <geom name="base_self" type="box" size="0.03 0.03 0.03" class="selfc"/>
      <geom type="sphere" size="0.01" contype="0" conaffinity="0"/>
      <include file="parts.xml"/>
    </body>
  </worldbody>
</mujoco>
"""

PARTS_XML = """<mujocoinclude>
  <!-- parts comment must survive -->
  <body name="link1" pos="0 0 0.08" euler="0 0 90">
    <inertial pos="0 0 0.1" mass="0.4" diaginertia="0.001 0.001 0.001"/>
    <joint name="shoulder" type="hinge" axis="0 0 1" range="-1.57 1.57"/>
    <geom name="link1_col" type="capsule" fromto="0 0 0 0 0 0.2" size="0.03" class="coll"/>
    <site name="ee" pos="0 0 0.2" size="0.01" euler="0 0 90"/>
    <camera name="cam" pos="0.2 0 0.2" xyaxes="0 1 0 -1 0 0" fovy="60" mode="trackcom"/>
  </body>
</mujocoinclude>
"""


def _binary_stl(triangles: list[tuple[tuple[float, float, float], ...]]) -> bytes:
    payload = bytearray(b"orbit-patch-test".ljust(80, b"\x00"))
    payload += struct.pack("<I", len(triangles))
    for tri in triangles:
        payload += struct.pack("<3f", 0.0, 0.0, 1.0)
        for vertex in tri:
            payload += struct.pack("<3f", *vertex)
        payload += struct.pack("<H", 0)
    return bytes(payload)


TETRA_STL = _binary_stl(
    [
        ((0.0, 0.0, 0.0), (0.02, 0.0, 0.0), (0.0, 0.02, 0.0)),
        ((0.0, 0.0, 0.0), (0.0, 0.02, 0.0), (0.0, 0.0, 0.02)),
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.02), (0.02, 0.0, 0.0)),
        ((0.02, 0.0, 0.0), (0.0, 0.0, 0.02), (0.0, 0.02, 0.0)),
    ]
)


@pytest.fixture
def project_id(client: TestClient) -> str:
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        project = Repository(session, Project).add(Project(name="geometry-patch"))
        return project.id


def _zip_bytes(files: dict[str, bytes], compression: int = zipfile.ZIP_DEFLATED) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression) as archive:
        for path, payload in sorted(files.items()):
            archive.writestr(path, payload)
    return buffer.getvalue()


def _bundle_files(profile: dict[str, Any] | None = None) -> dict[str, bytes]:
    files = {
        "robot.xml": BUNDLE_XML.encode("utf-8"),
        "parts.xml": PARTS_XML.encode("utf-8"),
        "assets/link.stl": LINK_STL,
    }
    if profile is not None:
        files["robot_profile.json"] = json.dumps(profile).encode("utf-8")
    return files


def _import_bundle(client: TestClient, project_id: str, *, files: dict[str, bytes] | None = None) -> tuple[str, str, dict[str, Any]]:
    payload = _zip_bytes(files or _bundle_files())
    response = client.post(
        f"/api/v1/projects/{project_id}/models",
        data={"created_by": "gui", "name": "patch-arm"},
        files={"file": ("robot.zip", payload, "application/zip")},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    return body["model_id"], body["revision_id"], body


def _get_manifest(client: TestClient, model_id: str, revision_id: str) -> dict[str, Any]:
    response = client.get(f"/api/v1/models/{model_id}/revisions/{revision_id}/blender-workspace")
    assert response.status_code == 200, response.text
    return workspace_schema.read_workspace_zip(response.content).manifest


def _spec(manifest: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": "1.0",
        "kind": "orbit.replacement_spec",
        "revision_id": manifest["source"]["revision_id"],
        "source_hashes": manifest["source"]["source_hashes"],
        "meshes": [],
        "geoms": [],
        "sites": [],
    }
    base.update(overrides)
    return base


def _post_patch(
    client: TestClient,
    model_id: str,
    revision_id: str,
    spec: dict[str, Any],
    *,
    meshes: dict[str, bytes] | None = None,
    dry_run: bool = False,
    as_zip: bool = False,
):
    url = f"/api/v1/models/{model_id}/revisions/{revision_id}/geometry-patch"
    spec_bytes = json.dumps(spec).encode("utf-8")
    if as_zip:
        members = {"replacement_spec.json": spec_bytes}
        for source_path, payload in (meshes or {}).items():
            members[f"meshes/{source_path}"] = payload
        return client.post(
            url,
            data={"dry_run": "true" if dry_run else "false", "created_by": "cli"},
            files={"file": ("patch.zip", _zip_bytes(members), "application/zip")},
        )
    files: list[tuple[str, tuple[str, bytes, str]]] = [
        ("spec", ("replacement_spec.json", spec_bytes, "application/json"))
    ]
    for source_path, payload in (meshes or {}).items():
        files.append(("meshes", (f"meshes/{source_path}", payload, "application/octet-stream")))
    return client.post(
        url,
        data={"dry_run": "true" if dry_run else "false", "created_by": "cli"},
        files=files,
    )


def _snapshot_dir(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_dry_run_is_side_effect_free_and_apply_creates_new_bundle_revision(
    client: TestClient, project_id: str
) -> None:
    model_id, revision_id, imported = _import_bundle(client, project_id)
    manifest = _get_manifest(client, model_id, revision_id)
    spec = _spec(
        manifest,
        meshes=[{"action": "replace", "source_path": "assets/link.stl"}],
        geoms=[
            {
                "action": "update",
                "id": "link1_col",
                "pos": [0.0, 0.0, 0.12],
                "quat": [1.0, 0.0, 0.0, 0.0],
            },
            {
                "action": "add",
                "name": "base_extra",
                "body": "base",
                "type": "box",
                "size": [0.02, 0.02, 0.02],
                "class": "coll",
            },
        ],
        sites=[{"action": "update", "id": "ee", "pos": [0.0, 0.0, 0.25], "quat": [1.0, 0.0, 0.0, 0.0]}],
    )
    factory = client.app.state.session_factory
    store = client.app.state.artifact_store
    original_prefix = f"{project_id}/models/{model_id}/original"
    original_dir = store.resolve(original_prefix)
    before_store_snapshot = _snapshot_dir(original_dir)
    before_workspace = client.get(
        f"/api/v1/models/{model_id}/revisions/{revision_id}/blender-workspace"
    ).content
    with session_scope(factory) as session:
        before_audits = len(Repository(session, AuditLog).find(limit=10_000))
        before_revisions = len(
            Repository(session, ModelRevision).find(model_id=model_id, limit=10_000)
        )

    dry = _post_patch(
        client, model_id, revision_id, spec, meshes={"assets/link.stl": TETRA_STL}, dry_run=True
    )
    assert dry.status_code == 200, dry.text
    dry_body = dry.json()
    assert dry_body["dry_run"] is True
    assert dry_body["new_revision_id"] is None
    assert dry_body["compile"]["ok"] is True
    assert dry_body["invariants"]["kinematics_unchanged"] is True
    assert dry_body["invariants"]["mass_inertia_valid"] is True
    assert dry_body["dangling_references"] == []
    assert dry_body["validation_status"] == "valid"
    assert {item["kind"] for item in dry_body["diff"]["changed"]} >= {"mesh", "geom", "site"}
    assert {item["kind"] for item in dry_body["diff"]["added"]} >= {"geom"}

    assert _snapshot_dir(original_dir) == before_store_snapshot
    assert (
        client.get(f"/api/v1/models/{model_id}/revisions/{revision_id}/blender-workspace").content
        == before_workspace
    )
    with session_scope(factory) as session:
        assert len(Repository(session, AuditLog).find(limit=10_000)) == before_audits
        assert len(Repository(session, ModelRevision).find(model_id=model_id, limit=10_000)) == before_revisions

    applied = _post_patch(
        client, model_id, revision_id, spec, meshes={"assets/link.stl": TETRA_STL}, dry_run=False, as_zip=True
    )
    assert applied.status_code == 200, applied.text
    body = applied.json()
    assert body["dry_run"] is False
    assert body["new_revision_id"] is not None
    assert body["new_revision_id"] != revision_id
    assert body["new_revision_number"] == 2
    assert body["content_sha256"]
    assert len(body["files"]) >= 2

    # Original base bundle is untouched even after apply.
    assert _snapshot_dir(original_dir) == before_store_snapshot
    assert (
        client.get(f"/api/v1/models/{model_id}/revisions/{revision_id}/blender-workspace").content
        == before_workspace
    )
    with session_scope(factory) as session:
        assert len(Repository(session, AuditLog).find(limit=10_000)) == before_audits + 1

    # New revision carries its own bundle and compiles from it.
    new_revision_id = body["new_revision_id"]
    new_manifest = _get_manifest(client, model_id, new_revision_id)
    assert new_manifest["source"]["revision_id"] == new_revision_id
    assert new_manifest["source"]["revision_number"] == 2
    assert new_manifest["source"]["parent_revision_id"] == revision_id
    assert new_manifest["source"]["source_bundle_artifact_id"] is not None
    assert new_manifest["source"]["source_hashes"]["assets/link.stl"] == hashlib.sha256(TETRA_STL).hexdigest()
    mesh = new_manifest["meshes"][0]
    assert mesh["scale"] == [1.0, 1.0, 1.0]
    assert mesh["ref_pos"] == [0.0, 0.0, 0.0]
    assert mesh["ref_quat"] == [1.0, 0.0, 0.0, 0.0]
    geoms = {item["id"]: item for item in new_manifest["geoms"]}
    assert geoms["link1_col"]["pos"] == pytest.approx([0.0, 0.0, 0.12], abs=1e-6)
    assert geoms["link1_col"]["quat"] == pytest.approx([1.0, 0.0, 0.0, 0.0], abs=1e-6)
    assert geoms["link1_col"]["size"] == pytest.approx([0.03, 0.1, 0.0], abs=1e-6)
    assert geoms["base_extra"]["role"] == "collision"
    assert geoms["base_extra"]["body"] == "base"
    sites = {item["id"]: item for item in new_manifest["sites"]}
    assert sites["ee"]["pos"] == pytest.approx([0.0, 0.0, 0.25], abs=1e-6)
    assert sites["ee"]["quat"] == pytest.approx([1.0, 0.0, 0.0, 0.0], abs=1e-6)

    root_xml = client.get(
        f"/api/v1/models/{model_id}/revisions/{new_revision_id}/files",
        params={"path": "robot.xml"},
    )
    assert root_xml.status_code == 200
    root_text = root_xml.content.decode("utf-8")
    assert "root comment must survive" in root_text
    assert "refpos" not in root_text and "refquat" not in root_text
    assert 'scale="1 1 1"' in root_text
    assert 'name="base_extra"' in root_text
    parts_xml = client.get(
        f"/api/v1/models/{model_id}/revisions/{new_revision_id}/files",
        params={"path": "parts.xml"},
    )
    assert parts_xml.status_code == 200
    parts_text = parts_xml.content.decode("utf-8")
    assert "parts comment must survive" in parts_text
    link_line = next(line for line in parts_text.splitlines() if 'name="link1_col"' in line)
    assert "fromto" not in link_line and "euler" not in link_line
    site_line = next(line for line in parts_text.splitlines() if 'name="ee"' in line)
    assert "euler" not in site_line
    new_stl = client.get(
        f"/api/v1/models/{model_id}/revisions/{new_revision_id}/files",
        params={"path": "assets/link.stl"},
    )
    assert new_stl.status_code == 200 and new_stl.content == TETRA_STL
    old_parts = client.get(
        f"/api/v1/models/{model_id}/revisions/{revision_id}/files",
        params={"path": "parts.xml"},
    )
    assert old_parts.status_code == 200 and old_parts.content == PARTS_XML.encode("utf-8")


def test_stale_revision_and_source_hash_mismatch_are_rejected(
    client: TestClient, project_id: str
) -> None:
    model_id, revision_id, _ = _import_bundle(client, project_id)
    manifest = _get_manifest(client, model_id, revision_id)
    spec = _spec(
        manifest,
        geoms=[{"action": "update", "id": "link1_col", "pos": [0.0, 0.0, 0.12], "quat": [1, 0, 0, 0]}],
    )
    first = _post_patch(client, model_id, revision_id, spec)
    assert first.status_code == 200, first.text
    assert first.json()["new_revision_number"] == 2

    # Revision 1 is now stale (revision 2 exists).
    stale = _post_patch(client, model_id, revision_id, spec)
    assert stale.status_code == 409
    assert stale.json()["error"]["code"] == "STALE_GEOMETRY_PATCH"

    # New revision id but old source hash is rejected.
    new_revision_id = first.json()["new_revision_id"]
    new_manifest = _get_manifest(client, model_id, new_revision_id)
    bad_hash = _spec(
        new_manifest,
        geoms=[{"action": "update", "id": "link1_col", "pos": [0.0, 0.0, 0.13], "quat": [1, 0, 0, 0]}],
    )
    bad_hash["source_hashes"]["robot.xml"] = "0" * 64
    response = _post_patch(client, model_id, new_revision_id, bad_hash, dry_run=True)
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "STALE_GEOMETRY_PATCH"

    wrong_revision = _spec(
        new_manifest,
        geoms=[{"action": "update", "id": "link1_col", "pos": [0.0, 0.0, 0.13], "quat": [1, 0, 0, 0]}],
    )
    wrong_revision["revision_id"] = revision_id
    response = _post_patch(client, model_id, new_revision_id, wrong_revision, dry_run=True)
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "STALE_GEOMETRY_PATCH"

    alt_binding = _spec(
        new_manifest,
        geoms=[{"action": "update", "id": "link1_col", "pos": [0.0, 0.0, 0.13], "quat": [1, 0, 0, 0]}],
    )
    alt_binding.pop("source_hashes")
    alt_binding["root_mjcf_sha256"] = new_manifest["source"]["root_mjcf_sha256"]
    alt_binding["content_sha256"] = new_manifest["source"]["content_sha256"]
    ok = _post_patch(client, model_id, new_revision_id, alt_binding, dry_run=True)
    assert ok.status_code == 200, ok.text
    alt_binding["root_mjcf_sha256"] = "0" * 64
    bad = _post_patch(client, model_id, new_revision_id, alt_binding, dry_run=True)
    assert bad.status_code == 409
    assert bad.json()["error"]["code"] == "STALE_GEOMETRY_PATCH"


def test_patch_refuses_non_patchable_elements_and_untrusted_payloads(
    client: TestClient, project_id: str
) -> None:
    model_id, revision_id, _ = _import_bundle(client, project_id)
    manifest = _get_manifest(client, model_id, revision_id)
    unnamed = next(item for item in manifest["geoms"] if not item["patchable"])
    bad_target = _spec(
        manifest,
        geoms=[{"action": "delete", "id": unnamed["id"]}],
    )
    response = _post_patch(client, model_id, revision_id, bad_target, dry_run=True)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_GEOMETRY_PATCH"

    world_body = _spec(
        manifest,
        geoms=[{"action": "add", "name": "floorish", "body": "world", "type": "box", "size": [0.1, 0.1, 0.1]}],
    )
    response = _post_patch(client, model_id, revision_id, world_body)
    assert response.status_code == 400

    # Path traversal in spec and multipart filenames.
    traversal = _spec(
        manifest,
        meshes=[{"action": "replace", "source_path": "../escape.stl"}],
    )
    assert _post_patch(client, model_id, revision_id, traversal).status_code == 400
    traversal_upload = client.post(
        f"/api/v1/models/{model_id}/revisions/{revision_id}/geometry-patch",
        data={"dry_run": "true"},
        files=[
            ("spec", ("replacement_spec.json", json.dumps(_spec(manifest, meshes=[{"action": "replace", "source_path": "assets/link.stl"}])).encode(), "application/json")),
            ("meshes", ("meshes/../evil.stl", TETRA_STL, "application/octet-stream")),
        ],
    )
    assert traversal_upload.status_code == 400

    # Degenerate STL rejected.
    degenerate = _binary_stl([((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))])
    response = _post_patch(
        client,
        model_id,
        revision_id,
        _spec(manifest, meshes=[{"action": "replace", "source_path": "assets/link.stl"}]),
        meshes={"assets/link.stl": degenerate},
        dry_run=True,
    )
    assert response.status_code == 400

    # Duplicate JSON key / NaN spec rejected.
    bad_json = (
        b'{"schema_version":"1.0","kind":"orbit.replacement_spec","revision_id":"x","revision_id":"y",'
        b'"source_hashes":{},"geoms":[]}'
    )
    response = client.post(
        f"/api/v1/models/{model_id}/revisions/{revision_id}/geometry-patch",
        data={"dry_run": "true"},
        files={"spec": ("replacement_spec.json", bad_json, "application/json")},
    )
    assert response.status_code == 400
    nan_spec = _spec(
        manifest,
        geoms=[{"action": "update", "id": "link1_col", "pos": [0.0, 0.0, 0.02], "quat": [1, 0, 0, 0]}],
    )
    nan_bytes = json.dumps(nan_spec).replace("0.02", "NaN").encode()
    assert b"NaN" in nan_bytes
    response = client.post(
        f"/api/v1/models/{model_id}/revisions/{revision_id}/geometry-patch",
        data={"dry_run": "true"},
        files={"spec": ("replacement_spec.json", nan_bytes, "application/json")},
    )
    assert response.status_code == 400

    # ZIP with traversal or symlink is rejected.
    zip_traversal = _zip_bytes({"replacement_spec.json": json.dumps(_spec(manifest, geoms=[{"action": "delete", "id": "base_self"}])).encode(), "../evil.stl": b"x"})
    response = client.post(
        f"/api/v1/models/{model_id}/revisions/{revision_id}/geometry-patch",
        data={"dry_run": "true"},
        files={"file": ("patch.zip", zip_traversal, "application/zip")},
    )
    assert response.status_code == 400
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("replacement_spec.json", json.dumps(_spec(manifest, geoms=[{"action": "delete", "id": "base_self"}])).encode())
        info = zipfile.ZipInfo("meshes/assets/link.stl")
        info.external_attr = 0o120777 << 16
        archive.writestr(info, TETRA_STL)
    response = client.post(
        f"/api/v1/models/{model_id}/revisions/{revision_id}/geometry-patch",
        data={"dry_run": "true"},
        files={"file": ("patch.zip", buffer.getvalue(), "application/zip")},
    )
    assert response.status_code == 400


def test_deleting_referenced_geom_or_site_reports_dangling_task_references(
    client: TestClient, project_id: str
) -> None:
    model_id, revision_id, _ = _import_bundle(client, project_id)
    manifest = _get_manifest(client, model_id, revision_id)
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        task = Repository(session, TaskDefinition).add(
            TaskDefinition(project_id=project_id, name="walk")
        )
        Repository(session, TaskRevision).add(
            TaskRevision(
                task_id=task.id,
                revision_number=1,
                control_dt=0.02,
                decimation=4,
                role_binding=TaskRoleBinding(model_revision_id=revision_id, target_sites=["ee"]),
                scene=TaskScene(
                    sensors=SceneSensors(
                        foot_height=SceneFootHeight(site_names=["ee"]),
                        feet_contact={"geom_names": ["base_col"]},
                    )
                ),
                content_sha256="b" * 64,
            )
        )
    spec = _spec(
        manifest,
        geoms=[{"action": "delete", "id": "base_col"}],
        sites=[{"action": "delete", "id": "ee"}],
    )
    dry = _post_patch(client, model_id, revision_id, spec, dry_run=True)
    assert dry.status_code == 200, dry.text
    body = dry.json()
    assert body["validation_status"] == "invalid"
    targets = {(item["kind"], item["name"], item["target"]) for item in body["dangling_references"]}
    assert ("site", "ee", "role_binding.target_sites") in targets
    assert ("site", "ee", "scene.sensors.foot_height.site_names") in targets
    assert ("geom", "base_col", "scene.sensors.feet_contact.geom_names") in targets

    apply = _post_patch(client, model_id, revision_id, spec)
    assert apply.status_code == 409
    error = apply.json()["error"]
    assert error["code"] == "GEOMETRY_PATCH_CONFLICT"
    assert any(item["name"] == "ee" for item in error["details"])


def test_profile_protected_parts_and_collision_rules_are_enforced(
    client: TestClient, project_id: str
) -> None:
    profile = {
        "schema_version": "1.0",
        "protected_parts": ["link_*"],
        "collision_rules": [{"body": "base", "role": "collision", "exactly": 1}],
        "variants": [{"id": "main", "root": "robot.xml"}],
    }
    model_id, revision_id, _ = _import_bundle(client, project_id, files=_bundle_files(profile))
    manifest = _get_manifest(client, model_id, revision_id)
    assert manifest["source"]["profile"] is not None

    protected = _post_patch(
        client,
        model_id,
        revision_id,
        _spec(manifest, meshes=[{"action": "replace", "source_path": "assets/link.stl"}]),
        meshes={"assets/link.stl": TETRA_STL},
        dry_run=True,
    )
    assert protected.status_code == 400
    assert "protected" in protected.json()["error"]["message"]

    delete_geom = _spec(manifest, geoms=[{"action": "delete", "id": "base_col"}])
    dry = _post_patch(client, model_id, revision_id, delete_geom, dry_run=True)
    assert dry.status_code == 200, dry.text
    assert dry.json()["invariants"]["profile_collision_rules_valid"] is False
    assert dry.json()["validation_status"] == "invalid"
    rejected = _post_patch(client, model_id, revision_id, delete_geom)
    assert rejected.status_code == 422
    assert rejected.json()["error"]["code"] == "GEOMETRY_PATCH_REJECTED"


def test_mass_inertia_validity_rejects_body_without_mass(client: TestClient, project_id: str) -> None:
    xml = """<mujoco model="density-only">
  <worldbody>
    <body name="base">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="base_box" type="box" size="0.1 0.1 0.1"/>
      <body name="derived" pos="0 0 0.1">
        <geom name="derived_box" type="box" size="0.05 0.05 0.05" density="1000"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
    files = {"robot.xml": xml.encode("utf-8")}
    model_id, revision_id, _ = _import_bundle(client, project_id, files=files)
    manifest = _get_manifest(client, model_id, revision_id)
    spec = _spec(manifest, geoms=[{"action": "delete", "id": "derived_box"}])
    dry = _post_patch(client, model_id, revision_id, spec, dry_run=True)
    assert dry.status_code == 200, dry.text
    body = dry.json()
    assert body["compile"]["ok"] is False or body["invariants"]["mass_inertia_valid"] is False
    assert body["validation_status"] == "invalid"
    apply = _post_patch(client, model_id, revision_id, spec)
    assert apply.status_code in (400, 422)


def test_patch_through_bundle_revision_and_dry_run_json_endpoint(
    client: TestClient, project_id: str
) -> None:
    model_id, base_revision_id, _ = _import_bundle(client, project_id)
    factory = client.app.state.session_factory
    store = client.app.state.artifact_store
    with session_scope(factory) as session:
        result = ModelImportService(session, store).create_bundle_revision(
            model_id=model_id,
            parent_revision_id=base_revision_id,
            package=MjcfPackage(files=_bundle_files(), root_mjcf="robot.xml"),
            created_by="cli",
        )
        bundle_revision_id = result.revision.id
    manifest = _get_manifest(client, model_id, bundle_revision_id)
    spec = _spec(manifest, geoms=[{"action": "delete", "id": "base_self"}])
    response = client.post(
        f"/api/v1/models/{model_id}/revisions/{bundle_revision_id}/geometry-patch",
        params={"dry_run": "true"},
        json={"spec": spec},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["dry_run"] is True
    assert body["compile"]["ok"] is True
    assert body["invariants"]["kinematics_unchanged"] is True
    assert body["diff"]["removed"] == [
        {"kind": "geom", "id": "base_self", "before": {"name": "base_self", "type": "box", "size": "0.03 0.03 0.03", "class": "selfc"}}
    ]


def test_compiled_invariant_checkers_detect_body_joint_and_inertia_mutations() -> None:
    base = """<mujoco><worldbody><body name="base" pos="0 0 0.1">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <joint name="j" type="hinge" axis="0 0 1" range="-1 1"/>
      <geom name="g" type="box" size="0.1 0.1 0.1"/>
    </body></worldbody></mujoco>"""
    moved_body = base.replace('pos="0 0 0.1"', 'pos="0 0 0.2"')
    moved_axis = base.replace('axis="0 0 1"', 'axis="0 1 0"')
    moved_range = base.replace('range="-1 1"', 'range="-2 2"')
    renamed_joint = base.replace('name="j"', 'name="j2"')
    original_model = mujoco.MjModel.from_xml_string(base)
    assert _check_kinematic_invariants(original_model, original_model) == []
    for mutated in (moved_body, moved_axis, moved_range, renamed_joint):
        problems = _check_kinematic_invariants(
            original_model, mujoco.MjModel.from_xml_string(mutated)
        )
        assert problems, "mutation should violate a kinematic invariant"
    assert _check_mass_inertia(original_model) == []
    zero_mass = """<mujoco><worldbody><body name="base">
      <inertial pos="0 0 0" mass="-1" diaginertia="0.02 0.02 0.02"/>
    </body></worldbody></mujoco>"""
    assert _check_mass_inertia(mujoco.MjModel.from_xml_string(zero_mass))


# ---------------------------------------------------------------------------
# Helpers for compiled-geometry regression checks
# ---------------------------------------------------------------------------


def _compile_model(client: TestClient, model_id: str, revision_id: str) -> Any:
    factory = client.app.state.session_factory
    store = client.app.state.artifact_store
    with session_scope(factory) as session:
        return ModelImportService(session, store).compile_for_simulation(
            model_id=model_id, revision_id=revision_id
        )


def _rotate_quat(quat: list[float], vec: list[float]) -> list[float]:
    w, x, y, z = quat
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    vx, vy, vz = vec
    # R(q) @ v for wxyz quaternion.
    return [
        (1 - 2 * (y * y + z * z)) * vx + 2 * (x * y - z * w) * vy + 2 * (x * z + y * w) * vz,
        2 * (x * y + z * w) * vx + (1 - 2 * (x * x + z * z)) * vy + 2 * (y * z - x * w) * vz,
        2 * (x * z - y * w) * vx + 2 * (y * z + x * w) * vy + (1 - 2 * (x * x + y * y)) * vz,
    ]


def _compiled_geom(model: Any, name: str) -> dict[str, Any]:
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert gid >= 0, f"geom {name!r} missing from compiled model"
    body_id = int(model.geom_bodyid[gid])
    return {
        "id": gid,
        "pos": [float(v) for v in model.geom_pos[gid]],
        "quat": [float(v) for v in model.geom_quat[gid]],
        "size": [float(v) for v in model.geom_size[gid]],
        "body": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id),
        "dataid": int(model.geom_dataid[gid]),
    }


def _compiled_site(model: Any, name: str) -> dict[str, Any]:
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
    assert sid >= 0, f"site {name!r} missing from compiled model"
    return {
        "pos": [float(v) for v in model.site_pos[sid]],
        "quat": [float(v) for v in model.site_quat[sid]],
        "size": [float(v) for v in model.site_size[sid]],
    }


def _compiled_mesh_body_points(model: Any, geom_name: str) -> list[list[float]]:
    geom = _compiled_geom(model, geom_name)
    mesh_id = geom["dataid"]
    adr = int(model.mesh_vertadr[mesh_id])
    num = int(model.mesh_vertnum[mesh_id])
    points: list[list[float]] = []
    for row in range(adr, adr + num):
        local = [float(model.mesh_vert[row][axis]) for axis in range(3)]
        rotated = _rotate_quat(geom["quat"], local)
        points.append([geom["pos"][axis] + rotated[axis] for axis in range(3)])
    return sorted(points, key=lambda item: tuple(round(value, 4) for value in item))


def _expected_body_points(
    raw_vertices: list[tuple[float, float, float]],
    pos: list[float],
    quat: list[float],
) -> list[list[float]]:
    points = []
    for vertex in raw_vertices:
        rotated = _rotate_quat(quat, list(vertex))
        points.append([pos[axis] + rotated[axis] for axis in range(3)])
    return sorted(points, key=lambda item: tuple(round(value, 4) for value in item))


def _assert_points_close(actual: list[list[float]], expected: list[list[float]]) -> None:
    assert len(actual) == len(expected)
    for left, right in zip(actual, expected):
        for axis in range(3):
            assert left[axis] == pytest.approx(right[axis], abs=2e-5)


TETRA_POINTS = sorted({vertex for tri in (
    ((0.0, 0.0, 0.0), (0.02, 0.0, 0.0), (0.0, 0.02, 0.0)),
    ((0.0, 0.0, 0.0), (0.0, 0.02, 0.0), (0.0, 0.0, 0.02)),
    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.02), (0.02, 0.0, 0.0)),
    ((0.02, 0.0, 0.0), (0.0, 0.0, 0.02), (0.0, 0.02, 0.0)),
) for vertex in tri})


def _custom_bundle(client: TestClient, project_id: str, files: dict[str, bytes], *, profile: dict[str, Any] | None = None) -> tuple[str, str, dict[str, Any]]:
    payload = dict(files)
    if profile is not None:
        payload["robot_profile.json"] = json.dumps(profile).encode("utf-8")
    return _import_bundle(client, project_id, files=payload)


# ---------------------------------------------------------------------------
# Review regression tests (items 1-14)
# ---------------------------------------------------------------------------


def test_review_01_frame_pose_size_updates_are_refused_without_changes(
    client: TestClient, project_id: str
) -> None:
    xml = """<mujoco model="frame-test">
  <worldbody>
    <body name="base">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="base_col" type="box" size="0.1 0.1 0.1"/>
      <frame pos="0 0 0.2" euler="0 0 90">
        <geom name="framed_box" type="box" size="0.05 0.05 0.05" pos="0 0 0.1"/>
        <site name="framed_site" pos="0 0 0.1" size="0.01"/>
      </frame>
    </body>
  </worldbody>
</mujoco>
"""
    model_id, revision_id, _ = _custom_bundle(client, project_id, {"robot.xml": xml.encode()})
    manifest = _get_manifest(client, model_id, revision_id)
    parent_model = _compile_model(client, model_id, revision_id)
    before_geom = _compiled_geom(parent_model, "framed_box")
    before_site = _compiled_site(parent_model, "framed_site")

    geom_spec = _spec(
        manifest,
        geoms=[{"action": "update", "id": "framed_box", "pos": [0.01, 0.0, 0.1], "quat": [1, 0, 0, 0]}],
    )
    for dry_run in (True, False):
        response = _post_patch(client, model_id, revision_id, geom_spec, dry_run=dry_run)
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "INVALID_GEOMETRY_PATCH"
    site_spec = _spec(
        manifest,
        sites=[{"action": "update", "id": "framed_site", "pos": [0.01, 0.0, 0.1], "quat": [1, 0, 0, 0]}],
    )
    response = _post_patch(client, model_id, revision_id, site_spec, dry_run=True)
    assert response.status_code == 400

    after_model = _compile_model(client, model_id, revision_id)
    assert _compiled_geom(after_model, "framed_box") == pytest.approx(before_geom)
    assert _compiled_site(after_model, "framed_site") == pytest.approx(before_site)


def test_review_02_nested_includes_resolve_main_model_dir_first(
    client: TestClient, project_id: str
) -> None:
    files = {
        "robot.xml": (
            '<mujoco model="nested"><worldbody>'
            '<include file="parts/a.xml"/><include file="parts/d.xml"/>'
            "</worldbody></mujoco>"
        ).encode(),
        "parts/a.xml": b'<mujocoinclude><include file="b.xml"/></mujocoinclude>',
        "b.xml": (
            '<mujocoinclude><body name="main_child">'
            '<inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>'
            '<geom name="main_geom" type="box" size="0.04 0.04 0.04" pos="0 0 0.02"/>'
            "</body></mujocoinclude>"
        ).encode(),
        "parts/b.xml": (
            '<mujocoinclude><body name="wrong_child">'
            '<inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>'
            '<geom name="wrong_geom" type="box" size="0.04 0.04 0.04"/>'
            "</body></mujocoinclude>"
        ).encode(),
        "parts/d.xml": b'<mujocoinclude><include file="c.xml"/></mujocoinclude>',
        "parts/c.xml": (
            '<mujocoinclude><body name="sub_child">'
            '<inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>'
            '<geom name="sub_geom" type="box" size="0.03 0.03 0.03" pos="0 0 0.08"/>'
            "</body></mujocoinclude>"
        ).encode(),
    }
    model_id, revision_id, _ = _custom_bundle(client, project_id, files)
    manifest = _get_manifest(client, model_id, revision_id)
    body_ids = {item["id"] for item in manifest["bodies"]}
    assert {"main_child", "sub_child"} <= body_ids
    assert "wrong_child" not in body_ids

    spec = _spec(
        manifest,
        geoms=[
            {"action": "update", "id": "main_geom", "pos": [0.0, 0.0, 0.03], "quat": [1, 0, 0, 0]},
            {"action": "update", "id": "sub_geom", "pos": [0.01, 0.0, 0.08], "quat": [1, 0, 0, 0]},
        ],
    )
    response = _post_patch(client, model_id, revision_id, spec)
    assert response.status_code == 200, response.text
    new_revision_id = response.json()["new_revision_id"]
    new_model = _compile_model(client, model_id, new_revision_id)
    main_geom = _compiled_geom(new_model, "main_geom")
    sub_geom = _compiled_geom(new_model, "sub_geom")
    assert main_geom["pos"] == pytest.approx([0.0, 0.0, 0.03], abs=1e-6)
    assert main_geom["quat"] == pytest.approx([1.0, 0.0, 0.0, 0.0], abs=1e-6)
    assert sub_geom["pos"] == pytest.approx([0.01, 0.0, 0.08], abs=1e-6)
    assert sub_geom["quat"] == pytest.approx([1.0, 0.0, 0.0, 0.0], abs=1e-6)

    def _read_file(rev: str, path: str) -> bytes:
        r = client.get(f"/api/v1/models/{model_id}/revisions/{rev}/files", params={"path": path})
        assert r.status_code == 200, r.text
        return r.content

    assert b'pos="0 0 0.03"' in _read_file(new_revision_id, "b.xml")
    assert b'pos="0.01 0 0.08"' in _read_file(new_revision_id, "parts/c.xml")
    assert _read_file(new_revision_id, "parts/b.xml") == files["parts/b.xml"]
    parent_model = _compile_model(client, model_id, revision_id)
    assert _compiled_geom(parent_model, "main_geom")["pos"] == pytest.approx([0.0, 0.0, 0.02], abs=1e-6)
    assert _compiled_geom(parent_model, "sub_geom")["pos"] == pytest.approx([0.0, 0.0, 0.08], abs=1e-6)


def test_review_03_shared_mesh_replace_requires_naming_all_geoms(
    client: TestClient, project_id: str
) -> None:
    xml = """<mujoco model="shared-mesh">
  <compiler meshdir="assets"/>
  <asset>
    <mesh name="link_mesh" file="link.stl" scale="0.001 0.001 0.001"/>
  </asset>
  <worldbody>
    <body name="base">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="vis_a" type="mesh" mesh="link_mesh" pos="0 0 0" contype="0" conaffinity="0"/>
      <geom name="vis_b" type="mesh" mesh="link_mesh" pos="0.1 0 0" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""
    files = {"robot.xml": xml.encode(), "assets/link.stl": LINK_STL}
    model_id, revision_id, _ = _custom_bundle(client, project_id, files)
    manifest = _get_manifest(client, model_id, revision_id)
    parent_model = _compile_model(client, model_id, revision_id)

    base_replace = _spec(manifest, meshes=[{"action": "replace", "source_path": "assets/link.stl"}])
    response = _post_patch(
        client, model_id, revision_id, base_replace,
        meshes={"assets/link.stl": TETRA_STL}, dry_run=True,
    )
    assert response.status_code == 400
    assert "multiple geoms" in response.json()["error"]["message"]

    partial = _spec(
        manifest,
        meshes=[{"action": "replace", "source_path": "assets/link.stl", "geoms": ["vis_a"]}],
    )
    response = _post_patch(
        client, model_id, revision_id, partial, meshes={"assets/link.stl": TETRA_STL}, dry_run=True
    )
    assert response.status_code == 400
    assert "omits affected geom" in response.json()["error"]["message"]

    named = _spec(
        manifest,
        meshes=[
            {
                "action": "replace",
                "source_path": "assets/link.stl",
                "geoms": ["vis_a", "vis_b"],
            }
        ],
    )
    applied = _post_patch(
        client, model_id, revision_id, named, meshes={"assets/link.stl": TETRA_STL}
    )
    assert applied.status_code == 200, applied.text
    new_revision_id = applied.json()["new_revision_id"]
    new_manifest = _get_manifest(client, model_id, new_revision_id)
    assert new_manifest["source"]["source_hashes"]["assets/link.stl"] == hashlib.sha256(TETRA_STL).hexdigest()
    new_model = _compile_model(client, model_id, new_revision_id)
    for name, pos in (("vis_a", [0.0, 0.0, 0.0]), ("vis_b", [0.1, 0.0, 0.0])):
        actual = _compiled_mesh_body_points(new_model, name)
        expected = _expected_body_points(TETRA_POINTS, pos, [1.0, 0.0, 0.0, 0.0])
        _assert_points_close(actual, expected)
    parent_after = _compile_model(client, model_id, revision_id)
    assert _compiled_geom(parent_after, "vis_a")["size"] == pytest.approx(
        _compiled_geom(parent_model, "vis_a")["size"]
    )


def test_review_04_protected_parts_hold_against_class_and_childclass_changes(
    client: TestClient, project_id: str
) -> None:
    xml = """<mujoco model="protected-class">
  <compiler meshdir="assets"/>
  <default>
    <geom contype="0" conaffinity="0"/>
    <default class="prot_mesh"><geom type="mesh" mesh="link_mesh"/></default>
    <default class="alt_mesh"><geom type="mesh" mesh="other_mesh"/></default>
    <default class="alt_same_mesh"><geom type="mesh" mesh="link_mesh" contype="1" conaffinity="1"/></default>
    <default class="plain"><geom type="box" size="0.05 0.05 0.05" contype="1" conaffinity="1"/></default>
  </default>
  <asset>
    <mesh name="link_mesh" file="link.stl"/>
    <mesh name="other_mesh" file="other.stl"/>
  </asset>
  <worldbody>
    <body name="prot_body" childclass="prot_mesh">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="prot_vis" pos="0 0 0.05"/>
    </body>
    <body name="other_body" pos="0 0 0.2">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="box_geom" class="plain"/>
    </body>
  </worldbody>
</mujoco>
"""
    files = {
        "robot.xml": xml.encode(),
        "assets/link.stl": LINK_STL,
        "assets/other.stl": LINK_STL,
    }
    profile = {
        "schema_version": "1.0",
        "protected_parts": ["link_mesh"],
        "variants": [{"id": "main", "root": "robot.xml"}],
    }
    model_id, revision_id, _ = _custom_bundle(client, project_id, files, profile=profile)
    manifest = _get_manifest(client, model_id, revision_id)
    parent_model = _compile_model(client, model_id, revision_id)
    parent_dataid = _compiled_geom(parent_model, "prot_vis")["dataid"]
    parent_mesh_name = mujoco.mj_id2name(parent_model, mujoco.mjtObj.mjOBJ_MESH, parent_dataid)
    assert parent_mesh_name == "link_mesh"

    spec = _spec(manifest, geoms=[{"action": "update", "id": "prot_vis", "class": "alt_mesh"}])
    dry = _post_patch(client, model_id, revision_id, spec, dry_run=True)
    assert dry.status_code == 200, dry.text
    body = dry.json()
    assert body["invariants"]["protected_parts_valid"] is False
    assert body["validation_status"] == "invalid"
    rejected = _post_patch(client, model_id, revision_id, spec)
    assert rejected.status_code == 422
    assert rejected.json()["error"]["code"] == "GEOMETRY_PATCH_REJECTED"
    parent_after = _compile_model(client, model_id, revision_id)
    assert _compiled_geom(parent_after, "prot_vis")["dataid"] == parent_dataid

    # Switching class to another class that reuses the white-listed mesh name but
    # changes effective collision flags is also rejected by the compiled check.
    same_mesh_spec = _spec(
        manifest, geoms=[{"action": "update", "id": "prot_vis", "class": "alt_same_mesh"}]
    )
    dry_same = _post_patch(client, model_id, revision_id, same_mesh_spec, dry_run=True)
    assert dry_same.status_code == 200, dry_same.text
    assert dry_same.json()["invariants"]["protected_parts_valid"] is False
    rejected_same = _post_patch(client, model_id, revision_id, same_mesh_spec)
    assert rejected_same.status_code == 422


def test_review_05_fromto_inherited_from_default_class_is_rewritten_correctly(
    client: TestClient, project_id: str
) -> None:
    xml = """<mujoco model="inherited-fromto">
  <default>
    <geom contype="1" conaffinity="1"/>
    <default class="ft"><geom type="capsule" fromto="0 0 0 0 0 0.2" size="0.03"/></default>
  </default>
  <worldbody>
    <body name="base">
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="ft_col" class="ft"/>
      <geom name="ft_col2" class="ft"/>
    </body>
  </worldbody>
</mujoco>
"""
    model_id, revision_id, _ = _custom_bundle(client, project_id, {"robot.xml": xml.encode()})
    manifest = _get_manifest(client, model_id, revision_id)
    spec = _spec(
        manifest,
        geoms=[
            {
                "action": "update",
                "id": "ft_col",
                "pos": [0.02, 0.0, 0.1],
                "quat": [1.0, 0.0, 0.0, 0.0],
                "size": [0.04, 0.15, 0.0],
            },
            {"action": "update", "id": "ft_col2", "size": [0.02, 0.12, 0.0]},
        ],
    )
    applied = _post_patch(client, model_id, revision_id, spec)
    assert applied.status_code == 200, applied.text
    new_revision_id = applied.json()["new_revision_id"]
    model = _compile_model(client, model_id, new_revision_id)
    ft = _compiled_geom(model, "ft_col")
    assert ft["pos"] == pytest.approx([0.02, 0.0, 0.1], abs=1e-6)
    assert ft["quat"] == pytest.approx([1.0, 0.0, 0.0, 0.0], abs=1e-6)
    assert ft["size"][:2] == pytest.approx([0.04, 0.15], abs=1e-6)
    ft2 = _compiled_geom(model, "ft_col2")
    assert ft2["pos"] == pytest.approx([0.0, 0.0, 0.1], abs=1e-6)
    assert abs(abs(ft2["quat"][0]) - 1.0) < 1e-6 or abs(abs(ft2["quat"][1]) - 1.0) < 1e-6
    assert ft2["size"][:2] == pytest.approx([0.02, 0.12], abs=1e-6)
    xml_new = client.get(
        f"/api/v1/models/{model_id}/revisions/{new_revision_id}/files",
        params={"path": "robot.xml"},
    ).content.decode("utf-8")
    geom_lines = [line for line in xml_new.splitlines() if 'name="ft_col' in line]
    assert len(geom_lines) == 2
    assert all("fromto=" not in line for line in geom_lines)
    assert any('class="__orbit_patch_' in line for line in geom_lines)
    parent_model = _compile_model(client, model_id, revision_id)
    assert _compiled_geom(parent_model, "ft_col")["size"][:2] == pytest.approx([0.03, 0.1], abs=1e-6)


def test_review_06_general_compiled_guard_detects_unrequested_and_mismatched_changes(
    client: TestClient, project_id: str
) -> None:
    import copy

    from orbit_backend.blender.patch import _check_compiled_geometry_matches

    model_id, revision_id, _ = _import_bundle(client, project_id)
    manifest = _get_manifest(client, model_id, revision_id)
    spec = _spec(
        manifest,
        geoms=[{"action": "update", "id": "link1_col", "pos": [0.0, 0.0, 0.12], "quat": [1, 0, 0, 0]}],
    )
    patched = copy.deepcopy(manifest)
    for geom in patched["geoms"]:
        if geom["id"] == "link1_col":
            geom["pos"] = [0.0, 0.0, 0.12]
            geom["quat"] = [1.0, 0.0, 0.0, 0.0]
    assert _check_compiled_geometry_matches(manifest, patched, spec) == []

    unrequested = copy.deepcopy(patched)
    for geom in unrequested["geoms"]:
        if geom["id"] == "base_col":
            geom["pos"] = [0.01, 0.0, 0.0]
    problems = _check_compiled_geometry_matches(manifest, unrequested, spec)
    assert any("base_col" in item["message"] for item in problems)

    mismatched = copy.deepcopy(patched)
    for geom in mismatched["geoms"]:
        if geom["id"] == "link1_col":
            geom["pos"] = [0.0, 0.0, 0.99]
    problems = _check_compiled_geometry_matches(manifest, mismatched, spec)
    assert any(
        item["target"] == "geoms.link1_col" and "differs" in item["message"]
        for item in problems
    )


def test_review_07_latest_revision_is_rechecked_at_child_creation(
    client: TestClient, project_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_id, revision_id, _ = _import_bundle(client, project_id)
    manifest = _get_manifest(client, model_id, revision_id)
    spec = _spec(
        manifest,
        geoms=[{"action": "update", "id": "link1_col", "pos": [0.0, 0.0, 0.12], "quat": [1, 0, 0, 0]}],
    )
    factory = client.app.state.session_factory
    store = client.app.state.artifact_store
    store_before = _snapshot_dir(store.root)
    original = ModelImportService.create_bundle_revision
    raced = {"done": False}

    def racing_create(self, **kwargs):  # type: ignore[no-untyped-def]
        if not raced["done"]:
            raced["done"] = True
            with session_scope(factory) as session:
                Repository(session, ModelRevision).add(
                    ModelRevision(
                        model_id=model_id,
                        revision_number=2,
                        parent_revision_id=revision_id,
                        content_sha256="a" * 64,
                        created_by="gui",
                    )
                )
        return original(self, **kwargs)

    monkeypatch.setattr(ModelImportService, "create_bundle_revision", racing_create)
    response = _post_patch(client, model_id, revision_id, spec)
    assert response.status_code == 409, response.text
    assert response.json()["error"]["code"] == "STALE_GEOMETRY_PATCH"
    assert raced["done"] is True
    assert _snapshot_dir(store.root) == store_before
    with session_scope(factory) as session:
        revisions = Repository(session, ModelRevision).find(model_id=model_id, limit=10)
        assert sorted(item.revision_number for item in revisions) == [1, 2]


def test_review_08_bad_and_corrupt_zip_returns_400(client: TestClient, project_id: str) -> None:
    model_id, revision_id, _ = _import_bundle(client, project_id)
    manifest = _get_manifest(client, model_id, revision_id)
    spec = _spec(
        manifest,
        meshes=[{"action": "replace", "source_path": "assets/link.stl"}],
    )
    good = _zip_bytes(
        {"replacement_spec.json": json.dumps(spec).encode(), "meshes/assets/link.stl": TETRA_STL},
        compression=zipfile.ZIP_STORED,
    )
    response = client.post(
        f"/api/v1/models/{model_id}/revisions/{revision_id}/geometry-patch",
        data={"dry_run": "true"},
        files={"file": ("patch.zip", b"not a zip at all", "application/zip")},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_GEOMETRY_PATCH"
    truncated = good[: len(good) // 2]
    response = client.post(
        f"/api/v1/models/{model_id}/revisions/{revision_id}/geometry-patch",
        data={"dry_run": "true"},
        files={"file": ("patch.zip", truncated, "application/zip")},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_GEOMETRY_PATCH"
    corrupt = bytearray(good)
    index = corrupt.find(TETRA_STL[:64])
    assert index >= 0
    corrupt[index + 20] ^= 0xFF
    response = client.post(
        f"/api/v1/models/{model_id}/revisions/{revision_id}/geometry-patch",
        data={"dry_run": "true"},
        files={"file": ("patch.zip", bytes(corrupt), "application/zip")},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_GEOMETRY_PATCH"


def test_review_09_compiler_assetdir_is_honoured(client: TestClient, project_id: str) -> None:
    xml = """<mujoco model="assetdir-test">
  <compiler assetdir="assets"/>
  <asset>
    <mesh name="link_mesh" file="link.stl"/>
  </asset>
  <worldbody>
    <body name="base">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="base_vis" type="mesh" mesh="link_mesh" pos="0.05 0 0" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""
    files = {"robot.xml": xml.encode(), "assets/link.stl": LINK_STL}
    model_id, revision_id, _ = _custom_bundle(client, project_id, files)
    manifest = _get_manifest(client, model_id, revision_id)
    spec = _spec(
        manifest,
        meshes=[
            {"action": "replace", "source_path": "assets/link.stl"},
            {"action": "add", "name": "new_mesh", "source_path": "assets/new_mesh.stl"},
        ],
        geoms=[
            {
                "action": "add",
                "name": "new_vis",
                "body": "base",
                "type": "mesh",
                "mesh": "new_mesh",
                "pos": [0.0, 0.0, 0.02],
            }
        ],
    )
    response = _post_patch(
        client,
        model_id,
        revision_id,
        spec,
        meshes={"assets/link.stl": TETRA_STL, "assets/new_mesh.stl": TETRA_STL},
    )
    assert response.status_code == 200, response.text
    new_revision_id = response.json()["new_revision_id"]
    xml_new = client.get(
        f"/api/v1/models/{model_id}/revisions/{new_revision_id}/files",
        params={"path": "robot.xml"},
    ).content.decode("utf-8")
    assert '<mesh name="new_mesh" file="new_mesh.stl" scale="1 1 1"' in xml_new
    new_manifest = _get_manifest(client, model_id, new_revision_id)
    meshes = {item["id"]: item for item in new_manifest["meshes"]}
    assert meshes["new_mesh"]["source_path"] == "assets/new_mesh.stl"
    assert meshes["link_mesh"]["scale"] == [1.0, 1.0, 1.0]
    model = _compile_model(client, model_id, new_revision_id)
    _assert_points_close(
        _compiled_mesh_body_points(model, "base_vis"),
        _expected_body_points(TETRA_POINTS, [0.05, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
    )
    _assert_points_close(
        _compiled_mesh_body_points(model, "new_vis"),
        _expected_body_points(TETRA_POINTS, [0.0, 0.0, 0.02], [1.0, 0.0, 0.0, 0.0]),
    )


def test_review_10_body_vs_geom_name_in_dangling_scan(
    client: TestClient, project_id: str
) -> None:
    xml = """<mujoco model="name-clash">
  <worldbody>
    <body name="torso">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="torso" type="box" size="0.05 0.05 0.05"/>
    </body>
  </worldbody>
</mujoco>
"""
    model_id, revision_id, _ = _custom_bundle(client, project_id, {"robot.xml": xml.encode()})
    manifest = _get_manifest(client, model_id, revision_id)
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        task = Repository(session, TaskDefinition).add(
            TaskDefinition(project_id=project_id, name="body-refs")
        )
        Repository(session, TaskRevision).add(
            TaskRevision(
                task_id=task.id,
                revision_number=1,
                control_dt=0.02,
                decimation=4,
                scene=TaskScene(
                    sensors=SceneSensors(
                        self_collision=SceneSelfCollision(body_name="torso"),
                        angular_momentum=SceneAngularMomentum(body_name="torso"),
                    )
                ),
                content_sha256="c" * 64,
            )
        )
    spec = _spec(manifest, geoms=[{"action": "delete", "id": "torso"}])
    dry = _post_patch(client, model_id, revision_id, spec, dry_run=True)
    assert dry.status_code == 200, dry.text
    assert dry.json()["dangling_references"] == []
    applied = _post_patch(client, model_id, revision_id, spec)
    assert applied.status_code == 200, applied.text
    new_model = _compile_model(client, model_id, applied.json()["new_revision_id"])
    assert mujoco.mj_name2id(new_model, mujoco.mjtObj.mjOBJ_BODY, "torso") >= 0
    assert mujoco.mj_name2id(new_model, mujoco.mjtObj.mjOBJ_GEOM, "torso") == -1


def test_review_11_null_material_and_class_on_add(client: TestClient, project_id: str) -> None:
    model_id, revision_id, _ = _import_bundle(client, project_id)
    manifest = _get_manifest(client, model_id, revision_id)
    spec = _spec(
        manifest,
        geoms=[
            {
                "action": "add",
                "name": "null_geom",
                "body": "base",
                "type": "box",
                "pos": [0.01, 0.0, 0.0],
                "size": [0.02, 0.02, 0.02],
                "material": None,
                "class": None,
            }
        ],
        sites=[
            {
                "action": "add",
                "name": "null_site",
                "body": "base",
                "type": "sphere",
                "pos": [0.0, 0.02, 0.0],
                "size": [0.01, 0.0, 0.0],
                "material": None,
            }
        ],
    )
    applied = _post_patch(client, model_id, revision_id, spec)
    assert applied.status_code == 200, applied.text
    new_revision_id = applied.json()["new_revision_id"]
    xml_new = client.get(
        f"/api/v1/models/{model_id}/revisions/{new_revision_id}/files",
        params={"path": "robot.xml"},
    ).content.decode("utf-8")
    assert 'material="None"' not in xml_new and 'class="None"' not in xml_new
    new_manifest = _get_manifest(client, model_id, new_revision_id)
    geoms = {item["id"]: item for item in new_manifest["geoms"]}
    sites = {item["id"]: item for item in new_manifest["sites"]}
    assert geoms["null_geom"]["material"] is None
    assert sites["null_site"]["material"] is None
    model = _compile_model(client, model_id, new_revision_id)
    geom = _compiled_geom(model, "null_geom")
    assert geom["pos"] == pytest.approx([0.01, 0.0, 0.0], abs=1e-6)
    assert geom["size"] == pytest.approx([0.02, 0.02, 0.02], abs=1e-6)
    site = _compiled_site(model, "null_site")
    assert site["pos"] == pytest.approx([0.0, 0.02, 0.0], abs=1e-6)


def test_review_12_duplicate_keys_in_json_endpoint_rejected(
    client: TestClient, project_id: str
) -> None:
    model_id, revision_id, _ = _import_bundle(client, project_id)
    manifest = _get_manifest(client, model_id, revision_id)
    spec = _spec(manifest, geoms=[{"action": "delete", "id": "base_self"}])
    body_text = json.dumps(spec)
    duplicate = body_text[:-1] + ',"revision_id":' + json.dumps(spec["revision_id"]) + "}"
    response = client.post(
        f"/api/v1/models/{model_id}/revisions/{revision_id}/geometry-patch",
        content=duplicate.encode("utf-8"),
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 400
    assert "JSON" in response.json()["error"]["message"]
    revisions = client.get(f"/api/v1/models/{model_id}/revisions").json()
    assert len(revisions) == 1


def test_review_13_failed_dry_run_writes_no_audit_row(
    client: TestClient, project_id: str
) -> None:
    model_id, revision_id, _ = _import_bundle(client, project_id)
    manifest = _get_manifest(client, model_id, revision_id)
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        before_audits = len(Repository(session, AuditLog).find(limit=10_000))

    bad_target = _spec(
        manifest,
        geoms=[{"action": "delete", "id": "__orbit_unnamed_geom_3"}],
    )
    responses = []
    responses.append(_post_patch(client, model_id, revision_id, bad_target, dry_run=True))
    stale = _spec(manifest, geoms=[{"action": "delete", "id": "base_self"}])
    stale["revision_id"] = "mrev_stale"
    responses.append(_post_patch(client, model_id, revision_id, stale, dry_run=True))
    responses.append(
        client.post(
            f"/api/v1/models/{model_id}/revisions/{revision_id}/geometry-patch",
            data={"dry_run": "true"},
            files=[
                ("spec", ("replacement_spec.json", json.dumps(_spec(manifest, meshes=[{"action": "replace", "source_path": "assets/link.stl"}])).encode(), "application/json")),
                ("meshes", ("meshes/../evil.stl", TETRA_STL, "application/octet-stream")),
            ],
        )
    )
    responses.append(
        client.post(
            f"/api/v1/models/{model_id}/revisions/{revision_id}/geometry-patch",
            params={"dry_run": "true"},
            content=b'{"spec": {"schema_version": "1.0"',
            headers={"content-type": "application/json"},
        )
    )
    assert all(response.status_code >= 400 for response in responses)
    with session_scope(factory) as session:
        after_audits = len(Repository(session, AuditLog).find(limit=10_000))
    assert after_audits == before_audits


def test_review_14_tasks_in_other_projects_bound_to_revision_are_scanned(
    client: TestClient, project_id: str
) -> None:
    model_id, revision_id, _ = _import_bundle(client, project_id)
    manifest = _get_manifest(client, model_id, revision_id)
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        other = Repository(session, Project).add(Project(name="other-project"))
        bound_task = Repository(session, TaskDefinition).add(
            TaskDefinition(project_id=other.id, name="bound")
        )
        Repository(session, TaskRevision).add(
            TaskRevision(
                task_id=bound_task.id,
                revision_number=1,
                control_dt=0.02,
                decimation=4,
                role_binding=TaskRoleBinding(model_revision_id=revision_id, target_sites=["ee"]),
                scene=TaskScene(
                    sensors=SceneSensors(foot_height=SceneFootHeight(site_names=["ee"]))
                ),
                content_sha256="d" * 64,
            )
        )
        unbound_task = Repository(session, TaskDefinition).add(
            TaskDefinition(project_id=other.id, name="unbound")
        )
        Repository(session, TaskRevision).add(
            TaskRevision(
                task_id=unbound_task.id,
                revision_number=1,
                control_dt=0.02,
                decimation=4,
                role_binding=TaskRoleBinding(target_sites=["ee"]),
                content_sha256="e" * 64,
            )
        )
    spec = _spec(manifest, sites=[{"action": "delete", "id": "ee"}])
    dry = _post_patch(client, model_id, revision_id, spec, dry_run=True)
    assert dry.status_code == 200, dry.text
    refs = dry.json()["dangling_references"]
    assert any(item["task_id"] == bound_task.id and item["name"] == "ee" for item in refs)
    assert all(item["task_id"] != unbound_task.id for item in refs)
    applied = _post_patch(client, model_id, revision_id, spec)
    assert applied.status_code == 409
    assert applied.json()["error"]["code"] == "GEOMETRY_PATCH_CONFLICT"


# ---------------------------------------------------------------------------
# Second re-review regression tests
# ---------------------------------------------------------------------------


def test_rereview_01_frame_around_include_refused_and_guard_catches_without_frame_detection(
    client: TestClient, project_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = """<mujoco model="frame-include">
  <worldbody>
    <body name="base">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <frame pos="0 0 0.2" euler="0 0 90">
        <include file="parts.xml"/>
      </frame>
    </body>
  </worldbody>
</mujoco>
"""
    parts = """<mujocoinclude>
  <geom name="included_box" type="box" size="0.05 0.05 0.05" pos="0 0 0.1"/>
</mujocoinclude>
"""
    files = {"robot.xml": root.encode(), "parts.xml": parts.encode()}
    model_id, revision_id, _ = _custom_bundle(client, project_id, files)
    manifest = _get_manifest(client, model_id, revision_id)
    parent_model = _compile_model(client, model_id, revision_id)
    before = _compiled_geom(parent_model, "included_box")
    spec = _spec(
        manifest,
        geoms=[
            {
                "action": "update",
                "id": "included_box",
                "quat": [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)],
            }
        ],
    )
    for dry_run in (True, False):
        response = _post_patch(client, model_id, revision_id, spec, dry_run=dry_run)
        assert response.status_code == 400, response.text
        assert response.json()["error"]["code"] == "INVALID_GEOMETRY_PATCH"

    from orbit_blender import patch as shared_patch

    monkeypatch.setattr(shared_patch, "_element_under_frame", lambda doc, element: False)
    dry = _post_patch(client, model_id, revision_id, spec, dry_run=True)
    assert dry.status_code == 200, dry.text
    body = dry.json()
    assert body["validation_status"] == "invalid"
    assert body["invariants"]["compiled_geometry_matches_request"] is False
    assert any("unrequested pos changed" in item["message"] for item in body["invariants"]["problems"])
    applied = _post_patch(client, model_id, revision_id, spec)
    assert applied.status_code == 422
    assert applied.json()["error"]["code"] == "GEOMETRY_PATCH_REJECTED"
    after_model = _compile_model(client, model_id, revision_id)
    assert _compiled_geom(after_model, "included_box")["pos"] == pytest.approx(before["pos"])
    assert len(client.get(f"/api/v1/models/{model_id}/revisions").json()) == 1


def test_rereview_02_guard_matches_unnamed_elements_by_content_after_index_shift(
    client: TestClient, project_id: str
) -> None:
    xml = """<mujoco model="unnamed-shift">
  <worldbody>
    <body name="base">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="left_col" type="box" size="0.04 0.04 0.04" pos="-0.1 0 0"/>
      <geom type="box" size="0.03 0.03 0.03" pos="0 0 0"/>
      <geom name="right_col" type="box" size="0.04 0.04 0.04" pos="0.1 0 0"/>
    </body>
  </worldbody>
</mujoco>
"""
    model_id, revision_id, _ = _custom_bundle(client, project_id, {"robot.xml": xml.encode()})
    manifest = _get_manifest(client, model_id, revision_id)
    parent_unnamed = [item for item in manifest["geoms"] if not item["patchable"]]
    assert len(parent_unnamed) == 1
    spec = _spec(manifest, geoms=[{"action": "delete", "id": "left_col"}])
    dry = _post_patch(client, model_id, revision_id, spec, dry_run=True)
    assert dry.status_code == 200, dry.text
    assert dry.json()["validation_status"] == "valid"
    assert dry.json()["invariants"]["compiled_geometry_matches_request"] is True
    applied = _post_patch(client, model_id, revision_id, spec)
    assert applied.status_code == 200, applied.text
    new_revision_id = applied.json()["new_revision_id"]
    new_manifest = _get_manifest(client, model_id, new_revision_id)
    new_unnamed = [item for item in new_manifest["geoms"] if not item["patchable"]]
    assert len(new_unnamed) == 1
    stripped_old = {k: v for k, v in parent_unnamed[0].items() if k != "id"}
    stripped_new = {k: v for k, v in new_unnamed[0].items() if k != "id"}
    assert stripped_new == stripped_old
    model = _compile_model(client, model_id, new_revision_id)
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_col") == -1
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_col") >= 0
    positions = [[float(v) for v in model.geom_pos[i]] for i in range(int(model.ngeom))]
    sizes = [[float(v) for v in model.geom_size[i]] for i in range(int(model.ngeom))]
    assert any(
        pos == pytest.approx([0.0, 0.0, 0.0]) and size == pytest.approx([0.03, 0.03, 0.03])
        for pos, size in zip(positions, sizes)
    )


def test_rereview_03_streaming_limits_stop_at_cap(
    client: TestClient, project_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    import orbit_backend.agent.audit as audit_mod
    import orbit_backend.mjcf.routes as routes_mod

    async def run_helper(helper: Any, error_type: type[Exception]) -> int:
        pulled = 0

        async def generator():
            nonlocal pulled
            for chunk in (b"abcd", b"efgh", b"ijkl"):
                pulled += 1
                yield chunk

        with pytest.raises(error_type):
            await helper(generator(), 5)
        return pulled

    assert asyncio.run(run_helper(audit_mod.read_stream_capped, audit_mod.BodyTooLargeError)) == 2
    assert asyncio.run(run_helper(routes_mod._read_stream_capped, routes_mod._BodyTooLarge)) == 2

    model_id, revision_id, _ = _import_bundle(client, project_id)
    manifest = _get_manifest(client, model_id, revision_id)
    spec = _spec(manifest, geoms=[{"action": "delete", "id": "base_self"}])
    spec_bytes = json.dumps(spec).encode()
    url = f"/api/v1/models/{model_id}/revisions/{revision_id}/geometry-patch"

    # Audit middleware cap stops before the route (content-length + streamed cap).
    monkeypatch.setattr(audit_mod, "GEOMETRY_PATCH_BODY_LIMIT", 128)
    monkeypatch.setattr(audit_mod, "GEOMETRY_PATCH_JSON_LIMIT", 64)
    monkeypatch.setattr(routes_mod, "GEOMETRY_PATCH_BODY_LIMIT", 10_000_000)
    monkeypatch.setattr(routes_mod, "GEOMETRY_PATCH_JSON_LIMIT", 10_000_000)
    response = client.post(url, content=spec_bytes, headers={"content-type": "application/json"})
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "REQUEST_TOO_LARGE"

    # Route cap stops on its own when the middleware lets the body through.
    monkeypatch.setattr(audit_mod, "GEOMETRY_PATCH_BODY_LIMIT", 10_000_000)
    monkeypatch.setattr(audit_mod, "GEOMETRY_PATCH_JSON_LIMIT", 10_000_000)
    monkeypatch.setattr(routes_mod, "GEOMETRY_PATCH_BODY_LIMIT", 64)
    monkeypatch.setattr(routes_mod, "GEOMETRY_PATCH_JSON_LIMIT", 64)
    response = client.post(url, content=spec_bytes, headers={"content-type": "application/json"})
    assert response.status_code == 413
    # The cap also applies to path spellings like a trailing slash.
    monkeypatch.setattr(audit_mod, "GEOMETRY_PATCH_JSON_LIMIT", 64)
    monkeypatch.setattr(routes_mod, "GEOMETRY_PATCH_JSON_LIMIT", 10_000_000)
    response = client.post(
        url + "/", content=spec_bytes, headers={"content-type": "application/json"}
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "REQUEST_TOO_LARGE"
    with session_scope(client.app.state.session_factory) as session:
        assert len(Repository(session, ModelRevision).find(model_id=model_id, limit=10)) == 1


def test_rereview_04_parent_dir_include_falls_back_to_including_file_dir(
    client: TestClient, project_id: str
) -> None:
    files = {
        "robot.xml": (
            '<mujoco model="dotdot-include"><worldbody>'
            '<include file="parts/a.xml"/></worldbody></mujoco>'
        ).encode(),
        "parts/a.xml": b'<mujocoinclude><include file="../shared.xml"/></mujocoinclude>',
        "shared.xml": (
            '<mujocoinclude><body name="shared_body">'
            '<inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>'
            '<geom name="shared_geom" type="box" size="0.05 0.05 0.05" pos="0 0 0.05"/>'
            "</body></mujocoinclude>"
        ).encode(),
    }
    model_id, revision_id, _ = _custom_bundle(client, project_id, files)
    manifest = _get_manifest(client, model_id, revision_id)
    assert "shared_geom" in {item["id"] for item in manifest["geoms"]}
    spec = _spec(
        manifest,
        geoms=[{"action": "update", "id": "shared_geom", "pos": [0.01, 0.0, 0.06], "quat": [1, 0, 0, 0]}],
    )
    response = _post_patch(client, model_id, revision_id, spec)
    assert response.status_code == 200, response.text
    new_revision_id = response.json()["new_revision_id"]
    new_model = _compile_model(client, model_id, new_revision_id)
    geom = _compiled_geom(new_model, "shared_geom")
    assert geom["pos"] == pytest.approx([0.01, 0.0, 0.06], abs=1e-6)
    assert geom["quat"] == pytest.approx([1.0, 0.0, 0.0, 0.0], abs=1e-6)
    patched_shared = client.get(
        f"/api/v1/models/{model_id}/revisions/{new_revision_id}/files",
        params={"path": "shared.xml"},
    ).content
    assert b'pos="0.01 0 0.06"' in patched_shared
    parent_model = _compile_model(client, model_id, revision_id)
    assert _compiled_geom(parent_model, "shared_geom")["pos"] == pytest.approx([0.0, 0.0, 0.05], abs=1e-6)


def test_rereview_05_main_default_fromto_is_refused_and_defaults_untouched(
    client: TestClient, project_id: str
) -> None:
    xml = """<mujoco model="main-fromto">
  <default>
    <geom type="capsule" fromto="0 0 0 0 0 0.2" size="0.03"/>
  </default>
  <default>
    <geom contype="1" conaffinity="1"/>
    <default class="ft"><geom size="0.035"/></default>
  </default>
  <worldbody>
    <body name="base">
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="main_keep"/>
      <geom name="named_keep" class="ft"/>
      <geom name="named_edit" class="ft"/>
    </body>
  </worldbody>
</mujoco>
"""
    model_id, revision_id, _ = _custom_bundle(client, project_id, {"robot.xml": xml.encode()})
    manifest = _get_manifest(client, model_id, revision_id)
    parent_model = _compile_model(client, model_id, revision_id)
    before_main = _compiled_geom(parent_model, "main_keep")
    before_named = _compiled_geom(parent_model, "named_keep")
    assert before_main["size"][:2] == pytest.approx([0.03, 0.1], abs=1e-6)
    assert before_named["size"][:2] == pytest.approx([0.035, 0.1], abs=1e-6)
    spec = _spec(
        manifest,
        geoms=[
            {
                "action": "update",
                "id": "named_edit",
                "pos": [0.02, 0.0, 0.1],
                "quat": [1.0, 0.0, 0.0, 0.0],
                "size": [0.04, 0.15, 0.0],
            }
        ],
    )
    for dry_run in (True, False):
        response = _post_patch(client, model_id, revision_id, spec, dry_run=dry_run)
        assert response.status_code == 400, response.text
        error = response.json()["error"]
        assert error["code"] == "INVALID_GEOMETRY_PATCH"
        assert "main default" in error["message"]
        assert "make fromto explicit" in error["message"]
    parent_xml = client.get(
        f"/api/v1/models/{model_id}/revisions/{revision_id}/files",
        params={"path": "robot.xml"},
    ).content
    assert parent_xml == xml.encode()
    after_model = _compile_model(client, model_id, revision_id)
    assert _compiled_geom(after_model, "main_keep")["size"] == pytest.approx(before_main["size"])
    assert _compiled_geom(after_model, "named_keep")["size"] == pytest.approx(before_named["size"])
    with session_scope(client.app.state.session_factory) as session:
        assert len(Repository(session, ModelRevision).find(model_id=model_id, limit=10)) == 1


def test_third_01_named_class_fromto_multiple_default_blocks_and_defaults_untouched(
    client: TestClient, project_id: str
) -> None:
    xml = """<mujoco model="named-fromto-blocks">
  <default>
    <geom type="capsule" size="0.03" contype="1" conaffinity="1"/>
    <default class="ft"><geom fromto="0 0 0 0 0 0.2"/></default>
  </default>
  <default>
    <geom contype="1" conaffinity="1"/>
    <default class="other"><geom size="0.04"/></default>
  </default>
  <worldbody>
    <body name="base">
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="ft_col" class="ft"/>
    </body>
  </worldbody>
</mujoco>
"""
    model_id, revision_id, _ = _custom_bundle(client, project_id, {"robot.xml": xml.encode()})
    manifest = _get_manifest(client, model_id, revision_id)
    spec = _spec(
        manifest,
        geoms=[
            {
                "action": "update",
                "id": "ft_col",
                "pos": [0.02, 0.0, 0.1],
                "quat": [1.0, 0.0, 0.0, 0.0],
                "size": [0.04, 0.15, 0.0],
            }
        ],
    )
    response = _post_patch(client, model_id, revision_id, spec)
    assert response.status_code == 200, response.text
    new_revision_id = response.json()["new_revision_id"]
    model = _compile_model(client, model_id, new_revision_id)
    geom = _compiled_geom(model, "ft_col")
    assert geom["pos"] == pytest.approx([0.02, 0.0, 0.1], abs=1e-6)
    assert geom["quat"] == pytest.approx([1.0, 0.0, 0.0, 0.0], abs=1e-6)
    assert geom["size"][:2] == pytest.approx([0.04, 0.15], abs=1e-6)
    new_xml = client.get(
        f"/api/v1/models/{model_id}/revisions/{new_revision_id}/files",
        params={"path": "robot.xml"},
    ).content.decode("utf-8")
    import xml.etree.ElementTree as ET

    def _default_block_signatures(text: str) -> list[tuple[str, str]]:
        root = ET.fromstring(text)
        signatures = []
        for block in root.findall("default"):
            for cls in block.findall("default"):
                cls_name = cls.get("class", "")
                if cls_name.startswith("__orbit_patch_"):
                    continue
                for child in cls:
                    signatures.append((cls_name, ET.tostring(child, encoding="unicode")))
        return signatures

    assert _default_block_signatures(new_xml) == _default_block_signatures(xml)
    assert "__orbit_patch_geom_ft_col" in new_xml
    geom_lines = [line for line in new_xml.splitlines() if 'name="ft_col"' in line]
    assert len(geom_lines) == 1 and "fromto=" not in geom_lines[0]


def test_rereview_06_deleting_last_include_element_removes_empty_include(
    client: TestClient, project_id: str
) -> None:
    root = """<mujoco model="empty-include">
  <worldbody>
    <body name="base">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <include file="parts.xml"/>
    </body>
  </worldbody>
</mujoco>
"""
    parts = """<mujocoinclude>
  <!-- comment only after deletion -->
  <geom name="only_geom" type="box" size="0.05 0.05 0.05"/>
</mujocoinclude>
"""
    files = {"robot.xml": root.encode(), "parts.xml": parts.encode()}
    model_id, revision_id, _ = _custom_bundle(client, project_id, files)
    manifest = _get_manifest(client, model_id, revision_id)
    spec = _spec(manifest, geoms=[{"action": "delete", "id": "only_geom"}])
    response = _post_patch(client, model_id, revision_id, spec)
    assert response.status_code == 200, response.text
    body = response.json()
    assert "parts.xml" in body["changed_files"]
    new_revision_id = body["new_revision_id"]
    workspace = client.get(
        f"/api/v1/models/{model_id}/revisions/{new_revision_id}/blender-workspace"
    )
    assert workspace.status_code == 200, workspace.text
    new_manifest = workspace_schema.read_workspace_zip(workspace.content).manifest
    assert "only_geom" not in {item["id"] for item in new_manifest["geoms"]}
    assert "parts.xml" not in new_manifest["source"]["source_hashes"]
    root_xml = client.get(
        f"/api/v1/models/{model_id}/revisions/{new_revision_id}/files",
        params={"path": "robot.xml"},
    ).content.decode("utf-8")
    assert "<include" not in root_xml
    removed = client.get(
        f"/api/v1/models/{model_id}/revisions/{new_revision_id}/files",
        params={"path": "parts.xml"},
    )
    assert removed.status_code == 404
    model = _compile_model(client, model_id, new_revision_id)
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "only_geom") == -1
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base") >= 0
    parent_parts = client.get(
        f"/api/v1/models/{model_id}/revisions/{revision_id}/files",
        params={"path": "parts.xml"},
    )
    assert parent_parts.status_code == 200 and parent_parts.content == parts.encode()


def test_rereview_07_mesh_size_and_rgba_with_material_rejected_at_spec_validation(
    client: TestClient, project_id: str
) -> None:
    model_id, revision_id, _ = _import_bundle(client, project_id)
    manifest = _get_manifest(client, model_id, revision_id)

    mesh_size_add = _spec(
        manifest,
        geoms=[
            {
                "action": "add",
                "name": "bad_mesh_geom",
                "body": "base",
                "type": "mesh",
                "mesh": "link_mesh",
                "size": [0.02, 0.02, 0.02],
            }
        ],
    )
    response = _post_patch(client, model_id, revision_id, mesh_size_add, dry_run=True)
    assert response.status_code == 400
    assert "size is not allowed for mesh geoms" in response.json()["error"]["message"]

    mesh_size_update = _spec(
        manifest,
        geoms=[{"action": "update", "id": "base_vis", "size": [0.02, 0.02, 0.02]}],
    )
    response = _post_patch(client, model_id, revision_id, mesh_size_update, dry_run=True)
    assert response.status_code == 400
    assert "size is not allowed for mesh geoms" in response.json()["error"]["message"]

    rgba_material = _spec(
        manifest,
        geoms=[
            {
                "action": "add",
                "name": "bad_color",
                "body": "base",
                "type": "box",
                "size": [0.02, 0.02, 0.02],
                "material": "grey",
                "rgba": [1.0, 0.0, 0.0, 1.0],
            }
        ],
    )
    response = _post_patch(client, model_id, revision_id, rgba_material, dry_run=False)
    assert response.status_code == 400
    assert "cannot combine rgba with material" in response.json()["error"]["message"]

    site_rgba_material = _spec(
        manifest,
        sites=[
            {
                "action": "add",
                "name": "bad_site_color",
                "body": "base",
                "pos": [0.0, 0.0, 0.0],
                "material": "grey",
                "rgba": [0.0, 1.0, 0.0, 1.0],
            }
        ],
    )
    response = _post_patch(client, model_id, revision_id, site_rgba_material, dry_run=True)
    assert response.status_code == 400
    assert "cannot combine rgba with material" in response.json()["error"]["message"]
    with session_scope(client.app.state.session_factory) as session:
        assert len(Repository(session, ModelRevision).find(model_id=model_id, limit=10)) == 1


def test_third_03_mesh_replace_all_users_with_named_and_unnamed_geoms(
    client: TestClient, project_id: str
) -> None:
    xml = """<mujoco model="shared-unnamed">
  <compiler meshdir="assets"/>
  <asset>
    <mesh name="link_mesh" file="link.stl" scale="0.001 0.001 0.001"/>
  </asset>
  <worldbody>
    <body name="base">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="mesh_col" type="mesh" mesh="link_mesh" pos="0 0 0" contype="1" conaffinity="1"/>
      <geom type="mesh" mesh="link_mesh" pos="0.1 0 0" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""
    files = {"robot.xml": xml.encode(), "assets/link.stl": LINK_STL}
    model_id, revision_id, _ = _custom_bundle(client, project_id, files)
    manifest = _get_manifest(client, model_id, revision_id)
    assert any(not item["patchable"] for item in manifest["geoms"])

    no_opt_in = _spec(manifest, meshes=[{"action": "replace", "source_path": "assets/link.stl"}])
    response = _post_patch(
        client, model_id, revision_id, no_opt_in, meshes={"assets/link.stl": TETRA_STL}, dry_run=True
    )
    assert response.status_code == 400
    assert "all_users" in response.json()["error"]["message"]

    both = _spec(
        manifest,
        meshes=[
            {
                "action": "replace",
                "source_path": "assets/link.stl",
                "all_users": True,
                "geoms": ["mesh_col"],
            }
        ],
    )
    response = _post_patch(
        client, model_id, revision_id, both, meshes={"assets/link.stl": TETRA_STL}, dry_run=True
    )
    assert response.status_code == 400

    all_users = _spec(
        manifest,
        meshes=[{"action": "replace", "source_path": "assets/link.stl", "all_users": True}],
    )
    dry = _post_patch(
        client, model_id, revision_id, all_users, meshes={"assets/link.stl": TETRA_STL}, dry_run=True
    )
    assert dry.status_code == 200, dry.text
    assert dry.json()["validation_status"] == "valid"
    assert dry.json()["invariants"]["compiled_geometry_matches_request"] is True
    applied = _post_patch(
        client, model_id, revision_id, all_users, meshes={"assets/link.stl": TETRA_STL}
    )
    assert applied.status_code == 200, applied.text
    new_revision_id = applied.json()["new_revision_id"]
    new_manifest = _get_manifest(client, model_id, new_revision_id)
    new_unnamed = [item for item in new_manifest["geoms"] if not item["patchable"]]
    assert len(new_unnamed) == 1
    assert new_unnamed[0]["scale"] == [1.0, 1.0, 1.0]
    model = _compile_model(client, model_id, new_revision_id)
    _assert_points_close(
        _compiled_mesh_body_points(model, "mesh_col"),
        _expected_body_points(TETRA_POINTS, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
    )
    unnamed_points = None
    for gid in range(int(model.ngeom)):
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid):
            continue
        geom_quat = [float(v) for v in model.geom_quat[gid]]
        geom_pos = [float(v) for v in model.geom_pos[gid]]
        mesh_id = int(model.geom_dataid[gid])
        adr = int(model.mesh_vertadr[mesh_id])
        num = int(model.mesh_vertnum[mesh_id])
        points = []
        for row in range(adr, adr + num):
            local = [float(model.mesh_vert[row][axis]) for axis in range(3)]
            rotated = _rotate_quat(geom_quat, local)
            points.append([geom_pos[axis] + rotated[axis] for axis in range(3)])
        unnamed_points = sorted(points, key=lambda item: tuple(round(v, 4) for v in item))
    assert unnamed_points is not None
    _assert_points_close(
        unnamed_points,
        _expected_body_points(TETRA_POINTS, [0.1, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
    )


def test_third_04_class_update_size_change_is_not_rejected(
    client: TestClient, project_id: str
) -> None:
    xml = """<mujoco model="class-size">
  <default>
    <geom contype="0" conaffinity="0"/>
    <default class="small"><geom size="0.03 0.03 0.03"/></default>
    <default class="big"><geom size="0.07 0.07 0.07"/></default>
  </default>
  <worldbody>
    <body name="base">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="box_geom" type="box" class="small"/>
    </body>
  </worldbody>
</mujoco>
"""
    model_id, revision_id, _ = _custom_bundle(client, project_id, {"robot.xml": xml.encode()})
    manifest = _get_manifest(client, model_id, revision_id)
    before_model = _compile_model(client, model_id, revision_id)
    assert _compiled_geom(before_model, "box_geom")["size"] == pytest.approx([0.03, 0.03, 0.03])
    spec = _spec(manifest, geoms=[{"action": "update", "id": "box_geom", "class": "big"}])
    dry = _post_patch(client, model_id, revision_id, spec, dry_run=True)
    assert dry.status_code == 200, dry.text
    assert dry.json()["validation_status"] == "valid"
    assert dry.json()["invariants"]["compiled_geometry_matches_request"] is True
    applied = _post_patch(client, model_id, revision_id, spec)
    assert applied.status_code == 200, applied.text
    model = _compile_model(client, model_id, applied.json()["new_revision_id"])
    geom = _compiled_geom(model, "box_geom")
    assert geom["size"] == pytest.approx([0.07, 0.07, 0.07], abs=1e-6)
    new_manifest = _get_manifest(client, model_id, applied.json()["new_revision_id"])
    manifest_geom = next(item for item in new_manifest["geoms"] if item["id"] == "box_geom")
    assert manifest_geom["mjcf_class"] == "big"

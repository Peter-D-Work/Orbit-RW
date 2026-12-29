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
from orbit_backend.tasks.scene import SceneFootHeight, SceneSensors, TaskScene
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

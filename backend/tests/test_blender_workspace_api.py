"""Integration tests for GET .../blender-workspace (ORW-75 / PET-186).

All fixtures are self-made MJCF XML and the repository's minimal link.stl.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Project
from orbit_backend.mjcf.package import MjcfPackage
from orbit_backend.mjcf.service import ModelImportService
from orbit_blender import manifest as manifest_schema
from orbit_blender import profile as profile_schema
from orbit_blender import workspace as workspace_schema

FIXTURES = Path(__file__).parent / "fixtures" / "mjcf"
LINK_STL = (FIXTURES / "mesh_bundle" / "assets" / "link.stl").read_bytes()

BUNDLE_XML = """<mujoco model="arm-bundle">
  <compiler meshdir="assets"/>
  <default>
    <geom contype="0" conaffinity="0"/>
    <default class="coll"><geom contype="1" conaffinity="1"/></default>
    <default class="selfc"><geom contype="2" conaffinity="2"/></default>
  </default>
  <asset>
    <material name="grey" rgba="0.8 0.2 0.1 1"/>
    <mesh name="link_mesh" file="link.stl" scale="0.001 0.001 0.001"/>
  </asset>
  <worldbody>
    <body name="base" pos="0 0 0.1">
      <inertial pos="0 0 0.05" mass="2.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="base_vis" type="mesh" mesh="link_mesh" material="grey"/>
      <geom name="base_col" type="box" size="0.1 0.1 0.05" class="coll"/>
      <geom name="base_self" type="box" size="0.03 0.03 0.03" class="selfc"/>
      <include file="parts.xml"/>
    </body>
  </worldbody>
</mujoco>
"""

PARTS_XML = """<mujocoinclude>
  <body name="link1" pos="0 0 0.08" euler="0 0 90">
    <inertial pos="0 0 0.1" mass="0.4" diaginertia="0.001 0.001 0.001"/>
    <joint name="shoulder" type="hinge" axis="0 0 1" range="-1.57 1.57"/>
    <geom name="link1_col" type="capsule" fromto="0 0 0 0 0 0.2" size="0.03" class="coll"/>
    <site name="ee" pos="0 0 0.2" size="0.01" euler="0 0 90"/>
    <camera name="cam" pos="0.2 0 0.2" xyaxes="0 1 0 -1 0 0" fovy="60" mode="trackcom"/>
  </body>
</mujocoinclude>
"""

PROFILE = {
    "schema_version": "1.0",
    "protected_parts": ["link_*"],
    "collision_rules": [{"body": "base", "role": "collision", "exactly": 1}],
    "variants": [{"id": "main", "root": "robot.xml"}],
    "materials": {"pla": {"density_kg_m3": 1240, "infill_factor": 0.4}},
    "hardware_mass_kg": {"servo": 0.021},
}


@pytest.fixture
def project_id(client: TestClient) -> str:
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        project = Repository(session, Project).add(Project(name="blender-workspace"))
        return project.id


def _zip(files: dict[str, bytes], *, compression: int = zipfile.ZIP_DEFLATED) -> bytes:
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


def _import_arm(client: TestClient, project_id: str) -> tuple[str, str, dict[str, Any]]:
    response = _post_model(
        client,
        project_id,
        filename="robot.xml",
        data=(FIXTURES / "arm" / "robot.xml").read_bytes(),
        name="arm",
    )
    assert response.status_code == 201, response.text
    body = response.json()
    return body["model_id"], body["revision_id"], body


def _get_workspace(client: TestClient, model_id: str, revision_id: str):
    return client.get(
        f"/api/v1/models/{model_id}/revisions/{revision_id}/blender-workspace"
    )


def test_arm_workspace_zip_has_manifest_binding_and_source_hashes(
    client: TestClient, project_id: str
) -> None:
    model_id, revision_id, imported = _import_arm(client, project_id)
    response = _get_workspace(client, model_id, revision_id)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/zip")
    disposition = response.headers["content-disposition"]
    assert disposition.startswith("attachment;")
    assert model_id in disposition and revision_id in disposition
    assert disposition.endswith('.zip"')

    contents = workspace_schema.read_workspace_zip(response.content)
    manifest = contents.manifest
    manifest_schema.validate_manifest(manifest)
    arm_xml = (FIXTURES / "arm" / "robot.xml").read_bytes()
    arm_sha = hashlib.sha256(arm_xml).hexdigest()

    assert contents.profile is None
    assert [entry["path"] for entry in contents.workspace["entries"]] == [
        "scene_manifest.json"
    ]
    assert contents.workspace["revision_id"] == revision_id
    assert contents.workspace["model_id"] == model_id
    assert contents.workspace["project_id"] == project_id
    assert contents.workspace["revision_number"] == 1
    assert contents.workspace["parent_revision_id"] is None
    assert contents.workspace["content_sha256"] == imported["content_sha256"]
    assert contents.workspace["source_bundle_artifact_id"] is None
    assert contents.workspace["source_bundle_sha256"] == arm_sha
    assert contents.workspace["root_mjcf"] == "robot.xml"
    assert contents.workspace["source_hashes"] == {"robot.xml": arm_sha}

    source = manifest["source"]
    assert source["revision_id"] == revision_id
    assert source["model_id"] == model_id
    assert source["project_id"] == project_id
    assert source["revision_number"] == 1
    assert source["content_sha256"] == imported["content_sha256"]
    assert source["root_mjcf_sha256"] == arm_sha
    assert source["source_hashes"] == {"robot.xml": arm_sha}
    assert len(source["compiled_mjcf_sha256"]) == 64

    bodies = {item["id"]: item for item in manifest["bodies"]}
    assert bodies["world"]["parent"] is None
    assert bodies["link1"]["parent"] == "base"
    assert bodies["link2"]["parent"] == "link1"
    assert bodies["link2"]["pos"] == pytest.approx([0.0, 0.0, 0.2])
    joints = {item["id"]: item for item in manifest["joints"]}
    assert set(joints) == {"shoulder", "elbow"}
    geoms = {item["id"]: item for item in manifest["geoms"]}
    assert geoms["base_col"]["role"] == "collision"
    assert geoms["base_vis"]["role"] == "visual"
    assert geoms["link1_col"]["type"] == "capsule"
    assert geoms["link1_col"]["pos"] == pytest.approx([0.0, 0.0, 0.1], abs=1e-6)
    assert manifest["sites"][0]["id"] == "ee"
    assert manifest["cameras"] == []

    second = _get_workspace(client, model_id, revision_id)
    assert second.status_code == 200
    assert second.content == response.content, "workspace export must be deterministic"


def test_workspace_bundle_revision_resolves_own_assets_profile_and_override(
    client: TestClient, project_id: str
) -> None:
    model_id, base_revision_id, _imported = _import_arm(client, project_id)
    factory = client.app.state.session_factory
    store = client.app.state.artifact_store
    profile_bytes = json.dumps(PROFILE).encode("utf-8")
    files = _bundle_files(PROFILE)
    with session_scope(factory) as session:
        result = ModelImportService(session, store).create_bundle_revision(
            model_id=model_id,
            parent_revision_id=base_revision_id,
            package=MjcfPackage(files=files, root_mjcf="robot.xml"),
            created_by="cli",
        )
        bundle_revision_id = result.revision.id
        bundle_artifact_id = result.revision.source_bundle_artifact_id
        assert bundle_artifact_id is not None

    # Base revision still exports the model base bundle without meshes/profile.
    base_response = _get_workspace(client, model_id, base_revision_id)
    assert base_response.status_code == 200, base_response.text
    base_contents = workspace_schema.read_workspace_zip(base_response.content)
    assert base_contents.manifest["meshes"] == []
    assert base_contents.profile is None
    assert base_contents.workspace["source_hashes"] == {
        "robot.xml": hashlib.sha256((FIXTURES / "arm" / "robot.xml").read_bytes()).hexdigest()
    }

    # Bundle revision resolves its own assets, include fragment and profile.
    response = _get_workspace(client, model_id, bundle_revision_id)
    assert response.status_code == 200, response.text
    contents = workspace_schema.read_workspace_zip(response.content)
    manifest = contents.manifest
    assert contents.workspace["revision_id"] == bundle_revision_id
    assert contents.workspace["source_bundle_artifact_id"] == bundle_artifact_id
    assert manifest["source"]["source_bundle_artifact_id"] == bundle_artifact_id
    expected_hashes = {
        path: hashlib.sha256(payload).hexdigest() for path, payload in files.items()
    }
    assert contents.workspace["source_hashes"] == expected_hashes
    assert manifest["source"]["source_hashes"] == expected_hashes
    assert manifest["source"]["profile"] == {
        "path": "robot_profile.json",
        "source_path": "robot_profile.json",
        "sha256": expected_hashes["robot_profile.json"],
    }
    assert contents.files["meshes/assets/link.stl"] == LINK_STL
    assert contents.files["robot_profile.json"] == profile_bytes
    assert contents.profile == profile_schema.validate_profile(
        PROFILE, available_files=set(files)
    )
    assert profile_schema.protected_mesh_ids(contents.profile, manifest) == {"link_mesh"}
    assert profile_schema.check_collision_rules(contents.profile, manifest) == []

    assert manifest["meshes"] == [
        {
            "id": "link_mesh",
            "name": "link_mesh",
            "source_path": "assets/link.stl",
            "workspace_path": "meshes/assets/link.stl",
            "scale": [0.001, 0.001, 0.001],
            "ref_pos": [0.0, 0.0, 0.0],
            "ref_quat": [1.0, 0.0, 0.0, 0.0],
        }
    ]
    bodies = {item["id"]: item for item in manifest["bodies"]}
    assert set(bodies) == {"world", "base", "link1"}
    assert bodies["base"]["inertial"]["mass"] == pytest.approx(2.0)
    # <include>d body's euler orientation is resolved to a quaternion.
    assert bodies["link1"]["pos"] == pytest.approx([0.0, 0.0, 0.08])
    assert bodies["link1"]["quat"] == pytest.approx(
        [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)], abs=1e-9
    )
    geoms = {item["id"]: item for item in manifest["geoms"]}
    assert geoms["base_vis"]["role"] == "visual"
    assert geoms["base_vis"]["mesh"] == "link_mesh"
    assert geoms["base_vis"]["scale"] == [0.001, 0.001, 0.001]
    assert geoms["base_vis"]["material"] == "grey"
    assert geoms["base_vis"]["rgba"] == pytest.approx([0.8, 0.2, 0.1, 1.0])
    assert geoms["base_vis"]["pos"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)
    assert geoms["base_col"]["role"] == "collision"
    assert geoms["base_self"]["role"] == "self_collision_only"
    assert geoms["link1_col"]["role"] == "collision"
    assert geoms["link1_col"]["pos"] == pytest.approx([0.0, 0.0, 0.1], abs=1e-6)
    landmarks = {item["id"]: item for item in manifest["sites"]}
    assert landmarks["ee"]["quat"] == pytest.approx(
        [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)], abs=1e-9
    )
    cameras = {item["id"]: item for item in manifest["cameras"]}
    assert cameras["cam"]["mode"] == "trackcom"
    assert cameras["cam"]["quat"] == pytest.approx(
        [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)], abs=1e-9
    )

    # Override revision inherits the bundle revision's source bundle and assets.
    override_response = client.post(
        f"/api/v1/models/{model_id}/revisions",
        json={
            "parent_revision_id": bundle_revision_id,
            "overrides": [
                {"target_type": "body", "target_name": "base", "attribute": "mass", "value": 3.5}
            ],
        },
    )
    assert override_response.status_code == 200, override_response.text
    override = override_response.json()
    assert override["source_bundle_artifact_id"] == bundle_artifact_id
    override_response_ws = _get_workspace(client, model_id, override["revision_id"])
    assert override_response_ws.status_code == 200, override_response_ws.text
    override_contents = workspace_schema.read_workspace_zip(override_response_ws.content)
    override_manifest = override_contents.manifest
    assert override_contents.workspace["revision_id"] == override["revision_id"]
    assert override_contents.workspace["parent_revision_id"] == bundle_revision_id
    assert override_contents.workspace["source_bundle_artifact_id"] == bundle_artifact_id
    assert override_contents.workspace["source_hashes"] == expected_hashes
    assert override_contents.workspace["content_sha256"] == override["content_sha256"]
    override_bodies = {item["id"]: item for item in override_manifest["bodies"]}
    assert override_bodies["base"]["inertial"]["mass"] == pytest.approx(3.5)
    assert override_manifest["meshes"] == manifest["meshes"]
    assert override_contents.files["meshes/assets/link.stl"] == LINK_STL


def test_workspace_profile_next_to_subdirectory_root(
    client: TestClient, project_id: str
) -> None:
    arm_xml = (FIXTURES / "arm" / "robot.xml").read_bytes()
    profile_bytes = json.dumps({"schema_version": "1.0"}).encode("utf-8")
    uploaded = _zip(
        {
            "sub/robot.xml": arm_xml,
            "sub/robot_profile.json": profile_bytes,
        }
    )
    response = _post_model(
        client, project_id, filename="nested.zip", data=uploaded, name="nested"
    )
    assert response.status_code == 201, response.text
    body = response.json()
    ws = _get_workspace(client, body["model_id"], body["revision_id"])
    assert ws.status_code == 200, ws.text
    contents = workspace_schema.read_workspace_zip(ws.content)
    assert contents.workspace["root_mjcf"] == "sub/robot.xml"
    assert contents.workspace["profile"]["source_path"] == "sub/robot_profile.json"
    assert contents.manifest["source"]["profile"]["source_path"] == "sub/robot_profile.json"
    assert set(contents.workspace["source_hashes"]) == {
        "sub/robot.xml",
        "sub/robot_profile.json",
    }
    assert contents.files["robot_profile.json"] == profile_bytes
    assert contents.profile is not None
    assert contents.profile["schema_version"] == "1.0"


def test_workspace_errors_invalid_profile_compile_fail_and_missing(
    client: TestClient, project_id: str
) -> None:
    missing = _get_workspace(client, "mdl_missing", "mrev_missing")
    assert missing.status_code == 404

    bad_profile = {"schema_version": "1.0", "variants": [{"id": "v", "root": "missing.xml"}]}
    uploaded = _zip(_bundle_files(bad_profile))
    imported = _post_model(
        client, project_id, filename="bad_profile.zip", data=uploaded, name="bad-profile"
    )
    assert imported.status_code == 201, imported.text
    body = imported.json()
    response = _get_workspace(client, body["model_id"], body["revision_id"])
    assert response.status_code == 422, response.text
    error = response.json()["error"]
    assert error["code"] == "INVALID_ROBOT_PROFILE"
    assert "missing.xml" in error["message"]

    compile_fail = _post_model(
        client,
        project_id,
        filename="robot.xml",
        data=(FIXTURES / "compile_fail" / "robot.xml").read_bytes(),
        name="compile-fail",
    )
    assert compile_fail.status_code == 201, compile_fail.text
    failing = compile_fail.json()
    assert failing["validation_status"] == "invalid"
    failed_ws = _get_workspace(client, failing["model_id"], failing["revision_id"])
    assert failed_ws.status_code == 422, failed_ws.text
    error = failed_ws.json()["error"]
    assert error["code"] == "BLENDER_WORKSPACE_UNAVAILABLE"
    assert "cannot be exported" in error["message"]

    # Wrong model/revision pairing is a 404 too.
    model_id, revision_id, _ = _import_arm(client, project_id)
    wrong_pair = _get_workspace(client, model_id, "mrev_00000000000000000000000000")
    assert wrong_pair.status_code == 404
    assert "error" in wrong_pair.json()


INCLUDE_ROOT_XML = """<mujoco model="include-arm">
  <include file="sub/parts.xml"/>
</mujoco>
"""

INCLUDE_PARTS_XML = """<mujocoinclude>
  <asset>
    <mesh name="local_mesh" file="local.stl" scale="0.001 0.001 0.001"/>
  </asset>
  <worldbody>
    <body name="base">
      <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      <geom name="base_vis" type="mesh" mesh="local_mesh"/>
      <geom name="base_col" type="box" size="0.1 0.1 0.1" contype="1" conaffinity="1"/>
    </body>
  </worldbody>
</mujocoinclude>
"""


def test_workspace_include_subdirectory_mesh_is_bundle_relative_and_deterministic(
    client: TestClient, project_id: str
) -> None:
    files = {
        "robot.xml": INCLUDE_ROOT_XML.encode("utf-8"),
        "sub/parts.xml": INCLUDE_PARTS_XML.encode("utf-8"),
        "sub/local.stl": LINK_STL,
    }
    imported = _post_model(
        client, project_id, filename="include_mesh.zip", data=_zip(files), name="include-mesh"
    )
    assert imported.status_code == 201, imported.text
    body = imported.json()
    assert body["validation_status"] == "valid", body
    model_id = body["model_id"]
    revision_id = body["revision_id"]

    response = _get_workspace(client, model_id, revision_id)
    assert response.status_code == 200, response.text
    contents = workspace_schema.read_workspace_zip(response.content)
    manifest = contents.manifest
    assert manifest["meshes"] == [
        {
            "id": "local_mesh",
            "name": "local_mesh",
            "source_path": "sub/local.stl",
            "workspace_path": "meshes/sub/local.stl",
            "scale": [0.001, 0.001, 0.001],
            "ref_pos": [0.0, 0.0, 0.0],
            "ref_quat": [1.0, 0.0, 0.0, 0.0],
        }
    ]
    assert set(contents.workspace["source_hashes"]) == {
        "robot.xml",
        "sub/parts.xml",
        "sub/local.stl",
    }
    assert contents.files["meshes/sub/local.stl"] == LINK_STL
    for payload in (
        contents.files["scene_manifest.json"],
        contents.files["workspace.json"],
    ):
        assert b"orbit-mjcf" not in payload
        assert b"/tmp/" not in payload
    assert len(manifest["source"]["compiled_mjcf_sha256"]) == 64

    compiled = client.get(
        f"/api/v1/models/{model_id}/revisions/{revision_id}/files",
        params={"path": "compiled.xml"},
    )
    assert compiled.status_code == 200, compiled.text
    assert b"orbit-mjcf" not in compiled.content
    assert b"/tmp/" not in compiled.content
    assert b"sub/local.stl" in compiled.content

    second = _get_workspace(client, model_id, revision_id)
    assert second.status_code == 200
    assert second.content == response.content, "compiled hash and ZIP must be deterministic"


@pytest.mark.parametrize(
    "profile_bytes",
    [
        b'{"schema_version":"1.0","hardware_mass_kg":{"servo":' + b"9" * 5000 + b"}}",
        b"[" * 20000 + b"]" * 20000,
        b'{"schema_version":"1.0","materials":{"pla":{"density_kg_m3":' + b"9" * 400 + b"}}}",
    ],
)
def test_workspace_invalid_profile_numbers_and_nesting_return_422(
    client: TestClient, project_id: str, profile_bytes: bytes
) -> None:
    files = _bundle_files(None)
    files["robot_profile.json"] = profile_bytes
    imported = _post_model(
        client,
        project_id,
        filename="bad_profile.zip",
        data=_zip(files, compression=zipfile.ZIP_STORED),
        name="bad-profile-2",
    )
    assert imported.status_code == 201, imported.text
    body = imported.json()
    response = _get_workspace(client, body["model_id"], body["revision_id"])
    assert response.status_code == 422, response.text
    error = response.json()["error"]
    assert error["code"] == "INVALID_ROBOT_PROFILE"
    assert "orbit-mjcf" not in error["message"]

"""End-to-end round trip: workspace ZIP -> add-on core -> backend patch -> compiled model."""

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

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Project
from orbit_blender import addon
from orbit_blender import workspace as workspace_schema

BUNDLE_XML = """<mujoco model="addon-roundtrip">
  <compiler meshdir="assets"/>
  <default>
    <geom contype="0" conaffinity="0"/>
    <default class="coll"><geom contype="1" conaffinity="1"/></default>
  </default>
  <asset>
    <material name="grey" rgba="0.6 0.7 0.8 1"/>
    <mesh name="head_mesh" file="head.stl" scale="0.001 -0.001 0.001" refpos="0.01 0 0.02" refquat="0.92387953 0 0 0.38268343"/>
    <mesh name="sole_mesh" file="sole.stl" scale="1 1 1" refpos="0.02 0.01 0"/>
  </asset>
  <worldbody>
    <body name="base" pos="0 0 0.1">
      <inertial pos="0 0 0.02" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="head_shell" type="mesh" mesh="head_mesh" pos="0.01 0.02 0.03" quat="0.96592583 0 0.25881905 0" material="grey"/>
      <geom name="sole_vis" type="mesh" mesh="sole_mesh" pos="0 0 -0.05"/>
      <geom type="mesh" mesh="sole_mesh" pos="0.03 0 0.01"/>
      <geom name="base_col" type="box" size="0.1 0.1 0.05" class="coll"/>
    </body>
  </worldbody>
</mujoco>
"""

PROFILE = {
    "schema_version": "1.0",
    "protected_parts": ["core_*"],
    "collision_rules": [{"body": "base", "role": "collision", "exactly": 1}],
}


def _binary_stl(triangles: list[tuple[tuple[float, float, float], ...]]) -> bytes:
    payload = bytearray(b"orbit-addon-roundtrip".ljust(80, b"\x00"))
    payload += struct.pack("<I", len(triangles))
    for tri in triangles:
        payload += struct.pack("<3f", 0.0, 0.0, 1.0)
        for vertex in tri:
            payload += struct.pack("<3f", *vertex)
        payload += struct.pack("<H", 0)
    return bytes(payload)


def _tetra(scale: float) -> list[tuple[tuple[float, float, float], ...]]:
    v0 = (0.0, 0.0, 0.0)
    v1 = (scale, 0.0, 0.0)
    v2 = (0.0, scale, 0.0)
    v3 = (0.0, 0.0, scale)
    return [
        (v0, v2, v1),
        (v0, v1, v3),
        (v0, v3, v2),
        (v1, v2, v3),
    ]


HEAD_STL = _binary_stl(_tetra(20.0))  # scale 0.001 -> ~2 cm
SOLE_STL = _binary_stl(_tetra(0.04))


def _zip_bytes(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, payload in sorted(files.items()):
            archive.writestr(path, payload)
    return buffer.getvalue()


def _bundle_files() -> dict[str, bytes]:
    return {
        "robot.xml": BUNDLE_XML.encode("utf-8"),
        "assets/head.stl": HEAD_STL,
        "assets/sole.stl": SOLE_STL,
        "robot_profile.json": json.dumps(PROFILE).encode("utf-8"),
    }


@pytest.fixture
def project_id(client: TestClient) -> str:
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        project = Repository(session, Project).add(Project(name="blender-addon"))
        return project.id


def _import_model(client: TestClient, project_id: str) -> tuple[str, str]:
    response = client.post(
        f"/api/v1/projects/{project_id}/models",
        data={"created_by": "gui", "name": "addon-roundtrip"},
        files={"file": ("robot.zip", _zip_bytes(_bundle_files()), "application/zip")},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    return body["model_id"], body["revision_id"]


def _get_workspace_bytes(client: TestClient, model_id: str, revision_id: str) -> bytes:
    response = client.get(
        f"/api/v1/models/{model_id}/revisions/{revision_id}/blender-workspace"
    )
    assert response.status_code == 200, response.text
    return response.content


def _post_patch_zip(
    client: TestClient,
    model_id: str,
    revision_id: str,
    payload: bytes,
    *,
    dry_run: bool,
):
    return client.post(
        f"/api/v1/models/{model_id}/revisions/{revision_id}/geometry-patch",
        data={"dry_run": "true" if dry_run else "false", "created_by": "cli"},
        files={"file": ("patch.zip", payload, "application/zip")},
    )


def _new_tetra_local(scale: float) -> list[tuple[float, float, float]]:
    return [vertex for tri in _tetra(scale) for vertex in tri]


def _quat_rotate(quat: tuple[float, float, float, float], vector: tuple[float, float, float]) -> tuple[float, float, float]:
    w, x, y, z = quat
    vx, vy, vz = vector
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def _compile_revision_files(client: TestClient, model_id: str, revision_id: str, tmp_path: Path):
    workspace_bytes = _get_workspace_bytes(client, model_id, revision_id)
    manifest = workspace_schema.read_workspace_zip(workspace_bytes).manifest
    for rel in manifest["source"]["source_hashes"]:
        response = client.get(
            f"/api/v1/models/{model_id}/revisions/{revision_id}/files",
            params={"path": rel},
        )
        assert response.status_code == 200, (rel, response.text)
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(response.content)
    spec = mujoco.MjSpec.from_file(str(tmp_path / manifest["source"]["root_mjcf"]))
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return manifest, model, data


def _compiled_world_vertices(model, data, geom_name: str) -> list[tuple[float, float, float]]:
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    assert geom_id >= 0
    mesh_id = int(model.geom_dataid[geom_id])
    start = int(model.mesh_vertadr[mesh_id])
    count = int(model.mesh_vertnum[mesh_id])
    geom_pos = data.geom_xpos[geom_id]
    geom_mat = data.geom_xmat[geom_id].reshape(3, 3)
    result = []
    for row in model.mesh_vert[start : start + count]:
        world = geom_pos + geom_mat @ row
        result.append((float(world[0]), float(world[1]), float(world[2])))
    return result


def _assert_vertices_match(actual: list[tuple[float, float, float]], expected: list[tuple[float, float, float]], tolerance: float = 2e-5) -> None:
    assert actual
    for point in expected:
        nearest = min(math.dist(point, other) for other in actual)
        assert nearest <= tolerance, f"vertex {point} nearest compiled vertex is {nearest} away"
    for point in actual:
        nearest = min(math.dist(point, other) for other in expected)
        assert nearest <= tolerance, f"compiled vertex {point} is not in intended geometry ({nearest})"


def test_addon_workspace_to_backend_patch_round_trip(
    client: TestClient, project_id: str, tmp_path: Path
) -> None:
    model_id, revision_id = _import_model(client, project_id)
    original_workspace = _get_workspace_bytes(client, model_id, revision_id)

    plan = addon.load_workspace_plan(original_workspace)
    assert plan.geom_map["head_shell"].protected is False
    assert plan.collision_rule_violations == ()

    # No edits -> empty patch (nothing to upload).
    empty = addon.export_patch(plan, addon.original_snapshot(plan))
    assert empty.empty is True
    assert empty.spec["meshes"] == [] and empty.spec["geoms"] == []

    # Simulate a Blender edit: replace the head shell geometry and move it;
    # replace the sole mesh shared with an unnamed geom.
    head_pos = (0.02, 0.0, 0.05)
    head_quat = (0.92387953, 0.0, 0.0, 0.38268343)
    head_local = _new_tetra_local(0.03)
    head_snapshot = addon.snapshot_from_local_vertices(
        plan,
        "head_shell",
        head_local,
        pos=head_pos,
        quat=head_quat,
    )
    sole_local = _new_tetra_local(0.05)
    sole_snapshot = addon.snapshot_from_local_vertices(plan, "sole_vis", sole_local)

    # Default export refuses to silently change the unnamed geom sharing the sole mesh.
    with pytest.raises(addon.AddonError, match="shared by geoms|non-patchable"):
        addon.export_patch(plan, [head_snapshot, sole_snapshot])
    with pytest.raises(addon.AddonError, match="non-patchable"):
        addon.export_patch(
            plan, [head_snapshot, sole_snapshot], allow_shared_mesh_replace=True
        )

    exported = addon.export_patch(
        plan,
        [head_snapshot, sole_snapshot],
        allow_shared_mesh_replace=True,
        allow_all_users=True,
    )
    assert exported.empty is False
    assert {op["action"] for op in exported.spec["meshes"]} == {"replace"}
    mesh_ops = {op["source_path"]: op for op in exported.spec["meshes"]}
    assert mesh_ops["assets/head.stl"] == {"action": "replace", "source_path": "assets/head.stl"}
    assert mesh_ops["assets/sole.stl"] == {
        "action": "replace",
        "source_path": "assets/sole.stl",
        "all_users": True,
    }
    geom_ops = {op["id"]: op for op in exported.spec["geoms"]}
    assert geom_ops["head_shell"]["action"] == "update"
    assert geom_ops["head_shell"]["pos"] == pytest.approx(list(head_pos))
    assert geom_ops["head_shell"]["quat"] == pytest.approx(
        addon.canonicalize_quat(addon.normalize_quat(head_quat))
    )
    patch_zip = exported.to_zip_bytes()

    # Dry-run preview first: no new revision, valid compile/invariants.
    dry = _post_patch_zip(client, model_id, revision_id, patch_zip, dry_run=True)
    assert dry.status_code == 200, dry.text
    dry_body = dry.json()
    assert dry_body["dry_run"] is True
    assert dry_body["new_revision_id"] is None
    assert dry_body["validation_status"] == "valid"
    assert dry_body["compile"]["ok"] is True
    invariants = dry_body["invariants"]
    assert invariants["compiled"] is True
    assert invariants["kinematics_unchanged"] is True
    assert invariants["mass_inertia_valid"] is True
    assert invariants["protected_parts_valid"] is True
    assert invariants["compiled_geometry_matches_request"] is True
    assert invariants["problems"] == []
    assert any(item["kind"] == "mesh" and item["source_path"] == "assets/head.stl" for item in dry_body["diff"]["changed"])
    revisions = client.get(f"/api/v1/models/{model_id}/revisions").json()
    assert len(revisions) == 1

    # Confirm apply creates revision 2 and leaves the original workspace untouched.
    applied = _post_patch_zip(client, model_id, revision_id, patch_zip, dry_run=False)
    assert applied.status_code == 200, applied.text
    applied_body = applied.json()
    assert applied_body["dry_run"] is False
    assert applied_body["new_revision_id"] is not None
    assert applied_body["new_revision_number"] == 2
    assert applied_body["validation_status"] == "valid"
    new_revision_id = applied_body["new_revision_id"]
    assert _get_workspace_bytes(client, model_id, revision_id) == original_workspace

    new_workspace = _get_workspace_bytes(client, model_id, new_revision_id)
    new_plan = addon.load_workspace_plan(new_workspace)
    new_manifest = new_plan.manifest
    assert new_manifest["meshes"][0]["scale"] == [1.0, 1.0, 1.0]
    assert new_manifest["meshes"][0]["ref_pos"] == [0.0, 0.0, 0.0]
    assert new_manifest["meshes"][0]["ref_quat"] == [1.0, 0.0, 0.0, 0.0]
    for source_path in ("assets/head.stl", "assets/sole.stl"):
        assert new_manifest["source"]["source_hashes"][source_path] == hashlib.sha256(
            exported.mesh_files[source_path]
        ).hexdigest()
    new_head_geom = new_plan.geom_map["head_shell"]
    assert new_head_geom.pos == pytest.approx(head_pos, abs=1e-6)
    assert new_head_geom.quat == pytest.approx(
        addon.canonicalize_quat(addon.normalize_quat(head_quat)), abs=1e-6
    )
    assert new_plan.geom_map["sole_vis"].pos == pytest.approx(plan.geom_map["sole_vis"].pos)

    # The new workspace (built from the compiled revision) reproduces the edited
    # geometry in the body frame, including the moved head shell pose.
    new_snapshots = addon.original_snapshot(new_plan)
    expected_head_body = addon.snapshot_from_local_vertices(
        plan, "head_shell", head_local, pos=head_pos, quat=head_quat
    ).vertices
    for actual, intended in zip(new_snapshots["head_shell"].vertices, expected_head_body):
        assert actual == pytest.approx(intended, abs=1e-5)
    expected_sole_body = addon.snapshot_from_local_vertices(plan, "sole_vis", sole_local).vertices
    for actual, intended in zip(new_snapshots["sole_vis"].vertices, expected_sole_body):
        assert actual == pytest.approx(intended, abs=1e-5)
    # The unnamed sole geom also uses the replaced file (all_users) with its own pose.
    unnamed_geoms = [item for item in new_manifest["geoms"] if not item["patchable"]]
    assert len(unnamed_geoms) == 1
    unnamed_snapshot = new_snapshots[unnamed_geoms[0]["id"]]
    assert len(unnamed_snapshot.vertices) == len(expected_sole_body)

    # Independently compile the new revision from its stored bundle and compare
    # MuJoCo's world-space vertices against the intended geometry.
    _manifest, model, data = _compile_revision_files(client, model_id, new_revision_id, tmp_path)
    body = new_manifest["bodies"][1]  # base (bodies[0] is world)
    assert body["id"] == "base"
    base_pos = body["pos"]
    base_quat = addon.normalize_quat(body["quat"])
    expected_head_world = []
    for vertex in expected_head_body:
        rotated = addon.quat_rotate(base_quat, vertex)
        expected_head_world.append(tuple(base_pos[i] + rotated[i] for i in range(3)))
    _assert_vertices_match(_compiled_world_vertices(model, data, "head_shell"), expected_head_world)

    expected_sole_world = []
    for vertex in expected_sole_body:
        rotated = addon.quat_rotate(base_quat, vertex)
        expected_sole_world.append(tuple(base_pos[i] + rotated[i] for i in range(3)))
    _assert_vertices_match(_compiled_world_vertices(model, data, "sole_vis"), expected_sole_world)

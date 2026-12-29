"""Pure tests for tools/orbit_blender/addon.py (ORW-77 / PET-188).

Uses only self-made MJCF XML and binary STL fixtures. No Blender/bpy is needed.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import struct
import zipfile
from pathlib import Path
from typing import Any

import mujoco
import pytest

from orbit_blender import addon
from orbit_blender import patch as patch_schema
from orbit_blender import workspace as workspace_schema
from orbit_blender.errors import PatchValidationError
from orbit_blender.mjcf import build_scene_manifest

ROBOT_XML = """<mujoco model="addon-probe">
  <compiler meshdir="assets"/>
  <default>
    <geom contype="0" conaffinity="0"/>
    <default class="coll"><geom contype="1" conaffinity="1"/></default>
  </default>
  <asset>
    <material name="grey" rgba="0.4 0.5 0.6 1"/>
    <mesh name="head_mesh" file="head.stl" scale="0.001 -0.001 0.001" refpos="0.01 0 0.02" refquat="0.92387953 0 0 0.38268343"/>
    <mesh name="sole_mesh" file="sole.stl" scale="1 1 1" refpos="0.02 0.01 0"/>
    <mesh name="shared_mesh" file="shared.stl" scale="1 1 1"/>
    <mesh name="core_mesh" file="core.stl" scale="1 1 1"/>
  </asset>
  <worldbody>
    <body name="base" pos="0 0 0.1">
      <inertial pos="0 0 0.02" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="head_shell" type="mesh" mesh="head_mesh" pos="0.01 0.02 0.03" quat="0.96592583 0 0.25881905 0" material="grey"/>
      <geom name="sole_vis" type="mesh" mesh="sole_mesh" pos="0 0 -0.05"/>
      <geom type="mesh" mesh="sole_mesh" pos="0.03 0 0.01"/>
      <geom name="shared_a" type="mesh" mesh="shared_mesh" pos="0.01 0 0"/>
      <geom name="shared_b" type="mesh" mesh="shared_mesh" pos="0 0.01 0"/>
      <geom name="core_shell" type="mesh" mesh="core_mesh" pos="0 0 0.04"/>
      <geom name="base_col" type="box" size="0.1 0.1 0.05" class="coll"/>
      <geom type="sphere" size="0.01" contype="0" conaffinity="0"/>
      <body name="head" pos="0 0 0.2" euler="0 0 30">
        <inertial pos="0 0 0.05" mass="0.3" diaginertia="0.001 0.001 0.001"/>
        <joint name="neck" type="hinge" axis="0 0 1" range="-1 1"/>
        <geom name="head_joint_vis" type="box" size="0.02 0.02 0.02"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

PROFILE = {
    "schema_version": "1.0",
    "protected_parts": ["core_*"],
    "collision_rules": [{"body": "base", "role": "collision", "exactly": 1}],
}


def _binary_stl(triangles: list[tuple[tuple[float, float, float], ...]], *, header: bytes = b"orbit-addon-test") -> bytes:
    payload = bytearray(header.ljust(80, b"\x00"))
    payload += struct.pack("<I", len(triangles))
    for tri in triangles:
        payload += struct.pack("<3f", 0.0, 0.0, 1.0)
        for vertex in tri:
            payload += struct.pack("<3f", *vertex)
        payload += struct.pack("<H", 0)
    return bytes(payload)


TETRA_TRIANGLES = [
    ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
    ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
]
TETRA_STL = _binary_stl(TETRA_TRIANGLES)


def _source(files: dict[str, bytes], root: str = "robot.xml") -> dict[str, Any]:
    hashes = {path: hashlib.sha256(data).hexdigest() for path, data in files.items()}
    return {
        "project_id": "prj_test",
        "model_id": "mdl_test",
        "model_name": "probe",
        "revision_id": "mrev_test",
        "revision_number": 1,
        "parent_revision_id": None,
        "content_sha256": hashes[root],
        "compiled_mjcf_sha256": hashlib.sha256(b"<mujoco/>").hexdigest(),
        "source_bundle_artifact_id": None,
        "source_bundle_sha256": hashes[root],
        "root_mjcf": root,
        "root_mjcf_sha256": hashes[root],
        "profile": (
            {
                "path": "robot_profile.json",
                "source_path": "robot_profile.json",
                "sha256": hashes["robot_profile.json"],
            }
            if "robot_profile.json" in files
            else None
        ),
        "source_hashes": hashes,
    }


def _build_workspace(tmp_path: Path) -> tuple[bytes, addon.ScenePlan, dict[str, Any]]:
    files = {
        "robot.xml": ROBOT_XML.encode("utf-8"),
        "assets/head.stl": TETRA_STL,
        "assets/sole.stl": TETRA_STL,
        "assets/shared.stl": TETRA_STL,
        "assets/core.stl": TETRA_STL,
        "robot_profile.json": json.dumps(PROFILE).encode("utf-8"),
    }
    for rel, data in files.items():
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    spec = mujoco.MjSpec.from_file(str(tmp_path / "robot.xml"))
    model = spec.compile()
    manifest = build_scene_manifest(
        spec, model, source=_source(files), root_mjcf="robot.xml"
    )
    archive, _doc = workspace_schema.build_workspace_zip(
        manifest=manifest,
        source_files=files,
        profile_bytes=files["robot_profile.json"],
    )
    plan = addon.load_workspace_plan(archive)
    return archive, plan, manifest


@pytest.fixture
def workspace(tmp_path: Path) -> tuple[bytes, addon.ScenePlan, dict[str, Any]]:
    return _build_workspace(tmp_path)


def _local_vertices(plan: addon.ScenePlan, geom_id: str) -> list[tuple[float, float, float]]:
    geom = plan.geom_map[geom_id]
    assert geom.mesh is not None
    return [vertex for triangle in plan.mesh_map[geom.mesh].triangles_local for vertex in triangle]


def _scaled_local_vertices(plan: addon.ScenePlan, geom_id: str, factor: float, shift: tuple[float, float, float] = (0.0, 0.0, 0.0)):
    return [
        (v[0] * factor + shift[0], v[1] * factor + shift[1], v[2] * factor + shift[2])
        for v in _local_vertices(plan, geom_id)
    ]


def _quat_rotate(quat: list[float], vector: list[float]) -> list[float]:
    w, x, y, z = quat
    vx, vy, vz = vector
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return [
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    ]


def test_pure_addon_module_does_not_import_bpy_mujoco_or_backend() -> None:
    import subprocess
    import sys

    code = (
        "import sys; "
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[2] / 'tools')!r}); "
        "import orbit_blender.addon; "
        "assert 'bpy' not in sys.modules; "
        "assert 'mujoco' not in sys.modules; "
        "assert not any(m == 'orbit_backend' or m.startswith('orbit_backend.') for m in sys.modules)"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True, capture_output=True, text=True)


def test_stl_parse_encode_round_trip_and_rejections() -> None:
    parsed = addon.parse_stl_triangles(TETRA_STL)
    assert len(parsed) == 4
    assert parsed[0][0] == pytest.approx((0.0, 0.0, 0.0))

    encoded = addon.encode_binary_stl(parsed)
    assert encoded == TETRA_STL or addon.parse_stl_triangles(encoded) == parsed
    assert addon.parse_stl_triangles(addon.encode_binary_stl(parsed)) == parsed
    assert addon.encode_binary_stl(parsed) == addon.encode_binary_stl(parsed)

    ascii_stl = b"""solid t
facet normal 0 0 1
outer loop
vertex 0 0 0
vertex 1 0 0
vertex 0 1 0
endloop
endfacet
endsolid t
"""
    assert addon.parse_stl_triangles(ascii_stl) == (((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),)
    with pytest.raises(addon.AddonError):
        addon.parse_stl_triangles(b"")
    with pytest.raises(addon.AddonError):
        addon.parse_stl_triangles(b"not an stl")
    with pytest.raises(addon.AddonError):
        addon.parse_stl_triangles(_binary_stl([]))
    with pytest.raises(addon.AddonError):
        addon.encode_binary_stl([])


def test_scene_plan_reads_bodies_protection_and_collision_rules(workspace) -> None:
    _archive, plan, manifest = workspace
    assert [body.id for body in plan.bodies] == ["base", "head"]
    assert plan.body_map["head"].parent == "base"
    assert plan.body_map["head"].pos == pytest.approx((0.0, 0.0, 0.2))

    assert plan.protection_patterns == ("core_*",)
    assert plan.protected_mesh_ids == ("core_mesh",)
    assert plan.geom_map["core_shell"].protected is True
    assert plan.geom_map["head_shell"].protected is False
    assert plan.collision_rule_violations == ()
    assert plan.geom_map["head_shell"].editable is True
    assert plan.geom_map["base_col"].editable is False
    unnamed_geom = next(item for item in manifest["geoms"] if not item["patchable"])
    assert plan.geom_map[unnamed_geom["id"]].editable is False

    summary = addon.workspace_summary(plan)
    assert summary["model_id"] == "mdl_test"
    assert summary["revision_id"] == "mrev_test"
    assert summary["protected_patterns"] == ["core_*"]
    assert summary["collision_rule_count"] == 1
    assert summary["collision_rule_violations"] == []
    assert "head_shell" in summary["editable_geom_ids"]
    assert "core_shell" in summary["protected_geom_ids"]


def test_original_snapshot_matches_manifest_mesh_transform_including_negative_scale(workspace) -> None:
    _archive, plan, manifest = workspace
    geom = next(item for item in manifest["geoms"] if item["id"] == "head_shell")
    mesh = next(item for item in manifest["meshes"] if item["id"] == geom["mesh"])
    assert mesh["scale"][1] < 0
    snapshot = addon.original_snapshot(plan)["head_shell"]

    raw_vertices = [vertex for tri in TETRA_TRIANGLES for vertex in tri]
    inv_ref = [mesh["ref_quat"][0], -mesh["ref_quat"][1], -mesh["ref_quat"][2], -mesh["ref_quat"][3]]
    expected = []
    for raw in raw_vertices:
        shifted = [raw[i] - mesh["ref_pos"][i] for i in range(3)]
        rotated_ref = _quat_rotate(inv_ref, shifted)
        scaled = [rotated_ref[i] * mesh["scale"][i] for i in range(3)]
        rotated_geom = _quat_rotate(geom["quat"], scaled)
        expected.append(tuple(geom["pos"][i] + rotated_geom[i] for i in range(3)))
    for actual, wanted in zip(snapshot.vertices, expected):
        assert actual == pytest.approx(wanted, abs=1e-6)


def test_no_edit_snapshot_yields_empty_patch_including_float_noise(workspace) -> None:
    _archive, plan, _manifest = workspace
    snapshot = addon.original_snapshot(plan)
    result = addon.export_patch(plan, snapshot)
    assert result.empty is True
    assert result.change_count == 0
    assert result.spec["meshes"] == [] and result.spec["geoms"] == [] and result.spec["sites"] == []
    assert result.mesh_files == {}
    assert result.normalized_spec is None
    with pytest.raises(addon.AddonError, match="empty"):
        result.to_zip_bytes()

    noisy: dict[str, addon.MeshSnapshot] = {}
    for geom_id, item in snapshot.items():
        noisy[geom_id] = addon.MeshSnapshot(
            geom_id=item.geom_id,
            pos=item.pos,
            quat=item.quat,
            vertices=tuple(
                (v[0] + 1e-7, v[1] - 1e-7, v[2] + 1e-7) for v in item.vertices
            ),
            triangles=item.triangles,
        )
    assert addon.export_patch(plan, noisy).empty is True


def test_geometry_replace_rules_for_single_shared_named_and_shared_unnamed_meshes(workspace) -> None:
    _archive, plan, _manifest = workspace

    # Single-user named mesh -> plain replace op.
    single = addon.snapshot_from_local_vertices(
        plan, "head_shell", _scaled_local_vertices(plan, "head_shell", 1.5)
    )
    result = addon.export_patch(plan, {"head_shell": single})
    assert result.empty is False
    assert result.spec["meshes"] == [
        {"action": "replace", "source_path": "assets/head.stl"}
    ]
    assert result.spec["geoms"] == []
    decoded = addon.parse_stl_triangles(result.mesh_files["assets/head.stl"])
    expected_local = _scaled_local_vertices(plan, "head_shell", 1.5)
    for tri, expected in zip(decoded, [expected_local[i : i + 3] for i in range(0, len(expected_local), 3)]):
        for vertex, target in zip(tri, expected):
            assert vertex == pytest.approx(target, abs=1e-6)

    # Named mesh shared by two named geoms -> exact geoms list.
    shared = addon.snapshot_from_local_vertices(
        plan, "shared_a", _scaled_local_vertices(plan, "shared_a", 2.0)
    )
    result = addon.export_patch(plan, [shared])
    assert result.spec["meshes"] == [
        {
            "action": "replace",
            "source_path": "assets/shared.stl",
            "geoms": ["shared_a", "shared_b"],
        }
    ]
    _normalized, mesh_files, stats = patch_schema.validate_patch_package(
        result.spec_bytes(),
        {f"meshes/{path}": payload for path, payload in result.mesh_files.items()},
        manifest=plan.manifest,
        profile=plan.profile,
    )
    assert mesh_files["assets/shared.stl"]
    assert stats["assets/shared.stl"]["triangles"] == 4

    # Mesh shared with an unnamed geom -> all_users true.
    sole = addon.snapshot_from_local_vertices(
        plan, "sole_vis", _scaled_local_vertices(plan, "sole_vis", 0.5)
    )
    result = addon.export_patch(plan, {"sole_vis": sole})
    assert result.spec["meshes"] == [
        {
            "action": "replace",
            "source_path": "assets/sole.stl",
            "all_users": True,
        }
    ]
    assert "geoms" not in result.spec["meshes"][0]


def test_pose_only_change_emits_geom_update_without_replacing_mesh(workspace) -> None:
    _archive, plan, _manifest = workspace
    local = _local_vertices(plan, "head_shell")
    moved = addon.snapshot_from_local_vertices(
        plan,
        "head_shell",
        local,
        pos=(0.02, 0.03, 0.04),
        quat=(0.70710678, 0.0, 0.0, 0.70710678),
    )
    result = addon.export_patch(plan, {"head_shell": moved})
    assert result.empty is False
    assert result.spec["meshes"] == []
    assert result.mesh_files == {}
    assert result.spec["geoms"] == [
        {
            "action": "update",
            "id": "head_shell",
            "pos": [0.02, 0.03, 0.04],
            "quat": pytest.approx([0.70710678, 0.0, 0.0, 0.70710678]),
        }
    ]


def test_protected_parts_patchability_and_validation_errors(workspace) -> None:
    _archive, plan, manifest = workspace

    # Geometry edit on protected mesh fails via shared validation.
    protected = addon.snapshot_from_local_vertices(
        plan, "core_shell", _scaled_local_vertices(plan, "core_shell", 1.2)
    )
    with pytest.raises(PatchValidationError, match="protected"):
        addon.export_patch(plan, {"core_shell": protected})

    # Deleting a protected geom also fails shared validation.
    deleted_protected = addon.snapshot_from_local_vertices(plan, "core_shell", [], deleted=True)
    with pytest.raises(PatchValidationError, match="protected"):
        addon.export_patch(plan, {"core_shell": deleted_protected})

    # Unnamed geom pose cannot be updated.
    unnamed = next(item for item in manifest["geoms"] if not item["patchable"] and item["type"] == "mesh")
    unnamed_snapshot = addon.original_snapshot(plan)[unnamed["id"]]
    moved_unnamed = addon.MeshSnapshot(
        geom_id=unnamed["id"],
        pos=(0.5, 0.0, 0.0),
        quat=unnamed_snapshot.quat,
        vertices=unnamed_snapshot.vertices,
        triangles=unnamed_snapshot.triangles,
    )
    with pytest.raises(addon.AddonError, match="not patchable"):
        addon.export_patch(plan, {unnamed["id"]: moved_unnamed})

    # Named geom deletion is allowed.
    deleted = addon.snapshot_from_local_vertices(plan, "head_shell", [], deleted=True)
    result = addon.export_patch(plan, {"head_shell": deleted})
    assert result.spec["geoms"] == [{"action": "delete", "id": "head_shell"}]

    # Unknown / non-mesh / inconsistent shared edits are rejected.
    with pytest.raises(addon.AddonError, match="unknown geom"):
        addon.export_patch(
            plan,
            {"nope": addon.MeshSnapshot("nope", (0, 0, 0), (1, 0, 0, 0), ((0, 0, 0),), ((0, 0, 0),))},
        )
    with pytest.raises(addon.AddonError, match="not a mesh geom"):
        addon.export_patch(
            plan,
            {"base_col": addon.MeshSnapshot("base_col", (0, 0, 0), (1, 0, 0, 0), ((0, 0, 0),), ((0, 0, 0),))},
        )
    first = addon.snapshot_from_local_vertices(
        plan, "shared_a", _scaled_local_vertices(plan, "shared_a", 1.2)
    )
    second = addon.snapshot_from_local_vertices(
        plan, "shared_b", _scaled_local_vertices(plan, "shared_b", 1.7)
    )
    with pytest.raises(addon.AddonError, match="shared"):
        addon.export_patch(plan, [first, second])


def test_patch_zip_layout_is_deterministic_and_parseable(workspace) -> None:
    _archive, plan, _manifest = workspace
    edited = addon.snapshot_from_local_vertices(
        plan, "head_shell", _scaled_local_vertices(plan, "head_shell", 1.2)
    )
    result = addon.export_patch(plan, {"head_shell": edited})
    payload = result.to_zip_bytes()
    assert payload == result.to_zip_bytes()
    with zipfile.ZipFile(__import__("io").BytesIO(payload)) as archive:
        names = sorted(archive.namelist())
        assert names == ["meshes/assets/head.stl", "replacement_spec.json"]
        spec = json.loads(archive.read("replacement_spec.json").decode("utf-8"))
        assert spec["kind"] == "orbit.replacement_spec"
        assert spec["revision_id"] == "mrev_test"
        assert spec["source_hashes"] == plan.manifest["source"]["source_hashes"]
        assert archive.read("meshes/assets/head.stl") == result.mesh_files["assets/head.stl"]

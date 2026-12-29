"""Tests for tools/orbit_blender/patch.py (ORW-76 / PET-187).

Uses only self-made MJCF XML and the repository's minimal link.stl fixture.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

import mujoco
import pytest

from orbit_blender import patch as patch_schema
from orbit_blender.errors import PatchStaleError, PatchValidationError
from orbit_blender.mjcf import build_scene_manifest

FIXTURES = Path(__file__).parent / "fixtures" / "mjcf"
LINK_STL = (FIXTURES / "mesh_bundle" / "assets" / "link.stl").read_bytes()

ROBOT_XML = """<mujoco model="patch-probe">
  <compiler meshdir="assets"/>
  <!-- root comment must survive -->
  <default>
    <geom contype="0" conaffinity="0"/>
    <default class="coll"><geom contype="1" conaffinity="1"/></default>
  </default>
  <asset>
    <material name="grey" rgba="0.5 0.5 0.5 1"/>
    <mesh name="link_mesh" file="link.stl" scale="0.001 0.002 0.003" refpos="0.01 0 0" refquat="1 0 0 0"/>
  </asset>
  <worldbody>
    <body name="base" pos="0 0 0.1">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="base_vis" type="mesh" mesh="link_mesh" pos="0.01 0 0" material="grey"/>
      <geom name="base_col" type="box" size="0.1 0.1 0.05" class="coll"/>
      <include file="parts.xml"/>
    </body>
  </worldbody>
</mujoco>
"""

PARTS_XML = """<mujocoinclude>
  <!-- include comment must survive -->
  <body name="link1" pos="0 0 0.08" euler="0 0 90">
    <inertial pos="0 0 0.1" mass="0.4" diaginertia="0.001 0.001 0.001"/>
    <joint name="shoulder" type="hinge" axis="0 0 1" range="-1.57 1.57"/>
    <geom name="link1_col" type="capsule" fromto="0 0 0 0 0 0.2" size="0.03" class="coll"/>
    <site name="ee" pos="0 0 0.2" size="0.01" euler="0 0 90"/>
  </body>
</mujocoinclude>
"""


def _files() -> dict[str, bytes]:
    return {
        "robot.xml": ROBOT_XML.encode("utf-8"),
        "parts.xml": PARTS_XML.encode("utf-8"),
        "assets/link.stl": LINK_STL,
    }


def _source(manifest_files: dict[str, bytes], *, revision_id: str = "mrev_test") -> dict[str, Any]:
    hashes = {path: hashlib.sha256(data).hexdigest() for path, data in manifest_files.items()}
    return {
        "project_id": "prj_test",
        "model_id": "mdl_test",
        "model_name": "probe",
        "revision_id": revision_id,
        "revision_number": 1,
        "parent_revision_id": None,
        "content_sha256": hashes["robot.xml"],
        "compiled_mjcf_sha256": hashlib.sha256(b"<mujoco/>").hexdigest(),
        "source_bundle_artifact_id": None,
        "source_bundle_sha256": hashes["robot.xml"],
        "root_mjcf": "robot.xml",
        "root_mjcf_sha256": hashes["robot.xml"],
        "profile": None,
        "source_hashes": hashes,
    }


def _manifest(tmp_path: Path, files: dict[str, bytes]) -> tuple[dict[str, Any], mujoco.MjSpec]:
    for rel, data in files.items():
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    spec = mujoco.MjSpec.from_file(str(tmp_path / "robot.xml"))
    model = spec.compile()
    manifest = build_scene_manifest(
        spec, model, source=_source(files), root_mjcf="robot.xml"
    )
    return manifest, spec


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


def _binary_stl(triangles: list[tuple[tuple[float, float, float], ...]]) -> bytes:
    payload = bytearray(b"orbit-test".ljust(80, b"\x00"))
    payload += struct.pack("<I", len(triangles))
    for tri in triangles:
        payload += struct.pack("<3f", 0.0, 0.0, 1.0)
        for vertex in tri:
            payload += struct.pack("<3f", *vertex)
        payload += struct.pack("<H", 0)
    return bytes(payload)


VALID_TRI = (((0.0, 0.0, 0.0), (0.05, 0.0, 0.0), (0.0, 0.05, 0.0)),)


def test_parse_spec_rejects_untrusted_json_inputs() -> None:
    manifest_files = _files()
    spec = _spec(
        {"source": {"revision_id": "mrev_test", "source_hashes": {p: hashlib.sha256(d).hexdigest() for p, d in manifest_files.items()}}},
        geoms=[{"action": "delete", "id": "base_col"}],
    )
    parsed = patch_schema.parse_replacement_spec(json.dumps(spec).encode())
    assert parsed["revision_id"] == "mrev_test"

    with pytest.raises(PatchValidationError):
        patch_schema.parse_replacement_spec(b'{"schema_version":"1.0","schema_version":"1.0"}')
    with pytest.raises(PatchValidationError):
        patch_schema.parse_replacement_spec(b'{"a": NaN}')
    with pytest.raises(PatchValidationError):
        patch_schema.parse_replacement_spec(b"[" * 200 + b"]" * 200)
    with pytest.raises(PatchValidationError):
        patch_schema.parse_replacement_spec(b'{"a": 1' + b"0" * 5000 + b"}")
    with pytest.raises(PatchValidationError):
        patch_schema.parse_replacement_spec(b"x" * (patch_schema.MAX_SPEC_BYTES + 1))
    with pytest.raises(PatchValidationError):
        patch_schema.parse_replacement_spec(json.dumps({**spec, "extra": 1}).encode())


def test_stl_validation_accepts_binary_ascii_and_rejects_degenerate() -> None:
    assert patch_schema.validate_stl_bytes(LINK_STL)["triangles"] == 4
    ascii_stl = (
        "solid probe\n"
        " facet normal 0 0 1\n"
        "  outer loop\n"
        "   vertex 0 0 0\n"
        "   vertex 1 0 0\n"
        "   vertex 0 1 0\n"
        "  endloop\n"
        " endfacet\n"
        "endsolid probe\n"
    ).encode("ascii")
    stats = patch_schema.validate_stl_bytes(ascii_stl)
    assert stats["triangles"] == 1
    assert stats["size"] == pytest.approx([1.0, 1.0, 0.0])

    with pytest.raises(PatchValidationError):
        patch_schema.validate_stl_bytes(b"")
    with pytest.raises(PatchValidationError):
        patch_schema.validate_stl_bytes(_binary_stl([]))
    with pytest.raises(PatchValidationError):
        patch_schema.validate_stl_bytes(
            _binary_stl([((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))])
        )
    with pytest.raises(PatchValidationError):
        patch_schema.validate_stl_bytes(
            _binary_stl([((0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (2.0, 2.0, 0.0))])
        )
    nan_stl = bytearray(_binary_stl(list(VALID_TRI)))
    struct.pack_into("<f", nan_stl, 84 + 12, float("nan"))
    with pytest.raises(PatchValidationError):
        patch_schema.validate_stl_bytes(bytes(nan_stl))
    huge_stl = _binary_stl([((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 2000.0, 0.0))])
    with pytest.raises(PatchValidationError):
        patch_schema.validate_stl_bytes(huge_stl)
    with pytest.raises(PatchValidationError):
        patch_schema.validate_stl_bytes(LINK_STL[:-1])


def test_patch_validation_refuses_stale_and_non_patchable_targets(tmp_path: Path) -> None:
    files = _files()
    manifest, _ = _manifest(tmp_path, files)
    valid_spec = _spec(manifest, geoms=[{"action": "delete", "id": "base_col"}])

    patch_schema.validate_replacement_spec(valid_spec, manifest=manifest, existing_files=set(files))

    stale_revision = copy.deepcopy(valid_spec)
    stale_revision["revision_id"] = "mrev_other"
    with pytest.raises(PatchStaleError):
        patch_schema.validate_replacement_spec(stale_revision, manifest=manifest)

    stale_hash = copy.deepcopy(valid_spec)
    stale_hash["source_hashes"] = {**stale_hash["source_hashes"], "robot.xml": "0" * 64}
    with pytest.raises(PatchStaleError):
        patch_schema.validate_replacement_spec(stale_hash, manifest=manifest)

    with pytest.raises(PatchValidationError):
        patch_schema.validate_replacement_spec(
            _spec(manifest, geoms=[{"action": "delete", "id": "__orbit_unnamed_geom_0"}]),
            manifest=manifest,
        )
    with pytest.raises(PatchValidationError):
        patch_schema.validate_replacement_spec(
            _spec(manifest, geoms=[{"action": "add", "name": "w", "body": "world", "type": "box", "size": [0.1, 0.1, 0.1]}]),
            manifest=manifest,
        )
    with pytest.raises(PatchValidationError):
        patch_schema.validate_replacement_spec(
            _spec(manifest, meshes=[{"action": "replace", "source_path": "../escape.stl"}]),
            manifest=manifest,
        )
    with pytest.raises(PatchValidationError):
        patch_schema.validate_replacement_spec(
            _spec(manifest, meshes=[{"action": "replace", "source_path": "assets/missing.stl"}]),
            manifest=manifest,
        )


def test_apply_geometry_patch_updates_includes_poses_and_preserves_comments(tmp_path: Path) -> None:
    files = _files()
    manifest, _ = _manifest(tmp_path, files)
    spec = _spec(
        manifest,
        geoms=[
            {
                "action": "update",
                "id": "link1_col",
                "pos": [0.0, 0.0, 0.12],
                "quat": [1.0, 0.0, 0.0, 0.0],
            },
            {"action": "add", "name": "base_extra", "body": "base", "type": "box", "size": [0.02, 0.02, 0.02], "class": "coll"},
        ],
        sites=[{"action": "update", "id": "ee", "pos": [0.0, 0.0, 0.25], "quat": [1.0, 0.0, 0.0, 0.0]}],
    )
    normalized = patch_schema.validate_replacement_spec(
        spec, manifest=manifest, existing_files=set(files)
    )
    applied = patch_schema.apply_geometry_patch(
        files,
        root_mjcf="robot.xml",
        spec=normalized,
        mesh_bytes={},
        manifest=manifest,
    )
    assert "parts.xml" in applied.changed_files
    assert applied.files["assets/link.stl"] == files["assets/link.stl"]
    assert "root comment must survive" in applied.files["robot.xml"].decode()
    parts_text = applied.files["parts.xml"].decode()
    assert "include comment must survive" in parts_text
    assert "fromto" not in parts_text
    lines = {line.strip() for line in parts_text.splitlines()}
    link_col_line = next(line for line in lines if 'name="link1_col"' in line)
    site_line = next(line for line in lines if 'name="ee"' in line)
    assert "euler" not in link_col_line
    assert "euler" not in site_line
    assert 'size="0.03 0.1"' in link_col_line
    assert 'pos="0 0 0.12"' in link_col_line
    assert 'name="base_extra"' in applied.files["robot.xml"].decode()
    # Original mapping was not mutated.
    assert files["parts.xml"] == PARTS_XML.encode()


def test_apply_geometry_patch_replaces_mesh_removes_refpos_and_resets_scale(tmp_path: Path) -> None:
    files = _files()
    manifest, _ = _manifest(tmp_path, files)
    replacement = _binary_stl(list(VALID_TRI))
    spec = _spec(manifest, meshes=[{"action": "replace", "source_path": "assets/link.stl"}])
    normalized = patch_schema.validate_replacement_spec(
        spec,
        manifest=manifest,
        available_mesh_files={"assets/link.stl"},
        existing_files=set(files),
    )
    applied = patch_schema.apply_geometry_patch(
        files,
        root_mjcf="robot.xml",
        spec=normalized,
        mesh_bytes={"assets/link.stl": replacement},
        manifest=manifest,
    )
    assert applied.files["assets/link.stl"] == replacement
    xml_text = applied.files["robot.xml"].decode()
    assert 'refpos="' not in xml_text
    assert "refquat" not in xml_text
    assert 'scale="1 1 1"' in xml_text


def test_add_mesh_and_new_geom_uses_meshdir_relative_path(tmp_path: Path) -> None:
    files = _files()
    manifest, _ = _manifest(tmp_path, files)
    replacement = _binary_stl(list(VALID_TRI))
    spec = _spec(
        manifest,
        meshes=[{"action": "add", "name": "tip_mesh", "source_path": "assets/tip_mesh.stl"}],
        geoms=[{"action": "add", "name": "tip_vis", "body": "link1", "type": "mesh", "mesh": "tip_mesh"}],
    )
    normalized = patch_schema.validate_replacement_spec(
        spec,
        manifest=manifest,
        available_mesh_files={"assets/tip_mesh.stl"},
        existing_files=set(files),
    )
    applied = patch_schema.apply_geometry_patch(
        files,
        root_mjcf="robot.xml",
        spec=normalized,
        mesh_bytes={"assets/tip_mesh.stl": replacement},
        manifest=manifest,
    )
    xml_text = applied.files["robot.xml"].decode()
    assert '<mesh name="tip_mesh" file="tip_mesh.stl" scale="1 1 1"' in xml_text
    assert applied.files["assets/tip_mesh.stl"] == replacement
    assert 'name="tip_vis"' in applied.files["parts.xml"].decode()

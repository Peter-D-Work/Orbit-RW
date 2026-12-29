"""Tests for the shared tools/orbit_blender core (ORW-75 / PET-186).

Fixtures are self-made: tiny synthetic MJCF XML plus the repository's own
minimal ``link.stl`` test asset. No third-party robot meshes are used.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import struct
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import mujoco
import pytest

from orbit_blender import manifest as manifest_schema
from orbit_blender import profile as profile_schema
from orbit_blender import workspace as workspace_schema
from orbit_blender.errors import (
    ManifestValidationError,
    OrbitBlenderError,
    ProfileValidationError,
    WorkspaceValidationError,
)
from orbit_blender.mjcf import build_scene_manifest
from orbit_blender.paths import canonicalize_compiled_xml, resolve_absolute_bundle_path

FIXTURES = Path(__file__).parent / "fixtures" / "mjcf"
REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"

HALF_PI = math.pi / 2.0
QUARTER_PI = math.pi / 4.0

ROBOT_XML = f"""<mujoco model="probe">
  <compiler angle="radian" meshdir="assets"/>
  <default>
    <geom contype="0" conaffinity="0" rgba="0.2 0.3 0.4 1"/>
    <default class="coll"><geom contype="1" conaffinity="1"/></default>
    <default class="selfc"><geom contype="2" conaffinity="2"/></default>
  </default>
  <asset>
    <material name="red" rgba="1 0 0 1"/>
    <mesh name="linkmesh" file="link.stl" scale="0.001 0.002 0.003"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" contype="1" conaffinity="1"/>
    <body name="base" pos="0 0 0.5" euler="0 0 {HALF_PI}">
      <inertial pos="0 0 0.1" mass="1.0" diaginertia="0.01 0.02 0.03"/>
      <joint name="j1" type="hinge" axis="0 0 1" range="-1 1" ref="0.2" damping="0.3"/>
      <geom name="base_vis" type="mesh" mesh="linkmesh" pos="0.01 0 0"/>
      <geom name="base_coll" type="box" size="0.1 0.2 0.3" class="coll"/>
      <geom name="base_self" type="box" size="0.05 0.05 0.05" class="selfc"/>
      <camera name="cam_track" pos="0.2 0 0.3" mode="trackcom"/>
      <include file="parts.xml"/>
    </body>
    <body name="derived">
      <geom name="derived_vis" type="box" size="0.1 0.1 0.1" density="1000"/>
    </body>
  </worldbody>
</mujoco>
"""

PARTS_XML = f"""<mujocoinclude>
  <body name="arm2" euler="0 0 {QUARTER_PI}">
    <inertial pos="0 0 0.1" mass="0.25" diaginertia="0.001 0.002 0.003"/>
    <geom name="arm2_coll" type="capsule" fromto="0 0 0 0 0 0.2" size="0.02" class="coll" material="red"/>
    <site name="tip" pos="0 0 0.2" euler="0 0 {HALF_PI}" size="0.01"/>
    <camera name="cam2" pos="0.1 0 0.2" xyaxes="0 1 0 -1 0 0" fovy="60"/>
    <body name="tip_body" pos="0 0 0.2">
      <joint name="j2" type="slide" axis="0 1 0" range="-0.5 0.5"/>
      <geom name="tip_vis" type="sphere" size="0.01" contype="0" conaffinity="0"/>
    </body>
  </body>
</mujocoinclude>
"""

PROFILE_DICT = {
    "schema_version": "1.0",
    "protected_parts": ["link*"],
    "collision_rules": [
        {"body": "base", "role": "collision", "exactly": 1},
        {"body": "arm*", "role": "collision", "min": 1, "max": 1, "name": "arm*_coll"},
    ],
    "variants": [{"id": "main", "root": "robot.xml"}],
    "materials": {"pla": {"density_kg_m3": 1240, "infill_factor": 0.35}},
    "hardware_mass_kg": {"servo_body": 0.021},
}


def _write_bundle(tmp_path: Path, *, include_profile: bool = True) -> dict[str, bytes]:
    (tmp_path / "assets").mkdir(parents=True, exist_ok=True)
    link = (FIXTURES / "mesh_bundle" / "assets" / "link.stl").read_bytes()
    (tmp_path / "assets" / "link.stl").write_bytes(link)
    (tmp_path / "robot.xml").write_text(ROBOT_XML, encoding="utf-8")
    (tmp_path / "parts.xml").write_text(PARTS_XML, encoding="utf-8")
    if include_profile:
        (tmp_path / "robot_profile.json").write_text(
            json.dumps(PROFILE_DICT), encoding="utf-8"
        )
    return {
        path.relative_to(tmp_path).as_posix(): path.read_bytes()
        for path in sorted(tmp_path.rglob("*"))
        if path.is_file()
    }


def _source_document(
    files: dict[str, bytes],
    *,
    profile: bool = True,
    root_mjcf: str = "robot.xml",
    compiled_xml: str = "<mujoco/>",
) -> dict[str, Any]:
    hashes = {path: hashlib.sha256(payload).hexdigest() for path, payload in files.items()}
    profile_ref = None
    if profile:
        profile_ref = {
            "path": manifest_schema.PROFILE_WORKSPACE_PATH,
            "source_path": "robot_profile.json",
            "sha256": hashes["robot_profile.json"],
        }
    return {
        "project_id": "prj_test",
        "model_id": "mdl_test",
        "model_name": "probe",
        "revision_id": "mrev_test",
        "revision_number": 1,
        "parent_revision_id": None,
        "content_sha256": hashes[root_mjcf],
        "compiled_mjcf_sha256": hashlib.sha256(compiled_xml.encode("utf-8")).hexdigest(),
        "source_bundle_artifact_id": None,
        "source_bundle_sha256": hashes[root_mjcf],
        "root_mjcf": root_mjcf,
        "root_mjcf_sha256": hashes[root_mjcf],
        "profile": profile_ref,
        "source_hashes": hashes,
    }


def _build_fixture_manifest(
    tmp_path: Path, *, include_profile: bool = True
) -> tuple[dict[str, Any], dict[str, bytes], mujoco.MjSpec, mujoco.MjModel]:
    files = _write_bundle(tmp_path, include_profile=include_profile)
    spec = mujoco.MjSpec.from_file(str(tmp_path / "robot.xml"))
    model = spec.compile()
    source = _source_document(
        files, profile=include_profile, compiled_xml=spec.to_xml()
    )
    manifest = build_scene_manifest(spec, model, source=source, root_mjcf="robot.xml")
    return manifest, files, spec, model


def test_manifest_v2_extracts_include_defaults_and_compiled_values(tmp_path: Path) -> None:
    manifest, _files, _spec, _model = _build_fixture_manifest(tmp_path)
    manifest_schema.validate_manifest(manifest)
    assert manifest["schema_version"] == "2.0"
    assert manifest["kind"] == "orbit.scene_manifest"
    assert manifest["length_unit"] == "m"
    assert manifest["angle_unit"] == "rad"
    assert manifest["quaternion_order"] == "wxyz"

    # Body tree includes the <include>d body and resolves euler orientation.
    bodies = {item["id"]: item for item in manifest["bodies"]}
    assert list(bodies) == ["world", "base", "arm2", "tip_body", "derived"]
    assert bodies["world"]["parent"] is None
    assert bodies["world"]["inertial"] is None
    assert bodies["world"]["patchable"] is False
    assert bodies["base"]["patchable"] is True
    assert bodies["base"]["id"] == bodies["base"]["name"]
    assert bodies["base"]["parent"] == "world"
    assert bodies["arm2"]["parent"] == "base"
    assert bodies["tip_body"]["parent"] == "arm2"
    assert bodies["base"]["pos"] == pytest.approx([0.0, 0.0, 0.5])
    assert bodies["base"]["quat"] == pytest.approx(
        [math.cos(HALF_PI / 2), 0.0, 0.0, math.sin(HALF_PI / 2)], abs=1e-9
    )
    assert bodies["arm2"]["quat"] == pytest.approx(
        [math.cos(QUARTER_PI / 2), 0.0, 0.0, math.sin(QUARTER_PI / 2)], abs=1e-9
    )
    base_inertial = bodies["base"]["inertial"]
    assert base_inertial["explicit"] is True
    assert base_inertial["mass"] == pytest.approx(1.0)
    assert base_inertial["pos"] == pytest.approx([0.0, 0.0, 0.1])
    assert base_inertial["inertia"] == pytest.approx([0.01, 0.02, 0.03])
    derived_inertial = bodies["derived"]["inertial"]
    assert derived_inertial["explicit"] is False
    assert derived_inertial["mass"] == pytest.approx(8.0, rel=1e-6)

    joints = {item["id"]: item for item in manifest["joints"]}
    assert list(joints) == ["j1", "j2"]
    assert joints["j1"]["body"] == "base"
    assert joints["j1"]["type"] == "hinge"
    assert joints["j1"]["axis"] == pytest.approx([0.0, 0.0, 1.0])
    assert joints["j1"]["range"] == pytest.approx([-1.0, 1.0])
    assert joints["j1"]["limited"] is True
    assert joints["j1"]["ref"] == pytest.approx(0.2)
    assert joints["j1"]["damping"] == pytest.approx(0.3)
    assert joints["j1"]["mjcf_class"] == "main"
    assert joints["j1"]["patchable"] is True
    assert joints["j2"]["body"] == "tip_body"
    assert joints["j2"]["type"] == "slide"
    assert joints["j2"]["range"] == pytest.approx([-0.5, 0.5])

    geoms = {item["id"]: item for item in manifest["geoms"]}
    assert geoms["floor"]["role"] == "collision"
    assert geoms["floor"]["body"] == "world"
    assert geoms["base_vis"]["role"] == "visual"
    assert geoms["base_vis"]["type"] == "mesh"
    assert geoms["base_vis"]["mesh"] == "linkmesh"
    assert geoms["base_vis"]["scale"] == pytest.approx([0.001, 0.002, 0.003])
    # Mesh recentring frame is removed: declared pose pos=0.01 is preserved.
    assert geoms["base_vis"]["pos"] == pytest.approx([0.01, 0.0, 0.0], abs=1e-6)
    assert geoms["base_vis"]["quat"] == pytest.approx([1.0, 0.0, 0.0, 0.0], abs=1e-6)
    assert geoms["base_vis"]["rgba"] == pytest.approx([0.2, 0.3, 0.4, 1.0])
    assert geoms["base_vis"]["mjcf_class"] == "main"
    assert geoms["base_vis"]["patchable"] is True
    assert geoms["base_coll"]["role"] == "collision"
    assert geoms["base_coll"]["contype"] == 1
    assert geoms["base_coll"]["conaffinity"] == 1
    assert geoms["base_coll"]["mjcf_class"] == "coll"
    assert geoms["base_self"]["role"] == "self_collision_only"
    assert geoms["base_self"]["contype"] == 2
    assert geoms["base_self"]["conaffinity"] == 2
    assert geoms["arm2_coll"]["body"] == "arm2"
    assert geoms["arm2_coll"]["type"] == "capsule"
    assert geoms["arm2_coll"]["material"] == "red"
    assert geoms["arm2_coll"]["rgba"] == pytest.approx([1.0, 0.0, 0.0, 1.0])
    assert geoms["arm2_coll"]["pos"] == pytest.approx([0.0, 0.0, 0.1], abs=1e-6)
    assert geoms["arm2_coll"]["size"][0] == pytest.approx(0.02)
    assert geoms["tip_vis"]["role"] == "visual"

    assert manifest["materials"] == [
        {"id": "red", "name": "red", "rgba": pytest.approx([1.0, 0.0, 0.0, 1.0])}
    ]
    assert manifest["meshes"] == [
        {
            "id": "linkmesh",
            "name": "linkmesh",
            "source_path": "assets/link.stl",
            "workspace_path": "meshes/assets/link.stl",
            "scale": pytest.approx([0.001, 0.002, 0.003]),
            "ref_pos": pytest.approx([0.0, 0.0, 0.0]),
            "ref_quat": pytest.approx([1.0, 0.0, 0.0, 0.0]),
        }
    ]

    sites = {item["id"]: item for item in manifest["sites"]}
    assert sites["tip"]["body"] == "arm2"
    assert sites["tip"]["pos"] == pytest.approx([0.0, 0.0, 0.2])
    assert sites["tip"]["quat"] == pytest.approx(
        [math.cos(HALF_PI / 2), 0.0, 0.0, math.sin(HALF_PI / 2)], abs=1e-9
    )
    assert sites["tip"]["type"] == "sphere"
    assert sites["tip"]["patchable"] is True

    cameras = {item["id"]: item for item in manifest["cameras"]}
    assert cameras["cam2"]["body"] == "arm2"
    assert cameras["cam2"]["quat"] == pytest.approx(
        [math.cos(HALF_PI / 2), 0.0, 0.0, math.sin(HALF_PI / 2)], abs=1e-9
    )
    assert cameras["cam2"]["fovy"] == pytest.approx(60.0)
    assert cameras["cam2"]["mode"] == "fixed"
    assert cameras["cam_track"]["mode"] == "trackcom"
    assert cameras["cam2"]["patchable"] is True

    assert manifest["counts"] == {
        "bodies": 5,
        "joints": 2,
        "geoms": 7,
        "visual_geoms": 3,
        "collision_geoms": 3,
        "self_collision_only_geoms": 1,
        "sites": 1,
        "cameras": 2,
        "meshes": 1,
        "materials": 1,
    }


@pytest.mark.parametrize(
    ("contype", "conaffinity", "expected"),
    [
        (0, 0, "visual"),
        (1, 1, "collision"),
        (1, 2, "collision"),
        (3, 1, "collision"),
        (0, 2, "collision"),
        (2, 2, "self_collision_only"),
        (4, 4, "self_collision_only"),
        (6, 6, "self_collision_only"),
    ],
)
def test_classify_geom_role(contype: int, conaffinity: int, expected: str) -> None:
    assert manifest_schema.classify_geom_role(contype, conaffinity) == expected


def test_validate_manifest_rejects_broken_documents(tmp_path: Path) -> None:
    manifest, _files, _spec, _model = _build_fixture_manifest(tmp_path)

    broken = copy.deepcopy(manifest)
    broken["schema_version"] = "1.0"
    with pytest.raises(ManifestValidationError):
        manifest_schema.validate_manifest(broken)

    broken = copy.deepcopy(manifest)
    broken["geoms"][1]["id"] = broken["geoms"][0]["id"]
    with pytest.raises(ManifestValidationError, match="duplicates"):
        manifest_schema.validate_manifest(broken)

    broken = copy.deepcopy(manifest)
    broken["geoms"][1]["mesh"] = "missing_mesh"
    with pytest.raises(ManifestValidationError, match="unknown mesh"):
        manifest_schema.validate_manifest(broken)

    broken = copy.deepcopy(manifest)
    broken["joints"][0]["body"] = "missing_body"
    with pytest.raises(ManifestValidationError, match="unknown id"):
        manifest_schema.validate_manifest(broken)

    broken = copy.deepcopy(manifest)
    broken["counts"]["geoms"] += 1
    with pytest.raises(ManifestValidationError, match="counts.geoms"):
        manifest_schema.validate_manifest(broken)

    broken = copy.deepcopy(manifest)
    broken["extra"] = True
    with pytest.raises(ManifestValidationError, match="unexpected keys"):
        manifest_schema.validate_manifest(broken)

    broken = copy.deepcopy(manifest)
    broken["bodies"][1]["pos"][0] = float("nan")
    with pytest.raises(ManifestValidationError, match="finite numbers"):
        manifest_schema.validate_manifest(broken)

    broken = copy.deepcopy(manifest)
    broken["geoms"][1]["role"] = "hardware"
    with pytest.raises(ManifestValidationError, match="role"):
        manifest_schema.validate_manifest(broken)

    broken = copy.deepcopy(manifest)
    broken["meshes"][0]["workspace_path"] = "wrong/link.stl"
    with pytest.raises(ManifestValidationError, match="workspace_path"):
        manifest_schema.validate_manifest(broken)


def test_profile_validation_and_helpers(tmp_path: Path) -> None:
    files = _write_bundle(tmp_path)
    normalized = profile_schema.load_profile(
        files["robot_profile.json"], available_files=set(files)
    )
    assert normalized["schema_version"] == "1.0"
    assert normalized["protected_parts"] == ["link*"]
    assert normalized["collision_rules"][0] == {
        "body": "base",
        "role": "collision",
        "exactly": 1,
    }
    assert normalized["materials"]["pla"] == {
        "density_kg_m3": 1240.0,
        "infill_factor": 0.35,
    }
    assert normalized["hardware_mass_kg"] == {"servo_body": 0.021}

    # Missing optional keys and schema_version are filled with defaults.
    minimal = profile_schema.validate_profile({})
    assert minimal == {
        "schema_version": "1.0",
        "protected_parts": [],
        "collision_rules": [],
        "variants": [],
        "materials": {},
        "hardware_mass_kg": {},
    }

    invalid_cases: list[tuple[dict[str, Any], str]] = [
        ({"unknown": 1}, "unexpected keys"),
        ({"schema_version": "2.0"}, "schema_version"),
        ({"protected_parts": [""]}, "protected_parts"),
        ({"collision_rules": [{"body": "base"}]}, "must declare"),
        (
            {"collision_rules": [{"body": "base", "exactly": 1, "min": 0}]},
            "cannot combine",
        ),
        ({"collision_rules": [{"body": "base", "exactly": 1, "role": "x"}]}, "role"),
        ({"collision_rules": [{"body": "base", "min": 2, "max": 1}]}, "min must not"),
        ({"variants": [{"id": "a", "root": "../escape.xml"}]}, "segment"),
        (
            {"variants": [{"id": "a", "root": "robot.xml"}, {"id": "a", "root": "robot.xml"}]},
            "duplicates",
        ),
        ({"materials": {"pla": {"density_kg_m3": -1}}}, "density_kg_m3"),
        ({"materials": {"pla": {"density_kg_m3": 1200, "infill_factor": 1.5}}}, "infill_factor"),
        ({"hardware_mass_kg": {"servo": 0}}, "hardware_mass_kg"),
    ]
    for payload, message in invalid_cases:
        with pytest.raises(ProfileValidationError, match=message):
            profile_schema.validate_profile(payload)

    with pytest.raises(ProfileValidationError, match="does not exist"):
        profile_schema.validate_profile(
            {"variants": [{"id": "missing", "root": "missing.xml"}]},
            available_files=set(files),
        )
    with pytest.raises(ProfileValidationError, match="not valid JSON"):
        profile_schema.parse_profile_bytes(b"{not json")
    with pytest.raises(ProfileValidationError, match="duplicate key"):
        profile_schema.parse_profile_bytes(b'{"schema_version": "1.0", "schema_version": "1.0"}')

    manifest, _files, _spec, _model = _build_fixture_manifest(tmp_path)
    profile = dict(normalized)
    assert profile_schema.protected_mesh_ids(profile, manifest) == {"linkmesh"}
    assert profile_schema.check_collision_rules(profile, manifest) == []

    broken_profile = dict(profile)
    broken_profile["collision_rules"] = [
        {"body": "base", "role": "collision", "exactly": 2},
        {"body": "no_such_body", "role": "collision", "exactly": 1},
    ]
    violations = profile_schema.check_collision_rules(broken_profile, manifest)
    assert any("expected exactly 2" in item for item in violations)
    assert any("matches no bodies" in item for item in violations)


def test_workspace_zip_layout_hashes_and_reader(tmp_path: Path) -> None:
    manifest, files, _spec, _model = _build_fixture_manifest(tmp_path)
    profile_bytes = files["robot_profile.json"]
    archive, workspace_doc = workspace_schema.build_workspace_zip(
        manifest=manifest, source_files=files, profile_bytes=profile_bytes
    )
    second_archive, _ = workspace_schema.build_workspace_zip(
        manifest=manifest, source_files=files, profile_bytes=profile_bytes
    )
    assert archive == second_archive, "workspace ZIP must be byte-deterministic"

    entry_paths = [entry["path"] for entry in workspace_doc["entries"]]
    assert entry_paths == [
        "meshes/assets/link.stl",
        "robot_profile.json",
        "scene_manifest.json",
    ]
    assert workspace_doc["revision_id"] == "mrev_test"
    assert workspace_doc["model_id"] == "mdl_test"
    assert workspace_doc["source_hashes"] == manifest["source"]["source_hashes"]
    assert workspace_doc["profile"]["source_path"] == "robot_profile.json"
    assert workspace_doc["profile"]["sha256"] == hashlib.sha256(profile_bytes).hexdigest()

    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        infos = {info.filename: info for info in zf.infolist()}
        assert set(infos) == {
            "workspace.json",
            "scene_manifest.json",
            "robot_profile.json",
            "meshes/assets/link.stl",
        }
        for info in infos.values():
            assert info.date_time == (1980, 1, 1, 0, 0, 0)
            assert info.compress_type == zipfile.ZIP_DEFLATED
        assert zf.read("meshes/assets/link.stl") == files["assets/link.stl"]
        assert zf.read("robot_profile.json") == profile_bytes

    contents = workspace_schema.read_workspace_zip(archive)
    assert contents.manifest == manifest
    assert contents.profile == profile_schema.validate_profile(PROFILE_DICT)
    assert contents.files["meshes/assets/link.stl"] == files["assets/link.stl"]

    # Without a profile the archive has no robot_profile.json.
    manifest_no_profile, files_no_profile, _s, _m = _build_fixture_manifest(
        tmp_path / "no_profile", include_profile=False
    )
    archive_no_profile, doc_no_profile = workspace_schema.build_workspace_zip(
        manifest=manifest_no_profile, source_files=files_no_profile
    )
    assert doc_no_profile["profile"] is None
    assert [entry["path"] for entry in doc_no_profile["entries"]] == [
        "meshes/assets/link.stl",
        "scene_manifest.json",
    ]
    assert workspace_schema.read_workspace_zip(archive_no_profile).profile is None


def test_workspace_zip_reader_rejects_tampering(tmp_path: Path) -> None:
    manifest, files, _spec, _model = _build_fixture_manifest(tmp_path)
    archive, _doc = workspace_schema.build_workspace_zip(
        manifest=manifest, source_files=files, profile_bytes=files["robot_profile.json"]
    )
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        members = {info.filename: zf.read(info) for info in zf.infolist()}

    def _rezip(items: dict[str, bytes]) -> bytes:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for name, payload in items.items():
                zf.writestr(name, payload)
        return buffer.getvalue()

    tampered = dict(members)
    tampered["meshes/assets/link.stl"] = b"changed"
    with pytest.raises(WorkspaceValidationError):
        workspace_schema.read_workspace_zip(_rezip(tampered))

    extra = dict(members)
    extra["unlisted.txt"] = b"x"
    with pytest.raises(WorkspaceValidationError, match="unlisted"):
        workspace_schema.read_workspace_zip(_rezip(extra))

    missing = {name: payload for name, payload in members.items() if name != "workspace.json"}
    with pytest.raises(WorkspaceValidationError, match="workspace.json"):
        workspace_schema.read_workspace_zip(_rezip(missing))

    traversal = dict(members)
    traversal["../escape.txt"] = b"x"
    with pytest.raises(WorkspaceValidationError):
        workspace_schema.read_workspace_zip(_rezip(traversal))

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, payload in members.items():
            if name == "robot_profile.json":
                info = zipfile.ZipInfo(name)
                info.external_attr = 0o120777 << 16
                zf.writestr(info, payload)
            else:
                zf.writestr(name, payload)
    with pytest.raises(WorkspaceValidationError, match="symbolic links"):
        workspace_schema.read_workspace_zip(buffer.getvalue())

    with pytest.raises(WorkspaceValidationError):
        workspace_schema.read_workspace_zip(b"not a zip")

    # Builder-side checks.
    with pytest.raises(WorkspaceValidationError, match="missing from the revision bundle"):
        workspace_schema.build_workspace_zip(
            manifest=manifest,
            source_files={"robot.xml": files["robot.xml"], "robot_profile.json": files["robot_profile.json"]},
            profile_bytes=files["robot_profile.json"],
        )
    with pytest.raises(WorkspaceValidationError, match="profile_bytes must be provided"):
        workspace_schema.build_workspace_zip(manifest=manifest, source_files=files)
    with pytest.raises(WorkspaceValidationError, match="do not match"):
        workspace_schema.build_workspace_zip(
            manifest=manifest,
            source_files=files,
            profile_bytes=files["robot_profile.json"] + b" ",
        )


def test_core_pure_modules_do_not_import_mujoco_or_backend() -> None:
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(TOOLS_DIR)!r}); "
        "import orbit_blender, orbit_blender.manifest, orbit_blender.profile, "
        "orbit_blender.workspace, orbit_blender.paths; "
        "assert 'mujoco' not in sys.modules, 'mujoco imported'; "
        "assert not any(m == 'orbit_backend' or m.startswith('orbit_backend.') "
        "for m in sys.modules), 'backend imported'"
    )
    subprocess.run(
        [sys.executable, "-I", "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )


def _quat_rotate(quat: list[float], vector: list[float]) -> list[float]:
    """Rotate a 3-vector by a wxyz quaternion (pure test-side helper)."""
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


def _quat_conj(quat: list[float]) -> list[float]:
    return [quat[0], -quat[1], -quat[2], -quat[3]]


def _make_tetra_stl() -> bytes:
    v0 = (0.0, 0.0, 0.0)
    v1 = (1.0, 0.0, 0.0)
    v2 = (0.0, 2.0, 0.0)
    v3 = (0.0, 0.0, 3.0)
    tris = [(v0, v1, v2), (v0, v1, v3), (v0, v2, v3), (v1, v2, v3)]
    payload = bytearray(b"orbit-tetra".ljust(80, b"\0"))
    payload += struct.pack("<I", len(tris))
    for a, b, c in tris:
        payload += struct.pack("<12fH", 0, 0, 0, *a, *b, *c, 0)
    return bytes(payload)


def test_unnamed_elements_are_marked_not_patchable(tmp_path: Path) -> None:
    xml = """<mujoco model="unnamed">
      <worldbody>
        <body name="root">
          <inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/>
          <joint name="named_joint" type="hinge" axis="0 0 1"/>
          <geom name="named_geom" type="box" size="0.1 0.1 0.1" contype="1" conaffinity="1"/>
          <body>
            <joint type="hinge" axis="0 1 0"/>
            <geom type="sphere" size="0.05" contype="0" conaffinity="0"/>
          </body>
        </body>
      </worldbody>
    </mujoco>"""
    (tmp_path / "robot.xml").write_text(xml, encoding="utf-8")
    files = {"robot.xml": (tmp_path / "robot.xml").read_bytes()}
    spec = mujoco.MjSpec.from_file(str(tmp_path / "robot.xml"))
    model = spec.compile()
    source = _source_document(files, profile=False)
    manifest = build_scene_manifest(spec, model, source=source, root_mjcf="robot.xml")

    bodies = {item["id"]: item for item in manifest["bodies"]}
    unnamed_body = next(item for item in manifest["bodies"] if item["name"] is None)
    assert unnamed_body["id"].startswith(manifest_schema.UNNAMED_ID_PREFIX + "body_")
    assert unnamed_body["patchable"] is False
    assert bodies["root"]["id"] == "root"
    assert bodies["root"]["patchable"] is True
    assert bodies["world"]["id"] == "world"
    assert bodies["world"]["patchable"] is False

    unnamed_joint = next(item for item in manifest["joints"] if item["name"] is None)
    assert unnamed_joint["id"].startswith(manifest_schema.UNNAMED_ID_PREFIX + "joint_")
    assert unnamed_joint["patchable"] is False
    named_joint = next(item for item in manifest["joints"] if item["name"] == "named_joint")
    assert named_joint["id"] == named_joint["name"]
    assert named_joint["patchable"] is True

    unnamed_geom = next(item for item in manifest["geoms"] if item["name"] is None)
    assert unnamed_geom["id"].startswith(manifest_schema.UNNAMED_ID_PREFIX + "geom_")
    assert unnamed_geom["patchable"] is False
    assert unnamed_geom["body"] == unnamed_body["id"]
    named_geom = next(item for item in manifest["geoms"] if item["name"] == "named_geom")
    assert named_geom["id"] == named_geom["name"]
    assert named_geom["patchable"] is True

    broken = copy.deepcopy(manifest)
    broken_unnamed = next(item for item in broken["geoms"] if item["name"] is None)
    broken_unnamed["patchable"] = True
    with pytest.raises(ManifestValidationError, match="patchable"):
        manifest_schema.validate_manifest(broken)

    broken = copy.deepcopy(manifest)
    broken_named = next(item for item in broken["geoms"] if item["name"] == "named_geom")
    broken_named["id"] = "renamed"
    with pytest.raises(ManifestValidationError, match="id must equal name"):
        manifest_schema.validate_manifest(broken)

    broken = copy.deepcopy(manifest)
    broken_unnamed = next(item for item in broken["geoms"] if item["name"] is None)
    broken_unnamed["id"] = "geom_1"
    with pytest.raises(ManifestValidationError, match="__orbit_unnamed_"):
        manifest_schema.validate_manifest(broken)


@pytest.mark.parametrize(
    ("scale", "refpos", "refquat"),
    [
        ("0.5 -1 2", None, None),
        ("-0.5 1 -2", "0.1 0.2 -0.3", "0.92387953 0.38268343 0 0"),
    ],
)
def test_mesh_scale_and_ref_transform_match_compiled_model(
    tmp_path: Path,
    scale: str,
    refpos: str | None,
    refquat: str | None,
) -> None:
    (tmp_path / "tetra.stl").write_bytes(_make_tetra_stl())
    attrs = f'scale="{scale}"'
    if refpos is not None:
        attrs += f' refpos="{refpos}"'
    if refquat is not None:
        attrs += f' refquat="{refquat}"'
    xml = f"""<mujoco model="refmesh">
      <compiler angle="radian"/>
      <asset>
        <mesh name="tetra" file="tetra.stl" {attrs}/>
      </asset>
      <worldbody>
        <body name="b" pos="0.4 -0.2 0.3" euler="0.2 -0.1 0.5">
          <inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/>
          <geom name="g" type="mesh" mesh="tetra" pos="0.05 -0.02 0.01" quat="0.96592583 0 0.25881905 0"/>
        </body>
      </worldbody>
    </mujoco>"""
    (tmp_path / "robot.xml").write_text(xml, encoding="utf-8")
    files = {
        "robot.xml": (tmp_path / "robot.xml").read_bytes(),
        "tetra.stl": (tmp_path / "tetra.stl").read_bytes(),
    }
    spec = mujoco.MjSpec.from_file(str(tmp_path / "robot.xml"))
    model = spec.compile()
    source = _source_document(files, profile=False)
    manifest = build_scene_manifest(spec, model, source=source, root_mjcf="robot.xml")

    mesh = manifest["meshes"][0]
    assert mesh["scale"] == pytest.approx([float(v) for v in scale.split()])
    assert mesh["ref_pos"] == pytest.approx(
        [float(v) for v in (refpos or "0 0 0").split()]
    )
    expected_refquat = [float(v) for v in (refquat or "1 0 0 0").split()]
    norm = math.sqrt(sum(v * v for v in expected_refquat))
    assert mesh["ref_quat"] == pytest.approx([v / norm for v in expected_refquat])

    body = next(item for item in manifest["bodies"] if item["id"] == "b")
    geom = next(item for item in manifest["geoms"] if item["id"] == "g")
    raw_vertices = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 3.0],
    ]
    inverse_ref = _quat_conj(mesh["ref_quat"])
    predicted_world = []
    for raw in raw_vertices:
        shifted = [raw[i] - mesh["ref_pos"][i] for i in range(3)]
        rotated = _quat_rotate(inverse_ref, shifted)
        scaled = [rotated[i] * mesh["scale"][i] for i in range(3)]
        in_body = [
            geom["pos"][i] + _quat_rotate(geom["quat"], scaled)[i] for i in range(3)
        ]
        predicted_world.append(
            [body["pos"][i] + _quat_rotate(body["quat"], in_body)[i] for i in range(3)]
        )

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    compiled_world = [
        list(data.geom_xpos[0] + data.geom_xmat[0].reshape(3, 3) @ vertex)
        for vertex in model.mesh_vert
    ]
    for predicted in predicted_world:
        nearest = min(
            math.dist(predicted, compiled)
            for compiled in compiled_world
        )
        assert nearest < 1e-4, f"manifest mesh transform diverges from compiled model: {nearest}"

    broken = copy.deepcopy(manifest)
    broken["meshes"][0]["scale"] = [1.0, 0.0, 1.0]
    with pytest.raises(ManifestValidationError, match="non-zero"):
        manifest_schema.validate_manifest(broken)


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


def test_include_subdirectory_mesh_maps_to_bundle_relative_and_no_temp_leak(
    tmp_path: Path,
) -> None:
    link = (FIXTURES / "mesh_bundle" / "assets" / "link.stl").read_bytes()
    manifests = []
    canonical_xmls = []
    for subdir in ("a", "b"):
        root = tmp_path / subdir
        (root / "sub").mkdir(parents=True)
        (root / "robot.xml").write_text(INCLUDE_ROOT_XML, encoding="utf-8")
        (root / "sub" / "parts.xml").write_text(INCLUDE_PARTS_XML, encoding="utf-8")
        (root / "sub" / "local.stl").write_bytes(link)
        files = {
            path.relative_to(root).as_posix(): path.read_bytes()
            for path in sorted(root.rglob("*"))
            if path.is_file()
        }
        spec = mujoco.MjSpec.from_file(str(root / "robot.xml"))
        model = spec.compile()
        source = _source_document(files, profile=False)
        manifest = build_scene_manifest(spec, model, source=source, root_mjcf="robot.xml")
        manifests.append((manifest, files))
        assert manifest["meshes"][0]["source_path"] == "sub/local.stl"
        assert manifest["meshes"][0]["workspace_path"] == "meshes/sub/local.stl"
        canonical_xmls.append(
            canonicalize_compiled_xml(
                spec.to_xml(),
                modelfiledir=str(spec.modelfiledir),
                root_mjcf="robot.xml",
            )
        )

    assert canonical_xmls[0] == canonical_xmls[1]
    assert "sub/local.stl" in canonical_xmls[0]
    for manifest, files in manifests:
        rendered = json.dumps(manifest)
        assert "orbit-mjcf" not in rendered
        assert tmp_path.as_posix() not in rendered
        archive, workspace_doc = workspace_schema.build_workspace_zip(
            manifest=manifest, source_files=files
        )
        contents = workspace_schema.read_workspace_zip(archive)
        assert contents.files["meshes/sub/local.stl"] == link
        for payload in (
            contents.files["workspace.json"],
            contents.files["scene_manifest.json"],
        ):
            assert b"orbit-mjcf" not in payload
            assert str(tmp_path).encode() not in payload
        assert workspace_doc["source_hashes"]["sub/local.stl"] == hashlib.sha256(link).hexdigest()

    with pytest.raises(OrbitBlenderError) as excinfo:
        resolve_absolute_bundle_path(
            "/etc/passwd", modelfiledir="/tmp/secret-orbit-probe/", root_mjcf="robot.xml"
        )
    assert "/etc/passwd" not in str(excinfo.value)
    assert "/tmp/secret-orbit-probe" not in str(excinfo.value)


def test_workspace_writer_avoids_reader_rejected_compression(tmp_path: Path) -> None:
    manifest, files, _spec, _model = _build_fixture_manifest(tmp_path)
    zero_bytes = b"\0" * 300_000
    zero_sha = hashlib.sha256(zero_bytes).hexdigest()
    manifest = copy.deepcopy(manifest)
    manifest["source"]["source_hashes"]["assets/zeros.stl"] = zero_sha
    manifest["meshes"].append(
        {
            "id": "zeros",
            "name": "zeros",
            "source_path": "assets/zeros.stl",
            "workspace_path": "meshes/assets/zeros.stl",
            "scale": [1.0, 1.0, 1.0],
            "ref_pos": [0.0, 0.0, 0.0],
            "ref_quat": [1.0, 0.0, 0.0, 0.0],
        }
    )
    manifest["counts"]["meshes"] += 1
    files = dict(files)
    files["assets/zeros.stl"] = zero_bytes
    archive, _doc = workspace_schema.build_workspace_zip(
        manifest=manifest,
        source_files=files,
        profile_bytes=files["robot_profile.json"],
    )
    contents = workspace_schema.read_workspace_zip(archive)
    assert contents.files["meshes/assets/zeros.stl"] == zero_bytes
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        info = zf.getinfo("meshes/assets/zeros.stl")
        assert info.compress_type == zipfile.ZIP_STORED


def test_huge_integers_and_deep_json_raise_validation_errors(tmp_path: Path) -> None:
    huge_text = b'{"schema_version":"1.0","hardware_mass_kg":{"a":' + b"9" * 5000 + b"}}"
    with pytest.raises(ProfileValidationError):
        profile_schema.parse_profile_bytes(huge_text)
    deep_text = b"[" * 20_000 + b"]" * 20_000
    with pytest.raises(ProfileValidationError, match="nested too deeply"):
        profile_schema.parse_profile_bytes(deep_text)
    with pytest.raises(ProfileValidationError, match="density_kg_m3"):
        profile_schema.validate_profile(
            {"materials": {"pla": {"density_kg_m3": 10**400}}}
        )
    with pytest.raises(ProfileValidationError, match="exactly"):
        profile_schema.validate_profile(
            {"collision_rules": [{"body": "base", "exactly": 10**400}]}
        )

    manifest, files, _spec, _model = _build_fixture_manifest(tmp_path)
    broken = copy.deepcopy(manifest)
    broken["bodies"][1]["pos"][0] = 10**400
    with pytest.raises(ManifestValidationError, match="finite numbers"):
        manifest_schema.validate_manifest(broken)
    broken = copy.deepcopy(manifest)
    broken["counts"]["bodies"] = 10**400
    with pytest.raises(ManifestValidationError, match="counts.bodies"):
        manifest_schema.validate_manifest(broken)

    # Deeply nested JSON inside a workspace archive must be a validation error.
    archive, doc = workspace_schema.build_workspace_zip(
        manifest=manifest,
        source_files=files,
        profile_bytes=files["robot_profile.json"],
    )
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        members = {info.filename: zf.read(info) for info in zf.infolist()}
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        assert json.loads(zf.read("workspace.json")) == doc
    members["workspace.json"] = deep_text
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as zf:
        for name, payload in members.items():
            zf.writestr(name, payload)
    with pytest.raises(WorkspaceValidationError, match="nested too deeply"):
        workspace_schema.read_workspace_zip(buffer.getvalue())

    # And a deeply nested embedded manifest is rejected after hash verification.
    deep_manifest = deep_text
    members = {name: payload for name, payload in members.items() if name != "workspace.json"}
    members["scene_manifest.json"] = deep_manifest
    updated_doc = copy.deepcopy(doc)
    updated_doc["manifest"] = {
        "path": "scene_manifest.json",
        "sha256": hashlib.sha256(deep_manifest).hexdigest(),
        "size_bytes": len(deep_manifest),
    }
    for entry in updated_doc["entries"]:
        if entry["path"] == "scene_manifest.json":
            entry["sha256"] = hashlib.sha256(deep_manifest).hexdigest()
            entry["size_bytes"] = len(deep_manifest)
    members["workspace.json"] = json.dumps(updated_doc).encode("utf-8")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as zf:
        for name, payload in members.items():
            zf.writestr(name, payload)
    with pytest.raises(WorkspaceValidationError, match="nested too deeply"):
        workspace_schema.read_workspace_zip(buffer.getvalue())

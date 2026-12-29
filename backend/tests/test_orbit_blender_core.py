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
    ProfileValidationError,
    WorkspaceValidationError,
)
from orbit_blender.mjcf import build_scene_manifest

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
        }
    ]

    sites = {item["id"]: item for item in manifest["sites"]}
    assert sites["tip"]["body"] == "arm2"
    assert sites["tip"]["pos"] == pytest.approx([0.0, 0.0, 0.2])
    assert sites["tip"]["quat"] == pytest.approx(
        [math.cos(HALF_PI / 2), 0.0, 0.0, math.sin(HALF_PI / 2)], abs=1e-9
    )
    assert sites["tip"]["type"] == "sphere"

    cameras = {item["id"]: item for item in manifest["cameras"]}
    assert cameras["cam2"]["body"] == "arm2"
    assert cameras["cam2"]["quat"] == pytest.approx(
        [math.cos(HALF_PI / 2), 0.0, 0.0, math.sin(HALF_PI / 2)], abs=1e-9
    )
    assert cameras["cam2"]["fovy"] == pytest.approx(60.0)
    assert cameras["cam2"]["mode"] == "fixed"
    assert cameras["cam_track"]["mode"] == "trackcom"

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

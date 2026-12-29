"""Scene manifest v2 schema: constants, geom classification and validation.

Manifest v2 is the contract between the ORBIT backend, the Blender add-on and
geometry-patch write-back. See ``docs/architecture/blender-workspace-schema.md``
for the full field-by-field specification. This module is pure standard
library so Blender can use it without MuJoCo or backend imports.
"""

from __future__ import annotations

import math
import re
from typing import Any

from .errors import ManifestValidationError
from .paths import is_safe_relative_path, normalize_relative_path

MANIFEST_SCHEMA_VERSION = "2.0"
MANIFEST_KIND = "orbit.scene_manifest"
LENGTH_UNIT = "m"
ANGLE_UNIT = "rad"
MASS_UNIT = "kg"
INERTIA_UNIT = "kg*m^2"
QUATERNION_ORDER = "wxyz"
PROFILE_WORKSPACE_PATH = "robot_profile.json"
MESH_WORKSPACE_PREFIX = "meshes/"
UNNAMED_ID_PREFIX = "__orbit_unnamed_"

GEOM_ROLES = ("visual", "collision", "self_collision_only")
GEOM_TYPES = (
    "plane",
    "hfield",
    "sphere",
    "capsule",
    "ellipsoid",
    "cylinder",
    "box",
    "mesh",
    "sdf",
)
JOINT_TYPES = ("free", "ball", "slide", "hinge")
CAMERA_MODES = ("fixed", "track", "trackcom", "targetbody", "targetbodycom")

_HEX64 = re.compile(r"^[0-9a-f]{64}$")

_TOP_LEVEL_KEYS = {
    "schema_version",
    "kind",
    "length_unit",
    "angle_unit",
    "mass_unit",
    "inertia_unit",
    "quaternion_order",
    "source",
    "counts",
    "materials",
    "meshes",
    "bodies",
    "joints",
    "geoms",
    "sites",
    "cameras",
}
_SOURCE_KEYS = {
    "project_id",
    "model_id",
    "model_name",
    "revision_id",
    "revision_number",
    "parent_revision_id",
    "content_sha256",
    "compiled_mjcf_sha256",
    "source_bundle_artifact_id",
    "source_bundle_sha256",
    "root_mjcf",
    "root_mjcf_sha256",
    "profile",
    "source_hashes",
}
_PROFILE_REF_KEYS = {"path", "source_path", "sha256"}
_COUNT_KEYS = {
    "bodies",
    "joints",
    "geoms",
    "visual_geoms",
    "collision_geoms",
    "self_collision_only_geoms",
    "sites",
    "cameras",
    "meshes",
    "materials",
}
_MATERIAL_KEYS = {"id", "name", "rgba"}
_MESH_KEYS = {"id", "name", "source_path", "workspace_path", "scale", "ref_pos", "ref_quat"}
_BODY_KEYS = {"id", "name", "parent", "pos", "quat", "mjcf_class", "inertial", "patchable"}
_INERTIAL_KEYS = {"pos", "quat", "mass", "inertia", "explicit"}
_JOINT_KEYS = {
    "id",
    "name",
    "body",
    "type",
    "axis",
    "pos",
    "range",
    "limited",
    "ref",
    "damping",
    "mjcf_class",
    "patchable",
}
_GEOM_KEYS = {
    "id",
    "name",
    "body",
    "type",
    "role",
    "size",
    "pos",
    "quat",
    "rgba",
    "material",
    "mesh",
    "scale",
    "group",
    "contype",
    "conaffinity",
    "mjcf_class",
    "patchable",
}
_SITE_KEYS = {
    "id",
    "name",
    "body",
    "type",
    "pos",
    "quat",
    "size",
    "rgba",
    "material",
    "group",
    "patchable",
}
_CAMERA_KEYS = {"id", "name", "body", "pos", "quat", "fovy", "mode", "target_body", "patchable"}


def classify_geom_role(contype: int, conaffinity: int) -> str:
    """Classify a geom's collision role from its compiled contact masks.

    * ``visual``: ``contype == 0`` and ``conaffinity == 0`` (never participates
      in contacts; the standard MuJoCo visual-geom convention).
    * ``self_collision_only``: a collision geom whose mask has no bit 0
      (``contype == conaffinity`` and ``(contype & 1) == 0``), so it cannot
      collide with default-configured geoms such as the world plane
      (``contype=1 conaffinity=1``) and only collides within its own mask.
    * ``collision``: every other contacting geom.
    """
    ct = int(contype)
    ca = int(conaffinity)
    if ct == 0 and ca == 0:
        return "visual"
    if ct == ca and (ct & 1) == 0:
        return "self_collision_only"
    return "collision"


def manifest_counts(
    *,
    materials: list[Any],
    meshes: list[Any],
    bodies: list[Any],
    joints: list[Any],
    geoms: list[Any],
    sites: list[Any],
    cameras: list[Any],
) -> dict[str, int]:
    roles = [item.get("role") for item in geoms if isinstance(item, dict)]
    return {
        "bodies": len(bodies),
        "joints": len(joints),
        "geoms": len(geoms),
        "visual_geoms": roles.count("visual"),
        "collision_geoms": roles.count("collision"),
        "self_collision_only_geoms": roles.count("self_collision_only"),
        "sites": len(sites),
        "cameras": len(cameras),
        "meshes": len(meshes),
        "materials": len(materials),
    }


def validate_manifest(manifest: Any) -> None:
    """Raise :class:`ManifestValidationError` when ``manifest`` violates v2."""
    problems: list[str] = []
    if not isinstance(manifest, dict):
        raise ManifestValidationError("manifest must be a JSON object")
    _check_keys(manifest, "manifest", _TOP_LEVEL_KEYS, problems)
    _expect_equal(manifest.get("schema_version"), MANIFEST_SCHEMA_VERSION, "manifest.schema_version", problems)
    _expect_equal(manifest.get("kind"), MANIFEST_KIND, "manifest.kind", problems)
    _expect_equal(manifest.get("length_unit"), LENGTH_UNIT, "manifest.length_unit", problems)
    _expect_equal(manifest.get("angle_unit"), ANGLE_UNIT, "manifest.angle_unit", problems)
    _expect_equal(manifest.get("mass_unit"), MASS_UNIT, "manifest.mass_unit", problems)
    _expect_equal(manifest.get("inertia_unit"), INERTIA_UNIT, "manifest.inertia_unit", problems)
    _expect_equal(manifest.get("quaternion_order"), QUATERNION_ORDER, "manifest.quaternion_order", problems)

    source_hashes = _validate_source(manifest.get("source"), problems)

    materials = _validate_list(manifest, "materials", _MATERIAL_KEYS, problems)
    material_ids = _collect_ids(materials, "materials", problems)
    for index, item in enumerate(materials):
        where = f"materials[{index}]"
        _check_vec(item, "rgba", 4, where, problems)
        _check_optional_str(item, "name", where, problems)

    meshes = _validate_list(manifest, "meshes", _MESH_KEYS, problems)
    mesh_ids = _collect_ids(meshes, "meshes", problems)
    for index, item in enumerate(meshes):
        where = f"meshes[{index}]"
        _check_optional_str(item, "name", where, problems)
        _check_vec(item, "scale", 3, where, problems, nonzero=True)
        _check_vec(item, "ref_pos", 3, where, problems)
        _check_quat(item, where, problems, key="ref_quat")
        source_path = item.get("source_path")
        workspace_path = item.get("workspace_path")
        if source_path is None:
            if workspace_path is not None:
                problems.append(f"{where}.workspace_path must be null when source_path is null")
        else:
            if not _is_valid_relpath(source_path):
                problems.append(f"{where}.source_path is not a safe relative path: {source_path!r}")
            elif source_hashes is not None and source_path not in source_hashes:
                problems.append(f"{where}.source_path is not covered by source.source_hashes: {source_path}")
            expected_ws = f"{MESH_WORKSPACE_PREFIX}{source_path}"
            if workspace_path != expected_ws:
                problems.append(
                    f"{where}.workspace_path must be {expected_ws!r} when source_path is {source_path!r}"
                )

    bodies = _validate_list(manifest, "bodies", _BODY_KEYS, problems)
    body_ids = _collect_ids(bodies, "bodies", problems)
    _validate_bodies(bodies, body_ids, problems)

    joints = _validate_list(manifest, "joints", _JOINT_KEYS, problems)
    _collect_ids(joints, "joints", problems)
    for index, item in enumerate(joints):
        where = f"joints[{index}]"
        _check_optional_str(item, "name", where, problems)
        _check_ref(item, "body", body_ids, where, problems)
        _check_enum(item, "type", JOINT_TYPES, where, problems)
        _check_vec(item, "axis", 3, where, problems)
        _check_vec(item, "pos", 3, where, problems)
        _check_vec(item, "range", 2, where, problems)
        _check_bool(item, "limited", where, problems)
        if "ref" in item and item["ref"] is not None:
            _check_number(item["ref"], f"{where}.ref", problems)
        _check_number(item["damping"] if "damping" in item else None, f"{where}.damping", problems)
        _check_optional_str(item, "mjcf_class", where, problems)
        _check_identity(item, where, problems)

    geoms = _validate_list(manifest, "geoms", _GEOM_KEYS, problems)
    _collect_ids(geoms, "geoms", problems)
    for index, item in enumerate(geoms):
        where = f"geoms[{index}]"
        _check_optional_str(item, "name", where, problems)
        _check_ref(item, "body", body_ids, where, problems)
        _check_enum(item, "type", GEOM_TYPES, where, problems)
        _check_enum(item, "role", GEOM_ROLES, where, problems)
        _check_vec(item, "size", 3, where, problems)
        _check_vec(item, "pos", 3, where, problems)
        _check_quat(item, where, problems)
        _check_vec(item, "rgba", 4, where, problems)
        _check_vec(item, "scale", 3, where, problems, nonzero=True)
        _check_nonneg_int(item, "group", where, problems)
        _check_nonneg_int(item, "contype", where, problems)
        _check_nonneg_int(item, "conaffinity", where, problems)
        _check_optional_str(item, "mjcf_class", where, problems)
        _check_identity(item, where, problems)
        material = item.get("material")
        if material is not None and material not in material_ids:
            problems.append(f"{where}.material references unknown material {material!r}")
        mesh = item.get("mesh")
        if mesh is not None and mesh not in mesh_ids:
            problems.append(f"{where}.mesh references unknown mesh {mesh!r}")
        geom_type = item.get("type")
        if geom_type == "mesh" and mesh is None:
            problems.append(f"{where}.mesh is required when type is 'mesh'")
        if geom_type != "mesh" and mesh is not None:
            problems.append(f"{where}.mesh must be null when type is {geom_type!r}")

    sites = _validate_list(manifest, "sites", _SITE_KEYS, problems)
    _collect_ids(sites, "sites", problems)
    for index, item in enumerate(sites):
        where = f"sites[{index}]"
        _check_optional_str(item, "name", where, problems)
        _check_ref(item, "body", body_ids, where, problems)
        _check_enum(item, "type", GEOM_TYPES, where, problems)
        _check_vec(item, "pos", 3, where, problems)
        _check_quat(item, where, problems)
        _check_vec(item, "size", 3, where, problems)
        _check_vec(item, "rgba", 4, where, problems)
        _check_nonneg_int(item, "group", where, problems)
        _check_identity(item, where, problems)
        material = item.get("material")
        if material is not None and material not in material_ids:
            problems.append(f"{where}.material references unknown material {material!r}")

    cameras = _validate_list(manifest, "cameras", _CAMERA_KEYS, problems)
    _collect_ids(cameras, "cameras", problems)
    for index, item in enumerate(cameras):
        where = f"cameras[{index}]"
        _check_optional_str(item, "name", where, problems)
        _check_ref(item, "body", body_ids, where, problems)
        _check_vec(item, "pos", 3, where, problems)
        _check_quat(item, where, problems)
        _check_number(item["fovy"] if "fovy" in item else None, f"{where}.fovy", problems)
        _check_enum(item, "mode", CAMERA_MODES, where, problems)
        _check_identity(item, where, problems)
        target = item.get("target_body")
        if target is not None and target not in body_ids:
            problems.append(f"{where}.target_body references unknown body {target!r}")

    expected_counts = manifest_counts(
        materials=materials,
        meshes=meshes,
        bodies=bodies,
        joints=joints,
        geoms=geoms,
        sites=sites,
        cameras=cameras,
    )
    counts = manifest.get("counts")
    if not isinstance(counts, dict):
        problems.append("manifest.counts must be an object")
    else:
        _check_keys(counts, "manifest.counts", _COUNT_KEYS, problems)
        for key in sorted(_COUNT_KEYS):
            value = counts.get(key)
            if not _is_int(value) or value < 0:
                problems.append(f"manifest.counts.{key} must be a non-negative integer")
            elif value != expected_counts[key]:
                problems.append(
                    f"manifest.counts.{key} is {value}, expected {expected_counts[key]}"
                )

    if problems:
        raise ManifestValidationError("invalid scene manifest v2", problems=problems)


def _validate_source(source: Any, problems: list[str]) -> dict[str, str] | None:
    if not isinstance(source, dict):
        problems.append("manifest.source must be an object")
        return None
    _check_keys(source, "manifest.source", _SOURCE_KEYS, problems)
    for key in ("project_id", "model_id", "model_name", "revision_id"):
        _check_nonempty_str(source.get(key), f"manifest.source.{key}", problems)
    revision_number = source.get("revision_number")
    if not _is_int(revision_number) or revision_number < 1:
        problems.append("manifest.source.revision_number must be an integer >= 1")
    parent = source.get("parent_revision_id")
    if parent is not None and not _is_nonempty_str(parent):
        problems.append("manifest.source.parent_revision_id must be a non-empty string or null")
    for key in ("content_sha256", "compiled_mjcf_sha256", "source_bundle_sha256", "root_mjcf_sha256"):
        _check_hex64(source.get(key), f"manifest.source.{key}", problems)
    bundle_id = source.get("source_bundle_artifact_id")
    if bundle_id is not None and not _is_nonempty_str(bundle_id):
        problems.append("manifest.source.source_bundle_artifact_id must be a non-empty string or null")
    root_mjcf = source.get("root_mjcf")
    if not _is_valid_relpath(root_mjcf):
        problems.append(f"manifest.source.root_mjcf is not a safe relative path: {root_mjcf!r}")

    raw_hashes = source.get("source_hashes")
    source_hashes: dict[str, str] | None = None
    if not isinstance(raw_hashes, dict) or not raw_hashes:
        problems.append("manifest.source.source_hashes must be a non-empty object")
    else:
        source_hashes = {}
        for path, digest in raw_hashes.items():
            if not isinstance(path, str) or not _is_valid_relpath(path):
                problems.append(f"manifest.source.source_hashes has an unsafe path: {path!r}")
                continue
            if not isinstance(digest, str) or not _HEX64.fullmatch(digest):
                problems.append(f"manifest.source.source_hashes[{path!r}] must be a lowercase sha256 hex digest")
                continue
            source_hashes[path] = digest
        if isinstance(root_mjcf, str) and root_mjcf not in source_hashes:
            problems.append("manifest.source.root_mjcf is missing from source_hashes")
        elif source_hashes.get(root_mjcf) != source.get("root_mjcf_sha256"):
            problems.append("manifest.source.root_mjcf_sha256 does not match source_hashes[root_mjcf]")

    profile = source.get("profile")
    if profile is not None:
        if not isinstance(profile, dict):
            problems.append("manifest.source.profile must be an object or null")
        else:
            _check_keys(profile, "manifest.source.profile", _PROFILE_REF_KEYS, problems)
            if profile.get("path") != PROFILE_WORKSPACE_PATH:
                problems.append(f"manifest.source.profile.path must be {PROFILE_WORKSPACE_PATH!r}")
            source_path = profile.get("source_path")
            if not _is_valid_relpath(source_path):
                problems.append("manifest.source.profile.source_path must be a safe relative path")
            elif source_hashes is not None:
                if source_path not in source_hashes:
                    problems.append("manifest.source.profile.source_path is missing from source_hashes")
                elif source_hashes[source_path] != profile.get("sha256"):
                    problems.append("manifest.source.profile.sha256 does not match source_hashes entry")
            _check_hex64(profile.get("sha256"), "manifest.source.profile.sha256", problems)
    return source_hashes


def _validate_bodies(bodies: list[dict[str, Any]], body_ids: set[str], problems: list[str]) -> None:
    if "world" not in body_ids:
        problems.append("manifest.bodies must contain the world body with id 'world'")
    world_entries = [item for item in bodies if item.get("id") == "world"]
    if len(world_entries) == 1:
        if world_entries[0].get("parent") is not None:
            problems.append("world body must have parent null")
        if world_entries[0].get("inertial") is not None:
            problems.append("world body must have inertial null")
    for index, item in enumerate(bodies):
        where = f"bodies[{index}]"
        _check_optional_str(item, "name", where, problems)
        _check_vec(item, "pos", 3, where, problems)
        _check_quat(item, where, problems)
        _check_optional_str(item, "mjcf_class", where, problems)
        _check_identity(item, where, problems, named_unpatchable=("world",))
        inertial = item.get("inertial")
        if item.get("id") == "world":
            continue
        parent = item.get("parent")
        if parent is None:
            problems.append(f"{where}.parent must not be null for non-world body")
        elif parent not in body_ids:
            problems.append(f"{where}.parent references unknown body {parent!r}")
        elif parent == item.get("id"):
            problems.append(f"{where}.parent must not reference itself")
        if not isinstance(inertial, dict):
            problems.append(f"{where}.inertial must be an object for non-world bodies")
            continue
        _check_keys(inertial, f"{where}.inertial", _INERTIAL_KEYS, problems)
        _check_vec(inertial, "pos", 3, f"{where}.inertial", problems)
        _check_quat(inertial, f"{where}.inertial", problems)
        mass = inertial.get("mass")
        if not _is_number(mass) or mass < 0:
            problems.append(f"{where}.inertial.mass must be a non-negative number")
        _check_vec(inertial, "inertia", 3, f"{where}.inertial", problems)
        inertia = inertial.get("inertia")
        if isinstance(inertia, list) and all(_is_number(v) for v in inertia):
            if any(v < 0 for v in inertia):
                problems.append(f"{where}.inertial.inertia components must be non-negative")
        if not isinstance(inertial.get("explicit"), bool):
            problems.append(f"{where}.inertial.explicit must be a boolean")

    parent_by_id = {
        item.get("id"): item.get("parent")
        for item in bodies
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    }
    for body_id in parent_by_id:
        seen: set[str] = set()
        current: str | None = body_id
        while current is not None:
            if current in seen:
                problems.append(f"body parent cycle detected at {body_id!r}")
                break
            seen.add(current)
            current = parent_by_id.get(current)
            if current is not None and current not in body_ids:
                break


def _validate_list(
    manifest: dict[str, Any],
    key: str,
    expected_keys: set[str],
    problems: list[str],
) -> list[dict[str, Any]]:
    value = manifest.get(key)
    if not isinstance(value, list):
        problems.append(f"manifest.{key} must be a list")
        return []
    result: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        where = f"{key}[{index}]"
        if not isinstance(item, dict):
            problems.append(f"{where} must be an object")
            continue
        _check_keys(item, where, expected_keys, problems)
        _check_nonempty_str(item.get("id"), f"{where}.id", problems)
        result.append(item)
    return result


def _collect_ids(items: list[dict[str, Any]], kind: str, problems: list[str]) -> set[str]:
    seen: set[str] = set()
    for index, item in enumerate(items):
        item_id = item.get("id")
        if not isinstance(item_id, str) or not item_id:
            continue
        if item_id in seen:
            problems.append(f"{kind}[{index}].id duplicates {item_id!r}")
        seen.add(item_id)
    return seen


def _check_keys(obj: dict[str, Any], where: str, expected: set[str], problems: list[str]) -> None:
    actual = set(obj)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        problems.append(f"{where} is missing keys: {', '.join(missing)}")
    if extra:
        problems.append(f"{where} has unexpected keys: {', '.join(extra)}")


def _check_ref(
    obj: dict[str, Any], key: str, valid_ids: set[str], where: str, problems: list[str]
) -> None:
    value = obj.get(key)
    if not isinstance(value, str) or not value:
        problems.append(f"{where}.{key} must be a non-empty string")
    elif value not in valid_ids:
        problems.append(f"{where}.{key} references unknown id {value!r}")


def _check_enum(obj: dict[str, Any], key: str, allowed: tuple[str, ...], where: str, problems: list[str]) -> None:
    value = obj.get(key)
    if value not in allowed:
        problems.append(f"{where}.{key} must be one of {', '.join(allowed)}; got {value!r}")


def _check_vec(
    obj: dict[str, Any],
    key: str,
    length: int,
    where: str,
    problems: list[str],
    *,
    nonzero: bool = False,
) -> None:
    value = obj.get(key)
    if not isinstance(value, list) or len(value) != length:
        problems.append(f"{where}.{key} must be a list of {length} numbers")
        return
    if not all(_is_number(item) for item in value):
        problems.append(f"{where}.{key} must contain only finite numbers")
        return
    if nonzero and any(item == 0 for item in value):
        problems.append(f"{where}.{key} components must be non-zero")


def _check_quat(
    obj: dict[str, Any], where: str, problems: list[str], *, key: str = "quat"
) -> None:
    _check_vec(obj, key, 4, where, problems)
    value = obj.get(key)
    if isinstance(value, list) and len(value) == 4 and all(_is_number(v) for v in value):
        norm = math.sqrt(sum(float(v) * float(v) for v in value))
        if norm < 1e-9:
            problems.append(f"{where}.{key} must be a non-zero quaternion")


def _check_number(value: Any, where: str, problems: list[str]) -> None:
    if not _is_number(value):
        problems.append(f"{where} must be a finite number")


def _check_nonneg_int(obj: dict[str, Any], key: str, where: str, problems: list[str]) -> None:
    value = obj.get(key)
    if not _is_int(value) or value < 0:
        problems.append(f"{where}.{key} must be a non-negative integer")


def _check_bool(obj: dict[str, Any], key: str, where: str, problems: list[str]) -> None:
    if not isinstance(obj.get(key), bool):
        problems.append(f"{where}.{key} must be a boolean")


def _check_nonempty_str(value: Any, where: str, problems: list[str]) -> None:
    if not isinstance(value, str) or not value:
        problems.append(f"{where} must be a non-empty string")


def _check_optional_str(obj: dict[str, Any], key: str, where: str, problems: list[str]) -> None:
    if key not in obj:
        problems.append(f"{where} is missing key {key}")
        return
    value = obj[key]
    if value is not None and (not isinstance(value, str) or not value):
        problems.append(f"{where}.{key} must be a non-empty string or null")


def _check_hex64(value: Any, where: str, problems: list[str]) -> None:
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        problems.append(f"{where} must be a lowercase sha256 hex digest")


def _expect_equal(value: Any, expected: str, where: str, problems: list[str]) -> None:
    if value != expected:
        problems.append(f"{where} must be {expected!r}; got {value!r}")


_MAX_SAFE_INT = 1 << 53


def _is_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def _is_int(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and -_MAX_SAFE_INT <= value <= _MAX_SAFE_INT
    )


def _check_identity(
    obj: dict[str, Any],
    where: str,
    problems: list[str],
    *,
    named_unpatchable: tuple[str, ...] = (),
) -> None:
    element_id = obj.get("id")
    name = obj.get("name")
    patchable = obj.get("patchable")
    if not isinstance(patchable, bool):
        problems.append(f"{where}.patchable must be a boolean")
        return
    if name is None:
        if not isinstance(element_id, str) or not element_id.startswith(UNNAMED_ID_PREFIX):
            problems.append(
                f"{where}.id must start with {UNNAMED_ID_PREFIX!r} when name is null"
            )
        if patchable:
            problems.append(f"{where}.patchable must be false for unnamed elements")
    else:
        if isinstance(element_id, str) and element_id != name:
            problems.append(f"{where}.id must equal name ({name!r}) for named elements")
        expected = element_id not in named_unpatchable
        if patchable is not expected:
            problems.append(f"{where}.patchable must be {expected} for {element_id!r}")


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _is_valid_relpath(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        normalize_relative_path(value)
    except Exception:  # noqa: BLE001 - OrbitBlenderError only
        return False
    return is_safe_relative_path(value)

"""Shared geometry-patch specification, STL validation and XML write-back.

This module is pure standard library (no ``mujoco`` and no backend imports) so
the Blender add-on (PET-188) and the backend validate the exact same
``replacement_spec.json`` and safely patch MJCF XML in place while preserving
comments and unrelated structure.

The normative format is documented in
``docs/architecture/blender-geometry-patch.md``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import xml.etree.ElementTree as ET
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from .errors import (
    OrbitBlenderError,
    PatchStaleError,
    PatchValidationError,
)
from .manifest import GEOM_TYPES, UNNAMED_ID_PREFIX, validate_manifest
from .paths import normalize_relative_path, resolve_reference_path
from .profile import is_protected_mesh, validate_profile

PATCH_SPEC_FILENAME = "replacement_spec.json"
PATCH_MESH_PREFIX = "meshes/"
PATCH_SPEC_SCHEMA_VERSION = "1.0"
PATCH_SPEC_KIND = "orbit.replacement_spec"

MAX_SPEC_BYTES = 1024 * 1024
MAX_JSON_DEPTH = 24
MAX_PATCH_MESH_FILES = 64
MAX_PATCH_MESH_BYTES = 16 * 1024 * 1024
MAX_PATCH_TOTAL_MESH_BYTES = 64 * 1024 * 1024
MAX_STL_TRIANGLES = 200_000
MAX_MESH_COORD_M = 1000.0
MAX_PATCH_OBJECTS_PER_KIND = 256
MAX_NAME_LENGTH = 200
MAX_SOURCE_HASHES = 4096
MAX_SAFE_INT = 1 << 53
MAX_MASK_INT = (1 << 30) - 1

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_DTD_ENTITY = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_XML_DECLARATION = re.compile(r"^\ufeff?\s*(<\?xml[^?]*\?>)", re.IGNORECASE)
_GEOM_ORIENTATION_ATTRS = ("euler", "axisangle", "xyaxes", "zaxis", "fromto")
_POSE_ATTRS = _GEOM_ORIENTATION_ATTRS + ("refpos", "refquat")

_TOP_LEVEL_KEYS = {
    "schema_version",
    "kind",
    "revision_id",
    "source_hashes",
    "root_mjcf_sha256",
    "content_sha256",
    "meshes",
    "geoms",
    "sites",
}
_MESH_REPLACE_KEYS = {"action", "source_path", "geoms", "all_users"}
_MESH_REPLACE_REQUIRED = {"action", "source_path"}
_MESH_ADD_KEYS = {"action", "name", "source_path"}
_GEOM_UPDATE_OPTIONAL = {
    "pos",
    "quat",
    "size",
    "rgba",
    "material",
    "mesh",
    "contype",
    "conaffinity",
    "group",
    "class",
}
_GEOM_ADD_OPTIONAL = _GEOM_UPDATE_OPTIONAL | {"mesh"}
_GEOM_ADD_KEYS = {"action", "name", "body", "type"} | _GEOM_ADD_OPTIONAL
_SITE_UPDATE_OPTIONAL = {"type", "pos", "quat", "size", "rgba", "material", "group"}
_SITE_ADD_OPTIONAL = _SITE_UPDATE_OPTIONAL
_SITE_ADD_KEYS = {"action", "name", "body"} | _SITE_ADD_OPTIONAL
_DIFF_SNAPSHOT_ATTRS = (
    "name",
    "type",
    "pos",
    "quat",
    "size",
    "rgba",
    "material",
    "mesh",
    "class",
    "contype",
    "conaffinity",
    "group",
    "euler",
    "axisangle",
    "xyaxes",
    "zaxis",
    "fromto",
    "refpos",
    "refquat",
    "scale",
    "file",
)


# ---------------------------------------------------------------------------
# Hardened JSON parsing and primitive validation
# ---------------------------------------------------------------------------


def parse_replacement_spec(data: bytes | str) -> dict[str, Any]:
    """Parse and structurally validate ``replacement_spec.json`` bytes/text.

    Rejects oversized input, non-UTF-8, duplicate object keys, NaN/Infinity,
    floats beyond the safe range, deeply nested JSON and huge integers.
    """
    if isinstance(data, (bytes, bytearray)):
        if len(data) > MAX_SPEC_BYTES:
            raise PatchValidationError(
                f"{PATCH_SPEC_FILENAME} exceeds {MAX_SPEC_BYTES} bytes"
            )
        try:
            text = bytes(data).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise PatchValidationError(f"{PATCH_SPEC_FILENAME} is not valid UTF-8") from exc
    elif isinstance(data, str):
        if len(data.encode("utf-8")) > MAX_SPEC_BYTES:
            raise PatchValidationError(
                f"{PATCH_SPEC_FILENAME} exceeds {MAX_SPEC_BYTES} bytes"
            )
        text = data
    else:
        raise PatchValidationError(f"{PATCH_SPEC_FILENAME} must be UTF-8 JSON")
    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_non_finite_constant,
        )
    except OrbitBlenderError:
        raise
    except RecursionError as exc:
        raise PatchValidationError(f"{PATCH_SPEC_FILENAME} is nested too deeply") from exc
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise PatchValidationError(
            f"{PATCH_SPEC_FILENAME} is not valid JSON: {exc}"
        ) from exc
    _check_json_shape(parsed, depth=0)
    return validate_replacement_spec(parsed)


def validate_replacement_spec(
    spec: Any,
    *,
    manifest: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
    available_mesh_files: Collection[str] | None = None,
    existing_files: Collection[str] | None = None,
) -> dict[str, Any]:
    """Validate a replacement spec and return its normalized copy.

    When ``manifest`` is supplied, staleness binding and patchability rules are
    checked against it. ``profile`` enables ``protected_parts`` checks.
    """
    problems: list[str] = []
    if not isinstance(spec, dict):
        raise PatchValidationError("replacement spec must be a JSON object")
    _check_keys(spec, "spec", _TOP_LEVEL_KEYS, required={"schema_version", "kind", "revision_id"}, problems=problems)
    if spec.get("schema_version") != PATCH_SPEC_SCHEMA_VERSION:
        problems.append(
            f"spec.schema_version must be {PATCH_SPEC_SCHEMA_VERSION!r}; got {spec.get('schema_version')!r}"
        )
    if spec.get("kind") != PATCH_SPEC_KIND:
        problems.append(f"spec.kind must be {PATCH_SPEC_KIND!r}; got {spec.get('kind')!r}")
    revision_id = spec.get("revision_id")
    if not _is_name_like(revision_id):
        problems.append("spec.revision_id must be a non-empty string of at most 200 characters")

    source_hashes = spec.get("source_hashes")
    if "source_hashes" in spec:
        if not isinstance(source_hashes, dict) or not source_hashes:
            problems.append("spec.source_hashes must be a non-empty object when present")
        elif len(source_hashes) > MAX_SOURCE_HASHES:
            problems.append(f"spec.source_hashes must contain at most {MAX_SOURCE_HASHES} entries")
        else:
            for path, digest in source_hashes.items():
                if not _is_safe_relpath(path):
                    problems.append(f"spec.source_hashes has an unsafe path: {path!r}")
                if not _is_hex64(digest):
                    problems.append(
                        f"spec.source_hashes[{path!r}] must be a lowercase sha256 hex digest"
                    )
    has_root_hash = "root_mjcf_sha256" in spec
    has_content_hash = "content_sha256" in spec
    if "root_mjcf_sha256" in spec and not _is_hex64(spec.get("root_mjcf_sha256")):
        problems.append("spec.root_mjcf_sha256 must be a lowercase sha256 hex digest")
    if "content_sha256" in spec and not _is_hex64(spec.get("content_sha256")):
        problems.append("spec.content_sha256 must be a lowercase sha256 hex digest")
    if "source_hashes" not in spec and not (has_root_hash and has_content_hash):
        problems.append(
            "spec must bind to the workspace via source_hashes or both root_mjcf_sha256 and content_sha256"
        )

    meshes = _validate_spec_meshes(spec.get("meshes", []), problems)
    geoms = _validate_spec_geoms(spec.get("geoms", []), problems)
    sites = _validate_spec_sites(spec.get("sites", []), problems)
    if not meshes and not geoms and not sites:
        problems.append("spec must contain at least one mesh, geom or site operation")
    if (
        len(meshes) > MAX_PATCH_OBJECTS_PER_KIND
        or len(geoms) > MAX_PATCH_OBJECTS_PER_KIND
        or len(sites) > MAX_PATCH_OBJECTS_PER_KIND
    ):
        problems.append(
            f"spec may contain at most {MAX_PATCH_OBJECTS_PER_KIND} operations per kind"
        )

    if problems:
        raise PatchValidationError("invalid replacement spec", problems=problems)

    normalized: dict[str, Any] = {
        "schema_version": PATCH_SPEC_SCHEMA_VERSION,
        "kind": PATCH_SPEC_KIND,
        "revision_id": revision_id,
        "meshes": meshes,
        "geoms": geoms,
        "sites": sites,
    }
    if "source_hashes" in spec:
        normalized["source_hashes"] = dict(source_hashes)
    if has_root_hash:
        normalized["root_mjcf_sha256"] = spec["root_mjcf_sha256"]
    if has_content_hash:
        normalized["content_sha256"] = spec["content_sha256"]

    if manifest is not None:
        validate_patch_against_manifest(
            normalized,
            manifest,
            profile=profile,
            available_mesh_files=available_mesh_files,
            existing_files=existing_files,
        )
    return normalized


def validate_patch_against_manifest(
    spec: dict[str, Any],
    manifest: dict[str, Any],
    *,
    profile: dict[str, Any] | None = None,
    available_mesh_files: Collection[str] | None = None,
    existing_files: Collection[str] | None = None,
) -> None:
    """Enforce revision/hash binding, patchability and protected-part rules."""
    validate_manifest(manifest)
    source = manifest["source"]
    stale: list[str] = []
    if spec["revision_id"] != source["revision_id"]:
        stale.append(
            f"spec.revision_id {spec['revision_id']!r} does not match revision {source['revision_id']!r}"
        )
    if "source_hashes" in spec:
        expected_hashes = source["source_hashes"]
        if spec["source_hashes"] != expected_hashes:
            stale.append("spec.source_hashes does not match the revision source bundle")
        if existing_files is not None:
            computed = set(existing_files)
            if computed != set(expected_hashes.keys()):
                stale.append("revision source bundle files differ from the exported manifest")
    if "root_mjcf_sha256" in spec and spec["root_mjcf_sha256"] != source["root_mjcf_sha256"]:
        stale.append("spec.root_mjcf_sha256 does not match the revision root MJCF")
    if "content_sha256" in spec and spec["content_sha256"] != source["content_sha256"]:
        stale.append("spec.content_sha256 does not match the revision content hash")
    if stale:
        raise PatchStaleError("stale geometry patch", problems=stale)

    problems: list[str] = []
    file_set = set(existing_files if existing_files is not None else source["source_hashes"].keys())
    mesh_records = [item for item in manifest.get("meshes", []) if isinstance(item, dict)]
    mesh_ids = {str(item["id"]) for item in mesh_records}
    mesh_names = {str(item["name"]) for item in mesh_records if item.get("name")}
    mesh_by_id = {str(item["id"]): item for item in mesh_records}
    mesh_by_source: dict[str, list[dict[str, Any]]] = {}
    for item in mesh_records:
        sp = item.get("source_path")
        if isinstance(sp, str):
            mesh_by_source.setdefault(sp, []).append(item)
    geom_records = {str(item["id"]): item for item in manifest.get("geoms", []) if isinstance(item, dict)}
    site_records = {str(item["id"]): item for item in manifest.get("sites", []) if isinstance(item, dict)}
    body_records = {str(item["id"]): item for item in manifest.get("bodies", []) if isinstance(item, dict)}

    named_geom_updates = {
        str(item["id"])
        for item in spec.get("geoms", [])
        if isinstance(item, dict) and item.get("action") == "update"
    }
    added_meshes: set[str] = set()
    for index, op in enumerate(spec["meshes"]):
        where = f"meshes[{index}]"
        source_path = op["source_path"]
        if op["action"] == "replace":
            matches = mesh_by_source.get(source_path, [])
            if not matches:
                problems.append(f"{where}.source_path {source_path!r} does not match any manifest mesh")
            for record in matches:
                if profile is not None and is_protected_mesh(profile, record):
                    problems.append(
                        f"{where} targets protected mesh {record.get('id')!r} ({source_path!r})"
                    )
            affected_records = [
                geom
                for geom in geom_records.values()
                if geom.get("mesh") in {str(item["id"]) for item in matches}
            ]
            affected_ids = {str(geom["id"]) for geom in affected_records}
            affected_unnamed = sorted(
                str(geom["id"])
                for geom in affected_records
                if not geom.get("patchable")
                or str(geom["id"]).startswith("__orbit_unnamed_")
            )
            listed = op.get("geoms")
            all_users = bool(op.get("all_users"))
            if all_users:
                if listed is not None:
                    problems.append(f"{where} cannot combine all_users=true with geoms")
            elif affected_unnamed:
                problems.append(
                    f"{where} replaces mesh file {source_path!r} used by unnamed geom(s) "
                    f"({', '.join(affected_unnamed)}); set {where}.all_users=true to "
                    "intentionally change every geom using this file"
                )
            elif listed is not None:
                listed_set = set(listed)
                missing = sorted(affected_ids - listed_set)
                extra = sorted(listed_set - affected_ids)
                if missing:
                    problems.append(
                        f"{where}.geoms omits affected geom(s): {', '.join(missing)}"
                    )
                if extra:
                    problems.append(
                        f"{where}.geoms names geom(s) not using this mesh: {', '.join(extra)}"
                    )
                for geom_id in listed:
                    record = geom_records.get(geom_id)
                    if record is not None and (
                        not record.get("patchable") or record.get("name") != geom_id
                    ):
                        problems.append(
                            f"{where}.geoms names non-patchable geom {geom_id!r}"
                        )
            elif len(affected_ids) > 1 and not affected_ids <= named_geom_updates:
                problems.append(
                    f"{where} replaces shared mesh file {source_path!r} used by multiple geoms "
                    f"({', '.join(sorted(affected_ids))}); list all affected geoms in {where}.geoms, "
                    "name them in geom updates, or set all_users=true"
                )
        elif op["action"] == "add":
            name = op["name"]
            if source_path in file_set:
                problems.append(f"{where}.source_path {source_path!r} already exists in the source bundle")
            if name in mesh_ids or name in mesh_names:
                problems.append(f"{where}.name {name!r} collides with an existing mesh")
            if profile is not None and is_protected_mesh(profile, {"id": name, "name": name}):
                problems.append(f"{where}.name {name!r} matches a protected mesh pattern")
            added_meshes.add(name)
        if available_mesh_files is not None and source_path not in available_mesh_files:
            problems.append(f"{where} is missing mesh file {PATCH_MESH_PREFIX}{source_path!r}")

    existing_geom_ids = set(geom_records)
    existing_geom_names = {str(item["name"]) for item in geom_records.values() if item.get("name")}
    seen_geom_ops: set[str] = set()
    added_geom_names: set[str] = set()
    for index, op in enumerate(spec["geoms"]):
        where = f"geoms[{index}]"
        action = op["action"]
        if action == "add":
            name = op["name"]
            if name in existing_geom_ids or name in existing_geom_names or name in added_geom_names:
                problems.append(f"{where}.name {name!r} collides with an existing or added geom")
            added_geom_names.add(name)
            body = body_records.get(op["body"])
            if body is None:
                problems.append(f"{where}.body references unknown body {op['body']!r}")
            elif not body.get("patchable"):
                problems.append(f"{where}.body {op['body']!r} is not patchable")
            if op["type"] == "mesh":
                mesh_name = op.get("mesh")
                if not mesh_name:
                    problems.append(f"{where}.mesh is required when type is 'mesh'")
                elif mesh_name not in added_meshes and mesh_name not in mesh_names:
                    problems.append(f"{where}.mesh references unknown or unnamed mesh {mesh_name!r}")
            continue
        element_id = op["id"]
        if element_id in seen_geom_ops:
            problems.append(f"{where} duplicates another operation for geom {element_id!r}")
        seen_geom_ops.add(element_id)
        record = geom_records.get(element_id)
        if record is None:
            problems.append(f"{where}.id references unknown geom {element_id!r}")
            continue
        if not record.get("patchable") or record.get("name") != element_id:
            problems.append(f"{where}.id targets non-patchable geom {element_id!r}")
        if profile is not None:
            mesh_id = record.get("mesh")
            if isinstance(mesh_id, str) and mesh_id in mesh_by_id:
                mesh_record = mesh_by_id[mesh_id]
                if is_protected_mesh(profile, mesh_record):
                    if action == "delete":
                        problems.append(f"{where} deletes geom {element_id!r} using protected mesh {mesh_id!r}")
                    elif "mesh" in op and op.get("mesh") != mesh_id:
                        problems.append(f"{where} replaces the mesh of protected geom {element_id!r}")
        if action == "update" and "mesh" in op:
            mesh_name = op.get("mesh")
            if record.get("type") != "mesh":
                problems.append(f"{where}.mesh may only be updated on a mesh geom")
            if mesh_name not in added_meshes and mesh_name not in mesh_names:
                problems.append(f"{where}.mesh references unknown or unnamed mesh {mesh_name!r}")
        if action == "update" and "size" in op and record.get("type") == "mesh":
            problems.append(f"{where}.size is not allowed for mesh geoms; the mesh file defines its extents")

    existing_site_ids = set(site_records)
    existing_site_names = {str(item["name"]) for item in site_records.values() if item.get("name")}
    seen_site_ops: set[str] = set()
    added_site_names: set[str] = set()
    for index, op in enumerate(spec["sites"]):
        where = f"sites[{index}]"
        action = op["action"]
        if action == "add":
            name = op["name"]
            if name in existing_site_ids or name in existing_site_names or name in added_site_names:
                problems.append(f"{where}.name {name!r} collides with an existing or added site")
            added_site_names.add(name)
            body = body_records.get(op["body"])
            if body is None:
                problems.append(f"{where}.body references unknown body {op['body']!r}")
            elif not body.get("patchable"):
                problems.append(f"{where}.body {op['body']!r} is not patchable")
            continue
        element_id = op["id"]
        if element_id in seen_site_ops:
            problems.append(f"{where} duplicates another operation for site {element_id!r}")
        seen_site_ops.add(element_id)
        record = site_records.get(element_id)
        if record is None:
            problems.append(f"{where}.id references unknown site {element_id!r}")
            continue
        if not record.get("patchable") or record.get("name") != element_id:
            problems.append(f"{where}.id targets non-patchable site {element_id!r}")

    if problems:
        raise PatchValidationError("replacement spec does not match the scene manifest", problems=problems)


def validate_patch_package(
    spec_bytes: bytes,
    package_mesh_files: Mapping[str, bytes],
    *,
    manifest: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
    existing_files: Collection[str] | None = None,
) -> tuple[dict[str, Any], dict[str, bytes], dict[str, dict[str, Any]]]:
    """Validate raw spec bytes plus ``meshes/<source_path>`` package members.

    Returns ``(normalized_spec, mesh_bytes_by_source_path, stl_stats_by_source_path)``.
    """
    if len(package_mesh_files) > MAX_PATCH_MESH_FILES:
        raise PatchValidationError(
            f"patch contains more than {MAX_PATCH_MESH_FILES} mesh files"
        )
    mesh_bytes: dict[str, bytes] = {}
    stats_by_source: dict[str, dict[str, Any]] = {}
    total = 0
    for raw_path, payload in package_mesh_files.items():
        if not isinstance(raw_path, str):
            raise PatchValidationError("patch mesh paths must be strings")
        try:
            path = normalize_relative_path(raw_path, what="patch mesh path")
        except OrbitBlenderError as exc:
            raise PatchValidationError(str(exc)) from exc
        if not path.startswith(PATCH_MESH_PREFIX):
            raise PatchValidationError(
                f"patch mesh files must live under {PATCH_MESH_PREFIX!r}: {raw_path!r}"
            )
        source_path = path[len(PATCH_MESH_PREFIX) :]
        if not source_path.lower().endswith(".stl"):
            raise PatchValidationError(f"patch mesh files must be .stl files: {raw_path!r}")
        try:
            source_path = normalize_relative_path(source_path, what="patch mesh source_path")
        except OrbitBlenderError as exc:
            raise PatchValidationError(str(exc)) from exc
        if not isinstance(payload, (bytes, bytearray)):
            raise PatchValidationError(f"patch mesh file must be bytes: {raw_path!r}")
        data = bytes(payload)
        if len(data) > MAX_PATCH_MESH_BYTES:
            raise PatchValidationError(
                f"patch mesh file exceeds {MAX_PATCH_MESH_BYTES} bytes: {raw_path!r}"
            )
        total += len(data)
        if total > MAX_PATCH_TOTAL_MESH_BYTES:
            raise PatchValidationError(
                f"patch meshes exceed {MAX_PATCH_TOTAL_MESH_BYTES} uncompressed bytes"
            )
        if source_path in mesh_bytes:
            raise PatchValidationError(f"duplicate patch mesh file: {source_path!r}")
        stats = validate_stl_bytes(data)
        mesh_bytes[source_path] = data
        stats_by_source[source_path] = stats

    spec = parse_replacement_spec(spec_bytes)
    referenced = {op["source_path"] for op in spec["meshes"]}
    extra = sorted(set(mesh_bytes) - referenced)
    if extra:
        raise PatchValidationError(
            "patch contains mesh files not referenced by replacement_spec.meshes",
            problems=extra,
        )
    validate_replacement_spec(
        spec,
        manifest=manifest,
        profile=profile,
        available_mesh_files=set(mesh_bytes),
        existing_files=existing_files,
    )
    return spec, mesh_bytes, stats_by_source


# ---------------------------------------------------------------------------
# STL validation (binary and ASCII, metric local)
# ---------------------------------------------------------------------------


def validate_stl_bytes(data: bytes) -> dict[str, Any]:
    """Validate an untrusted STL file and return triangle/bounds statistics.

    Rejects empty files, excessive triangle counts, non-finite or huge
    coordinates and degenerate (zero-area) triangles.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise PatchValidationError("STL payload must be bytes")
    data = bytes(data)
    if not data:
        raise PatchValidationError("STL file is empty")
    if len(data) > MAX_PATCH_MESH_BYTES:
        raise PatchValidationError(f"STL file exceeds {MAX_PATCH_MESH_BYTES} bytes")

    triangles = 0
    bounds_min = [math.inf, math.inf, math.inf]
    bounds_max = [-math.inf, -math.inf, -math.inf]

    def add_triangle(vertices: list[tuple[float, float, float]]) -> None:
        nonlocal triangles
        for vertex in vertices:
            for value in vertex:
                if not math.isfinite(value):
                    raise PatchValidationError("STL contains non-finite coordinates")
                if abs(value) > MAX_MESH_COORD_M:
                    raise PatchValidationError(
                        f"STL coordinate magnitude exceeds {MAX_MESH_COORD_M} m"
                    )
        v0, v1, v2 = vertices
        ux, uy, uz = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
        vx, vy, vz = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
        cx = uy * vz - uz * vy
        cy = uz * vx - ux * vz
        cz = ux * vy - uy * vx
        area2 = cx * cx + cy * cy + cz * cz
        if not math.isfinite(area2) or area2 <= 1e-20:
            raise PatchValidationError("STL contains a degenerate zero-area triangle")
        triangles += 1
        if triangles > MAX_STL_TRIANGLES:
            raise PatchValidationError(
                f"STL exceeds {MAX_STL_TRIANGLES} triangles"
            )
        for vertex in vertices:
            for axis in range(3):
                bounds_min[axis] = min(bounds_min[axis], vertex[axis])
                bounds_max[axis] = max(bounds_max[axis], vertex[axis])

    parsed_binary = False
    if len(data) >= 84:
        count = struct.unpack_from("<I", data, 80)[0]
        if len(data) == 84 + 50 * count:
            if count == 0:
                raise PatchValidationError("STL file contains no triangles")
            if count > MAX_STL_TRIANGLES:
                raise PatchValidationError(f"STL exceeds {MAX_STL_TRIANGLES} triangles")
            for index in range(count):
                offset = 84 + index * 50
                values = struct.unpack_from("<12f", data, offset)
                if not all(math.isfinite(value) for value in values):
                    raise PatchValidationError("STL contains non-finite coordinates")
                v0 = (float(values[3]), float(values[4]), float(values[5]))
                v1 = (float(values[6]), float(values[7]), float(values[8]))
                v2 = (float(values[9]), float(values[10]), float(values[11]))
                add_triangle([v0, v1, v2])
            parsed_binary = True
    if not parsed_binary:
        _parse_ascii_stl(data, add_triangle)
    if triangles == 0:
        raise PatchValidationError("STL file contains no triangles")
    return {
        "triangles": triangles,
        "bounds_min": bounds_min,
        "bounds_max": bounds_max,
        "size": [bounds_max[axis] - bounds_min[axis] for axis in range(3)],
    }


def _parse_ascii_stl(data: bytes, add_triangle: Any) -> None:
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError as exc:
        raise PatchValidationError("STL is neither a valid binary nor ASCII STL") from exc
    in_solid = False
    saw_solid = False
    current_vertices: list[tuple[float, float, float]] = []
    in_loop = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lower = line.lower()
        if lower.startswith("solid"):
            if in_solid:
                raise PatchValidationError("malformed ASCII STL: nested solid")
            in_solid = True
            saw_solid = True
            continue
        if lower.startswith("endsolid"):
            if not in_solid or current_vertices or in_loop:
                raise PatchValidationError("malformed ASCII STL: unexpected endsolid")
            in_solid = False
            continue
        if not in_solid:
            raise PatchValidationError("malformed ASCII STL: content outside solid")
        if lower.startswith("facet"):
            if in_loop or current_vertices:
                raise PatchValidationError("malformed ASCII STL: nested facet")
            parts = line.split()
            if len(parts) != 5 or parts[1].lower() != "normal":
                raise PatchValidationError("malformed ASCII STL facet header")
            normal = (_parse_ascii_float(parts[2]), _parse_ascii_float(parts[3]), _parse_ascii_float(parts[4]))
            if not all(math.isfinite(value) for value in normal):
                raise PatchValidationError("STL contains non-finite coordinates")
            current_vertices = []
        elif lower == "outer loop":
            if in_loop or len(current_vertices) != 0:
                raise PatchValidationError("malformed ASCII STL outer loop")
            in_loop = True
        elif lower.startswith("vertex"):
            if not in_loop or len(current_vertices) >= 3:
                raise PatchValidationError("malformed ASCII STL vertex")
            parts = line.split()
            if len(parts) != 4:
                raise PatchValidationError("malformed ASCII STL vertex")
            current_vertices.append(
                (
                    _parse_ascii_float(parts[1]),
                    _parse_ascii_float(parts[2]),
                    _parse_ascii_float(parts[3]),
                )
            )
        elif lower == "endloop":
            if not in_loop or len(current_vertices) != 3:
                raise PatchValidationError("malformed ASCII STL endloop")
            in_loop = False
        elif lower.startswith("endfacet"):
            if in_loop or len(current_vertices) != 3:
                raise PatchValidationError("malformed ASCII STL endfacet")
            add_triangle(current_vertices)
            current_vertices = []
        else:
            raise PatchValidationError(f"malformed ASCII STL line: {line[:80]!r}")
    if not saw_solid or in_solid or in_loop or current_vertices:
        raise PatchValidationError("malformed ASCII STL: incomplete solid")


def _parse_ascii_float(token: str) -> float:
    try:
        value = float(token)
    except ValueError as exc:
        raise PatchValidationError(f"invalid STL number: {token!r}") from exc
    if not math.isfinite(value):
        raise PatchValidationError("STL contains non-finite coordinates")
    return value


# ---------------------------------------------------------------------------
# XML write-back (in place, comment and structure preserving)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AppliedGeometryPatch:
    files: dict[str, bytes]
    changed_files: list[str]
    diff: dict[str, list[dict[str, Any]]]
    mesh_stats: dict[str, dict[str, Any]]


@dataclass
class _XmlDoc:
    path: str
    root: ET.Element
    declaration: str | None
    ends_with_newline: bool
    dirty: bool = False
    parent_map: dict[ET.Element, ET.Element] = field(default_factory=dict)
    under_frame: bool = False
    include_edges: list[tuple[ET.Element, str]] = field(default_factory=list)


def apply_geometry_patch(
    files: Mapping[str, bytes],
    *,
    root_mjcf: str,
    spec: dict[str, Any],
    mesh_bytes: Mapping[str, bytes],
    manifest: dict[str, Any],
    profile: dict[str, Any] | None = None,
) -> AppliedGeometryPatch:
    """Apply a validated replacement spec to a copy of the bundle files.

    The input ``files`` mapping is never mutated. Modified XML files preserve
    their comments and untouched structure; unmodified files are byte-identical.
    """
    spec = validate_replacement_spec(
        spec,
        manifest=manifest,
        profile=profile,
        available_mesh_files=set(mesh_bytes),
        existing_files=set(files),
    )
    output_files = dict(files)
    docs = _load_reachable_docs(output_files, root_mjcf=root_mjcf)
    root_doc = docs[root_mjcf]
    default_attrs = _collect_default_attrs(docs)
    added_meshes: dict[str, dict[str, Any]] = {}
    added_geoms: dict[str, dict[str, Any]] = {}
    added_sites: dict[str, dict[str, Any]] = {}
    diff: dict[str, list[dict[str, Any]]] = {"added": [], "changed": [], "removed": []}
    mesh_stats: dict[str, dict[str, Any]] = {}

    for op in spec["meshes"]:
        source_path = op["source_path"]
        new_payload = mesh_bytes[source_path]
        if op["action"] == "replace":
            elements = _find_mesh_elements(docs, root_mjcf, source_path)
            if not elements:
                raise PatchValidationError(
                    f"could not find <mesh> element for source_path {source_path!r}"
                )
            old_payload = output_files.get(source_path)
            if old_payload is None:
                raise PatchValidationError(
                    f"source bundle is missing mesh file {source_path!r}"
                )
            for doc, element in elements:
                element.set("scale", "1 1 1")
                element.attrib.pop("refpos", None)
                element.attrib.pop("refquat", None)
                doc.dirty = True
            output_files[source_path] = new_payload
            mesh_stats[source_path] = validate_stl_bytes(new_payload)
            diff["changed"].append(
                {
                    "kind": "mesh",
                    "id": _mesh_id_for_source(manifest, source_path) or source_path,
                    "source_path": source_path,
                    "before": {"sha256": hashlib.sha256(old_payload).hexdigest()},
                    "after": {"sha256": hashlib.sha256(new_payload).hexdigest()},
                }
            )
        else:  # add
            name = op["name"]
            asset_dir = _asset_dir(docs, root_mjcf)
            if source_path in output_files:
                raise PatchValidationError(
                    f"new mesh source_path {source_path!r} already exists in the bundle"
                )
            if asset_dir and not source_path.startswith(asset_dir + "/"):
                raise PatchValidationError(
                    f"new mesh source_path {source_path!r} must be under compiler meshdir {asset_dir!r}"
                )
            file_attr = source_path[len(asset_dir) + 1 :] if asset_dir else source_path
            asset_elem = _ensure_asset_element(root_doc)
            mesh_elem = ET.Element(
                "mesh",
                {"name": name, "file": file_attr, "scale": "1 1 1"},
            )
            _insert_child(asset_elem, mesh_elem, before_tags=())
            root_doc.dirty = True
            output_files[source_path] = new_payload
            mesh_stats[source_path] = validate_stl_bytes(new_payload)
            added_meshes[name] = {"name": name, "source_path": source_path}
            diff["added"].append(
                {
                    "kind": "mesh",
                    "id": name,
                    "source_path": source_path,
                    "after": {"sha256": hashlib.sha256(new_payload).hexdigest()},
                }
            )

    for op in [item for item in spec["geoms"] if item["action"] == "delete"]:
        geom_id = op["id"]
        doc, element = _find_named_element(docs, "geom", geom_id)
        before = _snapshot_attrs(element)
        parent = doc.parent_map[element]
        parent.remove(element)
        doc.dirty = True
        diff["removed"].append({"kind": "geom", "id": geom_id, "before": before})

    for op in [item for item in spec["geoms"] if item["action"] == "update"]:
        geom_id = op["id"]
        doc, element = _find_named_element(docs, "geom", geom_id)
        record = _manifest_element(manifest, "geoms", geom_id)
        before = _snapshot_attrs(element)
        _apply_element_update(
            docs, doc, element, op, record, kind="geom", default_attrs=default_attrs
        )
        diff["changed"].append(
            {
                "kind": "geom",
                "id": geom_id,
                "before": before,
                "after": _snapshot_attrs(element),
            }
        )

    for op in [item for item in spec["geoms"] if item["action"] == "add"]:
        name = op["name"]
        doc, body_elem = _find_named_element(docs, "body", op["body"])
        class_override = _maybe_synthetic_class_for_add(
            docs,
            root_mjcf=root_mjcf,
            manifest=manifest,
            op=op,
            kind="geom",
            default_attrs=default_attrs,
        )
        attrs = _build_new_element_attrs(op, kind="geom", class_override=class_override)
        elem = ET.Element("geom", attrs)
        _insert_child(body_elem, elem, before_tags=("site", "camera", "body"))
        doc.dirty = True
        added_geoms[name] = dict(op)
        diff["added"].append(
            {
                "kind": "geom",
                "id": name,
                "body": op["body"],
                "after": _snapshot_attrs(elem),
            }
        )

    for op in [item for item in spec["sites"] if item["action"] == "delete"]:
        site_id = op["id"]
        doc, element = _find_named_element(docs, "site", site_id)
        before = _snapshot_attrs(element)
        parent = doc.parent_map[element]
        parent.remove(element)
        doc.dirty = True
        diff["removed"].append({"kind": "site", "id": site_id, "before": before})

    for op in [item for item in spec["sites"] if item["action"] == "update"]:
        site_id = op["id"]
        doc, element = _find_named_element(docs, "site", site_id)
        record = _manifest_element(manifest, "sites", site_id)
        before = _snapshot_attrs(element)
        _apply_element_update(
            docs, doc, element, op, record, kind="site", default_attrs=default_attrs
        )
        diff["changed"].append(
            {
                "kind": "site",
                "id": site_id,
                "before": before,
                "after": _snapshot_attrs(element),
            }
        )

    for op in [item for item in spec["sites"] if item["action"] == "add"]:
        name = op["name"]
        doc, body_elem = _find_named_element(docs, "body", op["body"])
        class_override = _maybe_synthetic_class_for_add(
            docs,
            root_mjcf=root_mjcf,
            manifest=manifest,
            op=op,
            kind="site",
            default_attrs=default_attrs,
        )
        attrs = _build_new_element_attrs(op, kind="site", class_override=class_override)
        elem = ET.Element("site", attrs)
        _insert_child(body_elem, elem, before_tags=("camera", "body"))
        doc.dirty = True
        added_sites[name] = dict(op)
        diff["added"].append(
            {
                "kind": "site",
                "id": name,
                "body": op["body"],
                "after": _snapshot_attrs(elem),
            }
        )

    removed_includes = _remove_empty_includes(
        docs, root_mjcf=root_mjcf, output_files=output_files
    )
    if profile is not None:
        try:
            validate_profile(profile, available_files=set(output_files.keys()))
        except OrbitBlenderError as exc:
            raise PatchValidationError(
                "robot_profile.json references a file removed by patch cleanup",
                problems=exc.problems or [str(exc)],
            ) from exc
    changed_files: list[str] = []
    for path, doc in docs.items():
        if not doc.dirty:
            continue
        output_files[path] = _serialize_doc(doc)
        changed_files.append(path)
    for source_path in mesh_bytes:
        if source_path not in changed_files:
            changed_files.append(source_path)
    for removed_path in removed_includes:
        if removed_path not in changed_files:
            changed_files.append(removed_path)
    changed_files.sort()
    return AppliedGeometryPatch(
        files=output_files,
        changed_files=changed_files,
        diff=diff,
        mesh_stats=mesh_stats,
    )


def _apply_element_update(
    docs: Mapping[str, _XmlDoc],
    doc: _XmlDoc,
    element: ET.Element,
    op: dict[str, Any],
    record: dict[str, Any],
    *,
    kind: str,
    default_attrs: dict[str, dict[str, dict[str, str]]],
) -> None:
    element_type = str(op.get("type") or record.get("type") or "sphere")
    pose_fields = ("pos", "quat", "size")
    if any(field in op for field in pose_fields) and _element_under_frame(doc, element):
        raise PatchValidationError(
            f"cannot rewrite pose/fromto/size of <{kind} name={record.get('id')!r}> inside <frame>; "
            "flatten the frame into the parent body first"
        )
    has_explicit_fromto = "fromto" in element.attrib
    current_class = str(record.get("mjcf_class") or _element_class_name(doc, element))
    inherited_fromto = _default_has_fromto(default_attrs, kind, current_class)
    effective_fromto = has_explicit_fromto or inherited_fromto
    pose_updated = (
        "pos" in op or "quat" in op or ("size" in op and effective_fromto)
    )
    synth_class: str | None = None
    if pose_updated:
        target_inherited_fromto = inherited_fromto
        if "class" in op:
            if op.get("class") is None:
                if _default_has_fromto(default_attrs, kind, "main"):
                    raise PatchValidationError(
                        f"cannot remove class from <{kind} name={record.get('id')!r}>: "
                        "the main default class declares fromto; make fromto explicit on "
                        f"the <{kind}> element before rewriting pose/size"
                    )
                target_inherited_fromto = False
            else:
                requested_class = str(op["class"])
                if _default_has_fromto(default_attrs, kind, requested_class):
                    if requested_class == "main" or not _named_class_has_explicit_fromto(
                        docs, kind, requested_class
                    ):
                        raise PatchValidationError(
                            f"<{kind} name={record.get('id')!r}> would inherit fromto from the "
                            "main default class; make fromto explicit on the element before "
                            "rewriting pose/size"
                        )
                    raise PatchValidationError(
                        f"cannot combine class {requested_class!r} (which inherits fromto) "
                        f"with a pose/size rewrite on <{kind} name={record.get('id')!r}>"
                    )
                target_inherited_fromto = False
        if target_inherited_fromto:
            if current_class == "main" or not _named_class_has_explicit_fromto(
                docs, kind, current_class
            ):
                raise PatchValidationError(
                    f"<{kind} name={record.get('id')!r}> inherits fromto from the main default "
                    f"class; make fromto explicit on the <{kind}> element before rewriting pose/size"
                )
            new_class = _synthesize_class_without_fromto(
                docs,
                kind=kind,
                element_id=str(record.get("id") or "element"),
                class_name=current_class,
                default_attrs=default_attrs,
            )
            synth_class = new_class
            element.set("class", new_class)
            doc.dirty = True
        pos = op.get("pos", record.get("pos", [0.0, 0.0, 0.0]))
        quat = op.get("quat", record.get("quat", [1.0, 0.0, 0.0, 0.0]))
        element.set("pos", _fmt_vec(pos))
        element.set("quat", _fmt_vec(_normalize_quat(quat)))
        for attr in _GEOM_ORIENTATION_ATTRS:
            element.attrib.pop(attr, None)
        if effective_fromto or "size" in op:
            size = op.get("size", record.get("size", [0.0, 0.0, 0.0]))
            _set_size_attribute(element, element_type, size)
    elif "size" in op:
        _set_size_attribute(element, element_type, op["size"])
    if "type" in op and kind == "site":
        element.set("type", str(op["type"]))
    if "rgba" in op:
        element.set("rgba", _fmt_vec(op["rgba"]))
    if "material" in op:
        if op["material"] is None:
            element.attrib.pop("material", None)
        else:
            element.set("material", str(op["material"]))
    if "class" in op and kind == "geom":
        if synth_class is None:
            if op["class"] is None:
                element.attrib.pop("class", None)
            else:
                element.set("class", str(op["class"]))
    if "mesh" in op and kind == "geom":
        element.set("mesh", str(op["mesh"]))
    for attr in ("contype", "conaffinity", "group"):
        if attr in op and kind == "geom":
            element.set(attr, str(int(op[attr])))
    if "group" in op and kind == "site":
        element.set("group", str(int(op["group"])))
    doc.dirty = True


def _build_new_element_attrs(
    op: dict[str, Any], *, kind: str, class_override: str | None = None
) -> dict[str, str]:
    attrs: dict[str, str] = {"name": str(op["name"])}
    element_type = str(op.get("type") or "sphere")
    attrs["type"] = element_type
    if op.get("mesh"):
        attrs["mesh"] = str(op["mesh"])
    if "pos" in op:
        attrs["pos"] = _fmt_vec(op["pos"])
    if "quat" in op:
        attrs["quat"] = _fmt_vec(_normalize_quat(op["quat"]))
    if "size" in op:
        attrs["size"] = _format_size(element_type, op["size"])
    if "rgba" in op:
        attrs["rgba"] = _fmt_vec(op["rgba"])
    if "material" in op and op["material"] is not None:
        attrs["material"] = str(op["material"])
    if class_override is not None:
        attrs["class"] = class_override
    elif "class" in op and kind == "geom" and op["class"] is not None:
        attrs["class"] = str(op["class"])
    for attr in ("contype", "conaffinity", "group"):
        if attr in op and kind == "geom":
            attrs[attr] = str(int(op[attr]))
    if "group" in op and kind == "site":
        attrs["group"] = str(int(op["group"]))
    return attrs


def _has_frame_ancestor(doc: _XmlDoc, element: ET.Element) -> bool:
    parent = doc.parent_map.get(element)
    while parent is not None:
        if isinstance(parent.tag, str) and parent.tag == "frame":
            return True
        parent = doc.parent_map.get(parent)
    return False


def _element_under_frame(doc: _XmlDoc, element: ET.Element) -> bool:
    """True when the element is inside a frame, including frames in parent docs.

    An included document is marked ``under_frame`` when its ``<include>`` site
    is nested inside a ``<frame>`` in any including document (recursively).
    """
    return bool(getattr(doc, "under_frame", False)) or _has_frame_ancestor(doc, element)


def _is_top_level_default(doc: _XmlDoc, elem: ET.Element) -> bool:
    if not isinstance(elem.tag, str) or elem.tag != "default":
        return False
    parent = doc.parent_map.get(elem)
    if parent is None:
        return True
    return not (isinstance(parent.tag, str) and parent.tag == "default")


def _collect_default_attrs(docs: Mapping[str, _XmlDoc]) -> dict[str, dict[str, dict[str, str]]]:
    """Merge all top-level <default> blocks and named class chains like MuJoCo."""
    main: dict[str, dict[str, str]] = {"geom": {}, "site": {}}

    def merge_direct(elem: ET.Element, attrs: dict[str, dict[str, str]]) -> None:
        for child in elem:
            if isinstance(child.tag, str) and child.tag in ("geom", "site"):
                attrs.setdefault(child.tag, {}).update(child.attrib)

    top_blocks: list[ET.Element] = []
    for doc in docs.values():
        for elem in doc.root.iter("default"):
            if _is_top_level_default(doc, elem):
                top_blocks.append(elem)
    # MuJoCo merges attributes from all unnamed top-level <default> blocks.
    for block in top_blocks:
        if not block.get("class"):
            merge_direct(block, main)

    result: dict[str, dict[str, dict[str, str]]] = {
        "geom": {"main": dict(main["geom"])},
        "site": {"main": dict(main["site"])},
    }

    def process_named(elem: ET.Element, base: dict[str, dict[str, str]]) -> None:
        class_name = elem.get("class")
        attrs = {kind: dict(values) for kind, values in base.items()}
        merge_direct(elem, attrs)
        if class_name:
            for kind in ("geom", "site"):
                result.setdefault(kind, {})[str(class_name)] = dict(attrs.get(kind, {}))
        for child in elem:
            if isinstance(child.tag, str) and child.tag == "default":
                if child.get("class"):
                    process_named(child, attrs)
                else:
                    process_named(child, attrs)

    for block in top_blocks:
        if block.get("class"):
            process_named(block, main)
        else:
            for child in block:
                if isinstance(child.tag, str) and child.tag == "default":
                    if child.get("class"):
                        process_named(child, main)
                    else:
                        process_named(child, main)
    return result


def _element_class_name(doc: _XmlDoc, element: ET.Element) -> str:
    explicit = (element.get("class") or "").strip()
    if explicit:
        return explicit
    parent = doc.parent_map.get(element)
    while parent is not None:
        childclass = (parent.get("childclass") or "").strip()
        if childclass:
            return childclass
        parent = doc.parent_map.get(parent)
    return "main"


def _default_has_fromto(
    default_attrs: dict[str, dict[str, dict[str, str]]], kind: str, class_name: str
) -> bool:
    attrs = default_attrs.get(kind, {}).get(class_name, {})
    return "fromto" in attrs and str(attrs.get("fromto", "")).strip() != ""


def _named_class_has_explicit_fromto(
    docs: Mapping[str, _XmlDoc], kind: str, class_name: str
) -> bool:
    """True when a named default class chain explicitly declares ``fromto``."""
    if class_name == "main":
        return False
    graph: dict[str, tuple[str | None, bool]] = {}

    def walk_named(elem: ET.Element, parent_name: str | None) -> None:
        cls = elem.get("class")
        if cls is None:
            return
        direct = any(
            isinstance(child.tag, str)
            and child.tag == kind
            and bool((child.get("fromto") or "").strip())
            for child in elem
        )
        graph[str(cls)] = (parent_name, direct)
        for child in elem:
            if isinstance(child.tag, str) and child.tag == "default":
                walk_named(child, str(cls))

    for doc in docs.values():
        for block in doc.root.iter("default"):
            if not _is_top_level_default(doc, block):
                continue
            if block.get("class"):
                walk_named(block, None)
            else:
                for child in block:
                    if isinstance(child.tag, str) and child.tag == "default":
                        walk_named(child, None)
    current: str | None = class_name
    seen: set[str] = set()
    while current and current != "main" and current not in seen:
        seen.add(current)
        entry = graph.get(current)
        if entry is None:
            return False
        parent, direct = entry
        if direct:
            return True
        current = parent
    return False


def _synthesize_class_without_fromto(
    docs: Mapping[str, _XmlDoc],
    *,
    kind: str,
    element_id: str,
    class_name: str,
    default_attrs: dict[str, dict[str, dict[str, str]]],
) -> str:
    if class_name == "main":
        raise PatchValidationError(
            f"<{kind} name={element_id!r}> inherits fromto from the main default class; "
            f"make fromto explicit on the <{kind}> element before rewriting pose/size"
        )
    attrs = default_attrs.get(kind, {}).get(class_name)
    if attrs is None:
        raise PatchValidationError(
            f"could not resolve default class {class_name!r} for <{kind} name={element_id!r}>"
        )
    if not _default_has_fromto(default_attrs, kind, class_name):
        return class_name
    if not _named_class_has_explicit_fromto(docs, kind, class_name):
        raise PatchValidationError(
            f"<{kind} name={element_id!r}> inherits fromto from the main default class; "
            f"make fromto explicit on the <{kind}> element before rewriting pose/size"
        )
    root_doc = None
    for doc in docs.values():
        if isinstance(doc.root.tag, str) and doc.root.tag == "mujoco":
            root_doc = doc
            break
    if root_doc is None:
        root_doc = next(iter(docs.values()))
    existing_classes = set(default_attrs.get(kind, {}).keys())
    for doc in docs.values():
        for elem in doc.root.iter("default"):
            cls = elem.get("class")
            if cls:
                existing_classes.add(str(cls))
    stem = re.sub(r"[^A-Za-z0-9_]", "_", f"__orbit_patch_{kind}_{element_id}")[:160]
    candidate = stem
    suffix = 2
    while candidate in existing_classes:
        candidate = f"{stem}_{suffix}"
        suffix += 1
    class_attrs = {
        key: value
        for key, value in attrs.items()
        if key != "fromto" and key != "class"
    }
    # Add a brand-new top-level <default> block; never mutate existing default
    # blocks or their classes.
    block = ET.Element("default")
    new_default = ET.Element("default", {"class": candidate})
    geom_elem = ET.Element(kind, class_attrs)
    _insert_child(new_default, geom_elem, before_tags=())
    _insert_child(block, new_default, before_tags=())
    asset = root_doc.root.find("asset")
    worldbody = root_doc.root.find("worldbody")
    anchor = asset if asset is not None else worldbody
    if anchor is not None:
        children = list(root_doc.root)
        root_doc.root.insert(children.index(anchor), block)
    else:
        root_doc.root.append(block)
    root_doc.parent_map[block] = root_doc.root
    root_doc.parent_map[new_default] = block
    root_doc.parent_map[geom_elem] = new_default
    root_doc.dirty = True
    default_attrs.setdefault(kind, {})[candidate] = dict(class_attrs)
    return candidate


def _maybe_synthetic_class_for_add(
    docs: Mapping[str, _XmlDoc],
    *,
    root_mjcf: str,
    manifest: dict[str, Any],
    op: dict[str, Any],
    kind: str,
    default_attrs: dict[str, dict[str, dict[str, str]]],
) -> str | None:
    if not any(field in op for field in ("pos", "quat", "size")):
        return None
    class_name = str(op.get("class") or "main")
    if not _default_has_fromto(default_attrs, kind, class_name):
        return None
    if class_name == "main" or not _named_class_has_explicit_fromto(docs, kind, class_name):
        raise PatchValidationError(
            f"cannot add <{kind} name={op.get('name')!r}> with pose/size while the main "
            "default class declares fromto; make fromto explicit on the element or use "
            "a named default class that declares it"
        )
    return _synthesize_class_without_fromto(
        docs,
        kind=kind,
        element_id=str(op.get("name") or "new"),
        class_name=class_name,
        default_attrs=default_attrs,
    )


def _set_size_attribute(element: ET.Element, element_type: str, size: list[float]) -> None:
    element.set("size", _format_size(element_type, size))


def _format_size(element_type: str, size: list[float]) -> str:
    if element_type == "sphere":
        values = size[:1]
    elif element_type in ("capsule", "cylinder"):
        values = size[:2]
    else:
        values = size[:3]
    return _fmt_vec(values)


def _snapshot_attrs(element: ET.Element) -> dict[str, str]:
    return {
        key: element.attrib[key]
        for key in _DIFF_SNAPSHOT_ATTRS
        if key in element.attrib
    }


def _load_reachable_docs(files: Mapping[str, bytes], *, root_mjcf: str) -> dict[str, _XmlDoc]:
    if root_mjcf not in files:
        raise PatchValidationError(f"root MJCF {root_mjcf!r} is missing from the source bundle")
    docs: dict[str, _XmlDoc] = {}
    pending = [root_mjcf]
    seen_refs: set[str] = set()
    root_dir = PurePosixPath(root_mjcf).parent.as_posix()
    if root_dir == ".":
        root_dir = ""
    while pending:
        path = pending.pop(0)
        if path in seen_refs:
            continue
        seen_refs.add(path)
        payload = files.get(path)
        if payload is None:
            raise PatchValidationError(f"included XML file {path!r} is missing from the bundle")
        doc = _parse_xml_document(path, payload)
        parent_map: dict[ET.Element, ET.Element] = {}
        for parent in doc.root.iter():
            for child in list(parent):
                parent_map[child] = parent
        doc.parent_map = parent_map
        docs[path] = doc
        base_dir = PurePosixPath(path).parent.as_posix()
        if base_dir == ".":
            base_dir = ""
        for elem in doc.root.iter("include"):
            ref = elem.get("file") or elem.get("href")
            if not ref:
                raise PatchValidationError(f"<include> missing file attribute in {path}")
            main_candidate: str | None = None
            local_candidate: str | None = None
            errors: list[OrbitBlenderError] = []
            try:
                main_candidate = resolve_reference_path(root_dir, ref)
            except OrbitBlenderError as exc:
                errors.append(exc)
            try:
                local_candidate = resolve_reference_path(base_dir, ref)
            except OrbitBlenderError as exc:
                errors.append(exc)
            # MuJoCo resolves nested includes relative to the main model
            # directory first, then relative to the including file (so
            # ``../`` references can still be valid from a subdirectory).
            if main_candidate is not None and main_candidate in files:
                target = main_candidate
            elif local_candidate is not None and local_candidate in files:
                target = local_candidate
            else:
                if main_candidate is None and local_candidate is None and errors:
                    raise PatchValidationError(str(errors[0]))
                raise PatchValidationError(
                    f"<include> target {main_candidate!r} (or {local_candidate!r}) "
                    f"is missing from the source bundle"
                )
            doc.include_edges.append((elem, target))
            if target not in docs and target not in pending:
                pending.append(target)
    # Propagate frame wrapping through include edges: an include site inside a
    # frame (or an already frame-wrapped document) puts the included content
    # under that frame in the expanded model.
    queue = [root_mjcf]
    visited: set[str] = set()
    while queue:
        path = queue.pop(0)
        if path in visited:
            continue
        visited.add(path)
        doc = docs[path]
        for include_elem, target in doc.include_edges:
            wrapped = doc.under_frame or _has_frame_ancestor(doc, include_elem)
            child = docs.get(target)
            if child is not None and wrapped and not child.under_frame:
                child.under_frame = True
                if target in visited:
                    visited.discard(target)
                    queue.append(target)
            if target not in visited:
                queue.append(target)
    return docs


def _parse_xml_document(path: str, payload: bytes) -> _XmlDoc:
    if not isinstance(payload, (bytes, bytearray)):
        raise PatchValidationError(f"XML file {path!r} must be bytes")
    try:
        text = bytes(payload).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PatchValidationError(f"MJCF file {path!r} is not valid UTF-8") from exc
    if _DTD_ENTITY.search(text):
        raise PatchValidationError(
            f"MJCF file {path!r} contains forbidden DTD or XML entities"
        )
    declaration_match = _XML_DECLARATION.match(text)
    declaration = declaration_match.group(1) if declaration_match else None
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True, insert_pis=True))
    try:
        root = ET.fromstring(text, parser=parser)
    except ET.ParseError as exc:
        raise PatchValidationError(f"malformed MJCF XML in {path!r}: {exc}") from exc
    return _XmlDoc(
        path=path,
        root=root,
        declaration=declaration,
        ends_with_newline=text.endswith("\n"),
    )


def _serialize_doc(doc: _XmlDoc) -> bytes:
    body = ET.tostring(doc.root, encoding="unicode")
    if doc.declaration:
        body = f"{doc.declaration}\n{body}"
    if doc.ends_with_newline and not body.endswith("\n"):
        body += "\n"
    return body.encode("utf-8")


def _remove_empty_includes(
    docs: dict[str, _XmlDoc],
    *,
    root_mjcf: str,
    output_files: dict[str, bytes],
) -> list[str]:
    """Remove includes whose fragment no longer has any XML element content.

    MuJoCo rejects an empty include file. If deletions leave an included
    fragment with no element children (comments/PIs only), detach its
    ``<include>`` sites and drop the file from the new bundle; repeat for
    nested includes that become empty in turn.
    """
    changed = True
    removed: list[str] = []
    while changed:
        changed = False
        for path in list(docs):
            if path == root_mjcf:
                continue
            doc = docs[path]
            has_element_child = any(
                isinstance(child.tag, str)
                for child in list(doc.root)
            )
            if has_element_child:
                continue
            # Detach every include edge pointing at this empty fragment.
            for owner in docs.values():
                remaining: list[tuple[ET.Element, str]] = []
                for include_elem, target in owner.include_edges:
                    if target != path:
                        remaining.append((include_elem, target))
                        continue
                    parent = owner.parent_map.get(include_elem)
                    if parent is not None:
                        parent.remove(include_elem)
                        owner.dirty = True
                    changed = True
                owner.include_edges = remaining
            docs.pop(path, None)
            output_files.pop(path, None)
            removed.append(path)
    return removed


def _find_named_element(
    docs: Mapping[str, _XmlDoc], tag: str, name: str
) -> tuple[_XmlDoc, ET.Element]:
    matches: list[tuple[_XmlDoc, ET.Element]] = []
    for doc in docs.values():
        for elem in doc.root.iter(tag):
            if elem.get("name") == name:
                matches.append((doc, elem))
    if not matches:
        raise PatchValidationError(f"could not find <{tag} name={name!r}> in the MJCF XML")
    if len(matches) > 1:
        raise PatchValidationError(f"duplicate <{tag} name={name!r}> in the MJCF XML")
    return matches[0]


def _find_mesh_elements(
    docs: Mapping[str, _XmlDoc],
    root_mjcf: str,
    source_path: str,
) -> list[tuple[_XmlDoc, ET.Element]]:
    asset_dir = _asset_dir(docs, root_mjcf)
    matches: list[tuple[_XmlDoc, ET.Element]] = []
    for doc in docs.values():
        for elem in doc.root.iter("mesh"):
            file_attr = (elem.get("file") or "").strip()
            if not file_attr:
                continue
            try:
                resolved = resolve_reference_path(asset_dir, file_attr)
            except OrbitBlenderError:
                continue
            if resolved == source_path:
                matches.append((doc, elem))
    return matches


def _asset_dir(docs: Mapping[str, _XmlDoc], root_mjcf: str) -> str:
    root_doc = docs[root_mjcf]
    meshdir = ""
    for attr in ("meshdir", "assetdir"):
        for compiler in root_doc.root.iter("compiler"):
            value = (compiler.get(attr) or "").strip()
            if value:
                meshdir = value
                break
        if meshdir:
            break
    if not meshdir:
        for attr in ("meshdir", "assetdir"):
            for doc in docs.values():
                for compiler in doc.root.iter("compiler"):
                    value = (compiler.get(attr) or "").strip()
                    if value:
                        meshdir = value
                        break
                if meshdir:
                    break
            if meshdir:
                break
    root_dir = PurePosixPath(root_mjcf).parent.as_posix()
    if root_dir == ".":
        root_dir = ""
    if not meshdir or meshdir == ".":
        return root_dir
    normalized = meshdir.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        raise PatchValidationError(
            "cannot patch a bundle whose compiler meshdir is an absolute path"
        )
    try:
        asset_dir = resolve_reference_path(root_dir, meshdir)
    except OrbitBlenderError as exc:
        raise PatchValidationError(str(exc)) from exc
    return "" if asset_dir == "." else asset_dir


def _ensure_asset_element(root_doc: _XmlDoc) -> ET.Element:
    asset = root_doc.root.find("asset")
    if asset is not None:
        return asset
    asset = ET.Element("asset")
    worldbody = root_doc.root.find("worldbody")
    if worldbody is not None:
        children = list(root_doc.root)
        root_doc.root.insert(children.index(worldbody), asset)
    else:
        root_doc.root.append(asset)
    root_doc.dirty = True
    return asset


def _insert_child(
    parent: ET.Element, child: ET.Element, *, before_tags: tuple[str, ...]
) -> None:
    insert_index = len(parent)
    if before_tags:
        for index, existing in enumerate(list(parent)):
            if isinstance(existing.tag, str) and existing.tag in before_tags:
                insert_index = index
                break
    parent.insert(insert_index, child)
    indent = parent.text if parent.text and not parent.text.strip() else "\n  "
    child.tail = indent


def _manifest_element(manifest: dict[str, Any], key: str, element_id: str) -> dict[str, Any]:
    for item in manifest.get(key, []):
        if isinstance(item, dict) and item.get("id") == element_id:
            return item
    raise PatchValidationError(f"manifest is missing {key} entry {element_id!r}")


def _mesh_id_for_source(manifest: dict[str, Any], source_path: str) -> str | None:
    for item in manifest.get("meshes", []):
        if isinstance(item, dict) and item.get("source_path") == source_path:
            return str(item["id"])
    return None


# ---------------------------------------------------------------------------
# Structural validators and small helpers
# ---------------------------------------------------------------------------


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise PatchValidationError(f"replacement spec has duplicate key {key!r}")
        result[key] = value
    return result


def _reject_non_finite_constant(token: str) -> Any:
    raise PatchValidationError(f"replacement spec contains non-finite number {token}")


def _check_json_shape(value: Any, *, depth: int) -> None:
    if depth > MAX_JSON_DEPTH:
        raise PatchValidationError(f"replacement spec is nested deeper than {MAX_JSON_DEPTH}")
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise PatchValidationError("replacement spec object keys must be strings")
            _check_json_shape(item, depth=depth + 1)
    elif isinstance(value, list):
        for item in value:
            _check_json_shape(item, depth=depth + 1)
    elif isinstance(value, bool) or value is None or isinstance(value, str):
        return
    elif isinstance(value, int):
        if abs(value) > MAX_SAFE_INT:
            raise PatchValidationError("replacement spec contains an integer beyond 2^53")
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise PatchValidationError("replacement spec contains a non-finite number")
        if abs(value) > MAX_SAFE_INT:
            raise PatchValidationError("replacement spec contains a number beyond 2^53")
    else:
        raise PatchValidationError("replacement spec contains an unsupported value")


def _validate_spec_meshes(raw: Any, problems: list[str]) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        problems.append("spec.meshes must be a list")
        return []
    result: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    seen_names: set[str] = set()
    for index, item in enumerate(raw):
        where = f"meshes[{index}]"
        if not isinstance(item, dict):
            problems.append(f"{where} must be an object")
            continue
        action = item.get("action")
        replace_geoms: list[str] | None = None
        replace_all_users: bool | None = None
        if action == "replace":
            _check_keys(item, where, _MESH_REPLACE_KEYS, required=_MESH_REPLACE_REQUIRED, problems=problems)
            name = None
            if "geoms" in item:
                raw_geoms = item["geoms"]
                if not isinstance(raw_geoms, list) or not all(
                    isinstance(entry, str) and entry for entry in raw_geoms
                ):
                    problems.append(f"{where}.geoms must be a list of non-empty geom ids")
                elif len(set(raw_geoms)) != len(raw_geoms):
                    problems.append(f"{where}.geoms must not contain duplicates")
                else:
                    replace_geoms = list(raw_geoms)
            if "all_users" in item:
                raw_all = item["all_users"]
                if not isinstance(raw_all, bool):
                    problems.append(f"{where}.all_users must be a boolean")
                else:
                    replace_all_users = raw_all
            if replace_all_users is True and replace_geoms is not None:
                problems.append(f"{where} cannot combine all_users=true with geoms")
        elif action == "add":
            _check_keys(item, where, _MESH_ADD_KEYS, required=_MESH_ADD_KEYS, problems=problems)
            name = item.get("name")
            if not _is_new_element_name(name):
                problems.append(f"{where}.name must be a valid new element name")
            elif name in seen_names:
                problems.append(f"{where}.name duplicates {name!r}")
            else:
                seen_names.add(name)
        else:
            problems.append(f"{where}.action must be 'replace' or 'add'; got {action!r}")
            continue
        source_path = item.get("source_path")
        normalized_path: str | None = None
        if not isinstance(source_path, str) or not source_path:
            problems.append(f"{where}.source_path must be a non-empty relative path")
        else:
            try:
                normalized_path = normalize_relative_path(source_path, what=f"{where}.source_path")
            except OrbitBlenderError as exc:
                problems.append(str(exc))
            else:
                if not normalized_path.lower().endswith(".stl"):
                    problems.append(f"{where}.source_path must be a .stl path")
                if normalized_path in seen_paths:
                    problems.append(f"{where}.source_path duplicates {normalized_path!r}")
                else:
                    seen_paths.add(normalized_path)
        entry: dict[str, Any] = {"action": action, "source_path": normalized_path or ""}
        if action == "add":
            entry["name"] = str(name) if isinstance(name, str) else ""
        elif action == "replace":
            if replace_geoms is not None:
                entry["geoms"] = replace_geoms
            if replace_all_users is not None:
                entry["all_users"] = replace_all_users
        result.append(entry)
    return result


def _validate_spec_geoms(raw: Any, problems: list[str]) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        problems.append("spec.geoms must be a list")
        return []
    result: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        where = f"geoms[{index}]"
        if not isinstance(item, dict):
            problems.append(f"{where} must be an object")
            continue
        action = item.get("action")
        if action == "delete":
            _check_keys(item, where, {"action", "id"}, required={"action", "id"}, problems=problems)
            if not _is_nonempty_str(item.get("id")):
                problems.append(f"{where}.id must be a non-empty string")
            result.append({"action": "delete", "id": str(item.get("id", ""))})
        elif action == "update":
            allowed = {"action", "id"} | _GEOM_UPDATE_OPTIONAL
            _check_keys(item, where, allowed, required={"action", "id"}, problems=problems)
            if not _is_nonempty_str(item.get("id")):
                problems.append(f"{where}.id must be a non-empty string")
            if not any(key in item for key in _GEOM_UPDATE_OPTIONAL):
                problems.append(f"{where} must update at least one field")
            entry = {"action": "update", "id": str(item.get("id", ""))}
            _validate_geom_fields(item, where, entry, problems)
            result.append(entry)
        elif action == "add":
            _check_keys(
                item,
                where,
                _GEOM_ADD_KEYS,
                required={"action", "name", "body", "type"},
                problems=problems,
            )
            if not _is_new_element_name(item.get("name")):
                problems.append(f"{where}.name must be a valid new element name")
            if not _is_nonempty_str(item.get("body")):
                problems.append(f"{where}.body must be a non-empty string")
            geom_type = item.get("type")
            if geom_type not in GEOM_TYPES:
                problems.append(f"{where}.type must be one of {', '.join(GEOM_TYPES)}")
            entry = {
                "action": "add",
                "name": str(item.get("name", "")),
                "body": str(item.get("body", "")),
                "type": str(geom_type) if geom_type in GEOM_TYPES else "",
            }
            _validate_geom_fields(item, where, entry, problems)
            if geom_type == "mesh" and not _is_nonempty_str(item.get("mesh")):
                problems.append(f"{where}.mesh is required when type is 'mesh'")
            if geom_type == "mesh" and "size" in item:
                problems.append(f"{where}.size is not allowed for mesh geoms; the mesh file defines its extents")
            if geom_type != "mesh" and "mesh" in item and item.get("mesh") is not None:
                problems.append(f"{where}.mesh is only valid when type is 'mesh'")
            result.append(entry)
        else:
            problems.append(f"{where}.action must be 'delete', 'update' or 'add'; got {action!r}")
    return result


def _validate_geom_fields(
    item: dict[str, Any], where: str, entry: dict[str, Any], problems: list[str]
) -> None:
    if "pos" in item:
        vec = _check_vec(item["pos"], 3, f"{where}.pos", problems)
        if vec is not None:
            entry["pos"] = vec
    if "quat" in item:
        quat = _check_quat(item["quat"], f"{where}.quat", problems)
        if quat is not None:
            entry["quat"] = quat
    if "size" in item:
        vec = _check_vec(item["size"], 3, f"{where}.size", problems, nonnegative=True, positive_first=True)
        if vec is not None:
            entry["size"] = vec
    if "rgba" in item:
        vec = _check_vec(item["rgba"], 4, f"{where}.rgba", problems, unit_interval=True)
        if vec is not None:
            entry["rgba"] = vec
    if "material" in item:
        value = item["material"]
        if value is not None and not _is_name_like(value):
            problems.append(f"{where}.material must be a non-empty string or null")
        entry["material"] = value
        if "rgba" in item and value is not None:
            problems.append(
                f"{where} cannot combine rgba with material; set material or rgba separately"
            )
    if "mesh" in item:
        value = item["mesh"]
        if not _is_name_like(value):
            problems.append(f"{where}.mesh must be a non-empty mesh name")
        entry["mesh"] = value
    if "class" in item:
        value = item["class"]
        if value is not None and not _is_name_like(value):
            problems.append(f"{where}.class must be a non-empty string or null")
        entry["class"] = value
    for key in ("contype", "conaffinity"):
        if key in item:
            value = item[key]
            if not _is_int(value) or value < 0 or value > MAX_MASK_INT:
                problems.append(f"{where}.{key} must be an integer in [0, {MAX_MASK_INT}]")
            else:
                entry[key] = int(value)
    if "group" in item:
        value = item["group"]
        if not _is_int(value) or value < 0 or value > MAX_MASK_INT:
            problems.append(f"{where}.group must be an integer in [0, {MAX_MASK_INT}]")
        else:
            entry["group"] = int(value)


def _validate_spec_sites(raw: Any, problems: list[str]) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        problems.append("spec.sites must be a list")
        return []
    result: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        where = f"sites[{index}]"
        if not isinstance(item, dict):
            problems.append(f"{where} must be an object")
            continue
        action = item.get("action")
        if action == "delete":
            _check_keys(item, where, {"action", "id"}, required={"action", "id"}, problems=problems)
            if not _is_nonempty_str(item.get("id")):
                problems.append(f"{where}.id must be a non-empty string")
            result.append({"action": "delete", "id": str(item.get("id", ""))})
        elif action == "update":
            allowed = {"action", "id"} | _SITE_UPDATE_OPTIONAL
            _check_keys(item, where, allowed, required={"action", "id"}, problems=problems)
            if not _is_nonempty_str(item.get("id")):
                problems.append(f"{where}.id must be a non-empty string")
            if not any(key in item for key in _SITE_UPDATE_OPTIONAL):
                problems.append(f"{where} must update at least one field")
            entry = {"action": "update", "id": str(item.get("id", ""))}
            _validate_site_fields(item, where, entry, problems)
            result.append(entry)
        elif action == "add":
            _check_keys(
                item,
                where,
                _SITE_ADD_KEYS,
                required={"action", "name", "body"},
                problems=problems,
            )
            if not _is_new_element_name(item.get("name")):
                problems.append(f"{where}.name must be a valid new element name")
            if not _is_nonempty_str(item.get("body")):
                problems.append(f"{where}.body must be a non-empty string")
            site_type = item.get("type", "sphere")
            if site_type not in GEOM_TYPES:
                problems.append(f"{where}.type must be one of {', '.join(GEOM_TYPES)}")
            entry = {
                "action": "add",
                "name": str(item.get("name", "")),
                "body": str(item.get("body", "")),
                "type": str(site_type) if site_type in GEOM_TYPES else "sphere",
            }
            _validate_site_fields(item, where, entry, problems)
            result.append(entry)
        else:
            problems.append(f"{where}.action must be 'delete', 'update' or 'add'; got {action!r}")
    return result


def _validate_site_fields(
    item: dict[str, Any], where: str, entry: dict[str, Any], problems: list[str]
) -> None:
    if "type" in item:
        if item["type"] not in GEOM_TYPES:
            problems.append(f"{where}.type must be one of {', '.join(GEOM_TYPES)}")
        else:
            entry["type"] = str(item["type"])
    if "pos" in item:
        vec = _check_vec(item["pos"], 3, f"{where}.pos", problems)
        if vec is not None:
            entry["pos"] = vec
    if "quat" in item:
        quat = _check_quat(item["quat"], f"{where}.quat", problems)
        if quat is not None:
            entry["quat"] = quat
    if "size" in item:
        vec = _check_vec(item["size"], 3, f"{where}.size", problems, nonnegative=True, positive_first=True)
        if vec is not None:
            entry["size"] = vec
    if "rgba" in item:
        vec = _check_vec(item["rgba"], 4, f"{where}.rgba", problems, unit_interval=True)
        if vec is not None:
            entry["rgba"] = vec
    if "material" in item:
        value = item["material"]
        if value is not None and not _is_name_like(value):
            problems.append(f"{where}.material must be a non-empty string or null")
        entry["material"] = value
        if "rgba" in item and value is not None:
            problems.append(
                f"{where} cannot combine rgba with material; set material or rgba separately"
            )
    if "group" in item:
        value = item["group"]
        if not _is_int(value) or value < 0 or value > MAX_MASK_INT:
            problems.append(f"{where}.group must be an integer in [0, {MAX_MASK_INT}]")
        else:
            entry["group"] = int(value)


def _check_keys(
    obj: dict[str, Any],
    where: str,
    allowed: set[str],
    *,
    required: set[str],
    problems: list[str],
) -> None:
    missing = sorted(required - set(obj))
    extra = sorted(set(obj) - allowed)
    if missing:
        problems.append(f"{where} is missing keys: {', '.join(missing)}")
    if extra:
        problems.append(f"{where} has unexpected keys: {', '.join(extra)}")


def _check_vec(
    value: Any,
    length: int,
    where: str,
    problems: list[str],
    *,
    nonnegative: bool = False,
    positive_first: bool = False,
    unit_interval: bool = False,
) -> list[float] | None:
    if not isinstance(value, list) or len(value) != length:
        problems.append(f"{where} must be a list of {length} numbers")
        return None
    if not all(_is_number(item) for item in value):
        problems.append(f"{where} must contain only finite numbers")
        return None
    numbers = [float(item) for item in value]
    if nonnegative and any(item < 0 for item in numbers):
        problems.append(f"{where} components must be non-negative")
        return None
    if positive_first and numbers and numbers[0] <= 0:
        problems.append(f"{where}[0] must be > 0")
        return None
    if unit_interval and any(item < 0 or item > 1 for item in numbers):
        problems.append(f"{where} components must be in [0, 1]")
        return None
    return numbers


def _check_quat(value: Any, where: str, problems: list[str]) -> list[float] | None:
    if not isinstance(value, list) or len(value) != 4:
        problems.append(f"{where} must be a list of 4 numbers")
        return None
    if not all(_is_number(item) for item in value):
        problems.append(f"{where} must contain only finite numbers")
        return None
    quat = [float(item) for item in value]
    norm = math.sqrt(sum(item * item for item in quat))
    if not math.isfinite(norm) or norm < 1e-9:
        problems.append(f"{where} must be a non-zero quaternion")
        return None
    return _normalize_quat(quat)


def _normalize_quat(quat: Iterable[float]) -> list[float]:
    values = [float(item) for item in quat]
    norm = math.sqrt(sum(item * item for item in values))
    if not math.isfinite(norm) or norm < 1e-12:
        return [1.0, 0.0, 0.0, 0.0]
    return [item / norm for item in values]


def _fmt_vec(values: Iterable[float]) -> str:
    parts: list[str] = []
    for value in values:
        numeric = float(value)
        if numeric == 0.0:
            numeric = 0.0
        parts.append(f"{numeric:.12g}")
    return " ".join(parts)


def _is_name_like(value: Any) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= MAX_NAME_LENGTH
        and value.strip() == value
        and not _CONTROL.search(value)
    )


def _is_new_element_name(value: Any) -> bool:
    return _is_name_like(value) and not str(value).startswith(UNNAMED_ID_PREFIX)


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _is_int(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and -MAX_SAFE_INT <= value <= MAX_SAFE_INT
    )


def _is_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value)) and abs(float(value)) <= MAX_SAFE_INT
    except (OverflowError, ValueError):
        return False


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64.fullmatch(value))


def _is_safe_relpath(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        normalize_relative_path(value)
    except OrbitBlenderError:
        return False
    return True

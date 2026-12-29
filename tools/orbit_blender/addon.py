"""Pure (bpy-free) core logic for the ORBIT Blender add-on (PET-188).

Everything in this module is standard library and can run inside Blender's
Python without MuJoCo or the backend. The thin Blender UI layer lives in
``tools/blender_addon/addon_src`` and is packaged together with the vendored
``orbit_blender`` pure modules.

The add-on consumes an untrusted workspace ZIP (verified by
:func:`orbit_blender.workspace.read_workspace_zip`), builds a scene plan, and
converts an edited scene snapshot back into a replacement patch package
(``replacement_spec.json`` + metric geom-local STL files) validated with the
shared :mod:`orbit_blender.patch` code.

Coordinate conventions (see ``docs/architecture/blender-workspace-schema.md``):

* units are metres, quaternions are ``[w, x, y, z]`` and the world is Z-up;
* body transforms are parent-relative;
* a raw mesh vertex ``v`` maps into the body frame as
  ``geom.pos + R(geom.quat) @ (mesh.scale * R(mesh.ref_quat)^T @ (v - mesh.ref_pos))``;
* a replacement STL is metric and expressed in the geom-local frame, because
  replacing a mesh resets ``scale`` to ``1 1 1`` and removes ``refpos``/``refquat``.
"""

from __future__ import annotations

import io
import json
import math
import struct
import zipfile
import zlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from . import patch as patch_schema
from . import profile as profile_schema
from .errors import OrbitBlenderError, PatchValidationError
from .manifest import validate_manifest
from .workspace import WorkspaceContents, read_workspace_zip

ADDON_ID = "orbit_blender_workspace"
ADDON_NAME = "Orbit Blender Workspace"
ADDON_VERSION = "1.0.0"
ADDON_VERSION_TUPLE = (1, 0, 0)
ADDON_TAGLINE = "Import ORBIT workspace snapshots and export geometry patches"
ADDON_MAINTAINER = "Orbit"
ADDON_BLENDER_MIN_EXTENSION = "4.2.0"
ADDON_BLENDER_MIN_LEGACY = (3, 6, 0)
EXTENSION_ZIP_NAME = f"{ADDON_ID}_extension_blender42.zip"
LEGACY_ZIP_NAME = f"{ADDON_ID}_addon_legacy.zip"

MAX_STL_LOAD_TRIANGLES = 2_000_000
DEFAULT_TOLERANCE = 1e-5

_STL_HEADER = b"ORBIT geometry patch STL"
_ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)
_QUAT_DOT_TOLERANCE = 1.0 - 1e-10

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]
Triangle = tuple[Vec3, Vec3, Vec3]


class AddonError(OrbitBlenderError):
    """Add-on scene/export error with a user-facing message."""

    code = "BLENDER_ADDON_ERROR"


# ---------------------------------------------------------------------------
# Small pure math helpers
# ---------------------------------------------------------------------------


def _finite_number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AddonError(f"{what} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise AddonError(f"{what} must be a finite number")
    return result


def _vec3(values: Any, what: str) -> Vec3:
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise AddonError(f"{what} must have 3 components")
    return (
        _finite_number(values[0], what),
        _finite_number(values[1], what),
        _finite_number(values[2], what),
    )


def normalize_quat(values: Any, what: str = "quaternion") -> Quat:
    """Validate and normalize a ``[w, x, y, z]`` quaternion."""
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        raise AddonError(f"{what} must have 4 components [w, x, y, z]")
    w = _finite_number(values[0], what)
    x = _finite_number(values[1], what)
    y = _finite_number(values[2], what)
    z = _finite_number(values[3], what)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if not math.isfinite(norm) or norm <= 1e-12:
        raise AddonError(f"{what} must be non-zero")
    return (w / norm, x / norm, y / norm, z / norm)


def canonicalize_quat(quat: Quat) -> Quat:
    """Choose a deterministic sign for a unit quaternion (``w >= 0``)."""
    w, x, y, z = quat
    if w < 0.0 or (w == 0.0 and (x < 0.0 or (x == 0.0 and (y < 0.0 or (y == 0.0 and z < 0.0))))):
        return (-w, -x, -y, -z)
    return quat


def quat_conjugate(quat: Quat) -> Quat:
    return (quat[0], -quat[1], -quat[2], -quat[3])


def quat_to_matrix(quat: Quat) -> tuple[tuple[float, float, float], ...]:
    """Rotation matrix (row-major 3x3) for a unit ``wxyz`` quaternion."""
    w, x, y, z = quat
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return (
        (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)),
        (2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)),
        (2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)),
    )


def _mat_vec(matrix: Sequence[Sequence[float]], vector: Vec3) -> Vec3:
    x, y, z = vector
    return (
        matrix[0][0] * x + matrix[0][1] * y + matrix[0][2] * z,
        matrix[1][0] * x + matrix[1][1] * y + matrix[1][2] * z,
        matrix[2][0] * x + matrix[2][1] * y + matrix[2][2] * z,
    )


def quat_rotate(quat: Quat, vector: Vec3) -> Vec3:
    """Rotate a 3-vector by a ``wxyz`` quaternion."""
    unit = normalize_quat(quat)
    return _mat_vec(quat_to_matrix(unit), vector)


def _vec_close(left: Sequence[float], right: Sequence[float], tolerance: float) -> bool:
    return all(abs(float(a) - float(b)) <= tolerance for a, b in zip(left, right))


def _quat_close(left: Quat, right: Quat) -> bool:
    dot = abs(sum(a * b for a, b in zip(left, right)))
    return dot >= _QUAT_DOT_TOLERANCE


# ---------------------------------------------------------------------------
# STL parsing / encoding (metric local STL wire format)
# ---------------------------------------------------------------------------


def parse_stl_triangles(data: bytes) -> tuple[Triangle, ...]:
    """Parse binary or ASCII STL bytes into a triangle soup.

    This importer is intentionally more permissive than the patch validator
    (workspace source meshes may use arbitrary file units or include degenerate
    triangles); it still rejects malformed structure, non-finite coordinates
    and absurdly large files.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise AddonError("STL payload must be bytes")
    payload = bytes(data)
    if not payload:
        raise AddonError("STL file is empty")
    if len(payload) >= 84:
        count = struct.unpack_from("<I", payload, 80)[0]
        if len(payload) == 84 + 50 * count:
            if count == 0:
                raise AddonError("STL file contains no triangles")
            if count > MAX_STL_LOAD_TRIANGLES:
                raise AddonError(f"STL exceeds {MAX_STL_LOAD_TRIANGLES} triangles")
            triangles: list[Triangle] = []
            for index in range(count):
                values = struct.unpack_from("<12f", payload, 84 + index * 50)
                coordinates = values[3:12]
                if not all(math.isfinite(value) for value in coordinates):
                    raise AddonError("STL contains non-finite coordinates")
                v0 = (float(values[3]), float(values[4]), float(values[5]))
                v1 = (float(values[6]), float(values[7]), float(values[8]))
                v2 = (float(values[9]), float(values[10]), float(values[11]))
                triangles.append((v0, v1, v2))
            return tuple(triangles)
    return _parse_ascii_stl(payload)


def _parse_ascii_stl(payload: bytes) -> tuple[Triangle, ...]:
    try:
        text = payload.decode("ascii")
    except UnicodeDecodeError as exc:
        raise AddonError("STL is neither a valid binary nor ASCII STL") from exc
    triangles: list[Triangle] = []
    vertices: list[Vec3] = []
    in_solid = False
    saw_solid = False
    in_loop = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lowered = line.lower()
        if lowered.startswith("solid"):
            if in_solid:
                raise AddonError("malformed ASCII STL: nested solid")
            in_solid = True
            saw_solid = True
            continue
        if lowered.startswith("endsolid"):
            if not in_solid or vertices or in_loop:
                raise AddonError("malformed ASCII STL: unexpected endsolid")
            in_solid = False
            continue
        if not in_solid:
            raise AddonError("malformed ASCII STL: content outside solid")
        if lowered.startswith("facet"):
            if in_loop or vertices:
                raise AddonError("malformed ASCII STL: nested facet")
            parts = line.split()
            if len(parts) != 5 or parts[1].lower() != "normal":
                raise AddonError("malformed ASCII STL facet header")
            for token in parts[2:]:
                _ascii_float(token)
        elif lowered == "outer loop":
            if in_loop or vertices:
                raise AddonError("malformed ASCII STL outer loop")
            in_loop = True
        elif lowered.startswith("vertex"):
            if not in_loop or len(vertices) >= 3:
                raise AddonError("malformed ASCII STL vertex")
            parts = line.split()
            if len(parts) != 4:
                raise AddonError("malformed ASCII STL vertex")
            vertices.append(
                (_ascii_float(parts[1]), _ascii_float(parts[2]), _ascii_float(parts[3]))
            )
        elif lowered == "endloop":
            if not in_loop or len(vertices) != 3:
                raise AddonError("malformed ASCII STL endloop")
            in_loop = False
        elif lowered.startswith("endfacet"):
            if in_loop or len(vertices) != 3:
                raise AddonError("malformed ASCII STL endfacet")
            triangles.append((vertices[0], vertices[1], vertices[2]))
            if len(triangles) > MAX_STL_LOAD_TRIANGLES:
                raise AddonError(f"STL exceeds {MAX_STL_LOAD_TRIANGLES} triangles")
            vertices = []
        else:
            raise AddonError(f"malformed ASCII STL line: {line[:80]!r}")
    if not saw_solid or in_solid or in_loop or vertices or not triangles:
        raise AddonError("malformed ASCII STL: incomplete solid")
    return tuple(triangles)


def _ascii_float(token: str) -> float:
    try:
        value = float(token)
    except ValueError as exc:
        raise AddonError(f"invalid STL number: {token!r}") from exc
    if not math.isfinite(value):
        raise AddonError("STL contains non-finite coordinates")
    return value


def encode_binary_stl(triangles: Sequence[Triangle]) -> bytes:
    """Encode a triangle soup as deterministic binary STL bytes."""
    if not triangles:
        raise AddonError("cannot encode an STL with no triangles")
    if len(triangles) > patch_schema.MAX_STL_TRIANGLES:
        raise PatchValidationError(
            f"STL exceeds {patch_schema.MAX_STL_TRIANGLES} triangles"
        )
    output = bytearray(_STL_HEADER.ljust(80, b"\x00"))
    output += struct.pack("<I", len(triangles))
    for v0, v1, v2 in triangles:
        values = (*v0, *v1, *v2)
        if not all(math.isfinite(value) for value in values):
            raise AddonError("STL contains non-finite coordinates")
        ux, uy, uz = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
        vx, vy, vz = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        length = math.sqrt(nx * nx + ny * ny + nz * nz)
        if length > 0.0 and math.isfinite(length):
            nx, ny, nz = nx / length, ny / length, nz / length
        else:
            nx, ny, nz = 0.0, 0.0, 0.0
        try:
            output += struct.pack(
                "<12fH",
                nx,
                ny,
                nz,
                v0[0],
                v0[1],
                v0[2],
                v1[0],
                v1[1],
                v1[2],
                v2[0],
                v2[1],
                v2[2],
                0,
            )
        except (OverflowError, struct.error) as exc:
            raise AddonError("STL coordinates are out of float32 range") from exc
    return bytes(output)


# ---------------------------------------------------------------------------
# Workspace scene plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BodyPlan:
    id: str
    name: str | None
    parent: str | None
    pos: Vec3
    quat: Quat
    patchable: bool


@dataclass(frozen=True)
class MeshPlan:
    id: str
    name: str | None
    source_path: str | None
    workspace_path: str | None
    scale: Vec3
    ref_pos: Vec3
    ref_quat: Quat
    protected: bool
    # Triangle soup in the geom-local frame after applying scale/ref_pos/ref_quat.
    triangles_local: tuple[Triangle, ...]


@dataclass(frozen=True)
class GeomPlan:
    id: str
    name: str | None
    body: str
    type: str
    role: str
    patchable: bool
    pos: Vec3
    quat: Quat
    size: Vec3
    rgba: tuple[float, float, float, float]
    material: str | None
    mesh: str | None
    scale: Vec3
    group: int
    contype: int
    conaffinity: int
    mjcf_class: str | None
    source_path: str | None
    workspace_path: str | None
    editable: bool
    protected: bool


@dataclass(frozen=True)
class ScenePlan:
    workspace: dict[str, Any]
    manifest: dict[str, Any]
    profile: dict[str, Any] | None
    bodies: tuple[BodyPlan, ...]
    geoms: tuple[GeomPlan, ...]
    meshes: tuple[MeshPlan, ...]
    mesh_bytes: Mapping[str, bytes]
    protection_patterns: tuple[str, ...]
    protected_mesh_ids: tuple[str, ...]
    collision_rule_violations: tuple[str, ...]
    body_map: Mapping[str, BodyPlan]
    geom_map: Mapping[str, GeomPlan]
    mesh_map: Mapping[str, MeshPlan]

    def geoms_using_source_path(self, source_path: str) -> tuple[GeomPlan, ...]:
        return tuple(geom for geom in self.geoms if geom.source_path == source_path)

    def original_snapshot(self) -> dict[str, "MeshSnapshot"]:
        return original_snapshot(self)


def _as_vec3(values: Any) -> Vec3:
    return (float(values[0]), float(values[1]), float(values[2]))


def build_scene_plan(contents: WorkspaceContents) -> ScenePlan:
    """Build a bpy-neutral scene plan from a verified workspace."""
    manifest = contents.manifest
    validate_manifest(manifest)
    profile = contents.profile
    source = manifest["source"]

    protected_ids: set[str] = set()
    violations: tuple[str, ...] = ()
    patterns: tuple[str, ...] = ()
    if profile is not None:
        protected_ids = profile_schema.protected_mesh_ids(profile, manifest)
        violations = tuple(profile_schema.check_collision_rules(profile, manifest))
        patterns = tuple(str(item) for item in profile.get("protected_parts", []))

    raw_cache: dict[str, tuple[Triangle, ...]] = {}
    mesh_bytes: dict[str, bytes] = {}
    mesh_plans: list[MeshPlan] = []
    mesh_map: dict[str, MeshPlan] = {}
    for record in manifest["meshes"]:
        mesh_id = str(record["id"])
        source_path = record["source_path"]
        workspace_path = record["workspace_path"]
        scale = _as_vec3(record["scale"])
        ref_pos = _as_vec3(record["ref_pos"])
        ref_quat = normalize_quat(record["ref_quat"], f"mesh {mesh_id!r} ref_quat")
        triangles_local: tuple[Triangle, ...] = ()
        if source_path is not None:
            assert workspace_path is not None
            payload = contents.files.get(workspace_path)
            if payload is None:
                raise AddonError(
                    f"workspace is missing mesh file {workspace_path!r} for mesh {mesh_id!r}"
                )
            mesh_bytes[source_path] = payload
            if not source_path.lower().endswith(".stl"):
                # Geometry patches only support metric STL replacements; keep the
                # workspace usable while leaving non-STL meshes display-unsupported.
                raw = None
            else:
                raw = raw_cache.get(source_path)
                if raw is None:
                    try:
                        raw = parse_stl_triangles(payload)
                    except AddonError as exc:
                        raise AddonError(f"mesh file {source_path!r}: {exc}") from exc
                    raw_cache[source_path] = raw
            if raw is not None:
                inverse_ref = quat_to_matrix(quat_conjugate(ref_quat))
                # The linear mesh transform is diag(scale) @ R(ref_quat)^T; its
                # determinant has the sign of the scale product. A negative
                # determinant reflects geometry, so reverse triangle winding to
                # keep normals matching MuJoCo's compiled mesh (MuJoCo also
                # reverses faces for negative scale).
                mesh_reflects = scale[0] * scale[1] * scale[2] < 0.0
                transformed: list[Triangle] = []
                for triangle in raw:
                    local_triangle: list[Vec3] = []
                    for vertex in triangle:
                        shifted = (
                            vertex[0] - ref_pos[0],
                            vertex[1] - ref_pos[1],
                            vertex[2] - ref_pos[2],
                        )
                        rotated = _mat_vec(inverse_ref, shifted)
                        local_triangle.append(
                            (
                                rotated[0] * scale[0],
                                rotated[1] * scale[1],
                                rotated[2] * scale[2],
                            )
                        )
                    if mesh_reflects:
                        transformed.append(
                            (local_triangle[0], local_triangle[2], local_triangle[1])
                        )
                    else:
                        transformed.append(
                            (local_triangle[0], local_triangle[1], local_triangle[2])
                        )
                triangles_local = tuple(transformed)
        plan = MeshPlan(
            id=mesh_id,
            name=record["name"],
            source_path=source_path,
            workspace_path=workspace_path,
            scale=scale,
            ref_pos=ref_pos,
            ref_quat=ref_quat,
            protected=mesh_id in protected_ids,
            triangles_local=triangles_local,
        )
        mesh_plans.append(plan)
        mesh_map[mesh_id] = plan

    body_plans: list[BodyPlan] = []
    body_map: dict[str, BodyPlan] = {}
    for record in manifest["bodies"]:
        body_id = str(record["id"])
        if body_id == "world":
            continue
        plan = BodyPlan(
            id=body_id,
            name=record["name"],
            parent=record["parent"],
            pos=_as_vec3(record["pos"]),
            quat=tuple(float(v) for v in record["quat"]),  # type: ignore[arg-type]
            patchable=bool(record["patchable"]),
        )
        body_plans.append(plan)
        body_map[body_id] = plan

    geom_plans: list[GeomPlan] = []
    geom_map: dict[str, GeomPlan] = {}
    for record in manifest["geoms"]:
        geom_id = str(record["id"])
        mesh_id = record["mesh"]
        mesh_record = mesh_map.get(mesh_id) if isinstance(mesh_id, str) else None
        source_path = mesh_record.source_path if mesh_record is not None else None
        workspace_path = mesh_record.workspace_path if mesh_record is not None else None
        protected = bool(mesh_id is not None and mesh_id in protected_ids)
        editable = bool(
            record["type"] == "mesh"
            and record["patchable"]
            and source_path is not None
            and mesh_record is not None
            and mesh_record.triangles_local
        )
        rgba_values = tuple(float(v) for v in record["rgba"])
        plan = GeomPlan(
            id=geom_id,
            name=record["name"],
            body=str(record["body"]),
            type=str(record["type"]),
            role=str(record["role"]),
            patchable=bool(record["patchable"]),
            pos=_as_vec3(record["pos"]),
            quat=tuple(float(v) for v in record["quat"]),  # type: ignore[arg-type]
            size=_as_vec3(record["size"]),
            rgba=(
                rgba_values[0],
                rgba_values[1],
                rgba_values[2],
                rgba_values[3],
            ),
            material=record["material"],
            mesh=mesh_id,
            scale=_as_vec3(record["scale"]),
            group=int(record["group"]),
            contype=int(record["contype"]),
            conaffinity=int(record["conaffinity"]),
            mjcf_class=record["mjcf_class"],
            source_path=source_path,
            workspace_path=workspace_path,
            editable=editable,
            protected=protected,
        )
        geom_plans.append(plan)
        geom_map[geom_id] = plan

    return ScenePlan(
        workspace=contents.workspace,
        manifest=manifest,
        profile=profile,
        bodies=tuple(body_plans),
        geoms=tuple(geom_plans),
        meshes=tuple(mesh_plans),
        mesh_bytes=dict(mesh_bytes),
        protection_patterns=patterns,
        protected_mesh_ids=tuple(sorted(protected_ids)),
        collision_rule_violations=violations,
        body_map=body_map,
        geom_map=geom_map,
        mesh_map=mesh_map,
    )


def load_workspace_plan(archive: bytes) -> ScenePlan:
    """Verify an untrusted workspace ZIP and return its scene plan."""
    return build_scene_plan(read_workspace_zip(archive))


@dataclass(frozen=True)
class BodySnapshot:
    """Body-empty transform as currently found in the Blender scene."""

    body_id: str
    pos: Vec3
    quat: Quat
    scale: Vec3 = (1.0, 1.0, 1.0)
    parent: str | None = None


def original_body_transforms(plan: ScenePlan) -> dict[str, BodySnapshot]:
    return {
        body.id: BodySnapshot(
            body_id=body.id,
            pos=body.pos,
            quat=normalize_quat(body.quat, f"body {body.id!r} quat"),
            scale=(1.0, 1.0, 1.0),
            parent=None if body.parent in (None, "world") else body.parent,
        )
        for body in plan.bodies
    }


def validate_body_transforms(
    plan: ScenePlan,
    transforms: Mapping[str, BodySnapshot] | Iterable[BodySnapshot],
    *,
    tolerance: float = DEFAULT_TOLERANCE,
) -> None:
    """Refuse exports when a body empty was moved, rotated or scaled.

    The geometry-patch contract keeps body kinematics unchanged, so body frames
    are read-only reference transforms taken from the workspace.
    """
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise AddonError("tolerance must be a finite non-negative number")
    mapping: dict[str, BodySnapshot] = {}
    if isinstance(transforms, Mapping):
        for key, value in transforms.items():
            if not isinstance(key, str) or not isinstance(value, BodySnapshot):
                raise AddonError("body transforms must map body id strings to BodySnapshot values")
            if value.body_id != key:
                raise AddonError(
                    f"body transform key {key!r} does not match body_id {value.body_id!r}"
                )
            mapping[key] = value
    else:
        for value in transforms:
            if not isinstance(value, BodySnapshot):
                raise AddonError("body transform entries must be BodySnapshot values")
            if value.body_id in mapping:
                raise AddonError(f"duplicate body transform for {value.body_id!r}")
            mapping[value.body_id] = value

    plan_ids = {body.id for body in plan.bodies}
    unknown = sorted(set(mapping) - plan_ids)
    if unknown:
        raise AddonError(
            "body transform snapshot contains unknown body id(s): " + ", ".join(unknown)
        )
    problems: list[str] = []
    for body in plan.bodies:
        snap = mapping.get(body.id)
        if snap is None:
            problems.append(f"body {body.id!r} object is missing")
            continue
        pos = _vec3(snap.pos, f"body {body.id!r} pos")
        quat = normalize_quat(snap.quat, f"body {body.id!r} quat")
        scale = _vec3(snap.scale, f"body {body.id!r} scale")
        expected_quat = normalize_quat(body.quat, f"body {body.id!r} quat")
        expected_parent = None if body.parent in (None, "world") else body.parent
        if snap.parent != expected_parent:
            problems.append(
                f"body {body.id!r} parent changed ({snap.parent!r} != {expected_parent!r})"
            )
        elif not _vec_close(pos, body.pos, tolerance):
            problems.append(f"body {body.id!r} was moved")
        elif not _quat_close(quat, expected_quat):
            problems.append(f"body {body.id!r} was rotated")
        elif not _vec_close(scale, (1.0, 1.0, 1.0), tolerance):
            problems.append(f"body {body.id!r} was scaled")
    if problems:
        raise AddonError(
            "body empties must stay at the workspace pose (kinematics are fixed and "
            "body frames are locked). Reset these body objects or re-import the "
            "workspace ZIP: " + "; ".join(problems)
        )


def workspace_summary(plan: ScenePlan) -> dict[str, Any]:
    """Summary displayed by the add-on panel (read from the workspace package)."""
    source = plan.manifest["source"]
    profile = plan.profile
    return {
        "model_id": source["model_id"],
        "model_name": source["model_name"],
        "revision_id": source["revision_id"],
        "revision_number": source["revision_number"],
        "body_count": len(plan.bodies),
        "body_ids": [body.id for body in plan.bodies],
        "geom_count": len(plan.geoms),
        "mesh_geom_count": sum(1 for geom in plan.geoms if geom.type == "mesh"),
        "editable_geom_ids": [geom.id for geom in plan.geoms if geom.editable],
        "unsupported_mesh_geom_ids": [
            geom.id
            for geom in plan.geoms
            if geom.type == "mesh"
            and geom.mesh is not None
            and geom.mesh in plan.mesh_map
            and plan.mesh_map[geom.mesh].source_path is not None
            and not plan.mesh_map[geom.mesh].triangles_local
        ],
        "has_profile": profile is not None,
        "protected_patterns": list(plan.protection_patterns),
        "protected_mesh_ids": list(plan.protected_mesh_ids),
        "protected_geom_ids": [geom.id for geom in plan.geoms if geom.protected],
        "collision_rule_count": len(profile.get("collision_rules", [])) if profile else 0,
        "collision_rule_violations": list(plan.collision_rule_violations),
    }


# ---------------------------------------------------------------------------
# Editable scene snapshot and patch export
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MeshSnapshot:
    """Current Blender state of one mesh geom.

    ``pos``/``quat`` describe the object's geom pose in its owning body frame
    (``quat`` is ``wxyz``); ``vertices`` are the mesh vertices already expressed
    in the body frame (object scale/shear baked in); ``triangles`` index into
    ``vertices``. ``flip_winding`` is true when the object's linear transform
    relative to the body frame has negative determinant (object negative scale),
    so exported STL triangles must be reversed. ``deleted`` marks an explicitly
    removed geom.
    """

    geom_id: str
    pos: Vec3
    quat: Quat
    vertices: tuple[Vec3, ...]
    triangles: tuple[tuple[int, int, int], ...]
    deleted: bool = False
    flip_winding: bool = False


@dataclass(frozen=True)
class PatchExportResult:
    empty: bool
    spec: dict[str, Any]
    mesh_files: Mapping[str, bytes]
    normalized_spec: dict[str, Any] | None
    mesh_stats: Mapping[str, dict[str, Any]]
    change_count: int

    def spec_bytes(self) -> bytes:
        return _spec_bytes(self.spec)

    def to_zip_bytes(self) -> bytes:
        if self.empty:
            raise AddonError("no changes to export: the patch is empty")
        members: dict[str, bytes] = {patch_schema.PATCH_SPEC_FILENAME: self.spec_bytes()}
        for source_path, payload in self.mesh_files.items():
            members[f"{patch_schema.PATCH_MESH_PREFIX}{source_path}"] = payload
        return _encode_patch_zip(members)


def _original_local_geometry(
    plan: ScenePlan, geom: GeomPlan
) -> tuple[tuple[Vec3, ...], tuple[tuple[int, int, int], ...]]:
    if geom.mesh is None or geom.mesh not in plan.mesh_map:
        raise AddonError(f"geom {geom.id!r} has no workspace mesh record")
    mesh = plan.mesh_map[geom.mesh]
    if mesh.source_path is None or not mesh.triangles_local:
        raise AddonError(f"geom {geom.id!r} has no workspace mesh file to edit")
    vertices: list[Vec3] = []
    triangles: list[tuple[int, int, int]] = []
    for triangle in mesh.triangles_local:
        vertices.extend(triangle)
        start = len(vertices) - 3
        triangles.append((start, start + 1, start + 2))
    return tuple(vertices), tuple(triangles)


def _original_geom_snapshot(plan: ScenePlan, geom: GeomPlan) -> MeshSnapshot:
    local_vertices, triangles = _original_local_geometry(plan, geom)
    pos = geom.pos
    quat = normalize_quat(geom.quat, f"geom {geom.id!r} quat")
    rotation = quat_to_matrix(quat)
    vertices: list[Vec3] = []
    for vertex in local_vertices:
        rotated = _mat_vec(rotation, vertex)
        vertices.append((pos[0] + rotated[0], pos[1] + rotated[1], pos[2] + rotated[2]))
    return MeshSnapshot(
        geom_id=geom.id,
        pos=pos,
        quat=quat,
        vertices=tuple(vertices),
        triangles=triangles,
        deleted=False,
    )


def original_snapshot(plan: ScenePlan) -> dict[str, MeshSnapshot]:
    """Snapshot matching the unmodified workspace (exports as an empty patch)."""
    result: dict[str, MeshSnapshot] = {}
    for geom in plan.geoms:
        if geom.type != "mesh":
            continue
        mesh = plan.mesh_map.get(geom.mesh) if geom.mesh else None
        if mesh is None or mesh.source_path is None or not mesh.triangles_local:
            continue
        result[geom.id] = _original_geom_snapshot(plan, geom)
    return result


def snapshot_from_local_vertices(
    plan: ScenePlan,
    geom_id: str,
    local_vertices: Sequence[Sequence[float]],
    *,
    triangles: Sequence[Sequence[int]] | None = None,
    pos: Sequence[float] | None = None,
    quat: Sequence[float] | None = None,
    deleted: bool = False,
    flip_winding: bool = False,
) -> MeshSnapshot:
    """Build a :class:`MeshSnapshot` from geom-local vertices and pose.

    Convenient for tests and for constructing an edit without Blender: the
    local vertices are placed in the body frame with the (new) geom pose. Set
    ``flip_winding`` when the object transform that produced them has a negative
    determinant (for example an object scale with an odd number of negative axes).
    """
    if not isinstance(flip_winding, bool):
        raise AddonError("flip_winding must be a boolean")
    if deleted:
        return MeshSnapshot(
            geom_id=geom_id,
            pos=(0.0, 0.0, 0.0),
            quat=(1.0, 0.0, 0.0, 0.0),
            vertices=(),
            triangles=(),
            deleted=True,
        )
    geom = plan.geom_map.get(geom_id)
    if geom is None:
        raise AddonError(f"unknown geom {geom_id!r}")
    original = _original_geom_snapshot(plan, geom)
    new_pos = original.pos if pos is None else _vec3(pos, "geom pos")
    new_quat = original.quat if quat is None else canonicalize_quat(
        normalize_quat(quat, "geom quat")
    )
    local = tuple(_vec3(item, "vertex") for item in local_vertices)
    if triangles is None:
        if len(local) % 3 != 0:
            raise AddonError("local vertices must be a multiple of 3 when triangles are omitted")
        tri_indices = tuple((i, i + 1, i + 2) for i in range(0, len(local), 3))
    else:
        tri_indices = tuple(tuple(int(v) for v in tri) for tri in triangles)
    rotation = quat_to_matrix(new_quat)
    body_vertices: list[Vec3] = []
    for vertex in local:
        rotated = _mat_vec(rotation, vertex)
        body_vertices.append(
            (new_pos[0] + rotated[0], new_pos[1] + rotated[1], new_pos[2] + rotated[2])
        )
    return MeshSnapshot(
        geom_id=geom_id,
        pos=new_pos,
        quat=new_quat,
        vertices=tuple(body_vertices),
        triangles=tri_indices,
        deleted=False,
        flip_winding=flip_winding,
    )


def _sanitize_snapshot(
    snapshot: MeshSnapshot,
) -> tuple[Vec3, Quat, tuple[Vec3, ...], tuple[tuple[int, int, int], ...], bool]:
    pos = _vec3(snapshot.pos, f"geom {snapshot.geom_id!r} pos")
    quat = normalize_quat(snapshot.quat, f"geom {snapshot.geom_id!r} quat")
    vertices = tuple(_vec3(vertex, f"geom {snapshot.geom_id!r} vertex") for vertex in snapshot.vertices)
    triangles: list[tuple[int, int, int]] = []
    for tri in snapshot.triangles:
        if not isinstance(tri, (list, tuple)) or len(tri) != 3:
            raise AddonError(f"geom {snapshot.geom_id!r} has an invalid triangle")
        corners: list[int] = []
        for index in tri:
            if isinstance(index, bool) or not isinstance(index, int):
                raise AddonError(f"geom {snapshot.geom_id!r} has a non-integer triangle index")
            if index < 0 or index >= len(vertices):
                raise AddonError(f"geom {snapshot.geom_id!r} triangle index is out of range")
            corners.append(index)
        triangles.append((corners[0], corners[1], corners[2]))
    if not vertices or not triangles:
        raise AddonError(f"geom {snapshot.geom_id!r} has no triangles")
    if not isinstance(snapshot.flip_winding, bool):
        raise AddonError(f"geom {snapshot.geom_id!r} flip_winding must be a boolean")
    return pos, quat, vertices, tuple(triangles), snapshot.flip_winding


def _triangles_close(
    left: Sequence[Triangle], right: Sequence[Triangle], tolerance: float
) -> bool:
    if len(left) != len(right):
        return False
    return all(
        _vec_close(a, b, tolerance)
        for tri_a, tri_b in zip(left, right)
        for a, b in zip(tri_a, tri_b)
    )


def _spec_bytes(spec: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(spec, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    ).encode("utf-8")


def _compression_ratio_within_limit(payload: bytes) -> bool:
    if not payload:
        return True
    compressor = zlib.compressobj(zlib.Z_DEFAULT_COMPRESSION, zlib.DEFLATED, -15)
    compressed = compressor.compress(payload) + compressor.flush()
    if not compressed:
        return False
    return len(payload) / len(compressed) <= 50


def _encode_patch_zip(members: Mapping[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(members):
            payload = members[path]
            info = zipfile.ZipInfo(path, date_time=_ZIP_TIMESTAMP)
            info.compress_type = (
                zipfile.ZIP_DEFLATED
                if _compression_ratio_within_limit(payload)
                else zipfile.ZIP_STORED
            )
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, payload)
    return buffer.getvalue()


def _normalize_snapshot_input(
    snapshot: Mapping[str, MeshSnapshot] | Iterable[MeshSnapshot],
) -> dict[str, MeshSnapshot]:
    result: dict[str, MeshSnapshot] = {}
    if isinstance(snapshot, Mapping):
        entries = list(snapshot.items())
        for key, value in entries:
            if not isinstance(key, str) or not isinstance(value, MeshSnapshot):
                raise AddonError("snapshot must map geom id strings to MeshSnapshot values")
            if value.geom_id != key:
                raise AddonError(
                    f"snapshot key {key!r} does not match MeshSnapshot.geom_id {value.geom_id!r}"
                )
            result[key] = value
    else:
        for value in snapshot:
            if not isinstance(value, MeshSnapshot):
                raise AddonError("snapshot entries must be MeshSnapshot values")
            if value.geom_id in result:
                raise AddonError(f"duplicate snapshot entry for geom {value.geom_id!r}")
            result[value.geom_id] = value
    return result


def export_patch(
    plan: ScenePlan,
    snapshot: Mapping[str, MeshSnapshot] | Iterable[MeshSnapshot],
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    validate: bool = True,
    allow_shared_mesh_replace: bool = False,
    allow_all_users: bool = False,
) -> PatchExportResult:
    """Compare an edited snapshot with the workspace and build a patch package.

    With no edits the result is empty (no operations, no mesh files). The
    returned patch is validated locally with the shared ``orbit_blender.patch``
    code against the workspace manifest, profile and source hashes.

    Shared mesh files are protected by default: replacing a file used by more
    than one geom requires ``allow_shared_mesh_replace=True`` (emits ``geoms``
    with every named user), and replacing a file used by an unnamed /
    non-patchable geom additionally requires ``allow_all_users=True`` (emits
    ``all_users: true``).
    """
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise AddonError("tolerance must be a finite non-negative number")
    if not isinstance(allow_shared_mesh_replace, bool):
        raise AddonError("allow_shared_mesh_replace must be a boolean")
    if not isinstance(allow_all_users, bool):
        raise AddonError("allow_all_users must be a boolean")
    snaps = _normalize_snapshot_input(snapshot)
    source = plan.manifest["source"]

    geom_ops: list[dict[str, Any]] = []
    mesh_candidates: dict[str, list[tuple[str, tuple[Triangle, ...], bytes]]] = {}

    for geom_id in sorted(snaps):
        snap = snaps[geom_id]
        geom = plan.geom_map.get(geom_id)
        if geom is None:
            raise AddonError(f"snapshot references unknown geom {geom_id!r}")
        if geom.type != "mesh":
            raise AddonError(f"geom {geom_id!r} is not a mesh geom")
        original = _original_geom_snapshot(plan, geom)
        if snap.deleted:
            if not geom.patchable:
                raise AddonError(
                    f"geom {geom_id!r} is not patchable and cannot be deleted"
                )
            geom_ops.append({"action": "delete", "id": geom_id})
            continue

        pos, quat, vertices, triangles, flip_winding = _sanitize_snapshot(snap)
        pos_changed = not _vec_close(pos, original.pos, tolerance)
        quat_changed = not _quat_close(quat, original.quat)
        final_pos = pos if pos_changed else original.pos
        final_quat = canonicalize_quat(quat) if quat_changed else original.quat

        # Compare geometry in the geom-local frame so a pure object move/rotate
        # does not look like a mesh edit. A negative object determinant reflects
        # the local geometry, so reverse triangle winding for export.
        original_local, original_local_triangles = _original_local_geometry(plan, geom)
        current_to_local = quat_to_matrix(quat_conjugate(quat))
        current_local: list[Vec3] = []
        for vertex in vertices:
            delta = (
                vertex[0] - pos[0],
                vertex[1] - pos[1],
                vertex[2] - pos[2],
            )
            current_local.append(_mat_vec(current_to_local, delta))
        effective_triangles = (
            tuple((a, c, b) for a, b, c in triangles)
            if flip_winding
            else triangles
        )
        geometry_changed = not (
            len(current_local) == len(original_local)
            and len(effective_triangles) == len(original_local_triangles)
            and effective_triangles == original_local_triangles
            and all(
                _vec_close(a, b, tolerance)
                for a, b in zip(current_local, original_local)
            )
        )

        if geometry_changed:
            # Convert body-frame vertices to geom-local coordinates of the new pose.
            inverse_parts = quat_to_matrix(quat_conjugate(final_quat))
            local_vertices: list[Vec3] = []
            for vertex in vertices:
                delta = (
                    vertex[0] - final_pos[0],
                    vertex[1] - final_pos[1],
                    vertex[2] - final_pos[2],
                )
                local_vertices.append(_mat_vec(inverse_parts, delta))
            local_triangles = tuple(
                (
                    local_vertices[a],
                    local_vertices[b],
                    local_vertices[c],
                )
                for a, b, c in effective_triangles
            )
            payload = encode_binary_stl(local_triangles)
            if geom.source_path is None:
                raise AddonError(
                    f"geom {geom_id!r} has no source mesh file and cannot be replaced"
                )
            mesh_candidates.setdefault(geom.source_path, []).append(
                (geom_id, local_triangles, payload)
            )

        if pos_changed or quat_changed:
            if not geom.patchable:
                raise AddonError(
                    f"geom {geom_id!r} is not patchable; restore its object transform"
                )
            op: dict[str, Any] = {"action": "update", "id": geom_id}
            if pos_changed:
                op["pos"] = [float(value) for value in final_pos]
            if quat_changed:
                op["quat"] = [float(value) for value in final_quat]
            geom_ops.append(op)

    mesh_ops: list[dict[str, Any]] = []
    mesh_files: dict[str, bytes] = {}
    for source_path in sorted(mesh_candidates):
        entries = mesh_candidates[source_path]
        first_id, first_triangles, first_payload = entries[0]
        for other_id, other_triangles, _ in entries[1:]:
            if not _triangles_close(first_triangles, other_triangles, tolerance):
                raise AddonError(
                    f"mesh file {source_path!r} is shared by geoms {first_id!r} and "
                    f"{other_id!r} but was edited to different geometries; keep shared "
                    "mesh edits identical"
                )
        affected = plan.geoms_using_source_path(source_path)
        affected_ids = sorted(geom.id for geom in affected)
        non_patchable_ids = sorted(geom.id for geom in affected if not geom.patchable)
        edited_ids = {entry[0] for entry in entries}
        if len(affected) > 1 and not allow_shared_mesh_replace:
            not_identically = [geom_id for geom_id in affected_ids if geom_id not in edited_ids]
            detail = (
                f"not edited identically: {', '.join(not_identically)}"
                if not_identically
                else "every user was edited, but replacing a shared mesh file must still be explicit"
            )
            raise AddonError(
                f"mesh file {source_path!r} is shared by geoms {', '.join(affected_ids)}; "
                f"replacing it changes every user ({detail}). Enable the explicit shared-mesh "
                "replacement option to replace this file for all users."
            )
        if non_patchable_ids and not allow_all_users:
            raise AddonError(
                f"mesh file {source_path!r} is used by non-patchable geom(s) "
                f"{', '.join(non_patchable_ids)}; replacing it would change them via "
                "all_users. Enable the explicit all-users replacement option to proceed."
            )
        op = {"action": "replace", "source_path": source_path}
        if non_patchable_ids:
            op["all_users"] = True
        elif len(affected) > 1:
            op["geoms"] = affected_ids
        mesh_ops.append(op)
        mesh_files[source_path] = first_payload

    geom_ops.sort(key=lambda item: (str(item["id"]), str(item["action"])))
    spec: dict[str, Any] = {
        "schema_version": patch_schema.PATCH_SPEC_SCHEMA_VERSION,
        "kind": patch_schema.PATCH_SPEC_KIND,
        "revision_id": source["revision_id"],
        "source_hashes": dict(source["source_hashes"]),
        "meshes": mesh_ops,
        "geoms": geom_ops,
        "sites": [],
    }
    if not mesh_ops and not geom_ops:
        return PatchExportResult(
            empty=True,
            spec=spec,
            mesh_files={},
            normalized_spec=None,
            mesh_stats={},
            change_count=0,
        )

    spec_bytes = _spec_bytes(spec)
    if not validate:
        return PatchExportResult(
            empty=False,
            spec=spec,
            mesh_files=mesh_files,
            normalized_spec=None,
            mesh_stats={},
            change_count=len(mesh_ops) + len(geom_ops),
        )
    package_meshes = {
        f"{patch_schema.PATCH_MESH_PREFIX}{source_path}": payload
        for source_path, payload in mesh_files.items()
    }
    normalized, validated_files, stats = patch_schema.validate_patch_package(
        spec_bytes,
        package_meshes,
        manifest=plan.manifest,
        profile=plan.profile,
        existing_files=set(source["source_hashes"].keys()),
    )
    return PatchExportResult(
        empty=False,
        spec=normalized,
        mesh_files=dict(validated_files),
        normalized_spec=normalized,
        mesh_stats=stats,
        change_count=len(mesh_ops) + len(geom_ops),
    )

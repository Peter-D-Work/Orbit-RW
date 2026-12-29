"""Apply Blender geometry patches as new model revisions (ORW-76 / PET-187).

The shared ``tools/orbit_blender.patch`` module owns the untrusted-input
format/STL/XML validation so the Blender add-on and backend agree. This module
binds a patch package to a revision, checks overrides/tasks for dangling name
references, compiles both models on CPU, verifies kinematic and inertial
invariants, and (unless ``dry_run``) calls ``create_bundle_revision`` so the new
revision owns a fresh bundle while the original bundle stays untouched.
"""

from __future__ import annotations

import copy
import hashlib
import io
import math
import re
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TYPE_CHECKING

import mujoco

_TOOLS_DIR = Path(__file__).resolve().parents[4] / "tools"
if (_TOOLS_DIR / "orbit_blender").is_dir() and str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from orbit_backend.mjcf.errors import (
    GeometryPatchConflict,
    GeometryPatchRejected,
    InvalidGeometryPatch,
    InvalidMjcfPackage,
    StaleGeometryPatch,
    XxeRejected,
)
from orbit_backend.mjcf.overrides import OverrideError, apply_overrides
from orbit_backend.mjcf.package import MjcfPackage
from orbit_backend.mjcf.security import (
    assert_package_paths_contained,
    collect_unsupported_features,
    parse_mjcf_xml,
)
from orbit_backend.mjcf.structure import build_diagnostics, extract_structure, validation_status_for
from orbit_backend.storage.artifacts import StoredFile
from orbit_backend.domain import ModelRevision, RobotModel, TaskDefinition, TaskRevision
from orbit_backend.db.repository import Repository
from orbit_blender import patch as patch_schema
from orbit_blender import profile as profile_schema
from orbit_blender.patch import (
    MAX_PATCH_MESH_BYTES,
    MAX_PATCH_MESH_FILES,
    MAX_PATCH_TOTAL_MESH_BYTES,
    MAX_SPEC_BYTES,
    PATCH_MESH_PREFIX,
    PATCH_SPEC_FILENAME,
    apply_geometry_patch,
    validate_patch_package,
)
from orbit_blender.errors import (
    OrbitBlenderError,
    PatchStaleError,
    PatchValidationError,
)
from orbit_blender.mjcf import build_scene_manifest
from orbit_blender.paths import canonicalize_compiled_xml, normalize_relative_path

if TYPE_CHECKING:  # pragma: no cover
    from orbit_backend.mjcf.service import ModelImportService

_TEMP_PATH_PATTERN = re.compile(r"/[^\s\"'<>]*orbit-mjcf-[A-Za-z0-9_-]+/?")
_MAX_ZIP_MEMBERS = MAX_PATCH_MESH_FILES + 1
_MAX_ZIP_COMPRESSION_RATIO = 100


@dataclass(frozen=True)
class GeometryPatchResult:
    model: RobotModel
    parent_revision: ModelRevision
    new_revision: ModelRevision | None
    dry_run: bool
    diff: dict[str, list[dict[str, Any]]]
    changed_files: list[str]
    dangling_references: list[dict[str, Any]]
    compile_info: dict[str, Any]
    invariants: dict[str, Any]
    diagnostics: list[dict[str, Any]]
    validation_status: str
    structure: dict[str, Any]
    files: list[StoredFile]
    content_sha256: str | None
    warnings: list[str] = field(default_factory=list)
    mesh_stats: dict[str, dict[str, Any]] = field(default_factory=dict)


def load_patch_zip(data: bytes) -> tuple[bytes, dict[str, bytes]]:
    """Safely unpack a patch ZIP (``replacement_spec.json`` + ``meshes/...``)."""
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise InvalidGeometryPatch("patch archive is empty")
    if len(data) > MAX_PATCH_TOTAL_MESH_BYTES + MAX_SPEC_BYTES + 1024 * 1024:
        raise InvalidGeometryPatch("patch archive is too large")
    try:
        archive = zipfile.ZipFile(io.BytesIO(bytes(data)))
    except (zipfile.BadZipFile, zipfile.LargeZipFile, ValueError, OSError) as exc:
        raise InvalidGeometryPatch("patch upload is not a valid ZIP archive") from exc
    with archive:
        infos = [info for info in archive.infolist() if not info.is_dir()]
        if not infos:
            raise InvalidGeometryPatch("patch archive contains no files")
        if len(infos) > _MAX_ZIP_MEMBERS:
            raise InvalidGeometryPatch(f"patch archive may contain at most {_MAX_ZIP_MEMBERS} files")
        declared_total = 0
        names: list[str] = []
        for info in infos:
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                raise InvalidGeometryPatch(
                    f"symbolic links are not allowed in patch archive: {info.filename}"
                )
            try:
                name = normalize_relative_path(info.filename, what="patch member")
            except OrbitBlenderError as exc:
                raise InvalidGeometryPatch(str(exc)) from exc
            if info.file_size > MAX_PATCH_MESH_BYTES:
                raise InvalidGeometryPatch(f"patch member exceeds size limit: {name}")
            declared_total += info.file_size
            if declared_total > MAX_PATCH_TOTAL_MESH_BYTES + MAX_SPEC_BYTES:
                raise InvalidGeometryPatch("patch archive exceeds the uncompressed size limit")
            if info.compress_size > 0 and info.file_size / info.compress_size > _MAX_ZIP_COMPRESSION_RATIO:
                raise InvalidGeometryPatch(
                    f"patch archive compression ratio exceeds {_MAX_ZIP_COMPRESSION_RATIO}: {name}"
                )
            names.append(name)
        if len(set(names)) != len(names):
            raise InvalidGeometryPatch("patch archive contains duplicate paths")
        if PATCH_SPEC_FILENAME not in names:
            raise InvalidGeometryPatch(
                f"patch archive is missing {PATCH_SPEC_FILENAME}"
            )
        extracted: dict[str, bytes] = {}
        total = 0
        for info, name in zip(infos, names):
            if name != PATCH_SPEC_FILENAME and not name.startswith(PATCH_MESH_PREFIX):
                raise InvalidGeometryPatch(
                    f"unexpected patch archive member {name!r}; only {PATCH_SPEC_FILENAME} and {PATCH_MESH_PREFIX} are allowed"
                )
            try:
                payload = archive.read(info)
            except (zipfile.BadZipFile, zipfile.LargeZipFile, NotImplementedError, RuntimeError, OSError, ValueError) as exc:
                raise InvalidGeometryPatch(f"corrupt or unsupported patch archive member {name!r}: {exc}") from exc
            total += len(payload)
            if total > MAX_PATCH_TOTAL_MESH_BYTES + MAX_SPEC_BYTES:
                raise InvalidGeometryPatch("patch archive exceeds the uncompressed size limit")
            extracted[name] = payload
    spec_bytes = extracted.pop(PATCH_SPEC_FILENAME)
    if len(spec_bytes) > MAX_SPEC_BYTES:
        raise InvalidGeometryPatch(f"{PATCH_SPEC_FILENAME} exceeds {MAX_SPEC_BYTES} bytes")
    return spec_bytes, extracted


def collect_upload_meshes(uploads: list[tuple[str, bytes]]) -> dict[str, bytes]:
    """Normalize multipart mesh uploads to ``meshes/<source_path>`` package keys."""
    if len(uploads) > MAX_PATCH_MESH_FILES:
        raise InvalidGeometryPatch(
            f"patch contains more than {MAX_PATCH_MESH_FILES} mesh files"
        )
    result: dict[str, bytes] = {}
    total = 0
    for raw_name, payload in uploads:
        name = (raw_name or "").replace("\\", "/")
        if name.startswith("meshes/"):
            candidate = name
        else:
            candidate = f"{PATCH_MESH_PREFIX}{name}"
        try:
            normalized = normalize_relative_path(candidate, what="patch mesh filename")
        except OrbitBlenderError as exc:
            raise InvalidGeometryPatch(str(exc)) from exc
        if not normalized.startswith(PATCH_MESH_PREFIX):
            raise InvalidGeometryPatch(f"patch mesh filename must be under meshes/: {raw_name!r}")
        if len(payload) > MAX_PATCH_MESH_BYTES:
            raise InvalidGeometryPatch(f"patch mesh file exceeds {MAX_PATCH_MESH_BYTES} bytes: {normalized}")
        total += len(payload)
        if total > MAX_PATCH_TOTAL_MESH_BYTES:
            raise InvalidGeometryPatch(
                f"patch meshes exceed {MAX_PATCH_TOTAL_MESH_BYTES} bytes"
            )
        if normalized in result:
            raise InvalidGeometryPatch(f"duplicate patch mesh filename: {normalized}")
        result[normalized] = payload
    return result


def apply_revision_geometry_patch(
    service: "ModelImportService",
    *,
    model_id: str,
    revision_id: str,
    spec_bytes: bytes,
    package_mesh_files: dict[str, bytes],
    dry_run: bool = False,
    created_by: str = "gui",
) -> GeometryPatchResult:
    if len(spec_bytes) > MAX_SPEC_BYTES:
        raise InvalidGeometryPatch(f"{PATCH_SPEC_FILENAME} exceeds {MAX_SPEC_BYTES} bytes")
    try:
        parsed_spec = patch_schema.parse_replacement_spec(spec_bytes)
    except PatchStaleError as exc:
        raise StaleGeometryPatch(str(exc), details=_problem_details(exc)) from exc
    except PatchValidationError as exc:
        raise InvalidGeometryPatch(str(exc), details=_problem_details(exc)) from exc

    robot, revision, bundle, original_prefix, root_mjcf = service._load_revision_context(
        model_id=model_id, revision_id=revision_id
    )
    if parsed_spec["revision_id"] != revision.id:
        raise StaleGeometryPatch(
            f"patch revision_id {parsed_spec['revision_id']!r} does not match target revision {revision.id!r}"
        )
    revisions = service.list_revisions(model_id=model_id)
    latest_number = max((item.revision_number for item in revisions), default=revision.revision_number)
    if revision.revision_number < latest_number:
        raise StaleGeometryPatch(
            f"revision {revision.id!r} (number {revision.revision_number}) is stale; "
            f"latest revision number is {latest_number}"
        )

    files = _collect_bundle_files(service._store, original_prefix)
    try:
        workspace = service.build_blender_workspace(model_id=model_id, revision_id=revision_id)
    except OrbitBlenderError as exc:
        raise InvalidGeometryPatch(_sanitize(str(exc))) from exc
    manifest = workspace.manifest
    profile: dict[str, Any] | None = None
    profile_ref = manifest["source"].get("profile")
    if profile_ref is not None:
        profile_source_path = profile_ref["source_path"]
        try:
            profile = profile_schema.load_profile(
                files[profile_source_path], available_files=set(files)
            )
        except OrbitBlenderError as exc:
            raise InvalidGeometryPatch(_sanitize(str(exc))) from exc

    try:
        spec, mesh_bytes, mesh_stats = validate_patch_package(
            spec_bytes,
            package_mesh_files,
            manifest=manifest,
            profile=profile,
            existing_files=set(files),
        )
    except PatchStaleError as exc:
        raise StaleGeometryPatch(str(exc), details=_problem_details(exc)) from exc
    except PatchValidationError as exc:
        raise InvalidGeometryPatch(str(exc), details=_problem_details(exc)) from exc

    before_error: str | None = None
    before_spec = None
    before_model = None
    try:
        before_spec, before_model, _before_xml = _compile_files(
            files, root_mjcf=root_mjcf, overrides=list(revision.overrides)
        )
    except (OverrideError, OrbitBlenderError) as exc:
        before_error = _sanitize(str(exc))
    except Exception as exc:  # noqa: BLE001 - MuJoCo raises native errors
        before_error = _sanitize(str(exc))
    if before_error is not None or before_model is None:
        raise GeometryPatchRejected(
            "current revision cannot be compiled for geometry patching: "
            f"{before_error or 'unknown compile error'}"
        )

    try:
        applied = apply_geometry_patch(
            files,
            root_mjcf=root_mjcf,
            spec=spec,
            mesh_bytes=mesh_bytes,
            manifest=manifest,
            profile=profile,
        )
    except PatchStaleError as exc:
        raise StaleGeometryPatch(str(exc), details=_problem_details(exc)) from exc
    except PatchValidationError as exc:
        raise InvalidGeometryPatch(str(exc), details=_problem_details(exc)) from exc

    new_files = applied.files
    try:
        _validate_patched_xml(new_files, root_mjcf=root_mjcf)
    except XxeRejected as exc:
        raise InvalidGeometryPatch(_sanitize(str(exc))) from exc
    except InvalidMjcfPackage as exc:
        raise InvalidGeometryPatch(_sanitize(str(exc))) from exc

    compile_problems: list[dict[str, Any]] = []
    patched_spec = None
    patched_model = None
    patched_xml: str | None = None
    compile_error: str | None = None
    try:
        patched_spec, patched_model, patched_xml = _compile_files(
            new_files, root_mjcf=root_mjcf, overrides=list(revision.overrides)
        )
    except (OverrideError, OrbitBlenderError) as exc:
        compile_error = _sanitize(str(exc))
    except Exception as exc:  # noqa: BLE001 - MuJoCo raises native errors
        compile_error = _sanitize(str(exc))

    try:
        unsupported = collect_unsupported_features(new_files)
    except InvalidMjcfPackage as exc:
        unsupported = []
        compile_problems.append(
            {"level": "ERROR", "code": "invalid_xml", "message": _sanitize(str(exc)), "target": "mjcf"}
        )
    diag_objs = build_diagnostics(
        patched_spec, unsupported_xml_paths=unsupported, compile_error=compile_error
    )
    diagnostics = [item.as_dict() for item in diag_objs]

    dangling = _collect_dangling_references(
        service._session,
        robot=robot,
        revision=revision,
        spec=spec,
    )

    invariant_problems: list[dict[str, Any]] = []
    mass_inertia_problems: list[dict[str, Any]] = []
    profile_violations: list[str] = []
    protected_problems: list[dict[str, Any]] = []
    request_match_problems: list[dict[str, Any]] = []
    if compile_error is None and patched_model is not None and patched_spec is not None:
        invariant_problems = _check_kinematic_invariants(before_model, patched_model)
        mass_inertia_problems = _check_mass_inertia(patched_model)
        try:
            patched_manifest = _build_patched_manifest(
                parent_manifest=manifest,
                files=new_files,
                root_mjcf=root_mjcf,
                spec=patched_spec,
                model=patched_model,
                compiled_xml=patched_xml or "",
            )
            if profile is not None:
                profile_violations = profile_schema.check_collision_rules(profile, patched_manifest)
                protected_problems = _check_protected_parts(
                    manifest, patched_manifest, profile, spec
                )
            request_match_problems = _check_compiled_geometry_matches(
                manifest, patched_manifest, spec
            )
        except OrbitBlenderError as exc:
            compile_problems.append(
                {
                    "level": "ERROR",
                    "code": "manifest_failed",
                    "message": _sanitize(str(exc)),
                    "target": "manifest",
                }
            )

    invariants = {
        "kinematics_unchanged": not invariant_problems,
        "mass_inertia_valid": not mass_inertia_problems,
        "profile_collision_rules_valid": not profile_violations,
        "protected_parts_valid": not protected_problems,
        "compiled_geometry_matches_request": not request_match_problems,
        "problems": [
            *invariant_problems,
            *mass_inertia_problems,
            *profile_violations,
            *protected_problems,
            *request_match_problems,
        ],
    }
    if compile_error is not None:
        invariants["compiled"] = False
    else:
        invariants["compiled"] = True
    for problem in [
        *invariant_problems,
        *mass_inertia_problems,
        *protected_problems,
        *request_match_problems,
    ]:
        diagnostics.append(problem)
    for violation in profile_violations:
        diagnostics.append(
            {
                "level": "ERROR",
                "code": "profile_collision_rule_violation",
                "message": violation,
                "target": "robot_profile.collision_rules",
            }
        )
    for ref in dangling:
        diagnostics.append(
            {
                "level": "ERROR",
                "code": "dangling_name_reference",
                "message": (
                    f"{ref['source']} references deleted {ref['kind']} {ref['name']!r} "
                    f"via {ref['target']}"
                ),
                "target": ref["target"],
            }
        )

    compile_info = {
        "ok": compile_error is None and patched_model is not None,
        "error": compile_error,
        "diagnostics": diagnostics,
    }
    rejected = (
        compile_info["ok"] is False
        or bool(invariant_problems)
        or bool(mass_inertia_problems)
        or bool(profile_violations)
        or bool(protected_problems)
        or bool(request_match_problems)
        or bool(compile_problems)
    )
    validation_status = (
        "valid"
        if compile_info["ok"]
        and not rejected
        and not dangling
        else "invalid"
    )

    if dry_run:
        preview_files = [
            StoredFile(
                relative_path=f"{robot.project_id}/models/{model_id}/revisions/{revision.id}/original/{path}",
                size_bytes=len(payload),
                sha256=hashlib.sha256(payload).hexdigest(),
            )
            for path, payload in sorted(new_files.items())
        ]
        structure = extract_structure(patched_spec, model=patched_model) if patched_spec is not None else _empty_structure()
        return GeometryPatchResult(
            model=robot,
            parent_revision=revision,
            new_revision=None,
            dry_run=True,
            diff=applied.diff,
            changed_files=applied.changed_files,
            dangling_references=dangling,
            compile_info=compile_info,
            invariants=invariants,
            diagnostics=diagnostics,
            validation_status=validation_status,
            structure=structure,
            files=preview_files,
            content_sha256=None,
            mesh_stats=mesh_stats,
        )

    if dangling:
        raise GeometryPatchConflict(
            "geometry patch would leave dangling name references",
            details=dangling,
        )
    if rejected:
        problems: list[dict[str, Any]] = []
        if compile_error is not None:
            problems.append(
                {"code": "compile_failed", "message": compile_error, "target": "mjcf"}
            )
        problems.extend(invariant_problems)
        problems.extend(mass_inertia_problems)
        problems.extend(protected_problems)
        problems.extend(request_match_problems)
        problems.extend(
            {"code": "profile_collision_rule_violation", "message": item, "target": "robot_profile.collision_rules"}
            for item in profile_violations
        )
        problems.extend(compile_problems)
        raise GeometryPatchRejected(
            "geometry patch failed validation",
            details=problems,
        )

    try:
        result = service.create_bundle_revision(
            model_id=model_id,
            parent_revision_id=revision_id,
            package=MjcfPackage(files=new_files, root_mjcf=root_mjcf),
            overrides=None,
            created_by=created_by,  # type: ignore[arg-type]
            require_latest_parent=True,
        )
    except InvalidMjcfPackage as exc:
        raise GeometryPatchRejected(_sanitize(str(exc))) from exc

    return GeometryPatchResult(
        model=robot,
        parent_revision=revision,
        new_revision=result.revision,
        dry_run=False,
        diff=applied.diff,
        changed_files=applied.changed_files,
        dangling_references=dangling,
        compile_info=compile_info,
        invariants=invariants,
        diagnostics=list(result.revision.diagnostics) or diagnostics,
        validation_status=result.revision.validation_status,
        structure=result.structure,
        files=list(result.files),
        content_sha256=result.revision.content_sha256,
        mesh_stats=mesh_stats,
    )


# ---------------------------------------------------------------------------
# Compilation, invariant checks and manifest preview
# ---------------------------------------------------------------------------


def _compile_files(
    files: dict[str, bytes], *, root_mjcf: str, overrides: list[Any]
) -> tuple[Any, Any, str]:
    with tempfile.TemporaryDirectory(prefix="orbit-mjcf-") as tmp:
        tmp_root = Path(tmp)
        for rel, payload in files.items():
            target = tmp_root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
        mjcf_path = tmp_root / root_mjcf
        if not mjcf_path.is_file():
            raise InvalidMjcfPackage(f"root MJCF missing after materialization: {root_mjcf}")
        tmp_prefix = str(tmp_root.resolve())
        try:
            spec = mujoco.MjSpec.from_file(str(mjcf_path))
            if overrides:
                apply_overrides(spec, overrides)
            model = spec.compile()
            canonical_xml = canonicalize_compiled_xml(
                spec.to_xml(),
                modelfiledir=str(getattr(spec, "modelfiledir", "") or tmp_prefix),
                root_mjcf=root_mjcf,
            )
        except Exception as exc:  # noqa: BLE001 - MuJoCo raises varied native errors
            raise InvalidMjcfPackage(_sanitize(str(exc), tmp_prefix)) from exc
        return spec, model, canonical_xml


def _validate_patched_xml(files: dict[str, bytes], *, root_mjcf: str) -> None:
    for path, payload in files.items():
        if path.lower().endswith(".xml"):
            parse_mjcf_xml(payload, path=path)
    assert_package_paths_contained(files, root_mjcf=root_mjcf)


def _build_patched_manifest(
    *,
    parent_manifest: dict[str, Any],
    files: dict[str, bytes],
    root_mjcf: str,
    spec: Any,
    model: Any,
    compiled_xml: str,
) -> dict[str, Any]:
    source = copy.deepcopy(parent_manifest["source"])
    source_hashes = {
        path: hashlib.sha256(payload).hexdigest() for path, payload in sorted(files.items())
    }
    compiled_sha = hashlib.sha256(compiled_xml.encode("utf-8")).hexdigest()
    source["source_hashes"] = source_hashes
    source["root_mjcf_sha256"] = source_hashes[root_mjcf]
    source["compiled_mjcf_sha256"] = compiled_sha
    source["content_sha256"] = compiled_sha
    source["source_bundle_sha256"] = source_hashes[root_mjcf]
    source["revision_number"] = max(1, int(source.get("revision_number", 1)) + 1)
    source["parent_revision_id"] = source.get("revision_id")
    profile_ref = source.get("profile")
    if profile_ref is not None:
        profile_source_path = profile_ref["source_path"]
        if profile_source_path not in source_hashes:
            raise InvalidMjcfPackage("robot_profile.json is missing from the patched bundle")
        profile_ref["sha256"] = source_hashes[profile_source_path]
    return build_scene_manifest(spec, model, source=source, root_mjcf=root_mjcf)


def _check_kinematic_invariants(before: Any, after: Any) -> list[dict[str, Any]]:
    problems: list[dict[str, Any]] = []

    def add(message: str, target: str) -> None:
        problems.append(
            {"level": "ERROR", "code": "kinematics_changed", "message": message, "target": target}
        )

    if int(before.nbody) != int(after.nbody):
        add(f"body count changed: {int(before.nbody)} -> {int(after.nbody)}", "bodies")
    else:
        for index in range(int(before.nbody)):
            before_name = mujoco.mj_id2name(before, mujoco.mjtObj.mjOBJ_BODY, index) or ""
            after_name = mujoco.mj_id2name(after, mujoco.mjtObj.mjOBJ_BODY, index) or ""
            if before_name != after_name:
                add(f"body name changed at index {index}: {before_name!r} -> {after_name!r}", "bodies")
                continue
            if int(before.body_parentid[index]) != int(after.body_parentid[index]):
                add(f"parent of body {before_name!r} changed", f"bodies.{before_name}")
            if not _vec_close(before.body_pos[index], after.body_pos[index], 3, 1e-6) or not _vec_close(
                before.body_quat[index], after.body_quat[index], 4, 1e-6
            ):
                add(f"body frame transform changed for {before_name!r}", f"bodies.{before_name}")

    if int(before.njnt) != int(after.njnt):
        add(f"joint count changed: {int(before.njnt)} -> {int(after.njnt)}", "joints")
    else:
        for index in range(int(before.njnt)):
            before_name = mujoco.mj_id2name(before, mujoco.mjtObj.mjOBJ_JOINT, index) or ""
            after_name = mujoco.mj_id2name(after, mujoco.mjtObj.mjOBJ_JOINT, index) or ""
            if before_name != after_name:
                add(f"joint name changed at index {index}: {before_name!r} -> {after_name!r}", "joints")
                continue
            if int(before.jnt_type[index]) != int(after.jnt_type[index]):
                add(f"joint {before_name!r} type changed", f"joints.{before_name}")
            if int(before.jnt_bodyid[index]) != int(after.jnt_bodyid[index]):
                add(f"joint {before_name!r} body changed", f"joints.{before_name}")
            if not _vec_close(before.jnt_axis[index], after.jnt_axis[index], 3, 1e-6):
                add(f"joint {before_name!r} axis changed", f"joints.{before_name}")
            if not _vec_close(before.jnt_pos[index], after.jnt_pos[index], 3, 1e-6):
                add(f"joint {before_name!r} position changed", f"joints.{before_name}")
            if bool(before.jnt_limited[index]) != bool(after.jnt_limited[index]):
                add(f"joint {before_name!r} limited flag changed", f"joints.{before_name}")
            if not _vec_close(before.jnt_range[index], after.jnt_range[index], 2, 1e-6):
                add(f"joint {before_name!r} range changed", f"joints.{before_name}")
            if int(before.jnt_dofadr[index]) != int(after.jnt_dofadr[index]) or int(
                before.jnt_qposadr[index]
            ) != int(after.jnt_qposadr[index]):
                add(f"joint {before_name!r} DOF layout changed", f"joints.{before_name}")
            qadr = int(before.jnt_qposadr[index])
            if qadr < int(before.nq) and qadr < int(after.nq):
                if abs(float(before.qpos0[qadr]) - float(after.qpos0[qadr])) > 1e-6:
                    add(f"joint {before_name!r} reference pose changed", f"joints.{before_name}")
    return problems


def _check_mass_inertia(model: Any) -> list[dict[str, Any]]:
    problems: list[dict[str, Any]] = []
    total_mass = 0.0

    def add(message: str, target: str) -> None:
        problems.append(
            {"level": "ERROR", "code": "invalid_mass_inertia", "message": message, "target": target}
        )

    for index in range(int(model.nbody)):
        if index == 0:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, index) or f"body_{index}"
        mass = float(model.body_mass[index])
        if not math.isfinite(mass) or mass <= 0.0:
            add(f"body {name!r} has invalid mass {mass}", f"bodies.{name}.inertial.mass")
        else:
            total_mass += mass
        inertia = [float(model.body_inertia[index][axis]) for axis in range(3)]
        if any(not math.isfinite(value) for value in inertia):
            add(f"body {name!r} has non-finite inertia", f"bodies.{name}.inertial.inertia")
        else:
            if any(value < -1e-12 for value in inertia):
                add(f"body {name!r} has negative principal inertia {inertia}", f"bodies.{name}.inertial.inertia")
            if max(inertia) <= 0.0:
                add(f"body {name!r} has zero inertia", f"bodies.{name}.inertial.inertia")
            ordered = sorted(max(0.0, value) for value in inertia)
            tolerance = max(1e-9, 1e-6 * max(ordered))
            if ordered[0] + ordered[1] < ordered[2] - tolerance:
                add(
                    f"body {name!r} principal inertia violates the triangle inequality {inertia}",
                    f"bodies.{name}.inertial.inertia",
                )
        ipos = [float(model.body_ipos[index][axis]) for axis in range(3)]
        iquat = [float(model.body_iquat[index][axis]) for axis in range(4)]
        if any(not math.isfinite(value) for value in [*ipos, *iquat]):
            add(f"body {name!r} has non-finite inertial frame", f"bodies.{name}.inertial")
        else:
            norm = math.sqrt(sum(value * value for value in iquat))
            if abs(norm - 1.0) > 1e-4:
                add(f"body {name!r} has non-unit inertial quaternion", f"bodies.{name}.inertial.quat")
    if not math.isfinite(total_mass) or total_mass <= 0.0:
        add(f"model total mass is invalid ({total_mass})", "mass")
    return problems


def _vec_close(left: Any, right: Any, length: int, tolerance: float) -> bool:
    for axis in range(length):
        a = float(left[axis])
        b = float(right[axis])
        if not math.isfinite(a) or not math.isfinite(b):
            return False
        if abs(a - b) > tolerance:
            return False
    return True


# ---------------------------------------------------------------------------
# Compiled-result guards (protected parts, request match, untouched elements)
# ---------------------------------------------------------------------------


def _check_protected_parts(
    parent_manifest: dict[str, Any],
    patched_manifest: dict[str, Any],
    profile: dict[str, Any],
    spec: dict[str, Any],
) -> list[dict[str, Any]]:
    protected_ids = profile_schema.protected_mesh_ids(profile, parent_manifest)
    problems: list[dict[str, Any]] = []
    if not protected_ids:
        return problems

    def add(message: str, target: str) -> None:
        problems.append(
            {
                "level": "ERROR",
                "code": "protected_part_changed",
                "message": message,
                "target": target,
            }
        )

    parent_meshes = {str(item["id"]): item for item in parent_manifest.get("meshes", [])}
    patched_meshes = {str(item["id"]): item for item in patched_manifest.get("meshes", [])}
    for mesh_id in sorted(protected_ids):
        old = parent_meshes.get(mesh_id)
        new = patched_meshes.get(mesh_id)
        if old is None:
            continue
        if new is None:
            add(f"protected mesh {mesh_id!r} is missing after patch", f"meshes.{mesh_id}")
            continue
        for key in ("name", "source_path", "scale", "ref_pos", "ref_quat"):
            if not _values_equal(old.get(key), new.get(key)):
                add(
                    f"protected mesh {mesh_id!r} changed {key} ({old.get(key)!r} -> {new.get(key)!r})",
                    f"meshes.{mesh_id}.{key}",
                )
    protected_geom_ids = sorted(
        str(item["id"])
        for item in parent_manifest.get("geoms", [])
        if isinstance(item, dict) and item.get("mesh") in protected_ids
    )
    parent_geoms = {str(item["id"]): item for item in parent_manifest.get("geoms", [])}
    patched_geoms = {str(item["id"]): item for item in patched_manifest.get("geoms", [])}
    explicit_fields: dict[str, set[str]] = {}
    for op in spec.get("geoms", []):
        if op.get("action") == "update":
            explicit_fields.setdefault(str(op.get("id")), set()).update(
                key for key in op if key not in ("action", "id")
            )
    for geom_id in protected_geom_ids:
        old = parent_geoms.get(geom_id)
        new = patched_geoms.get(geom_id)
        if old is None:
            continue
        if new is None:
            add(
                f"protected geom {geom_id!r} (using a protected mesh) is missing after patch",
                f"geoms.{geom_id}",
            )
            continue
        for key in ("mesh", "type", "body"):
            if new.get(key) != old.get(key):
                add(
                    f"protected geom {geom_id!r} changed {key} ({old.get(key)!r} -> {new.get(key)!r})",
                    f"geoms.{geom_id}.{key}",
                )
        requested = explicit_fields.get(geom_id, set())
        for key in (
            "pos",
            "quat",
            "size",
            "scale",
            "rgba",
            "material",
            "group",
            "contype",
            "conaffinity",
            "role",
        ):
            if key in requested:
                continue
            if not _values_equal(old.get(key), new.get(key)):
                add(
                    f"protected geom {geom_id!r} changed effective {key} without an explicit "
                    f"request ({old.get(key)!r} -> {new.get(key)!r})",
                    f"geoms.{geom_id}.{key}",
                )
    return problems


def _check_compiled_geometry_matches(
    parent_manifest: dict[str, Any],
    patched_manifest: dict[str, Any],
    spec: dict[str, Any],
) -> list[dict[str, Any]]:
    problems: list[dict[str, Any]] = []

    def add(message: str, target: str) -> None:
        problems.append(
            {
                "level": "ERROR",
                "code": "compiled_geometry_mismatch",
                "message": message,
                "target": target,
            }
        )

    # --- Meshes -----------------------------------------------------------
    parent_meshes, parent_unnamed_meshes = _split_named_unnamed(
        parent_manifest.get("meshes", [])
    )
    patched_meshes, patched_unnamed_meshes = _split_named_unnamed(
        patched_manifest.get("meshes", [])
    )
    replace_paths = {
        op["source_path"] for op in spec.get("meshes", []) if op["action"] == "replace"
    }
    add_meshes = {
        op["name"]: op for op in spec.get("meshes", []) if op["action"] == "add"
    }
    affected_mesh_ids = {
        str(item["id"])
        for item in parent_manifest.get("meshes", [])
        if isinstance(item, dict) and item.get("source_path") in replace_paths
    }
    for mesh_id, old in parent_meshes.items():
        new = patched_meshes.get(mesh_id)
        if new is None:
            add(f"mesh {mesh_id!r} disappeared", f"meshes.{mesh_id}")
            continue
        if old.get("source_path") in replace_paths:
            if new.get("source_path") != old.get("source_path") or new.get("name") != old.get("name"):
                add(f"replaced mesh {mesh_id!r} changed identity", f"meshes.{mesh_id}")
            if not _values_equal(new.get("scale"), [1.0, 1.0, 1.0]):
                add(f"replaced mesh {mesh_id!r} scale was not reset to 1 1 1", f"meshes.{mesh_id}.scale")
            if not _values_equal(new.get("ref_pos"), [0.0, 0.0, 0.0]):
                add(f"replaced mesh {mesh_id!r} ref_pos was not reset", f"meshes.{mesh_id}.ref_pos")
            if not _quat_equal(new.get("ref_quat"), [1.0, 0.0, 0.0, 0.0]):
                add(f"replaced mesh {mesh_id!r} ref_quat was not reset", f"meshes.{mesh_id}.ref_quat")
        elif not _values_equal(old, new):
            add(f"mesh {mesh_id!r} changed without a mesh operation", f"meshes.{mesh_id}")
    for name, op in add_meshes.items():
        new = patched_meshes.get(name)
        if new is None:
            add(f"added mesh {name!r} is missing from the compiled result", f"meshes.{name}")
            continue
        if new.get("source_path") != op["source_path"]:
            add(f"added mesh {name!r} source_path differs from request", f"meshes.{name}.source_path")
        if not _values_equal(new.get("scale"), [1.0, 1.0, 1.0]) or not _values_equal(
            new.get("ref_pos"), [0.0, 0.0, 0.0]
        ) or not _quat_equal(new.get("ref_quat"), [1.0, 0.0, 0.0, 0.0]):
            add(f"added mesh {name!r} transform differs from requested metric mesh", f"meshes.{name}")
    for mesh_id in sorted(set(patched_meshes) - set(parent_meshes) - set(add_meshes)):
        add(f"unexpected mesh {mesh_id!r} appeared in compiled result", f"meshes.{mesh_id}")
    if len(parent_unnamed_meshes) != len(patched_unnamed_meshes):
        add("unnamed mesh count changed without a mesh operation", "meshes")
    else:
        for index, (old, new) in enumerate(zip(parent_unnamed_meshes, patched_unnamed_meshes)):
            if old.get("source_path") in replace_paths:
                if (
                    new.get("source_path") != old.get("source_path")
                    or not _values_equal(new.get("scale"), [1.0, 1.0, 1.0])
                    or not _values_equal(new.get("ref_pos"), [0.0, 0.0, 0.0])
                    or not _quat_equal(new.get("ref_quat"), [1.0, 0.0, 0.0, 0.0])
                ):
                    add(
                        f"unnamed mesh #{index} replacement transform mismatch",
                        f"meshes.unnamed.{index}",
                    )
            elif not _values_equal(old, new):
                add(
                    f"unnamed mesh #{index} changed without a mesh operation",
                    f"meshes.unnamed.{index}",
                )

    _check_untouched_records(
        parent_manifest, patched_manifest, "materials", add, ignore_fields=()
    )
    _check_untouched_records(
        parent_manifest, patched_manifest, "cameras", add, ignore_fields=()
    )
    _check_untouched_records(
        parent_manifest, patched_manifest, "joints", add, ignore_fields=()
    )

    # --- Bodies -----------------------------------------------------------
    parent_bodies = {str(item["id"]): item for item in parent_manifest.get("bodies", [])}
    patched_bodies = {str(item["id"]): item for item in patched_manifest.get("bodies", [])}
    if set(parent_bodies) != set(patched_bodies):
        add("body id set changed", "bodies")
    for body_id, old in parent_bodies.items():
        new = patched_bodies.get(body_id)
        if new is None:
            continue
        old_cmp = {key: value for key, value in old.items() if key != "inertial"}
        new_cmp = {key: value for key, value in new.items() if key != "inertial"}
        if not _values_equal(old_cmp, new_cmp):
            add(f"body {body_id!r} changed outside the patch request", f"bodies.{body_id}")

    # --- Geoms (unnamed elements matched by content, not index-based ids) --
    parent_geoms, parent_unnamed_geoms = _split_named_unnamed(
        parent_manifest.get("geoms", [])
    )
    patched_geoms, patched_unnamed_geoms = _split_named_unnamed(
        patched_manifest.get("geoms", [])
    )
    delete_geoms = {op["id"] for op in spec.get("geoms", []) if op["action"] == "delete"}
    update_geoms = {
        op["id"]: op for op in spec.get("geoms", []) if op["action"] == "update"
    }
    add_geoms = {
        op["name"]: op for op in spec.get("geoms", []) if op["action"] == "add"
    }
    affected_geoms = {
        geom_id
        for geom_id, item in parent_geoms.items()
        if item.get("mesh") in affected_mesh_ids
    }
    if len(parent_unnamed_geoms) != len(patched_unnamed_geoms):
        add("unnamed geom count changed without being named in the patch", "geoms")
    else:
        for index, (old, new) in enumerate(zip(parent_unnamed_geoms, patched_unnamed_geoms)):
            if old.get("mesh") in affected_mesh_ids:
                old_cmp = {
                    key: value
                    for key, value in old.items()
                    if key not in ("scale", "size")
                }
                new_cmp = {
                    key: value
                    for key, value in new.items()
                    if key not in ("scale", "size")
                }
                if not _values_equal(old_cmp, new_cmp):
                    add(
                        f"unnamed geom #{index} changed outside the replaced mesh scale/AABB reset",
                        f"geoms.unnamed.{index}",
                    )
                if not _values_equal(new.get("scale"), [1.0, 1.0, 1.0]):
                    add(
                        f"unnamed geom #{index} scale was not reset after mesh replacement",
                        f"geoms.unnamed.{index}",
                    )
            elif not _values_equal(old, new):
                add(
                    f"unnamed geom #{index} changed without being named in the patch",
                    f"geoms.unnamed.{index}",
                )
    for geom_id, old in parent_geoms.items():
        target = f"geoms.{geom_id}"
        if geom_id in delete_geoms:
            if geom_id in patched_geoms:
                add(f"deleted geom {geom_id!r} is still present in compiled result", target)
            continue
        new = patched_geoms.get(geom_id)
        if new is None:
            add(f"geom {geom_id!r} disappeared without being named in the patch", target)
            continue
        if geom_id in update_geoms:
            op = update_geoms[geom_id]
            allow_size_change = (
                "class" in op
                or geom_id in affected_geoms
                or old.get("mesh") in affected_mesh_ids
            )
            for problem in _verify_geom_request(
                new, op, old, patched_manifest, allow_size_change=allow_size_change
            ):
                add(problem, target)
        elif geom_id in affected_geoms:
            old_cmp = {key: value for key, value in old.items() if key not in ("scale", "size")}
            new_cmp = {key: value for key, value in new.items() if key not in ("scale", "size")}
            if not _values_equal(old_cmp, new_cmp):
                add(f"geom {geom_id!r} changed outside the replaced mesh scale reset", target)
            if not _values_equal(new.get("scale"), [1.0, 1.0, 1.0]):
                add(f"geom {geom_id!r} scale was not reset after mesh replacement", target)
        elif not _values_equal(old, new):
            add(f"geom {geom_id!r} changed without being named in the patch", target)
    for name, op in add_geoms.items():
        target = f"geoms.{name}"
        new = patched_geoms.get(name)
        if new is None:
            add(f"added geom {name!r} is missing from compiled result", target)
            continue
        for problem in _verify_geom_add(new, op, patched_manifest):
            add(problem, target)
    for geom_id in sorted(set(patched_geoms) - set(parent_geoms) - set(add_geoms)):
        add(f"unexpected geom {geom_id!r} appeared in compiled result", f"geoms.{geom_id}")

    # --- Sites (unnamed elements matched by content) ----------------------
    parent_sites, parent_unnamed_sites = _split_named_unnamed(
        parent_manifest.get("sites", [])
    )
    patched_sites, patched_unnamed_sites = _split_named_unnamed(
        patched_manifest.get("sites", [])
    )
    delete_sites = {op["id"] for op in spec.get("sites", []) if op["action"] == "delete"}
    update_sites = {op["id"]: op for op in spec.get("sites", []) if op["action"] == "update"}
    add_sites = {op["name"]: op for op in spec.get("sites", []) if op["action"] == "add"}
    if len(parent_unnamed_sites) != len(patched_unnamed_sites):
        add("unnamed site count changed without being named in the patch", "sites")
    else:
        for index, (old, new) in enumerate(zip(parent_unnamed_sites, patched_unnamed_sites)):
            if not _values_equal(old, new):
                add(
                    f"unnamed site #{index} changed without being named in the patch",
                    f"sites.unnamed.{index}",
                )
    for site_id, old in parent_sites.items():
        target = f"sites.{site_id}"
        if site_id in delete_sites:
            if site_id in patched_sites:
                add(f"deleted site {site_id!r} is still present in compiled result", target)
            continue
        new = patched_sites.get(site_id)
        if new is None:
            add(f"site {site_id!r} disappeared without being named in the patch", target)
            continue
        if site_id in update_sites:
            for problem in _verify_site_request(
                new, update_sites[site_id], patched_manifest, old
            ):
                add(problem, target)
        elif not _values_equal(old, new):
            add(f"site {site_id!r} changed without being named in the patch", target)
    for name, op in add_sites.items():
        target = f"sites.{name}"
        new = patched_sites.get(name)
        if new is None:
            add(f"added site {name!r} is missing from compiled result", target)
            continue
        for problem in _verify_site_add(new, op, patched_manifest):
            add(problem, target)
    for site_id in sorted(set(patched_sites) - set(parent_sites) - set(add_sites)):
        add(f"unexpected site {site_id!r} appeared in compiled result", f"sites.{site_id}")
    return problems


def _is_unnamed_id(value: Any) -> bool:
    return isinstance(value, str) and value.startswith("__orbit_unnamed_")


def _split_named_unnamed(
    records: list[dict[str, Any]],
    *,
    ignore_fields: tuple[str, ...] = (),
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    named: dict[str, dict[str, Any]] = {}
    unnamed: list[dict[str, Any]] = []
    for index, item in enumerate(records):
        if not isinstance(item, dict):
            continue
        item_id = str(item.get("id", index))
        if _is_unnamed_id(item_id):
            unnamed.append(
                {k: v for k, v in item.items() if k not in ignore_fields and k != "id"}
            )
        else:
            named[item_id] = item
    return named, unnamed


def _check_untouched_records(
    parent_manifest: dict[str, Any],
    patched_manifest: dict[str, Any],
    key: str,
    add: Any,
    *,
    ignore_fields: tuple[str, ...],
) -> None:
    # Match unnamed elements by content: their synthetic ids are index-based
    # and shift when a named sibling is added or deleted.
    parent_map, parent_unnamed = _split_named_unnamed(
        parent_manifest.get(key, []), ignore_fields=ignore_fields
    )
    patched_map, patched_unnamed = _split_named_unnamed(
        patched_manifest.get(key, []), ignore_fields=ignore_fields
    )
    if set(parent_map) != set(patched_map):
        add(f"{key} id set changed without a patch operation", key)
    for item_id, old in parent_map.items():
        new = patched_map.get(item_id)
        if new is None:
            continue
        old_cmp = {k: v for k, v in old.items() if k not in ignore_fields}
        new_cmp = {k: v for k, v in new.items() if k not in ignore_fields}
        if not _values_equal(old_cmp, new_cmp):
            add(f"{key}.{item_id} changed without a patch operation", f"{key}.{item_id}")
    if len(parent_unnamed) != len(patched_unnamed):
        add(f"unnamed {key} count changed without a patch operation", key)
    else:
        for index, (old, new) in enumerate(zip(parent_unnamed, patched_unnamed)):
            old_cmp = {k: v for k, v in old.items() if k not in ignore_fields}
            new_cmp = {k: v for k, v in new.items() if k not in ignore_fields}
            if not _values_equal(old_cmp, new_cmp):
                add(
                    f"unnamed {key} #{index} changed without a patch operation",
                    f"{key}.unnamed.{index}",
                )


def _verify_geom_request(
    new: dict[str, Any],
    op: dict[str, Any],
    old: dict[str, Any],
    manifest: dict[str, Any],
    *,
    allow_size_change: bool = False,
) -> list[str]:
    problems: list[str] = []
    elem_type = str(new.get("type") or old.get("type") or "")
    if "pos" in op:
        if not _vec_equal(new.get("pos"), op["pos"], 3):
            problems.append(f"compiled pos {new.get('pos')} differs from requested {op['pos']}")
    elif not _vec_equal(new.get("pos"), old.get("pos"), 3):
        problems.append(f"unrequested pos changed ({old.get('pos')} -> {new.get('pos')})")
    if "quat" in op:
        if not _quat_equal(new.get("quat"), op["quat"]):
            problems.append(f"compiled quat {new.get('quat')} differs from requested {op['quat']}")
    elif not _quat_equal(new.get("quat"), old.get("quat")):
        problems.append(f"unrequested quat changed ({old.get('quat')} -> {new.get('quat')})")
    if "size" in op:
        if elem_type == "mesh":
            problems.append("size cannot be updated on a mesh geom")
        elif not _size_equal(elem_type, new.get("size"), op["size"]):
            problems.append(f"compiled size {new.get('size')} differs from requested {op['size']}")
    elif not allow_size_change:
        if elem_type == "mesh" or old.get("type") == "mesh":
            if not _values_equal(old.get("size"), new.get("size")):
                problems.append(f"unrequested size changed ({old.get('size')} -> {new.get('size')})")
        elif not _size_equal(elem_type, new.get("size"), old.get("size")):
            problems.append(f"unrequested size changed ({old.get('size')} -> {new.get('size')})")
    if "mesh" in op and new.get("mesh") != op["mesh"]:
        problems.append(f"compiled mesh {new.get('mesh')!r} differs from requested {op['mesh']!r}")
    if "material" in op:
        expected = _material_id_for(manifest, op["material"])
        if new.get("material") != expected:
            problems.append(
                f"compiled material {new.get('material')!r} differs from requested {expected!r}"
            )
    if "rgba" in op and op.get("material") is None:
        if not _vec_equal(new.get("rgba"), op["rgba"], 4):
            problems.append(f"compiled rgba {new.get('rgba')} differs from requested {op['rgba']}")
    for key in ("contype", "conaffinity", "group"):
        if key in op and int(new.get(key, -1)) != int(op[key]):
            problems.append(f"compiled {key} {new.get(key)!r} differs from requested {op[key]!r}")
    if "class" in op and op["class"] is not None:
        if new.get("mjcf_class") != op["class"]:
            problems.append(
                f"compiled class {new.get('mjcf_class')!r} differs from requested {op['class']!r}"
            )
    return problems


def _verify_geom_add(
    new: dict[str, Any], op: dict[str, Any], manifest: dict[str, Any]
) -> list[str]:
    problems: list[str] = []
    if new.get("id") != op["name"] or new.get("name") != op["name"]:
        problems.append(f"added geom id/name mismatch: {new.get('id')!r}")
    if new.get("body") != op["body"]:
        problems.append(f"added geom body {new.get('body')!r} differs from requested {op['body']!r}")
    if new.get("type") != op["type"]:
        problems.append(f"added geom type {new.get('type')!r} differs from requested {op['type']!r}")
    problems.extend(_verify_geom_request(new, op, new, manifest))
    return problems


def _verify_site_request(
    new: dict[str, Any],
    op: dict[str, Any],
    manifest: dict[str, Any],
    old: dict[str, Any],
) -> list[str]:
    problems: list[str] = []
    if "type" in op and new.get("type") != op["type"]:
        problems.append(f"compiled site type {new.get('type')!r} differs from requested {op['type']!r}")
    if "pos" in op:
        if not _vec_equal(new.get("pos"), op["pos"], 3):
            problems.append(f"compiled site pos {new.get('pos')} differs from requested {op['pos']}")
    elif not _vec_equal(new.get("pos"), old.get("pos"), 3):
        problems.append(f"unrequested site pos changed ({old.get('pos')} -> {new.get('pos')})")
    if "quat" in op:
        if not _quat_equal(new.get("quat"), op["quat"]):
            problems.append(f"compiled site quat {new.get('quat')} differs from requested {op['quat']}")
    elif not _quat_equal(new.get("quat"), old.get("quat")):
        problems.append(f"unrequested site quat changed ({old.get('quat')} -> {new.get('quat')})")
    elem_type = str(new.get("type") or old.get("type") or "sphere")
    if "size" in op:
        if not _size_equal(elem_type, new.get("size"), op["size"]):
            problems.append(f"compiled site size {new.get('size')} differs from requested {op['size']}")
    elif not _size_equal(elem_type, new.get("size"), old.get("size")):
        problems.append(f"unrequested site size changed ({old.get('size')} -> {new.get('size')})")
    if "material" in op:
        expected = _material_id_for(manifest, op["material"])
        if new.get("material") != expected:
            problems.append(
                f"compiled site material {new.get('material')!r} differs from requested {expected!r}"
            )
    if "rgba" in op and op.get("material") is None:
        if not _vec_equal(new.get("rgba"), op["rgba"], 4):
            problems.append(f"compiled site rgba {new.get('rgba')} differs from requested {op['rgba']}")
    if "group" in op and int(new.get("group", -1)) != int(op["group"]):
        problems.append(f"compiled site group {new.get('group')!r} differs from requested {op['group']!r}")
    if "class" in op and op["class"] is not None and new.get("mjcf_class") != op["class"]:
        problems.append(
            f"compiled site class {new.get('mjcf_class')!r} differs from requested {op['class']!r}"
        )
    return problems


def _verify_site_add(
    new: dict[str, Any], op: dict[str, Any], manifest: dict[str, Any]
) -> list[str]:
    problems: list[str] = []
    if new.get("id") != op["name"] or new.get("name") != op["name"]:
        problems.append(f"added site id/name mismatch: {new.get('id')!r}")
    if new.get("body") != op["body"]:
        problems.append(f"added site body {new.get('body')!r} differs from requested {op['body']!r}")
    if new.get("type") != op["type"]:
        problems.append(f"added site type {new.get('type')!r} differs from requested {op['type']!r}")
    problems.extend(_verify_site_request(new, op, manifest, new))
    return problems


def _material_id_for(manifest: dict[str, Any], reference: Any) -> str | None:
    if reference is None:
        return None
    for material in manifest.get("materials", []):
        if not isinstance(material, dict):
            continue
        if material.get("id") == reference or material.get("name") == reference:
            return str(material.get("id"))
    return str(reference)


def _size_equal(element_type: str, actual: Any, requested: Any) -> bool:
    if not isinstance(actual, list) or not isinstance(requested, list):
        return False
    if element_type == "sphere":
        dims = 1
    elif element_type in ("capsule", "cylinder"):
        dims = 2
    else:
        dims = 3
    if len(actual) < dims or len(requested) < dims:
        return False
    return all(_float_equal(actual[index], requested[index]) for index in range(dims))


def _vec_equal(actual: Any, requested: Any, length: int) -> bool:
    if not isinstance(actual, list) or not isinstance(requested, list):
        return False
    if len(actual) < length or len(requested) < length:
        return False
    return all(_float_equal(actual[index], requested[index]) for index in range(length))


def _quat_equal(actual: Any, requested: Any) -> bool:
    if not isinstance(actual, list) or not isinstance(requested, list):
        return False
    if len(actual) != 4 or len(requested) != 4:
        return False
    try:
        a = [float(value) for value in actual]
        b = [float(value) for value in requested]
    except (TypeError, ValueError):
        return False
    na = math.sqrt(sum(value * value for value in a))
    nb = math.sqrt(sum(value * value for value in b))
    if na < 1e-12 or nb < 1e-12:
        return False
    a = [value / na for value in a]
    b = [value / nb for value in b]
    if sum(a[i] * b[i] for i in range(4)) < 0:
        b = [-value for value in b]
    return all(_float_equal(a[i], b[i]) for i in range(4))


def _float_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
        return left == right
    a = float(left)
    b = float(right)
    if not math.isfinite(a) or not math.isfinite(b):
        return False
    return abs(a - b) <= max(1e-5, 1e-5 * max(abs(a), abs(b)))


def _values_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, (int, float)) or isinstance(right, (int, float)):
        return _float_equal(left, right)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _values_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(
            _values_equal(left[key], right[key]) for key in left
        )
    return left == right


# ---------------------------------------------------------------------------
# Dangling name references in overrides and task revisions
# ---------------------------------------------------------------------------


def _collect_dangling_references(
    session: Any,
    *,
    robot: RobotModel,
    revision: ModelRevision,
    spec: dict[str, Any],
) -> list[dict[str, Any]]:
    deleted_geoms = {op["id"] for op in spec["geoms"] if op["action"] == "delete"}
    deleted_sites = {op["id"] for op in spec["sites"] if op["action"] == "delete"}
    if not deleted_geoms and not deleted_sites:
        return []
    references: list[dict[str, Any]] = []
    for override in revision.overrides:
        if override.target_type == "geom" and override.target_name in deleted_geoms:
            references.append(
                {
                    "source": "revision_override",
                    "revision_id": revision.id,
                    "kind": "geom",
                    "name": override.target_name,
                    "target": f"overrides.{override.target_type}.{override.target_name}",
                }
            )
        elif override.target_type == "site" and override.target_name in deleted_sites:
            references.append(
                {
                    "source": "revision_override",
                    "revision_id": revision.id,
                    "kind": "site",
                    "name": override.target_name,
                    "target": f"overrides.{override.target_type}.{override.target_name}",
                }
            )
    all_tasks = sorted(
        Repository(session, TaskDefinition).find(limit=100_000),
        key=lambda item: item.id,
    )
    for task in all_tasks:
        revisions = Repository(session, TaskRevision).find(task_id=task.id, limit=100_000)
        for task_revision in sorted(revisions, key=lambda item: (item.revision_number, item.id)):
            binding = task_revision.role_binding
            binding_dict = (
                binding.model_dump()
                if hasattr(binding, "model_dump")
                else binding if isinstance(binding, dict) else {}
            )
            bound_revision = binding_dict.get("model_revision_id")
            # Scan every task in the model's project plus tasks in any project
            # explicitly bound to this revision.
            if task.project_id != robot.project_id and bound_revision != revision.id:
                continue
            references.extend(
                _task_dangling_references(
                    task=task,
                    task_revision=task_revision,
                    deleted_geoms=deleted_geoms,
                    deleted_sites=deleted_sites,
                )
            )
    return references


def _task_dangling_references(
    *,
    task: TaskDefinition,
    task_revision: TaskRevision,
    deleted_geoms: set[str],
    deleted_sites: set[str],
) -> list[dict[str, Any]]:
    found: list[tuple[str, str, str]] = []

    def record(kind: str, name: str, target: str) -> None:
        found.append((kind, name, target))

    binding = task_revision.role_binding
    if hasattr(binding, "model_dump"):
        binding_dict = binding.model_dump()
    elif isinstance(binding, dict):
        binding_dict = binding
    else:
        binding_dict = {}
    for name in binding_dict.get("target_sites") or []:
        if isinstance(name, str) and name in deleted_sites:
            record("site", name, "role_binding.target_sites")

    scene = task_revision.scene
    if hasattr(scene, "model_dump"):
        scene_dict = scene.model_dump()
    elif isinstance(scene, dict):
        scene_dict = scene
    else:
        scene_dict = {}
    sensors = scene_dict.get("sensors") or {}
    if isinstance(sensors, dict):
        feet_contact = sensors.get("feet_contact") or {}
        if isinstance(feet_contact, dict):
            for name in feet_contact.get("geom_names") or []:
                if isinstance(name, str) and name in deleted_geoms:
                    record("geom", name, "scene.sensors.feet_contact.geom_names")
        foot_height = sensors.get("foot_height") or {}
        if isinstance(foot_height, dict):
            for name in foot_height.get("site_names") or []:
                if isinstance(name, str) and name in deleted_sites:
                    record("site", name, "scene.sensors.foot_height.site_names")
        # self_collision/angular_momentum body_name references are body names,
        # not geom names; bodies are never deleted by a geometry patch.
    collisions = scene_dict.get("collisions") or {}
    if isinstance(collisions, dict):
        patterns = list(collisions.get("geom_names") or [])
        for index, override in enumerate(collisions.get("overrides") or []):
            if isinstance(override, dict):
                for pattern in override.get("geom_names") or []:
                    patterns.append((pattern, f"scene.collisions.overrides[{index}].geom_names"))
        for pattern_item in patterns:
            if isinstance(pattern_item, tuple):
                pattern, target = pattern_item
            else:
                pattern, target = pattern_item, "scene.collisions.geom_names"
            if not isinstance(pattern, str):
                continue
            for name in deleted_geoms:
                if _regex_matches(pattern, name):
                    record("geom", name, target)

    for component in _iter_task_components(task_revision):
        _scan_component_params(component, deleted_geoms, deleted_sites, record)

    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for kind, name, target in found:
        key = (kind, name, target)
        if key in seen:
            continue
        seen.add(key)
        result.append(
            {
                "source": "task_revision",
                "task_id": task.id,
                "task_name": task.name,
                "task_revision_id": task_revision.id,
                "kind": kind,
                "name": name,
                "target": target,
            }
        )
    return result


def _iter_task_components(task_revision: TaskRevision) -> list[Any]:
    components: list[Any] = []
    for section in (
        "commands",
        "observations",
        "actions",
        "rewards",
        "terminations",
        "events",
        "randomization",
        "curriculum",
    ):
        components.extend(getattr(task_revision, section, []) or [])
    for contract in getattr(task_revision, "observation_contracts", []) or []:
        components.extend(getattr(contract, "fields", []) or [])
    return components


def _scan_component_params(
    component: Any,
    deleted_geoms: set[str],
    deleted_sites: set[str],
    record: Any,
) -> None:
    component_type = getattr(component, "component_type", None)
    params = getattr(component, "params", None) or {}
    if not isinstance(component_type, str) or not isinstance(params, dict):
        return
    ref_params: dict[str, str] = {}
    try:
        from orbit_backend.tasks.registry import get_component

        builtin = get_component(component_type)
        if builtin is not None:
            ref_params = dict(builtin.ref_params)
    except Exception:  # noqa: BLE001 - plugin/registry errors never crash the scan
        ref_params = {}
    # Also scan well-known name parameters even for plugin components.
    for key, value in params.items():
        kind = ref_params.get(key)
        if kind not in ("geom", "site"):
            if key in ("geom_names", "geom_name"):
                kind = "geom"
            elif key in ("site_names", "site_name", "foot_site_names"):
                kind = "site"
            else:
                continue
        raw_names = [value] if isinstance(value, str) else value if isinstance(value, list) else []
        if raw_names == ["*"]:
            continue
        deleted = deleted_geoms if kind == "geom" else deleted_sites
        for name in raw_names:
            if isinstance(name, str) and name in deleted:
                record(kind, name, f"{component_type}.params.{key}")


def _regex_matches(pattern: str, name: str) -> bool:
    try:
        return re.match(pattern, name) is not None
    except re.error:
        return pattern == name


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _collect_bundle_files(store: Any, original_prefix: str) -> dict[str, bytes]:
    root = store.resolve(original_prefix)
    if not root.is_dir():
        raise InvalidGeometryPatch(f"source bundle directory is missing: {original_prefix}")
    files: dict[str, bytes] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        files[rel] = path.read_bytes()
    if not files:
        raise InvalidGeometryPatch(f"source bundle directory is empty: {original_prefix}")
    return files


def _sanitize(message: str, tmp_prefix: str | None = None) -> str:
    if tmp_prefix:
        prefix = tmp_prefix.rstrip("/")
        if prefix:
            message = message.replace(prefix + "/", "").replace(prefix, "")
    return _TEMP_PATH_PATTERN.sub("", message)


def _problem_details(exc: OrbitBlenderError) -> list[dict[str, Any]]:
    return [
        {"code": getattr(exc, "code", "INVALID_GEOMETRY_PATCH"), "message": item}
        for item in exc.problems
    ] if exc.problems else [{"code": getattr(exc, "code", "INVALID_GEOMETRY_PATCH"), "message": str(exc)}]


def _empty_structure() -> dict[str, Any]:
    return {
        "bodies": [],
        "joints": [],
        "geoms": [],
        "sites": [],
        "actuators": [],
        "sensors": [],
        "tendons": [],
    }

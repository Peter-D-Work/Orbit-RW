"""Build and read deterministic Blender workspace ZIP archives.

Layout (see ``docs/architecture/blender-workspace-schema.md``)::

    workspace.json            revision binding, source hashes and member index
    scene_manifest.json       scene manifest v2
    robot_profile.json        optional, copied verbatim from the source bundle
    meshes/<source_path>      referenced mesh files from the source bundle

Pure standard library; no MuJoCo, bpy or backend imports.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .errors import ManifestValidationError, OrbitBlenderError, WorkspaceValidationError
from .manifest import PROFILE_WORKSPACE_PATH, validate_manifest
from .paths import normalize_relative_path
from .profile import load_profile

WORKSPACE_SCHEMA_VERSION = "1.0"
WORKSPACE_KIND = "orbit.blender.workspace"
WORKSPACE_METADATA_PATH = "workspace.json"
MANIFEST_PATH = "scene_manifest.json"

MAX_ARCHIVE_MEMBERS = 1024
MAX_ARCHIVE_MEMBER_BYTES = 64 * 1024 * 1024
MAX_ARCHIVE_TOTAL_BYTES = 256 * 1024 * 1024
MAX_COMPRESSION_RATIO = 100

_ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)

_WORKSPACE_KEYS = {
    "schema_version",
    "kind",
    "project_id",
    "model_id",
    "model_name",
    "revision_id",
    "revision_number",
    "parent_revision_id",
    "content_sha256",
    "source_bundle_artifact_id",
    "source_bundle_sha256",
    "root_mjcf",
    "source_hashes",
    "manifest",
    "profile",
    "entries",
}
_MANIFEST_META_KEYS = {"path", "sha256", "size_bytes"}
_PROFILE_META_KEYS = {"path", "source_path", "sha256", "size_bytes"}
_ENTRY_KEYS = {"path", "sha256", "size_bytes"}
_BINDING_KEYS = (
    "project_id",
    "model_id",
    "model_name",
    "revision_id",
    "revision_number",
    "parent_revision_id",
    "content_sha256",
    "source_bundle_artifact_id",
    "source_bundle_sha256",
    "root_mjcf",
    "source_hashes",
)


@dataclass(frozen=True)
class WorkspaceContents:
    """Verified contents of a Blender workspace ZIP."""

    workspace: dict[str, Any]
    manifest: dict[str, Any]
    profile: dict[str, Any] | None
    files: dict[str, bytes]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dump_json_bytes(payload: Any) -> bytes:
    """Deterministic JSON encoding used for manifest and workspace metadata."""
    return (
        json.dumps(payload, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    ).encode("utf-8")


def build_workspace_zip(
    *,
    manifest: dict[str, Any],
    source_files: Mapping[str, bytes],
    profile_bytes: bytes | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Assemble the workspace ZIP. Returns ``(archive_bytes, workspace_doc)``.

    ``source_files`` maps bundle-relative paths to the revision bundle's bytes.
    ``profile_bytes`` must be given iff ``manifest.source.profile`` is set.
    """
    validate_manifest(manifest)
    source = manifest["source"]
    profile_ref = source["profile"]
    if (profile_ref is None) != (profile_bytes is None):
        raise WorkspaceValidationError(
            "profile_bytes must be provided iff manifest.source.profile is set"
        )

    members: dict[str, bytes] = {}

    if profile_bytes is not None:
        assert profile_ref is not None
        if sha256_bytes(profile_bytes) != profile_ref["sha256"]:
            raise WorkspaceValidationError("profile bytes do not match manifest.source.profile.sha256")
        source_path = profile_ref["source_path"]
        bundle_bytes = source_files.get(source_path)
        if bundle_bytes is None:
            raise WorkspaceValidationError(
                f"profile source file is missing from the revision bundle: {source_path}"
            )
        if bundle_bytes != profile_bytes:
            raise WorkspaceValidationError(
                "profile bytes differ from the revision bundle's profile file"
            )
        try:
            load_profile(profile_bytes, available_files=set(source_files.keys()))
        except OrbitBlenderError as exc:
            raise WorkspaceValidationError("robot_profile.json is invalid", problems=exc.problems) from exc
        members[profile_ref["path"]] = profile_bytes

    for mesh in manifest["meshes"]:
        source_path = mesh["source_path"]
        if source_path is None:
            continue
        payload = source_files.get(source_path)
        if payload is None:
            raise WorkspaceValidationError(
                f"mesh file {source_path!r} (mesh {mesh['id']!r}) is missing from the revision bundle"
            )
        if sha256_bytes(payload) != source["source_hashes"][source_path]:
            raise WorkspaceValidationError(
                f"mesh file {source_path!r} does not match source.source_hashes"
            )
        workspace_path = mesh["workspace_path"]
        existing = members.get(workspace_path)
        if existing is not None and existing != payload:
            raise WorkspaceValidationError(
                f"conflicting mesh contents for workspace path {workspace_path!r}"
            )
        members[workspace_path] = payload

    manifest_bytes = dump_json_bytes(manifest)
    members[MANIFEST_PATH] = manifest_bytes

    entries = [
        {
            "path": path,
            "sha256": sha256_bytes(payload),
            "size_bytes": len(payload),
        }
        for path, payload in sorted(members.items())
    ]
    profile_meta = None
    if profile_ref is not None:
        assert profile_bytes is not None
        profile_meta = {
            "path": profile_ref["path"],
            "source_path": profile_ref["source_path"],
            "sha256": profile_ref["sha256"],
            "size_bytes": len(profile_bytes),
        }
    workspace_doc: dict[str, Any] = {
        "schema_version": WORKSPACE_SCHEMA_VERSION,
        "kind": WORKSPACE_KIND,
        "project_id": source["project_id"],
        "model_id": source["model_id"],
        "model_name": source["model_name"],
        "revision_id": source["revision_id"],
        "revision_number": source["revision_number"],
        "parent_revision_id": source["parent_revision_id"],
        "content_sha256": source["content_sha256"],
        "source_bundle_artifact_id": source["source_bundle_artifact_id"],
        "source_bundle_sha256": source["source_bundle_sha256"],
        "root_mjcf": source["root_mjcf"],
        "source_hashes": dict(source["source_hashes"]),
        "manifest": {
            "path": MANIFEST_PATH,
            "sha256": sha256_bytes(manifest_bytes),
            "size_bytes": len(manifest_bytes),
        },
        "profile": profile_meta,
        "entries": entries,
    }
    members[WORKSPACE_METADATA_PATH] = dump_json_bytes(workspace_doc)
    archive = _encode_zip(members)
    return archive, workspace_doc


def read_workspace_zip(archive: bytes) -> WorkspaceContents:
    """Safely unpack and verify a workspace ZIP against its own hashes."""
    files = _extract_members(archive)
    if WORKSPACE_METADATA_PATH not in files:
        raise WorkspaceValidationError(
            f"workspace archive is missing {WORKSPACE_METADATA_PATH}"
        )
    try:
        workspace_doc = json.loads(files[WORKSPACE_METADATA_PATH].decode("utf-8"))
    except RecursionError as exc:
        raise WorkspaceValidationError(
            f"{WORKSPACE_METADATA_PATH} is nested too deeply"
        ) from exc
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise WorkspaceValidationError(f"{WORKSPACE_METADATA_PATH} is not valid JSON") from exc
    problems: list[str] = []
    _validate_workspace_document(workspace_doc, problems)
    if problems:
        raise WorkspaceValidationError("invalid workspace metadata", problems=problems)

    entries = workspace_doc["entries"]
    listed_paths = [entry["path"] for entry in entries]
    if len(set(listed_paths)) != len(listed_paths):
        raise WorkspaceValidationError("workspace entries contain duplicate paths")
    listed = set(listed_paths)
    actual = set(files) - {WORKSPACE_METADATA_PATH}
    missing = sorted(listed - actual)
    unlisted = sorted(actual - listed)
    if missing or unlisted:
        details: list[str] = []
        if missing:
            details.append(f"missing listed files: {', '.join(missing)}")
        if unlisted:
            details.append(f"unlisted files: {', '.join(unlisted)}")
        raise WorkspaceValidationError("workspace archive members do not match entries", problems=details)
    for entry in entries:
        payload = files[entry["path"]]
        if len(payload) != entry["size_bytes"]:
            raise WorkspaceValidationError(
                f"{entry['path']} size is {len(payload)}, expected {entry['size_bytes']}"
            )
        if sha256_bytes(payload) != entry["sha256"]:
            raise WorkspaceValidationError(f"{entry['path']} sha256 does not match entries")

    manifest_meta = workspace_doc["manifest"]
    manifest_bytes = files.get(manifest_meta["path"])
    if manifest_bytes is None:
        raise WorkspaceValidationError(f"workspace archive is missing {manifest_meta['path']}")
    if sha256_bytes(manifest_bytes) != manifest_meta["sha256"]:
        raise WorkspaceValidationError("scene_manifest.json sha256 does not match workspace metadata")
    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except RecursionError as exc:
        raise WorkspaceValidationError("scene_manifest.json is nested too deeply") from exc
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise WorkspaceValidationError("scene_manifest.json is not valid JSON") from exc
    try:
        validate_manifest(manifest)
    except ManifestValidationError as exc:
        raise WorkspaceValidationError("embedded scene manifest is invalid", problems=exc.problems) from exc

    source = manifest["source"]
    for key in _BINDING_KEYS:
        if workspace_doc[key] != source[key]:
            problems.append(f"workspace.{key} does not match manifest.source.{key}")

    profile_meta = workspace_doc["profile"]
    manifest_profile = source["profile"]
    profile: dict[str, Any] | None = None
    if profile_meta is None:
        if manifest_profile is not None:
            problems.append("workspace.profile is null but manifest.source.profile is set")
    else:
        if manifest_profile is None:
            problems.append("manifest.source.profile is null but workspace.profile is set")
        else:
            for key in ("path", "source_path", "sha256"):
                if profile_meta[key] != manifest_profile[key]:
                    problems.append(f"workspace.profile.{key} does not match manifest.source.profile.{key}")
        profile_bytes = files.get(profile_meta["path"])
        if profile_bytes is None:
            problems.append(f"workspace archive is missing {profile_meta['path']}")
        else:
            if len(profile_bytes) != profile_meta["size_bytes"]:
                problems.append("robot_profile.json size does not match workspace metadata")
            if sha256_bytes(profile_bytes) != profile_meta["sha256"]:
                problems.append("robot_profile.json sha256 does not match workspace metadata")
            try:
                profile = load_profile(
                    profile_bytes,
                    available_files=set(source["source_hashes"].keys()),
                )
            except OrbitBlenderError as exc:
                problems.append(f"robot_profile.json is invalid: {exc}")
    if problems:
        raise WorkspaceValidationError("workspace metadata is inconsistent", problems=problems)

    return WorkspaceContents(
        workspace=workspace_doc,
        manifest=manifest,
        profile=profile,
        files=files,
    )


def _encode_zip(members: Mapping[str, bytes]) -> bytes:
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


def _compression_ratio_within_limit(payload: bytes) -> bool:
    """Only deflate members when the stored ratio stays well under the reader limit.

    The workspace writer must never emit an archive its own reader rejects; highly
    compressible meshes (e.g. zero-filled blocks) are stored uncompressed instead.
    """
    if not payload:
        return True
    compressor = zlib.compressobj(zlib.Z_DEFAULT_COMPRESSION, zlib.DEFLATED, -15)
    compressed = compressor.compress(payload) + compressor.flush()
    if not compressed:
        return False
    # Use half the reader's threshold so zipfile's own encoder stays safely below 100:1.
    return len(payload) / len(compressed) <= MAX_COMPRESSION_RATIO / 2


def _extract_members(archive: bytes) -> dict[str, bytes]:
    try:
        zf = zipfile.ZipFile(io.BytesIO(archive))
    except zipfile.BadZipFile as exc:
        raise WorkspaceValidationError("workspace archive is not a valid ZIP") from exc
    with zf:
        infos = [info for info in zf.infolist() if not info.is_dir()]
        if not infos:
            raise WorkspaceValidationError("workspace archive contains no files")
        if len(infos) > MAX_ARCHIVE_MEMBERS:
            raise WorkspaceValidationError(
                f"workspace archive exceeds {MAX_ARCHIVE_MEMBERS} members"
            )
        declared_total = 0
        names: list[str] = []
        for info in infos:
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                raise WorkspaceValidationError(
                    f"symbolic links are not allowed in workspace archive: {info.filename}"
                )
            try:
                name = normalize_relative_path(info.filename, what="zip member")
            except OrbitBlenderError as exc:
                raise WorkspaceValidationError(str(exc)) from exc
            if info.file_size > MAX_ARCHIVE_MEMBER_BYTES:
                raise WorkspaceValidationError(
                    f"zip entry exceeds {MAX_ARCHIVE_MEMBER_BYTES} bytes: {name}"
                )
            declared_total += info.file_size
            if declared_total > MAX_ARCHIVE_TOTAL_BYTES:
                raise WorkspaceValidationError(
                    f"workspace archive exceeds {MAX_ARCHIVE_TOTAL_BYTES} uncompressed bytes"
                )
            if (
                info.compress_size > 0
                and info.file_size / info.compress_size > MAX_COMPRESSION_RATIO
            ):
                raise WorkspaceValidationError(
                    f"zip compression ratio exceeds {MAX_COMPRESSION_RATIO}: {name}"
                )
            names.append(name)
        if len(set(names)) != len(names):
            raise WorkspaceValidationError("workspace archive contains duplicate member paths")
        extracted: dict[str, bytes] = {}
        actual_total = 0
        for info, name in zip(infos, names):
            payload = zf.read(info)
            if len(payload) > MAX_ARCHIVE_MEMBER_BYTES:
                raise WorkspaceValidationError(
                    f"zip entry exceeds {MAX_ARCHIVE_MEMBER_BYTES} bytes: {name}"
                )
            actual_total += len(payload)
            if actual_total > MAX_ARCHIVE_TOTAL_BYTES:
                raise WorkspaceValidationError(
                    f"workspace archive exceeds {MAX_ARCHIVE_TOTAL_BYTES} uncompressed bytes"
                )
            extracted[name] = payload
    return extracted


def _validate_workspace_document(doc: Any, problems: list[str]) -> None:
    if not isinstance(doc, dict):
        problems.append("workspace.json must be a JSON object")
        return
    if set(doc) != _WORKSPACE_KEYS:
        missing = sorted(_WORKSPACE_KEYS - set(doc))
        extra = sorted(set(doc) - _WORKSPACE_KEYS)
        if missing:
            problems.append(f"workspace.json is missing keys: {', '.join(missing)}")
        if extra:
            problems.append(f"workspace.json has unexpected keys: {', '.join(extra)}")
        return
    if doc["schema_version"] != WORKSPACE_SCHEMA_VERSION:
        problems.append(f"workspace.schema_version must be {WORKSPACE_SCHEMA_VERSION!r}")
    if doc["kind"] != WORKSPACE_KIND:
        problems.append(f"workspace.kind must be {WORKSPACE_KIND!r}")
    for key in ("project_id", "model_id", "model_name", "revision_id"):
        if not isinstance(doc[key], str) or not doc[key]:
            problems.append(f"workspace.{key} must be a non-empty string")
    if not _is_safe_int(doc["revision_number"]) or doc["revision_number"] < 1:
        problems.append("workspace.revision_number must be an integer >= 1")
    parent = doc["parent_revision_id"]
    if parent is not None and (not isinstance(parent, str) or not parent):
        problems.append("workspace.parent_revision_id must be a non-empty string or null")
    bundle_id = doc["source_bundle_artifact_id"]
    if bundle_id is not None and (not isinstance(bundle_id, str) or not bundle_id):
        problems.append("workspace.source_bundle_artifact_id must be a non-empty string or null")
    _check_hex(doc["content_sha256"], "workspace.content_sha256", problems)
    _check_hex(doc["source_bundle_sha256"], "workspace.source_bundle_sha256", problems)
    _check_relpath(doc["root_mjcf"], "workspace.root_mjcf", problems)
    _check_source_hashes(doc["source_hashes"], problems)
    _check_meta_object(doc["manifest"], "workspace.manifest", _MANIFEST_META_KEYS, problems)
    if isinstance(doc["manifest"], dict) and doc["manifest"].get("path") != MANIFEST_PATH:
        problems.append(f"workspace.manifest.path must be {MANIFEST_PATH!r}")
    profile = doc["profile"]
    if profile is not None:
        _check_meta_object(profile, "workspace.profile", _PROFILE_META_KEYS, problems)
        if isinstance(profile, dict):
            if profile.get("path") != PROFILE_WORKSPACE_PATH:
                problems.append(f"workspace.profile.path must be {PROFILE_WORKSPACE_PATH!r}")
            _check_relpath(profile.get("source_path"), "workspace.profile.source_path", problems)
            _check_hex(profile.get("sha256"), "workspace.profile.sha256", problems)
    entries = doc["entries"]
    if not isinstance(entries, list) or not entries:
        problems.append("workspace.entries must be a non-empty list")
    else:
        for index, entry in enumerate(entries):
            where = f"workspace.entries[{index}]"
            _check_meta_object(entry, where, _ENTRY_KEYS, problems)
            if isinstance(entry, dict):
                _check_relpath(entry.get("path"), f"{where}.path", problems)
                _check_hex(entry.get("sha256"), f"{where}.sha256", problems)


def _check_meta_object(value: Any, where: str, keys: set[str], problems: list[str]) -> None:
    if not isinstance(value, dict):
        problems.append(f"{where} must be an object")
        return
    if set(value) != keys:
        missing = sorted(keys - set(value))
        extra = sorted(set(value) - keys)
        if missing:
            problems.append(f"{where} is missing keys: {', '.join(missing)}")
        if extra:
            problems.append(f"{where} has unexpected keys: {', '.join(extra)}")
        return
    for key in keys:
        if key in ("sha256",):
            _check_hex(value[key], f"{where}.{key}", problems)
        elif key == "size_bytes":
            size = value[key]
            if not _is_safe_int(size) or size < 0:
                problems.append(f"{where}.size_bytes must be a non-negative integer")
        elif key in ("path", "source_path"):
            _check_relpath(value[key], f"{where}.{key}", problems)
        elif not isinstance(value[key], str) or not value[key]:
            problems.append(f"{where}.{key} must be a non-empty string")


def _check_hex(value: Any, where: str, problems: list[str]) -> None:
    if not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
        problems.append(f"{where} must be a lowercase sha256 hex digest")


def _check_relpath(value: Any, where: str, problems: list[str]) -> None:
    if not isinstance(value, str):
        problems.append(f"{where} must be a safe relative path")
        return
    try:
        normalized = normalize_relative_path(value)
    except OrbitBlenderError as exc:
        problems.append(f"{where}: {exc}")
        return
    if normalized != value:
        problems.append(f"{where} is not canonical: {value!r}")


def _check_source_hashes(value: Any, problems: list[str]) -> None:
    if not isinstance(value, dict) or not value:
        problems.append("workspace.source_hashes must be a non-empty object")
        return
    for path, digest in value.items():
        _check_relpath(path, "workspace.source_hashes path", problems)
        _check_hex(digest, f"workspace.source_hashes[{path!r}]", problems)


_MAX_SAFE_INT = 1 << 53


def _is_safe_int(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and -_MAX_SAFE_INT <= value <= _MAX_SAFE_INT
    )

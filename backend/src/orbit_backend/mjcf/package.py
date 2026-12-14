"""Unpack a single MJCF or ZIP package into an in-memory file map with size limits."""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import PurePosixPath

from orbit_backend.mjcf.errors import InvalidMjcfPackage
from orbit_backend.storage.errors import ArtifactTooLarge, InvalidArtifactPath
from orbit_backend.storage.paths import validate_relative_path

MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_FILE_COUNT = 128
MAX_TOTAL_BYTES = 64 * 1024 * 1024
MAX_COMPRESSION_RATIO = 100


@dataclass(frozen=True)
class PackageFile:
    relative_path: str
    data: bytes


@dataclass(frozen=True)
class MjcfPackage:
    """In-memory import package. ``root_mjcf`` is a path key inside ``files``."""

    files: dict[str, bytes]
    root_mjcf: str


def load_upload(*, filename: str, data: bytes) -> MjcfPackage:
    """Build a package from a raw multipart upload (``.xml`` or ``.zip``)."""
    if len(data) > MAX_FILE_BYTES:
        raise ArtifactTooLarge(f"uploaded file exceeds {MAX_FILE_BYTES} bytes")
    name = PurePosixPath(filename.replace("\\", "/")).name
    if not name:
        raise InvalidMjcfPackage("upload filename is required")
    lower = name.lower()
    if lower.endswith(".xml"):
        return MjcfPackage(files={name: data}, root_mjcf=name)
    if lower.endswith(".zip"):
        return _load_zip(data)
    raise InvalidMjcfPackage("upload must be a .xml or .zip file")


def load_directory(files: dict[str, bytes], *, root_mjcf: str | None = None) -> MjcfPackage:
    """Build a package from an already-normalized relative-path map (tests / ZIP)."""
    if not files:
        raise InvalidMjcfPackage("package contains no files")
    if len(files) > MAX_FILE_COUNT:
        raise ArtifactTooLarge(f"package exceeds {MAX_FILE_COUNT} files")
    total = 0
    normalized: dict[str, bytes] = {}
    for raw_path, payload in files.items():
        rel = _normalize_member_path(raw_path)
        if len(payload) > MAX_FILE_BYTES:
            raise ArtifactTooLarge(f"file exceeds {MAX_FILE_BYTES} bytes: {rel}")
        total += len(payload)
        if total > MAX_TOTAL_BYTES:
            raise ArtifactTooLarge(f"package exceeds {MAX_TOTAL_BYTES} uncompressed bytes")
        if rel in normalized:
            raise InvalidMjcfPackage(f"duplicate path in package: {rel}")
        normalized[rel] = payload
    root = root_mjcf or _choose_root_mjcf(normalized)
    if root not in normalized:
        raise InvalidMjcfPackage(f"root MJCF not found in package: {root}")
    return MjcfPackage(files=normalized, root_mjcf=root)


def _load_zip(data: bytes) -> MjcfPackage:
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise InvalidMjcfPackage("upload is not a valid zip archive") from exc

    members = [info for info in archive.infolist() if not info.is_dir()]
    if not members:
        raise InvalidMjcfPackage("zip archive contains no files")
    if len(members) > MAX_FILE_COUNT:
        raise ArtifactTooLarge(f"package exceeds {MAX_FILE_COUNT} files")

    declared_total = 0
    for info in members:
        if info.file_size > MAX_FILE_BYTES:
            raise ArtifactTooLarge(f"zip entry exceeds {MAX_FILE_BYTES} bytes: {info.filename}")
        declared_total += info.file_size
        if declared_total > MAX_TOTAL_BYTES:
            raise ArtifactTooLarge(f"package exceeds {MAX_TOTAL_BYTES} uncompressed bytes")
        if info.compress_size > 0 and info.file_size / info.compress_size > MAX_COMPRESSION_RATIO:
            raise ArtifactTooLarge(f"zip compression ratio exceeds {MAX_COMPRESSION_RATIO}: {info.filename}")
        if _zip_entry_is_symlink(info):
            raise InvalidArtifactPath(f"symbolic links are not allowed in zip: {info.filename}")

    extracted: dict[str, bytes] = {}
    actual_total = 0
    for info in members:
        rel = _normalize_member_path(info.filename)
        payload = archive.read(info)
        if len(payload) > MAX_FILE_BYTES:
            raise ArtifactTooLarge(f"zip entry exceeds {MAX_FILE_BYTES} bytes: {rel}")
        actual_total += len(payload)
        if actual_total > MAX_TOTAL_BYTES:
            raise ArtifactTooLarge(f"package exceeds {MAX_TOTAL_BYTES} uncompressed bytes")
        if rel in extracted:
            raise InvalidMjcfPackage(f"duplicate path in package: {rel}")
        extracted[rel] = payload
    return load_directory(extracted)


def _normalize_member_path(raw: str) -> str:
    path = raw.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    if path.startswith("/") or PurePosixPath(path).is_absolute():
        raise InvalidArtifactPath(f"absolute paths are not allowed: {raw}")
    # Strip a single top-level folder prefix only when validating segments via shared helper.
    try:
        return validate_relative_path(path).as_posix()
    except InvalidArtifactPath as exc:
        raise InvalidArtifactPath(f"invalid package path: {raw}") from exc


def _choose_root_mjcf(files: dict[str, bytes]) -> str:
    xml_files = sorted(path for path in files if path.lower().endswith(".xml"))
    if not xml_files:
        raise InvalidMjcfPackage("package contains no MJCF .xml file")
    for preferred in ("robot.xml", "scene.xml", "model.xml"):
        matches = [path for path in xml_files if PurePosixPath(path).name.lower() == preferred]
        if len(matches) == 1:
            return matches[0]
    top_level = [path for path in xml_files if "/" not in path]
    if len(top_level) == 1:
        return top_level[0]
    if len(xml_files) == 1:
        return xml_files[0]
    raise InvalidMjcfPackage("ambiguous root MJCF; include a top-level robot.xml")


def _zip_entry_is_symlink(info: zipfile.ZipInfo) -> bool:
    # Unix symlink: upper 16 bits of external_attr == 0o120000
    return ((info.external_attr >> 16) & 0o170000) == 0o120000

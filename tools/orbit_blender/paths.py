"""Portable POSIX path checks shared by manifests, profiles and workspaces.

The core never touches the filesystem here: every helper is a pure syntactic
check so the same code runs on the backend and inside Blender's Python.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath

from .errors import OrbitBlenderError

MAX_PATH_LENGTH = 512
MAX_SEGMENT_BYTES = 255
_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")


def _invalid(message: str) -> OrbitBlenderError:
    return OrbitBlenderError(message)


def normalize_relative_path(raw: str, *, what: str = "path") -> str:
    """Validate an already-canonical relative POSIX path and return it.

    Rejects absolute paths, drive prefixes, backslashes, NUL bytes, empty,
    ``.`` and ``..`` segments.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise _invalid(f"{what} must be a non-empty string")
    if len(raw) > MAX_PATH_LENGTH:
        raise _invalid(f"{what} must be at most {MAX_PATH_LENGTH} characters")
    if "\x00" in raw or "\\" in raw:
        raise _invalid(f"{what} must use '/' and must not contain NUL bytes")
    if raw.startswith("/") or _DRIVE_PREFIX.match(raw):
        raise _invalid(f"{what} must be relative: {raw}")
    segments = raw.split("/")
    if any(segment in ("", ".", "..") for segment in segments):
        raise _invalid(f"{what} contains an empty, '.' or '..' segment: {raw}")
    if any(len(segment.encode("utf-8")) > MAX_SEGMENT_BYTES for segment in segments):
        raise _invalid(f"{what} has a segment longer than {MAX_SEGMENT_BYTES} bytes: {raw}")
    return PurePosixPath(raw).as_posix()


def resolve_reference_path(base_dir: str, reference: str) -> str:
    """Resolve an MJCF asset reference relative to ``base_dir`` inside the bundle.

    ``base_dir`` is a canonical bundle-relative directory (``""`` for the bundle
    root). ``.`` and ``..`` are collapsed; escaping the bundle root is rejected.
    """
    if not isinstance(reference, str) or not reference.strip():
        raise _invalid("asset reference must be a non-empty string")
    if "\x00" in reference or "\\" in reference:
        raise _invalid(f"asset reference must use '/': {reference}")
    raw = reference.strip()
    if raw.startswith("/") or _DRIVE_PREFIX.match(raw):
        raise _invalid(f"absolute asset reference is not allowed: {reference}")
    base_parts = [part for part in base_dir.split("/") if part and part != "."]
    if any(part == ".." for part in base_parts):
        raise _invalid(f"asset base directory escapes bundle root: {base_dir}")
    parts = list(base_parts)
    for part in raw.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if not parts:
                raise _invalid(f"asset reference escapes bundle root: {reference}")
            parts.pop()
            continue
        parts.append(part)
    if not parts:
        raise _invalid(f"asset reference resolves to an empty path: {reference}")
    return normalize_relative_path("/".join(parts), what="asset path")


def is_safe_relative_path(raw: str) -> bool:
    try:
        normalize_relative_path(raw)
    except OrbitBlenderError:
        return False
    return True


def bundle_temp_root(modelfiledir: str, root_mjcf: str) -> str:
    """Recover the materialized source-bundle root from ``MjSpec.modelfiledir``.

    ``modelfiledir`` is the directory containing the root MJCF inside the
    backend's temporary extraction directory. Walking up by the depth of the
    bundle-relative root MJCF directory yields the temp directory that mirrors
    the bundle root, so absolute paths MuJoCo resolves for included fragments
    (and for compiled XML serialization) can be mapped back to bundle-relative
    POSIX paths without leaking server temp paths.
    """
    raw = str(modelfiledir or "").replace("\\", "/").strip()
    if not raw:
        return ""
    model_dir = PurePosixPath(raw)
    root_parent = PurePosixPath(str(root_mjcf).replace("\\", "/")).parent
    depth = len([part for part in root_parent.parts if part not in ("", ".")])
    for _ in range(depth):
        model_dir = model_dir.parent
    return model_dir.as_posix().rstrip("/")


def canonicalize_compiled_xml(xml: str, *, modelfiledir: str, root_mjcf: str) -> str:
    """Strip the temporary extraction prefix from compiled XML paths.

    MuJoCo writes absolute paths (under the materialized temp directory) into
    ``spec.to_xml()`` for meshes declared in included fragments. Replacing the
    temp root with the bundle root keeps compiled XML and its sha256
    deterministic across exports.
    """
    temp_root = bundle_temp_root(modelfiledir, root_mjcf)
    if not temp_root:
        return xml
    return xml.replace(f"{temp_root}/", "")


def resolve_absolute_bundle_path(raw_path: str, *, modelfiledir: str, root_mjcf: str) -> str:
    """Map an absolute path resolved by MuJoCo back to a bundle-relative path.

    Error messages never include ``raw_path`` so a temporary extraction path
    cannot leak to API clients.
    """
    normalized = str(raw_path or "").replace("\\", "/")
    candidate = PurePosixPath(normalized)
    if not candidate.is_absolute():
        raise OrbitBlenderError("mesh path must be absolute or bundle-relative")
    temp_root = bundle_temp_root(modelfiledir, root_mjcf)
    if not temp_root:
        raise OrbitBlenderError("absolute mesh paths are not allowed in the source bundle")
    try:
        relative = candidate.relative_to(PurePosixPath(temp_root))
    except ValueError as exc:
        raise OrbitBlenderError("mesh path resolves outside the source bundle") from exc
    if not relative.parts:
        raise OrbitBlenderError("mesh path resolves to an empty path")
    try:
        return normalize_relative_path(relative.as_posix(), what="mesh source_path")
    except OrbitBlenderError as exc:
        raise OrbitBlenderError("mesh path resolves outside the source bundle") from exc

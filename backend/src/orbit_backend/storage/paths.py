"""Syntactic validation of artifact-relative paths (no filesystem access)."""

from __future__ import annotations

import re
from pathlib import PurePosixPath

from orbit_backend.storage.errors import InvalidArtifactPath

MAX_PATH_LENGTH = 512
MAX_SEGMENT_BYTES = 255  # Linux NAME_MAX
_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")


def validate_relative_path(raw: str) -> PurePosixPath:
    """Reject absolute paths, traversal segments, backslashes and NUL bytes."""
    if not isinstance(raw, str) or not raw.strip():
        raise InvalidArtifactPath("relative_path must be a non-empty string")
    if len(raw) > MAX_PATH_LENGTH:
        raise InvalidArtifactPath(f"relative_path must be at most {MAX_PATH_LENGTH} characters")
    if "\x00" in raw or "\\" in raw:
        raise InvalidArtifactPath("relative_path must use '/' and must not contain NUL bytes")
    if raw.startswith("/") or _DRIVE_PREFIX.match(raw):
        raise InvalidArtifactPath("absolute paths are not allowed")
    # Inspect raw segments: PurePosixPath silently drops "." and collapses "//".
    segments = raw.split("/")
    if any(segment in ("", ".", "..") for segment in segments):
        raise InvalidArtifactPath("empty, '.' and '..' path segments are not allowed")
    if any(len(segment.encode("utf-8")) > MAX_SEGMENT_BYTES for segment in segments):
        raise InvalidArtifactPath(f"path segments must be at most {MAX_SEGMENT_BYTES} bytes")
    return PurePosixPath(raw)

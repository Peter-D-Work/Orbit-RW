"""Error types for artifact storage. Each maps to an HTTP status and stable error code."""

from __future__ import annotations


class ArtifactError(Exception):
    code: str = "ARTIFACT_ERROR"
    http_status: int = 400


class InvalidArtifactPath(ArtifactError, ValueError):
    """Path is absolute, contains traversal segments, or is otherwise malformed."""

    code = "INVALID_PATH"
    http_status = 400


class PathContainmentViolation(ArtifactError):
    """Path resolves (via a symbolic link or otherwise) outside the artifacts root."""

    code = "PATH_CONTAINMENT_VIOLATION"
    http_status = 403


class ArtifactConflict(ArtifactError):
    """An artifact already exists at the requested path. Artifacts are immutable."""

    code = "ARTIFACT_EXISTS"
    http_status = 409


class ArtifactTooLarge(ArtifactError):
    code = "ARTIFACT_TOO_LARGE"
    http_status = 413

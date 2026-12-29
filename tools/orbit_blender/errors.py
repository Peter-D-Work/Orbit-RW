"""Validation errors raised by the shared Blender workspace core."""

from __future__ import annotations

from collections.abc import Iterable


class OrbitBlenderError(ValueError):
    """Base error for manifest, profile and workspace validation failures."""

    code = "ORBIT_BLENDER_ERROR"

    def __init__(self, message: str = "", *, problems: Iterable[str] | None = None) -> None:
        self.problems = [str(item) for item in (problems or [])]
        if self.problems:
            joined = "; ".join(self.problems)
            message = f"{message}: {joined}" if message else joined
        super().__init__(message)


class ManifestValidationError(OrbitBlenderError):
    code = "INVALID_SCENE_MANIFEST"


class ProfileValidationError(OrbitBlenderError):
    code = "INVALID_ROBOT_PROFILE"


class WorkspaceValidationError(OrbitBlenderError):
    code = "INVALID_BLENDER_WORKSPACE"


class PatchValidationError(OrbitBlenderError):
    """Invalid geometry patch specification, package or XML target."""

    code = "INVALID_GEOMETRY_PATCH"


class PatchStaleError(OrbitBlenderError):
    """Geometry patch is bound to a stale revision or outdated source hashes."""

    code = "STALE_GEOMETRY_PATCH"

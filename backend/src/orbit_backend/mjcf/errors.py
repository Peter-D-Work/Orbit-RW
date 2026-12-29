"""Import-specific errors mapped to stable HTTP codes."""

from __future__ import annotations


class MjcfImportError(Exception):
    code: str = "MJCF_IMPORT_ERROR"
    http_status: int = 400

    def __init__(self, message: str, *, details: list[dict[str, object]] | None = None) -> None:
        super().__init__(message)
        self.details = list(details or [])


class XxeRejected(MjcfImportError):
    code = "XXE_REJECTED"
    http_status = 422


class InvalidMjcfPackage(MjcfImportError):
    code = "INVALID_MJCF_PACKAGE"
    http_status = 400


class InvalidRobotProfile(MjcfImportError):
    code = "INVALID_ROBOT_PROFILE"
    http_status = 422


class WorkspaceUnavailable(MjcfImportError):
    code = "BLENDER_WORKSPACE_UNAVAILABLE"
    http_status = 422


class InvalidGeometryPatch(MjcfImportError):
    code = "INVALID_GEOMETRY_PATCH"
    http_status = 400


class StaleGeometryPatch(MjcfImportError):
    code = "STALE_GEOMETRY_PATCH"
    http_status = 409


class GeometryPatchConflict(MjcfImportError):
    code = "GEOMETRY_PATCH_CONFLICT"
    http_status = 409


class GeometryPatchRejected(MjcfImportError):
    code = "GEOMETRY_PATCH_REJECTED"
    http_status = 422

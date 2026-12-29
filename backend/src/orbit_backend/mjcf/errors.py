"""Import-specific errors mapped to stable HTTP codes."""

from __future__ import annotations


class MjcfImportError(Exception):
    code: str = "MJCF_IMPORT_ERROR"
    http_status: int = 400

    def __init__(self, message: str) -> None:
        super().__init__(message)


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

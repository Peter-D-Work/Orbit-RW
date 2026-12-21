"""Domain errors for teacher Policy Artifact registry."""

from __future__ import annotations


class TeacherError(Exception):
    """Base teacher registry error with HTTP mapping."""

    code: str = "TEACHER_ERROR"
    http_status: int = 400

    def __init__(self, message: str) -> None:
        super().__init__(message)


class TeacherNotFound(TeacherError):
    code = "TEACHER_NOT_FOUND"
    http_status = 404


class TeacherConfigError(TeacherError):
    code = "TEACHER_CONFIG"
    http_status = 400


class TeacherConflict(TeacherError):
    code = "TEACHER_CONFLICT"
    http_status = 409


class TeacherConfirmationRequired(TeacherError):
    code = "TEACHER_CONFIRMATION_REQUIRED"
    http_status = 403


class TeacherIncompatible(TeacherError):
    code = "ACTION_CONTRACT_MISMATCH"
    http_status = 409


class FrozenTeacherError(TeacherError):
    code = "TEACHER_FROZEN"
    http_status = 409

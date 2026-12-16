"""Domain errors for the Policy / artifact library."""

from __future__ import annotations


class PolicyError(Exception):
    """Base policy error with HTTP mapping."""

    code: str = "POLICY_ERROR"
    http_status: int = 400

    def __init__(self, message: str) -> None:
        super().__init__(message)


class PolicyNotFound(PolicyError):
    code = "POLICY_NOT_FOUND"
    http_status = 404


class PolicyConfigError(PolicyError):
    code = "POLICY_CONFIG"
    http_status = 400


class PolicyConflict(PolicyError):
    code = "POLICY_CONFLICT"
    http_status = 409


class CheckpointNotFound(PolicyError):
    code = "CHECKPOINT_NOT_FOUND"
    http_status = 404

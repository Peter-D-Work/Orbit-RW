"""Domain errors for Training Orchestrator / Experiment Manager."""

from __future__ import annotations


class TrainingError(Exception):
    """Base training error with HTTP mapping."""

    code: str = "TRAINING_ERROR"
    http_status: int = 400

    def __init__(self, message: str) -> None:
        super().__init__(message)


class ExperimentNotFound(TrainingError):
    code = "EXPERIMENT_NOT_FOUND"
    http_status = 404


class RunNotFound(TrainingError):
    code = "RUN_NOT_FOUND"
    http_status = 404


class CheckpointNotFound(TrainingError):
    code = "CHECKPOINT_NOT_FOUND"
    http_status = 404


class GpuConflict(TrainingError):
    code = "RUN_CONFLICT"
    http_status = 409


class SmokeGateError(TrainingError):
    code = "SMOKE_GATE"
    http_status = 409


class GpuLocked(TrainingError):
    code = "GPU_LOCKED"
    http_status = 409


class InvalidRunTransition(TrainingError):
    code = "INVALID_TRANSITION"
    http_status = 409


class ApprovalRequired(TrainingError):
    code = "APPROVAL_REQUIRED"
    http_status = 409


class ApprovalForbidden(TrainingError):
    code = "APPROVAL_FORBIDDEN"
    http_status = 403


class InvalidApprovalToken(TrainingError):
    code = "INVALID_APPROVAL_TOKEN"
    http_status = 403


class TrainingConfigError(TrainingError):
    code = "TRAINING_CONFIG"
    http_status = 400


class AlgorithmProfileNotFound(TrainingError):
    code = "ALGORITHM_PROFILE_NOT_FOUND"
    http_status = 404


class AlgorithmProfileInvalid(TrainingError):
    code = "ALGORITHM_PROFILE_INVALID"
    http_status = 400


class AlgorithmProfileConflict(TrainingError):
    code = "ALGORITHM_PROFILE_CONFLICT"
    http_status = 409

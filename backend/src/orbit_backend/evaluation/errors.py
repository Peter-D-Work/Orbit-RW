"""Domain errors for Evaluation Lab / policy export."""

from __future__ import annotations


class EvaluationError(Exception):
    """Base evaluation error with HTTP mapping."""

    code: str = "EVALUATION_ERROR"
    http_status: int = 400

    def __init__(self, message: str) -> None:
        super().__init__(message)


class EvaluationNotFound(EvaluationError):
    code = "EVALUATION_NOT_FOUND"
    http_status = 404


class EvaluationProtocolNotFound(EvaluationError):
    code = "EVALUATION_PROTOCOL_NOT_FOUND"
    http_status = 404


class ExportNotFound(EvaluationError):
    code = "EXPORT_NOT_FOUND"
    http_status = 404


class CheckpointNotFound(EvaluationError):
    code = "CHECKPOINT_NOT_FOUND"
    http_status = 404


class PolicyArtifactNotFound(EvaluationError):
    code = "POLICY_ARTIFACT_NOT_FOUND"
    http_status = 404


class EvaluationConfigError(EvaluationError):
    code = "EVALUATION_CONFIG"
    http_status = 400


class EvaluationConflict(EvaluationError):
    code = "EVALUATION_CONFLICT"
    http_status = 409


class EvaluationSnapshotMismatch(EvaluationError):
    code = "EVALUATION_SNAPSHOT_MISMATCH"
    http_status = 409


class OnnxConsistencyError(EvaluationError):
    code = "ONNX_CONSISTENCY"
    http_status = 422


class PathContainmentError(EvaluationError):
    code = "PATH_CONTAINMENT"
    http_status = 403


class DeploymentAdapterConfigError(EvaluationError):
    code = "EXPORT_ADAPTER_INVALID_CONFIG"
    http_status = 400

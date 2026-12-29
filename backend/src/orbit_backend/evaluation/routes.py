"""REST routes for Evaluation Lab and policy export."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from orbit_backend.agent.audit import record_audit, resolve_actor
from orbit_backend.db.engine import session_scope
from orbit_backend.domain import Evaluation, EvaluationProtocol
from orbit_backend.evaluation.errors import EvaluationError
from orbit_backend.evaluation.service import EvaluationService

router = APIRouter(prefix="/api/v1", tags=["evaluation"])


class EvaluationCreateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_video: bool = True
    realtime: bool = False
    num_episodes: int = Field(default=1, ge=1, le=16)
    seed: int = 42
    max_steps: int = Field(default=250, ge=1, le=10_000)
    prefer_gpu: bool = True
    twist_override: dict[str, Any] | str | None = None


class ExportCreateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prefer_gpu: bool = False
    deployment_adapter: str | dict[str, Any] | None = None


class EvaluationProtocolCreateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    model_revision_id: str
    task_revision_id: str
    seeds: list[int]
    scenes: list[dict[str, Any]]
    num_episodes: int = Field(ge=1, le=16)
    max_steps: int = Field(ge=1, le=10_000)
    metrics: list[dict[str, Any]]
    regression_thresholds: dict[str, float]
    pass_criteria: list[dict[str, Any]] | None = None
    inherit_task_scene: bool = False
    twist_override: dict[str, Any] | str | None = None


class ProtocolEvaluationCreateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checkpoint_id: str | None = None
    policy_artifact_id: str | None = None
    prefer_gpu: bool = True


class EvaluationResumeIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prefer_gpu: bool = True


class ProtocolRegressionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    left_evaluation_id: str
    right_evaluation_id: str


def _service(request: Request, session: Any) -> EvaluationService:
    return EvaluationService(
        session,
        settings=request.app.state.settings,
        artifact_store=request.app.state.artifact_store,
        orchestrator=request.app.state.evaluation_orchestrator,
        training_gpu_lock=request.app.state.training_orchestrator.gpu_lock,
    )


@router.get("/projects/{project_id}/checkpoints")
def list_project_checkpoints(project_id: str, request: Request) -> list[dict[str, Any]]:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).list_project_checkpoints(project_id)


@router.get("/checkpoints/{checkpoint_id}/evaluations", response_model=list[Evaluation])
def list_evaluations(checkpoint_id: str, request: Request) -> list[Evaluation]:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).list_evaluations(checkpoint_id)


@router.post(
    "/checkpoints/{checkpoint_id}/evaluations",
    status_code=201,
    response_model=Evaluation,
)
def create_evaluation(
    checkpoint_id: str,
    body: EvaluationCreateIn,
    request: Request,
) -> Evaluation:
    actor = resolve_actor(request, fallback="gui")
    bus = getattr(request.app.state, "event_bus", None)
    with session_scope(request.app.state.session_factory) as session:
        evl = _service(request, session).start_evaluation(
            checkpoint_id=checkpoint_id,
            num_episodes=body.num_episodes,
            record_video=body.record_video,
            realtime=body.realtime,
            seed=body.seed,
            max_steps=body.max_steps,
            prefer_gpu=body.prefer_gpu,
            twist_override=body.twist_override,
        )
        record_audit(
            session,
            actor=actor,
            tool="evaluate_checkpoint",
            request_payload={"checkpoint_id": checkpoint_id, **body.model_dump(mode="json")},
            diff_summary={
                "checkpoint_id": checkpoint_id,
                "evaluation_id": evl.id,
                "status": evl.status,
            },
            status=evl.status,
            event_bus=bus,
            request=request,
        )
        return evl


@router.post(
    "/projects/{project_id}/evaluation-protocols",
    status_code=201,
    response_model=EvaluationProtocol,
)
def create_evaluation_protocol(
    project_id: str,
    body: EvaluationProtocolCreateIn,
    request: Request,
) -> EvaluationProtocol:
    actor = resolve_actor(request, fallback="gui")
    bus = getattr(request.app.state, "event_bus", None)
    with session_scope(request.app.state.session_factory) as session:
        protocol = _service(request, session).create_protocol(project_id, body.model_dump(mode="json"))
        record_audit(
            session,
            actor=actor,
            tool="create_evaluation_protocol",
            request_payload={"project_id": project_id, **body.model_dump(mode="json")},
            diff_summary={"protocol_id": protocol.id, "project_id": project_id},
            status="ok",
            event_bus=bus,
            request=request,
        )
        return protocol


@router.get("/evaluation-protocols/{protocol_id}", response_model=EvaluationProtocol)
def get_evaluation_protocol(protocol_id: str, request: Request) -> EvaluationProtocol:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).get_protocol(protocol_id)


@router.post(
    "/evaluation-protocols/{protocol_id}/evaluations",
    status_code=201,
    response_model=Evaluation,
)
def create_protocol_evaluation(
    protocol_id: str,
    body: ProtocolEvaluationCreateIn,
    request: Request,
) -> Evaluation:
    actor = resolve_actor(request, fallback="gui")
    bus = getattr(request.app.state, "event_bus", None)
    with session_scope(request.app.state.session_factory) as session:
        evl = _service(request, session).start_protocol_evaluation(
            protocol_id=protocol_id,
            checkpoint_id=body.checkpoint_id,
            policy_artifact_id=body.policy_artifact_id,
            prefer_gpu=body.prefer_gpu,
        )
        record_audit(
            session,
            actor=actor,
            tool="evaluate_protocol",
            request_payload={"protocol_id": protocol_id, **body.model_dump(mode="json")},
            diff_summary={
                "protocol_id": protocol_id,
                "evaluation_id": evl.id,
                "status": evl.status,
            },
            status=evl.status,
            event_bus=bus,
            request=request,
        )
        return evl


@router.post(
    "/evaluations/{evaluation_id}/resume",
    status_code=201,
    response_model=Evaluation,
)
def resume_evaluation(
    evaluation_id: str,
    request: Request,
    body: EvaluationResumeIn | None = None,
) -> Evaluation:
    actor = resolve_actor(request, fallback="gui")
    bus = getattr(request.app.state, "event_bus", None)
    prefer_gpu = body.prefer_gpu if body is not None else True
    with session_scope(request.app.state.session_factory) as session:
        evl = _service(request, session).resume_protocol_evaluation(
            evaluation_id,
            prefer_gpu=prefer_gpu,
        )
        record_audit(
            session,
            actor=actor,
            tool="resume_evaluation",
            request_payload={"evaluation_id": evaluation_id, "prefer_gpu": prefer_gpu},
            diff_summary={
                "resumed_from_evaluation_id": evaluation_id,
                "evaluation_id": evl.id,
                "protocol_id": evl.protocol_id,
                "status": evl.status,
            },
            status=evl.status,
            event_bus=bus,
            request=request,
        )
        if bus is not None:
            bus.publish(
                "evaluation.resumed",
                {
                    "resumed_from_evaluation_id": evaluation_id,
                    "evaluation_id": evl.id,
                    "protocol_id": evl.protocol_id,
                    "status": evl.status,
                    "actor": actor,
                },
            )
        return evl


@router.post("/evaluation-protocols/{protocol_id}/regressions")
def compare_protocol_regression(
    protocol_id: str,
    body: ProtocolRegressionIn,
    request: Request,
) -> dict[str, Any]:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).compare_protocol_regression(
            protocol_id,
            left_evaluation_id=body.left_evaluation_id,
            right_evaluation_id=body.right_evaluation_id,
        )


@router.get("/evaluations/{evaluation_id}")
def get_evaluation(evaluation_id: str, request: Request) -> dict[str, Any]:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).evaluation_detail(evaluation_id)


@router.get("/evaluations/{evaluation_id}/trajectory")
def get_evaluation_trajectory(evaluation_id: str, request: Request) -> dict[str, Any]:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).evaluation_trajectory_json(evaluation_id)


@router.post("/checkpoints/{checkpoint_id}/exports", status_code=201)
def create_export(
    checkpoint_id: str,
    body: ExportCreateIn,
    request: Request,
) -> dict[str, Any]:
    actor = resolve_actor(request, fallback="gui")
    bus = getattr(request.app.state, "event_bus", None)
    with session_scope(request.app.state.session_factory) as session:
        result = _service(request, session).start_export(
            checkpoint_id=checkpoint_id,
            prefer_gpu=body.prefer_gpu,
            deployment_adapter=body.deployment_adapter,
        )
        record_audit(
            session,
            actor=actor,
            tool="export_policy",
            request_payload={"checkpoint_id": checkpoint_id, **body.model_dump(mode="json")},
            diff_summary={
                "checkpoint_id": checkpoint_id,
                "export_id": result.get("id"),
                "status": result.get("status"),
            },
            status=str(result.get("status") or "ok"),
            event_bus=bus,
            request=request,
        )
        return result


@router.get("/exports/{export_id}")
def get_export(export_id: str, request: Request) -> dict[str, Any]:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).get_export(export_id)


@router.get("/artifacts/{artifact_id}/content")
def get_artifact_content(artifact_id: str, request: Request) -> Response:
    with session_scope(request.app.state.session_factory) as session:
        art, path = _service(request, session).resolve_artifact_content(artifact_id)
    media = _media_type(art.kind, path.suffix)
    return FileResponse(path, media_type=media, filename=path.name)


def _media_type(kind: str, suffix: str) -> str:
    if kind == "eval_video" or suffix == ".mp4":
        return "video/mp4"
    if kind == "trajectory" or suffix == ".npz":
        return "application/octet-stream"
    if kind == "export_bundle" or suffix == ".zip":
        return "application/zip"
    if kind == "policy_onnx" or suffix == ".onnx":
        return "application/octet-stream"
    if suffix == ".json":
        return "application/json"
    return "application/octet-stream"


def evaluation_error_handler(_request: Request, exc: Exception):
    from orbit_backend.security import error_response

    assert isinstance(exc, EvaluationError)
    return error_response(exc.http_status, exc.code, str(exc))

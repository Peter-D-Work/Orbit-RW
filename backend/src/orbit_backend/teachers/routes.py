"""REST routes for frozen teacher Policy Artifacts."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from orbit_backend.agent.audit import record_audit, resolve_actor
from orbit_backend.db.engine import session_scope
from orbit_backend.teachers.errors import TeacherError, TeacherIncompatible
from orbit_backend.teachers.service import TeacherRegistryService

router = APIRouter(prefix="/api/v1", tags=["teachers"])


class TeacherImportIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checkpoint_id: str | None = None
    name: str | None = Field(default=None, max_length=200)
    model_identity: str | None = None
    model_revision_id: str | None = None
    source_experiment_id: str | None = None
    observation_contract: dict[str, Any] | None = None
    action_contract: dict[str, Any] | None = None
    normalization: dict[str, Any] | None = None
    network_architecture: dict[str, Any] | None = None
    student_action_contract: dict[str, Any] | None = None
    file_hash: str | None = None
    confirm_external: bool = False


class TeacherMappingIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: str
    teacher_artifact_id: str
    student_observation_contract: dict[str, Any]
    student_action_contract: dict[str, Any]


class StudentInitializationIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: str
    student_experiment_id: str
    policy_artifact_id: str


def _service(request: Request, session: Any) -> TeacherRegistryService:
    return TeacherRegistryService(
        session,
        settings=request.app.state.settings,
        artifact_store=request.app.state.artifact_store,
    )


async def _read_import_request(request: Request) -> tuple[dict[str, Any], bytes | None, str | None]:
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" in content_type:
        form = await request.form()
        raw_payload = form.get("payload") or "{}"
        body = json.loads(str(raw_payload))
        upload = form.get("file")
        file_bytes = await upload.read() if upload is not None and hasattr(upload, "read") else None
        original_name = getattr(upload, "filename", None)
        return body, file_bytes, original_name
    body = await request.json()
    return body, None, None


@router.post("/projects/{project_id}/teachers/import", status_code=201)
async def import_teacher(project_id: str, request: Request) -> dict[str, Any]:
    actor = resolve_actor(request, fallback="gui")
    body, file_bytes, original_name = await _read_import_request(request)
    parsed = TeacherImportIn.model_validate(body)
    bus = getattr(request.app.state, "event_bus", None)
    with session_scope(request.app.state.session_factory) as session:
        record = _service(request, session).import_teacher(
            project_id=project_id,
            payload=parsed.model_dump(mode="json"),
            created_by=actor,
            file_bytes=file_bytes,
            original_name=original_name,
        )
        record_audit(
            session,
            actor=actor,
            tool="import_teacher",
            request_payload={"project_id": project_id, "checkpoint_id": parsed.checkpoint_id},
            diff_summary={
                "teacher_id": record["id"],
                "version": record["version"],
                "file_hash": record["file_hash"],
                "frozen": record["frozen"],
            },
            status="ok",
            event_bus=bus,
            request=request,
        )
        return record


@router.post("/teachers/import", status_code=201)
async def import_teacher_legacy(request: Request) -> dict[str, Any]:
    """Compatibility entry used by PET-108 tests; still requires full artifact fields."""
    body, _file_bytes, _name = await _read_import_request(request)
    checkpoint_id = body.get("checkpoint_id")
    if not checkpoint_id:
        from orbit_backend.teachers.errors import TeacherConfigError

        raise TeacherConfigError("checkpoint_id is required")
    from orbit_backend.db.repository import Repository
    from orbit_backend.domain import Checkpoint, ExperimentRun, ExperimentSpec

    with session_scope(request.app.state.session_factory) as session:
        checkpoint = Repository(session, Checkpoint).get(str(checkpoint_id))
        if checkpoint is None:
            from orbit_backend.training.errors import CheckpointNotFound

            raise CheckpointNotFound(f"checkpoint not found: {checkpoint_id}")
        run = Repository(session, ExperimentRun).get(checkpoint.run_id)
        spec = None if run is None else Repository(session, ExperimentSpec).get(run.experiment_spec_id)
        if spec is None:
            from orbit_backend.teachers.errors import TeacherConfigError

            raise TeacherConfigError("checkpoint project missing")
        project_id = spec.project_id
    return await import_teacher(project_id, request)


@router.get("/projects/{project_id}/teachers")
def list_teachers(project_id: str, request: Request) -> list[dict[str, Any]]:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).list_teachers(project_id)


@router.get("/teachers/{artifact_id}")
def get_teacher(artifact_id: str, request: Request) -> dict[str, Any]:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).get_teacher(artifact_id)


@router.post("/teachers/{artifact_id}/freeze")
def freeze_teacher(artifact_id: str, request: Request) -> dict[str, Any]:
    actor = resolve_actor(request, fallback="gui")
    bus = getattr(request.app.state, "event_bus", None)
    with session_scope(request.app.state.session_factory) as session:
        record = _service(request, session).freeze_teacher(artifact_id)
        record_audit(
            session,
            actor=actor,
            tool="freeze_teacher",
            request_payload={"artifact_id": artifact_id},
            diff_summary={"teacher_id": artifact_id, "frozen": True},
            status="ok",
            event_bus=bus,
            request=request,
        )
        return record


@router.post("/teachers/mappings", status_code=201)
def create_mapping(body: TeacherMappingIn, request: Request) -> dict[str, Any]:
    actor = resolve_actor(request, fallback="gui")
    bus = getattr(request.app.state, "event_bus", None)
    with session_scope(request.app.state.session_factory) as session:
        try:
            record = _service(request, session).create_mapping(
                project_id=body.project_id,
                teacher_artifact_id=body.teacher_artifact_id,
                student_observation_contract=body.student_observation_contract,
                student_action_contract=body.student_action_contract,
            )
        except TeacherIncompatible:
            session.commit()
            raise
        record_audit(
            session,
            actor=actor,
            tool="map_teacher_student",
            request_payload=body.model_dump(mode="json"),
            diff_summary={"mapping_id": record["id"], "compatibility_status": record["compatibility_status"]},
            status="ok",
            event_bus=bus,
            request=request,
        )
        return record


@router.get("/projects/{project_id}/teacher-mappings")
def list_mappings(project_id: str, request: Request) -> list[dict[str, Any]]:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).list_mappings(project_id)


@router.post("/teachers/student-initializations", status_code=201)
def record_student_initialization(body: StudentInitializationIn, request: Request) -> dict[str, Any]:
    actor = resolve_actor(request, fallback="gui")
    bus = getattr(request.app.state, "event_bus", None)
    with session_scope(request.app.state.session_factory) as session:
        record = _service(request, session).record_student_initialization(
            project_id=body.project_id,
            student_experiment_id=body.student_experiment_id,
            policy_artifact_id=body.policy_artifact_id,
        )
        record_audit(
            session,
            actor=actor,
            tool="record_student_initialization",
            request_payload=body.model_dump(mode="json"),
            diff_summary={"initialization_id": record["id"]},
            status="ok",
            event_bus=bus,
            request=request,
        )
        return record


@router.get("/projects/{project_id}/student-initializations")
def list_student_initializations(project_id: str, request: Request) -> list[dict[str, Any]]:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).list_student_initializations(project_id)


def teacher_error_handler(_request: Request, exc: Exception):
    from orbit_backend.security import error_response

    assert isinstance(exc, TeacherError)
    return error_response(exc.http_status, exc.code, str(exc))

"""REST routes for project model library listing, rename, and archive."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Artifact, ModelRevision, Name
from orbit_backend.models import library

router = APIRouter(prefix="/api/v1", tags=["model-library"])


class ModelRename(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Name


class ModelReadinessOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    files_archived: bool
    mujoco_compile_ok: bool
    cpu_simulation_ready: bool
    mjlab_warp_compatible: bool
    task_configured: bool


class ModelRevisionSummaryOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    revision_number: int = Field(ge=1)
    validation_status: Literal["pending", "valid", "invalid"]
    diagnostics: list[dict[str, Any]]
    content_sha256: str
    created_at: str


class ModelLibraryItemOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    project_id: str
    name: str
    created_at: str
    updated_at: str
    archived_at: str | None
    original_sha256: str | None
    revisions: list[ModelRevisionSummaryOut]
    readiness: ModelReadinessOut


@router.get("/projects/{project_id}/models", response_model=list[ModelLibraryItemOut])
def list_models(project_id: str, request: Request) -> list[ModelLibraryItemOut]:
    try:
        with session_scope(request.app.state.session_factory) as session:
            return [_to_out(item) for item in library.list_project_models(session, project_id)]
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=f"project not found: {project_id}") from exc


@router.patch("/projects/{project_id}/models/{model_id}", response_model=ModelLibraryItemOut)
def rename_model(project_id: str, model_id: str, body: ModelRename, request: Request) -> ModelLibraryItemOut:
    try:
        with session_scope(request.app.state.session_factory) as session:
            library.rename_model(session, project_id, model_id, name=body.name)
            return _to_out(_snapshot(session, model_id))
    except library.ModelNotFound as exc:
        raise HTTPException(status_code=404, detail=f"model not found: {model_id}") from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=f"project not found: {project_id}") from exc
    except library.ModelConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/projects/{project_id}/models/{model_id}/archive", response_model=ModelLibraryItemOut)
def archive_model(project_id: str, model_id: str, request: Request) -> ModelLibraryItemOut:
    try:
        with session_scope(request.app.state.session_factory) as session:
            library.archive_model(session, project_id, model_id)
            return _to_out(_snapshot(session, model_id, include_archived=True))
    except library.ModelNotFound as exc:
        raise HTTPException(status_code=404, detail=f"model not found: {model_id}") from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=f"project not found: {project_id}") from exc


def _snapshot(session: Session, model_id: str, *, include_archived: bool = False) -> library.ModelLibraryItem:
    from orbit_backend.domain import RobotModel

    model = Repository(session, RobotModel).get(model_id)
    if model is None:
        raise library.ModelNotFound(model_id)
    if model.archived_at is not None and not include_archived:
        raise library.ModelNotFound(model_id)
    revisions = sorted(
        Repository(session, ModelRevision).find(model_id=model_id, limit=10_000),
        key=lambda item: (-item.revision_number, item.id),
    )
    original_sha256 = None
    if model.base_asset_bundle_id is not None:
        bundle = Repository(session, Artifact).get(model.base_asset_bundle_id)
        original_sha256 = bundle.sha256 if bundle is not None else None
    latest = revisions[0] if revisions else None
    return library.ModelLibraryItem(
        model=model,
        revisions=revisions,
        readiness=library.readiness_for(
            latest, files_archived=model.base_asset_bundle_id is not None
        ),
        original_sha256=original_sha256,
    )


def _to_out(item: library.ModelLibraryItem) -> ModelLibraryItemOut:
    model = item.model
    return ModelLibraryItemOut(
        id=model.id,
        project_id=model.project_id,
        name=model.name,
        created_at=model.created_at.isoformat(),
        updated_at=model.updated_at.isoformat(),
        archived_at=model.archived_at.isoformat() if model.archived_at else None,
        original_sha256=item.original_sha256,
        revisions=[
            ModelRevisionSummaryOut(
                id=revision.id,
                revision_number=revision.revision_number,
                validation_status=revision.validation_status,
                diagnostics=list(revision.diagnostics),
                content_sha256=revision.content_sha256,
                created_at=revision.created_at.isoformat(),
            )
            for revision in item.revisions
        ],
        readiness=ModelReadinessOut(
            files_archived=item.readiness.files_archived,
            mujoco_compile_ok=item.readiness.mujoco_compile_ok,
            cpu_simulation_ready=item.readiness.cpu_simulation_ready,
            mjlab_warp_compatible=item.readiness.mjlab_warp_compatible,
            task_configured=item.readiness.task_configured,
        ),
    )

"""HTTP routes for MJCF model import and revision inspection."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from orbit_backend.db.engine import session_scope
from orbit_backend.domain import CreatedBy
from orbit_backend.mjcf.service import ImportResult, ModelImportService
from orbit_backend.storage.artifacts import ArtifactStore

router = APIRouter(tags=["models"])


class FileMetaOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    relative_path: str
    sha256: str
    size_bytes: int = Field(ge=0)


class ModelRevisionOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    revision_id: str
    name: str
    validation_status: Literal["pending", "valid", "invalid"]
    diagnostics: list[dict[str, Any]]
    structure: dict[str, Any]
    files: list[FileMetaOut]
    content_sha256: str


@router.post("/api/v1/projects/{project_id}/models", status_code=201, response_model=ModelRevisionOut)
async def import_model(
    project_id: str,
    request: Request,
    file: UploadFile = File(...),
    name: str | None = Form(default=None),
    created_by: CreatedBy = Form(default="gui"),
) -> ModelRevisionOut:
    raw = await file.read()
    filename = file.filename or "robot.xml"
    store: ArtifactStore = request.app.state.artifact_store
    with session_scope(request.app.state.session_factory) as session:
        service = ModelImportService(session, store)
        try:
            result = service.import_upload(
                project_id=project_id,
                filename=filename,
                data=raw,
                name=name,
                created_by=created_by,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=f"project not found: {project_id}") from exc
        return _to_response(result)


@router.get("/api/v1/models/{model_id}/revisions/{revision_id}", response_model=ModelRevisionOut)
def get_model_revision(
    model_id: str,
    revision_id: str,
    request: Request,
) -> ModelRevisionOut:
    store: ArtifactStore = request.app.state.artifact_store
    with session_scope(request.app.state.session_factory) as session:
        service = ModelImportService(session, store)
        try:
            result = service.get_revision(model_id=model_id, revision_id=revision_id)
        except LookupError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"model revision not found: {model_id}/{revision_id}",
            ) from exc
        return _to_response(result)


def _to_response(result: ImportResult) -> ModelRevisionOut:
    return ModelRevisionOut(
        model_id=result.model.id,
        revision_id=result.revision.id,
        name=result.model.name,
        validation_status=result.revision.validation_status,
        diagnostics=list(result.revision.diagnostics),
        structure=result.structure,
        files=[
            FileMetaOut(
                relative_path=item.relative_path,
                sha256=item.sha256,
                size_bytes=item.size_bytes,
            )
            for item in result.files
        ],
        content_sha256=result.revision.content_sha256,
    )

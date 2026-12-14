"""HTTP routes for MJCF model import and revision inspection."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.exc import IntegrityError

from orbit_backend.db.engine import session_scope
from orbit_backend.domain import CreatedBy
from orbit_backend.mjcf.service import ImportResult, ModelImportService, SceneResult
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


class SceneBodyOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    parent: str | None
    pos: list[float]
    quat: list[float]


class SceneGeomOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    body: str
    type: str
    visual: bool
    size: list[float]
    pos: list[float]
    quat: list[float]
    rgba: list[float]
    mesh: str | None


class ModelSceneOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    revision_id: str
    project_id: str
    original_prefix: str
    bodies: list[SceneBodyOut]
    geoms: list[SceneGeomOut]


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
        except IntegrityError as exc:
            raise HTTPException(status_code=409, detail="model name already exists") from exc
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


@router.get("/api/v1/models/{model_id}/revisions/{revision_id}/scene", response_model=ModelSceneOut)
def get_model_scene(
    model_id: str,
    revision_id: str,
    request: Request,
) -> ModelSceneOut:
    store: ArtifactStore = request.app.state.artifact_store
    with session_scope(request.app.state.session_factory) as session:
        service = ModelImportService(session, store)
        try:
            result = service.get_scene(model_id=model_id, revision_id=revision_id)
        except LookupError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"model revision not found: {model_id}/{revision_id}",
            ) from exc
        return _to_scene_response(result)


@router.get("/api/v1/models/{model_id}/revisions/{revision_id}/files")
def get_model_revision_file(
    model_id: str,
    revision_id: str,
    request: Request,
    path: str,
) -> Response:
    """Read an archived file. ``path`` is package-relative, original_prefix/..., or compiled.xml."""
    store: ArtifactStore = request.app.state.artifact_store
    with session_scope(request.app.state.session_factory) as session:
        service = ModelImportService(session, store)
        try:
            data = service.read_revision_file(
                model_id=model_id,
                revision_id=revision_id,
                file_path=path,
            )
        except LookupError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"model revision not found: {model_id}/{revision_id}",
            ) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"file not found: {path}") from exc
        return Response(content=data, media_type="application/octet-stream")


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


def _to_scene_response(result: SceneResult) -> ModelSceneOut:
    return ModelSceneOut(
        model_id=result.model.id,
        revision_id=result.revision.id,
        project_id=result.project_id,
        original_prefix=result.original_prefix,
        bodies=[SceneBodyOut.model_validate(item) for item in result.scene["bodies"]],
        geoms=[SceneGeomOut.model_validate(item) for item in result.scene["geoms"]],
    )

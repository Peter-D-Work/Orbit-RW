"""HTTP routes for MJCF model import and revision inspection."""

from __future__ import annotations

import json
from typing import Any, Literal

from fastapi import APIRouter, Body, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, model_serializer
from sqlalchemy.exc import IntegrityError

from orbit_backend.agent.audit import record_audit, resolve_actor
from orbit_backend.db.engine import session_scope
from orbit_backend.domain import BackendId, CreatedBy, ParameterOverride, ParameterTargetType
from orbit_backend.mjcf.service import CompileFailed, ImportResult, ModelImportService, SceneResult
from orbit_backend.blender.patch import collect_upload_meshes, load_patch_zip
from orbit_blender.patch import (
    MAX_PATCH_MESH_BYTES,
    MAX_PATCH_TOTAL_MESH_BYTES,
    MAX_SPEC_BYTES,
)
from orbit_backend.storage.artifacts import ArtifactStore

router = APIRouter(tags=["models"])


class FileMetaOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    relative_path: str
    sha256: str
    size_bytes: int = Field(ge=0)


class ParameterOverrideIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_type: ParameterTargetType
    target_name: str
    attribute: str
    value: Any
    previous_value: Any | None = None


class ModelRevisionOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    revision_id: str
    name: str
    revision_number: int = Field(ge=1)
    parent_revision_id: str | None = None
    overrides: list[dict[str, Any]] = Field(default_factory=list)
    source_bundle_artifact_id: str | None = None
    validation_status: Literal["pending", "valid", "invalid"]
    diagnostics: list[dict[str, Any]]
    structure: dict[str, Any]
    files: list[FileMetaOut]
    content_sha256: str
    dry_run: bool = False
    diff: dict[str, list[dict[str, Any]]] | None = None

    @model_serializer(mode="wrap")
    def _omit_unset_source_bundle(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict) and data.get("source_bundle_artifact_id") is None:
            data.pop("source_bundle_artifact_id", None)
        return data


class ModelValidateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend_id: BackendId = "mujoco_cpu"


class ModelValidateOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    revision_id: str
    backend_id: BackendId
    validation_status: Literal["pending", "valid", "invalid"]
    diagnostics: list[dict[str, Any]]
    structure: dict[str, Any]


class OverrideRevisionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    parent_revision_id: str
    overrides: list[ParameterOverrideIn]
    dry_run: bool = False
    created_by: CreatedBy = "gui"


class RollbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_revision_id: str
    created_by: CreatedBy = "gui"


class RevisionSummaryOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    revision_id: str
    revision_number: int
    parent_revision_id: str | None
    overrides: list[dict[str, Any]]
    source_bundle_artifact_id: str | None = None
    validation_status: Literal["pending", "valid", "invalid"]
    content_sha256: str
    created_at: str

    @model_serializer(mode="wrap")
    def _omit_unset_source_bundle(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict) and data.get("source_bundle_artifact_id") is None:
            data.pop("source_bundle_artifact_id", None)
        return data


class DiffOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    from_revision_id: str
    to_revision_id: str
    added: list[dict[str, Any]]
    changed: list[dict[str, Any]]
    removed: list[dict[str, Any]]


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
    scale: list[float]


class ModelSceneOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    revision_id: str
    project_id: str
    original_prefix: str
    bodies: list[SceneBodyOut]
    geoms: list[SceneGeomOut]


class GeometryPatchCompileOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: bool
    error: str | None = None
    diagnostics: list[dict[str, Any]] = Field(default_factory=list)


class GeometryPatchInvariantsOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    compiled: bool = True
    kinematics_unchanged: bool
    mass_inertia_valid: bool
    profile_collision_rules_valid: bool = True
    protected_parts_valid: bool = True
    compiled_geometry_matches_request: bool = True
    problems: list[Any] = Field(default_factory=list)


class GeometryPatchOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    revision_id: str
    new_revision_id: str | None = None
    new_revision_number: int | None = None
    dry_run: bool
    validation_status: Literal["pending", "valid", "invalid"]
    diagnostics: list[dict[str, Any]] = Field(default_factory=list)
    structure: dict[str, Any] = Field(default_factory=dict)
    files: list[FileMetaOut] = Field(default_factory=list)
    content_sha256: str | None = None
    diff: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    changed_files: list[str] = Field(default_factory=list)
    dangling_references: list[dict[str, Any]] = Field(default_factory=list)
    compile: GeometryPatchCompileOut
    invariants: GeometryPatchInvariantsOut
    mesh_stats: dict[str, dict[str, Any]] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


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
    actor = resolve_actor(request, fallback=created_by)
    store: ArtifactStore = request.app.state.artifact_store
    bus = getattr(request.app.state, "event_bus", None)
    with session_scope(request.app.state.session_factory) as session:
        service = ModelImportService(session, store)
        try:
            result = service.import_upload(
                project_id=project_id,
                filename=filename,
                data=raw,
                name=name,
                created_by=actor,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=f"project not found: {project_id}") from exc
        except IntegrityError as exc:
            raise HTTPException(status_code=409, detail="model name already exists") from exc
        record_audit(
            session,
            actor=actor,
            tool="import_model",
            request_payload={"project_id": project_id, "filename": filename, "name": name},
            diff_summary={
                "project_id": project_id,
                "model_id": result.model.id,
                "revision_id": result.revision.id,
                "name": result.model.name,
            },
            status="ok",
            event_bus=bus,
            request=request,
        )
        if bus is not None:
            bus.publish(
                "model.updated",
                {
                    "project_id": project_id,
                    "model_id": result.model.id,
                    "revision_id": result.revision.id,
                    "actor": actor,
                    "action": "import_model",
                },
            )
        return _to_response(result)


@router.get("/api/v1/models/{model_id}/revisions", response_model=list[RevisionSummaryOut])
def list_model_revisions(model_id: str, request: Request) -> list[RevisionSummaryOut]:
    store: ArtifactStore = request.app.state.artifact_store
    with session_scope(request.app.state.session_factory) as session:
        service = ModelImportService(session, store)
        try:
            revisions = service.list_revisions(model_id=model_id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=f"model not found: {model_id}") from exc
        return [
            RevisionSummaryOut(
                revision_id=item.id,
                revision_number=item.revision_number,
                parent_revision_id=item.parent_revision_id,
                overrides=[override.model_dump(mode="json") for override in item.overrides],
                source_bundle_artifact_id=item.source_bundle_artifact_id,
                validation_status=item.validation_status,
                content_sha256=item.content_sha256,
                created_at=item.created_at.isoformat(),
            )
            for item in revisions
        ]


@router.post("/api/v1/models/{model_id}/revisions", response_model=ModelRevisionOut)
def create_override_revision(
    model_id: str,
    body: OverrideRevisionCreate,
    request: Request,
) -> ModelRevisionOut:
    store: ArtifactStore = request.app.state.artifact_store
    actor = resolve_actor(request, fallback=body.created_by)
    bus = getattr(request.app.state, "event_bus", None)
    overrides = [
        ParameterOverride(
            target_type=item.target_type,
            target_name=item.target_name,
            attribute=item.attribute,
            value=item.value,
            previous_value=item.previous_value,
        )
        for item in body.overrides
    ]
    with session_scope(request.app.state.session_factory) as session:
        service = ModelImportService(session, store)
        try:
            result = service.create_override_revision(
                model_id=model_id,
                parent_revision_id=body.parent_revision_id,
                overrides=overrides,
                created_by=actor,
                dry_run=body.dry_run,
            )
        except LookupError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"model revision not found: {model_id}/{body.parent_revision_id}",
            ) from exc
        except CompileFailed as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        record_audit(
            session,
            actor=actor,
            tool="update_model_parameters",
            request_payload={"model_id": model_id, **body.model_dump(mode="json")},
            diff_summary={
                "model_id": model_id,
                "parent_revision_id": body.parent_revision_id,
                "revision_id": result.revision.id,
                "dry_run": body.dry_run,
                "diff": result.diff or {"added": [], "changed": [], "removed": []},
            },
            status="dry_run" if body.dry_run else "ok",
            event_bus=bus,
            request=request,
        )
        if not body.dry_run and bus is not None:
            bus.publish(
                "model.updated",
                {
                    "project_id": result.model.project_id,
                    "model_id": model_id,
                    "revision_id": result.revision.id,
                    "parent_revision_id": body.parent_revision_id,
                    "actor": actor,
                    "action": "update_model_parameters",
                    "diff": result.diff,
                },
            )
        return _to_response(result, dry_run=body.dry_run)


@router.get("/api/v1/models/{model_id}/diff", response_model=DiffOut)
def diff_model_revisions_query(
    model_id: str,
    request: Request,
    from_revision_id: str = Query(alias="from"),
    to_revision_id: str = Query(alias="to"),
) -> DiffOut:
    """Query-parameter alias matching docs/architecture/agent-api-design.md."""
    return diff_model_revisions(
        model_id=model_id,
        from_revision_id=from_revision_id,
        to_revision_id=to_revision_id,
        request=request,
    )


@router.post(
    "/api/v1/models/{model_id}/revisions/{revision_id}/validate",
    response_model=ModelValidateOut,
)
def validate_model_revision(
    model_id: str,
    revision_id: str,
    request: Request,
    body: ModelValidateIn | None = Body(default=None),
) -> ModelValidateOut:
    backend_id = body.backend_id if body is not None else "mujoco_cpu"
    store: ArtifactStore = request.app.state.artifact_store
    with session_scope(request.app.state.session_factory) as session:
        service = ModelImportService(session, store)
        try:
            outcome = service.validate_revision(
                model_id=model_id,
                revision_id=revision_id,
                backend_id=backend_id,
            )
        except LookupError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"model revision not found: {model_id}/{revision_id}",
            ) from exc
        return ModelValidateOut.model_validate(outcome)


@router.get(
    "/api/v1/models/{model_id}/revisions/{from_revision_id}/diff/{to_revision_id}",
    response_model=DiffOut,
)
def diff_model_revisions(
    model_id: str,
    from_revision_id: str,
    to_revision_id: str,
    request: Request,
) -> DiffOut:
    store: ArtifactStore = request.app.state.artifact_store
    with session_scope(request.app.state.session_factory) as session:
        service = ModelImportService(session, store)
        try:
            payload = service.diff_revisions(
                model_id=model_id,
                from_revision_id=from_revision_id,
                to_revision_id=to_revision_id,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail="model revision not found") from exc
        return DiffOut(
            from_revision_id=from_revision_id,
            to_revision_id=to_revision_id,
            added=payload["added"],
            changed=payload["changed"],
            removed=payload["removed"],
        )


@router.post(
    "/api/v1/models/{model_id}/revisions/{revision_id}/rollback",
    response_model=ModelRevisionOut,
)
def rollback_model_revision(
    model_id: str,
    revision_id: str,
    body: RollbackRequest,
    request: Request,
) -> ModelRevisionOut:
    store: ArtifactStore = request.app.state.artifact_store
    actor = resolve_actor(request, fallback=body.created_by)
    bus = getattr(request.app.state, "event_bus", None)
    with session_scope(request.app.state.session_factory) as session:
        service = ModelImportService(session, store)
        try:
            result = service.rollback_revision(
                model_id=model_id,
                current_revision_id=revision_id,
                target_revision_id=body.target_revision_id,
                created_by=actor,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail="model revision not found") from exc
        except CompileFailed as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        record_audit(
            session,
            actor=actor,
            tool="rollback_model_revision",
            request_payload={"model_id": model_id, "revision_id": revision_id, **body.model_dump(mode="json")},
            diff_summary={
                "model_id": model_id,
                "from_revision_id": revision_id,
                "target_revision_id": body.target_revision_id,
                "revision_id": result.revision.id,
            },
            status="ok",
            event_bus=bus,
            request=request,
        )
        if bus is not None:
            bus.publish(
                "model.updated",
                {
                    "project_id": result.model.project_id,
                    "model_id": model_id,
                    "revision_id": result.revision.id,
                    "actor": actor,
                    "action": "rollback_model_revision",
                },
            )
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


@router.get("/api/v1/models/{model_id}/revisions/{revision_id}/blender-workspace")
def get_blender_workspace(
    model_id: str,
    revision_id: str,
    request: Request,
) -> Response:
    """Download the manifest v2 workspace ZIP (manifest, meshes, profile, hashes)."""
    store: ArtifactStore = request.app.state.artifact_store
    with session_scope(request.app.state.session_factory) as session:
        service = ModelImportService(session, store)
        try:
            result = service.build_blender_workspace(
                model_id=model_id,
                revision_id=revision_id,
            )
        except LookupError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"model revision not found: {model_id}/{revision_id}",
            ) from exc
    return Response(
        content=result.archive,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{result.filename}"',
        },
    )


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


GEOMETRY_PATCH_BODY_LIMIT = MAX_PATCH_TOTAL_MESH_BYTES + MAX_SPEC_BYTES + 1024 * 1024
GEOMETRY_PATCH_JSON_LIMIT = MAX_SPEC_BYTES * 2 + 1024


class _BodyTooLarge(Exception):
    pass


async def _read_stream_capped(stream: Any, limit: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    async for chunk in stream:
        if not chunk:
            continue
        total += len(chunk)
        if total > limit:
            raise _BodyTooLarge()
        chunks.append(chunk)
    return b"".join(chunks)


async def _read_form_capped(request: Request, limit: int) -> Any:
    cached = getattr(request, "_body", None)
    if cached is not None and len(cached) > limit:
        raise _BodyTooLarge()
    original_receive = request._receive  # noqa: SLF001
    total = 0

    async def capped_receive() -> dict[str, Any]:
        nonlocal total
        message = await original_receive()
        if message.get("type") == "http.request":
            chunk = message.get("body") or b""
            total += len(chunk)
            if total > limit:
                raise _BodyTooLarge()
        return message

    request._receive = capped_receive  # noqa: SLF001
    try:
        return await request.form()
    finally:
        request._receive = original_receive  # noqa: SLF001


def _content_length(request: Request, *, limit: int, label: str) -> int | None:
    header = request.headers.get("content-length")
    if header is None:
        return None
    try:
        length = int(header)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="invalid Content-Length header") from exc
    if length < 0:
        raise HTTPException(status_code=400, detail="invalid Content-Length header")
    if length > limit:
        raise HTTPException(status_code=413, detail=f"{label} exceeds {limit} bytes")
    return length


def _json_no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _json_reject_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON number {token}")


def _parse_bool_flag(value: Any, *, name: str) -> bool:
    if value is None or value == "":
        return False
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise HTTPException(status_code=422, detail=f"{name} must be a boolean")


async def _read_upload_bytes(upload: Any, *, limit: int, label: str) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(min(65536, limit + 1 - total))
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise HTTPException(status_code=413, detail=f"{label} exceeds {limit} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


@router.post(
    "/api/v1/models/{model_id}/revisions/{revision_id}/geometry-patch",
    response_model=GeometryPatchOut,
)
async def apply_geometry_patch_route(
    model_id: str,
    revision_id: str,
    request: Request,
) -> GeometryPatchOut:
    """Apply a Blender replacement_spec + metric STL package as a new revision."""
    from starlette.datastructures import UploadFile as StarletteUploadFile

    spec_bytes: bytes
    package_mesh_files: dict[str, bytes]
    dry_run = _parse_bool_flag(request.query_params.get("dry_run"), name="dry_run")
    if dry_run:
        request.state.audit_recorded = True
    created_by_raw: Any = "gui"
    content_type = (request.headers.get("content-type") or "").lower()
    if content_type.startswith("application/json"):
        _content_length(request, limit=GEOMETRY_PATCH_JSON_LIMIT, label="JSON request body")
        try:
            body_bytes = await _read_stream_capped(request.stream(), GEOMETRY_PATCH_JSON_LIMIT)
        except _BodyTooLarge as exc:
            raise HTTPException(
                status_code=413,
                detail=f"JSON request body exceeds {GEOMETRY_PATCH_JSON_LIMIT} bytes",
            ) from exc
        try:
            payload = json.loads(
                body_bytes.decode("utf-8"),
                object_pairs_hook=_json_no_duplicate_keys,
                parse_constant=_json_reject_constant,
            )
        except Exception as exc:  # noqa: BLE001 - malformed client JSON
            raise HTTPException(status_code=400, detail="request body is not valid JSON") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="JSON body must be an object")
        if "spec" in payload and isinstance(payload.get("spec"), dict):
            dry_run = dry_run or _parse_bool_flag(payload.get("dry_run"), name="dry_run")
            created_by_raw = payload.get("created_by", "gui")
            spec_obj = payload["spec"]
        else:
            spec_obj = payload
        if dry_run:
            request.state.audit_recorded = True
        try:
            spec_text = json.dumps(spec_obj, allow_nan=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="spec is not valid JSON") from exc
        spec_bytes = spec_text.encode("utf-8")
        package_mesh_files = {}
    else:
        _content_length(request, limit=GEOMETRY_PATCH_BODY_LIMIT, label="request body")
        try:
            form = await _read_form_capped(request, GEOMETRY_PATCH_BODY_LIMIT)
        except _BodyTooLarge as exc:
            raise HTTPException(
                status_code=413,
                detail=f"request body exceeds {GEOMETRY_PATCH_BODY_LIMIT} bytes",
            ) from exc
        except Exception as exc:  # noqa: BLE001 - malformed multipart body
            raise HTTPException(status_code=400, detail="request must be multipart/form-data or JSON") from exc
        dry_run = dry_run or _parse_bool_flag(form.get("dry_run"), name="dry_run")
        if dry_run:
            request.state.audit_recorded = True
        created_by_raw = form.get("created_by", "gui")
        spec_value = form.get("spec")
        file_value = form.get("file")
        mesh_values = list(form.getlist("meshes")) if hasattr(form, "getlist") else []
        if spec_value is not None and file_value is not None:
            raise HTTPException(status_code=400, detail="provide either 'spec' or 'file', not both")
        if file_value is not None:
            if not isinstance(file_value, StarletteUploadFile):
                raise HTTPException(status_code=400, detail="'file' must be an uploaded file")
            if mesh_values:
                raise HTTPException(status_code=400, detail="use either a patch ZIP 'file' or 'spec'+'meshes'")
            archive_bytes = await _read_upload_bytes(
                file_value,
                limit=GEOMETRY_PATCH_BODY_LIMIT,
                label="patch archive",
            )
            filename = (file_value.filename or "").replace("\\", "/").lower()
            if filename.endswith(".json"):
                spec_bytes = archive_bytes
                package_mesh_files = {}
            else:
                spec_bytes, package_mesh_files = load_patch_zip(archive_bytes)
        elif spec_value is not None:
            if not isinstance(spec_value, StarletteUploadFile):
                raise HTTPException(status_code=400, detail="'spec' must be an uploaded replacement_spec.json")
            spec_bytes = await _read_upload_bytes(spec_value, limit=MAX_SPEC_BYTES, label=spec_value.filename or "spec")
            uploads: list[tuple[str, bytes]] = []
            for mesh_value in mesh_values:
                if not isinstance(mesh_value, StarletteUploadFile):
                    raise HTTPException(status_code=400, detail="'meshes' entries must be uploaded files")
                mesh_bytes = await _read_upload_bytes(
                    mesh_value, limit=MAX_PATCH_MESH_BYTES, label=mesh_value.filename or "mesh"
                )
                uploads.append((mesh_value.filename or "", mesh_bytes))
            package_mesh_files = collect_upload_meshes(uploads)
        else:
            raise HTTPException(status_code=400, detail="multipart field 'spec' or 'file' is required")

    if dry_run:
        # Dry-run must have zero side effects (including no fallback AuditLog row).
        request.state.audit_recorded = True
    if created_by_raw not in ("gui", "cli", "mcp"):
        raise HTTPException(status_code=422, detail="created_by must be one of gui, cli, mcp")
    actor = resolve_actor(request, fallback=created_by_raw)
    store: ArtifactStore = request.app.state.artifact_store
    bus = getattr(request.app.state, "event_bus", None)
    with session_scope(request.app.state.session_factory) as session:
        service = ModelImportService(session, store)
        try:
            result = service.apply_geometry_patch(
                model_id=model_id,
                revision_id=revision_id,
                spec_bytes=spec_bytes,
                package_mesh_files=package_mesh_files,
                dry_run=dry_run,
                created_by=actor,
            )
        except LookupError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"model revision not found: {model_id}/{revision_id}",
            ) from exc
        if not dry_run:
            assert result.new_revision is not None
            record_audit(
                session,
                actor=actor,
                tool="apply_geometry_patch",
                request_payload={
                    "model_id": model_id,
                    "revision_id": revision_id,
                    "changed_files": result.changed_files,
                    "diff": result.diff,
                },
                diff_summary={
                    "model_id": model_id,
                    "parent_revision_id": revision_id,
                    "revision_id": result.new_revision.id,
                    "diff": result.diff,
                },
                status="ok",
                event_bus=bus,
                request=request,
            )
            if bus is not None:
                bus.publish(
                    "model.updated",
                    {
                        "project_id": result.model.project_id,
                        "model_id": model_id,
                        "revision_id": result.new_revision.id,
                        "parent_revision_id": revision_id,
                        "actor": actor,
                        "action": "apply_geometry_patch",
                        "diff": result.diff,
                    },
                )
        return GeometryPatchOut(
            model_id=result.model.id,
            revision_id=result.parent_revision.id,
            new_revision_id=result.new_revision.id if result.new_revision is not None else None,
            new_revision_number=(
                result.new_revision.revision_number if result.new_revision is not None else None
            ),
            dry_run=result.dry_run,
            validation_status=result.validation_status,  # type: ignore[arg-type]
            diagnostics=result.diagnostics,
            structure=result.structure,
            files=[
                FileMetaOut(
                    relative_path=item.relative_path, sha256=item.sha256, size_bytes=item.size_bytes
                )
                for item in result.files
            ],
            content_sha256=result.content_sha256,
            diff=result.diff,
            changed_files=result.changed_files,
            dangling_references=result.dangling_references,
            compile=GeometryPatchCompileOut.model_validate(result.compile_info),
            invariants=GeometryPatchInvariantsOut.model_validate(result.invariants),
            mesh_stats=result.mesh_stats,
            warnings=list(result.warnings),
        )


def _to_response(result: ImportResult, *, dry_run: bool = False) -> ModelRevisionOut:
    return ModelRevisionOut(
        model_id=result.model.id,
        revision_id=result.revision.id,
        name=result.model.name,
        revision_number=result.revision.revision_number,
        parent_revision_id=result.revision.parent_revision_id,
        overrides=[item.model_dump(mode="json") for item in result.revision.overrides],
        source_bundle_artifact_id=result.revision.source_bundle_artifact_id,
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
        dry_run=dry_run,
        diff=result.diff,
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

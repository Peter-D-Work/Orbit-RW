"""List, rename, and soft-archive robot models within a project."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from orbit_backend.db import schema
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Artifact, ModelRevision, Project, RobotModel, utcnow


class ModelConflict(Exception):
    """Raised when an active model name already exists in the project."""


class ModelNotFound(LookupError):
    """Raised when a model id is missing or archived."""


@dataclass(frozen=True)
class ModelReadiness:
    files_archived: bool
    mujoco_compile_ok: bool
    cpu_simulation_ready: bool
    mjlab_warp_compatible: bool
    task_configured: bool


@dataclass(frozen=True)
class ModelLibraryItem:
    model: RobotModel
    revisions: list[ModelRevision]
    readiness: ModelReadiness
    original_sha256: str | None


def readiness_for(revision: ModelRevision | None, *, files_archived: bool) -> ModelReadiness:
    diagnostics = list(revision.diagnostics) if revision is not None else []
    compile_failed = any(item.get("code") == "compile_failed" for item in diagnostics)
    unsupported = any(item.get("code") == "unsupported_mjlab_feature" for item in diagnostics)
    compile_ok = revision is not None and not compile_failed
    return ModelReadiness(
        files_archived=files_archived,
        mujoco_compile_ok=compile_ok,
        cpu_simulation_ready=compile_ok,
        mjlab_warp_compatible=revision is not None and not unsupported,
        # Task binding lands in a later issue; never infer trainability from compile success.
        task_configured=False,
    )


def list_project_models(session: Session, project_id: str) -> list[ModelLibraryItem]:
    _require_active_project(session, project_id)
    query = (
        select(schema.robot_models.c.id)
        .where(schema.robot_models.c.project_id == project_id)
        .where(schema.robot_models.c.archived_at.is_(None))
        .order_by(schema.robot_models.c.updated_at.desc(), schema.robot_models.c.id.desc())
    )
    ids = [row[0] for row in session.execute(query).all()]
    return [_library_item(session, model_id) for model_id in ids]


def rename_model(session: Session, project_id: str, model_id: str, *, name: str) -> RobotModel:
    model = _require_active_model(session, project_id, model_id)
    try:
        return Repository(session, RobotModel).update(model.id, name=name, updated_at=utcnow())
    except IntegrityError as exc:
        raise ModelConflict(f"model name already exists: {name}") from exc


def archive_model(session: Session, project_id: str, model_id: str) -> RobotModel:
    model = _require_active_model(session, project_id, model_id)
    now = utcnow()
    return Repository(session, RobotModel).update(model.id, archived_at=now, updated_at=now)


def count_active_models(session: Session, project_id: str) -> int:
    query = (
        select(schema.robot_models.c.id)
        .where(schema.robot_models.c.project_id == project_id)
        .where(schema.robot_models.c.archived_at.is_(None))
    )
    return len(session.execute(query).all())


def _library_item(session: Session, model_id: str) -> ModelLibraryItem:
    model = Repository(session, RobotModel).get(model_id)
    if model is None:
        raise ModelNotFound(model_id)
    revisions = sorted(
        Repository(session, ModelRevision).find(model_id=model_id, limit=10_000),
        key=lambda item: (-item.revision_number, item.id),
    )
    latest = revisions[0] if revisions else None
    files_archived = model.base_asset_bundle_id is not None
    original_sha256: str | None = None
    if model.base_asset_bundle_id is not None:
        bundle = Repository(session, Artifact).get(model.base_asset_bundle_id)
        original_sha256 = bundle.sha256 if bundle is not None else None
    return ModelLibraryItem(
        model=model,
        revisions=revisions,
        readiness=readiness_for(latest, files_archived=files_archived),
        original_sha256=original_sha256,
    )


def _require_active_project(session: Session, project_id: str) -> Project:
    project = Repository(session, Project).get(project_id)
    if project is None or project.archived_at is not None:
        raise LookupError(project_id)
    return project


def _require_active_model(session: Session, project_id: str, model_id: str) -> RobotModel:
    _require_active_project(session, project_id)
    model = Repository(session, RobotModel).get(model_id)
    if model is None or model.project_id != project_id or model.archived_at is not None:
        raise ModelNotFound(model_id)
    return model


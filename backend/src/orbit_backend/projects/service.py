"""Project workspace operations on top of the shared Repository."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from orbit_backend.db import schema
from orbit_backend.db.repository import Repository
from orbit_backend.domain import ExperimentSpec, Project, TaskDefinition, utcnow
from orbit_backend.models.library import count_active_models


class ProjectConflict(Exception):
    """Raised when an active project name already exists."""


class ProjectNotFound(LookupError):
    """Raised when a project id is missing."""


@dataclass(frozen=True)
class ProjectOverview:
    project: Project
    model_count: int
    task_count: int
    experiment_count: int


def list_active_projects(session: Session, *, limit: int = 100, offset: int = 0) -> list[Project]:
    query = (
        select(schema.projects.c.id)
        .where(schema.projects.c.archived_at.is_(None))
        .order_by(schema.projects.c.updated_at.desc(), schema.projects.c.id.desc())
        .limit(limit)
        .offset(offset)
    )
    ids = [row[0] for row in session.execute(query).all()]
    repo = Repository(session, Project)
    projects: list[Project] = []
    for project_id in ids:
        project = repo.get(project_id)
        if project is not None:
            projects.append(project)
    return projects


def create_project(session: Session, *, name: str, description: str = "") -> Project:
    project = Project(name=name, description=description)
    try:
        return Repository(session, Project).add(project)
    except IntegrityError as exc:
        raise ProjectConflict(f"project name already exists: {name}") from exc


def get_project(session: Session, project_id: str, *, touch: bool = False) -> Project:
    repo = Repository(session, Project)
    project = repo.get(project_id)
    if project is None or project.archived_at is not None:
        raise ProjectNotFound(project_id)
    if touch:
        return repo.update(project_id, updated_at=utcnow())
    return project


def rename_project(session: Session, project_id: str, *, name: str) -> Project:
    repo = Repository(session, Project)
    project = repo.get(project_id)
    if project is None or project.archived_at is not None:
        raise ProjectNotFound(project_id)
    try:
        return repo.update(project_id, name=name, updated_at=utcnow())
    except IntegrityError as exc:
        raise ProjectConflict(f"project name already exists: {name}") from exc


def archive_project(session: Session, project_id: str) -> Project:
    repo = Repository(session, Project)
    project = repo.get(project_id)
    if project is None or project.archived_at is not None:
        raise ProjectNotFound(project_id)
    now = utcnow()
    return repo.update(project_id, archived_at=now, updated_at=now)


def project_overview(session: Session, project_id: str) -> ProjectOverview:
    project = get_project(session, project_id, touch=True)
    model_count = count_active_models(session, project_id)
    task_count = len(Repository(session, TaskDefinition).find(project_id=project_id, limit=10_000))
    experiment_count = len(Repository(session, ExperimentSpec).find(project_id=project_id, limit=10_000))
    return ProjectOverview(
        project=project,
        model_count=model_count,
        task_count=task_count,
        experiment_count=experiment_count,
    )

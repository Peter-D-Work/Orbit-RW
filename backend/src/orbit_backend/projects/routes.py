"""REST routes for workspace projects."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import ExperimentRun, ExperimentSpec, Name, Project
from orbit_backend.projects import service

router = APIRouter(prefix="/api/v1", tags=["projects"])


class ProjectCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Name
    description: str = ""


class ProjectRename(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Name


class ProjectCounts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: int = Field(ge=0)
    tasks: int = Field(ge=0)
    experiments: int = Field(ge=0)


class ProjectOverviewOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project: Project
    counts: ProjectCounts
    running_experiments: int = Field(ge=0)


@router.get("/projects", response_model=list[Project])
def list_projects(request: Request) -> list[Project]:
    with session_scope(request.app.state.session_factory) as session:
        return service.list_active_projects(session)


@router.post("/projects", status_code=201, response_model=Project)
def create_project(body: ProjectCreate, request: Request) -> Project:
    try:
        with session_scope(request.app.state.session_factory) as session:
            return service.create_project(session, name=body.name, description=body.description)
    except service.ProjectConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/projects/{project_id}", response_model=ProjectOverviewOut)
def get_project_overview(project_id: str, request: Request) -> ProjectOverviewOut:
    try:
        with session_scope(request.app.state.session_factory) as session:
            overview = service.project_overview(session, project_id)
            running = _count_running_experiments(session, project_id)
            return ProjectOverviewOut(
                project=overview.project,
                counts=ProjectCounts(
                    models=overview.model_count,
                    tasks=overview.task_count,
                    experiments=overview.experiment_count,
                ),
                running_experiments=running,
            )
    except service.ProjectNotFound as exc:
        raise HTTPException(status_code=404, detail=f"project not found: {project_id}") from exc


@router.patch("/projects/{project_id}", response_model=Project)
def rename_project(project_id: str, body: ProjectRename, request: Request) -> Project:
    try:
        with session_scope(request.app.state.session_factory) as session:
            return service.rename_project(session, project_id, name=body.name)
    except service.ProjectNotFound as exc:
        raise HTTPException(status_code=404, detail=f"project not found: {project_id}") from exc
    except service.ProjectConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/projects/{project_id}/archive", response_model=Project)
def archive_project(project_id: str, request: Request) -> Project:
    try:
        with session_scope(request.app.state.session_factory) as session:
            return service.archive_project(session, project_id)
    except service.ProjectNotFound as exc:
        raise HTTPException(status_code=404, detail=f"project not found: {project_id}") from exc


def _count_running_experiments(session: Session, project_id: str) -> int:
    """Read-only count of running experiment runs for overview; never mutates run status."""
    specs = Repository(session, ExperimentSpec).find(project_id=project_id, limit=10_000)
    running = 0
    runs = Repository(session, ExperimentRun)
    for spec in specs:
        for run in runs.find(experiment_spec_id=spec.id, limit=10_000):
            if run.status in {"running", "paused", "starting", "stopping"}:
                running += 1
    return running

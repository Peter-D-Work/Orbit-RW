"""REST routes for Training Studio / Experiment Manager."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from orbit_backend.db.engine import session_scope
from orbit_backend.domain import Checkpoint, CreatedBy, ExperimentRun, ExperimentSpec, RunKind
from orbit_backend.training.errors import TrainingError
from orbit_backend.training.service import ExperimentService

router = APIRouter(prefix="/api/v1", tags=["training"])


class ExperimentCreateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)
    model_revision_id: str
    task_revision_id: str
    backend_id: Literal["mujoco_cpu", "mjlab_warp"] = "mjlab_warp"
    algorithm_profile_id: str = "ppo_default"
    num_envs: int = Field(default=512, ge=1, le=65536)
    max_iterations: int = Field(default=1000, ge=1)
    save_interval: int = Field(default=50, ge=1)
    seed: int = 42


class RunCreateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: RunKind
    created_by: CreatedBy = "gui"
    resume_checkpoint_id: str | None = None
    parent_run_id: str | None = None
    approve: bool = False


class CompareIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_ids: list[str] = Field(min_length=2, max_length=8)


class PauseOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run: ExperimentRun
    warning: str


def _service(request: Request, session: Any) -> ExperimentService:
    return ExperimentService(
        session,
        settings=request.app.state.settings,
        artifact_store=request.app.state.artifact_store,
        orchestrator=request.app.state.training_orchestrator,
    )


@router.get("/projects/{project_id}/experiments", response_model=list[ExperimentSpec])
def list_experiments(project_id: str, request: Request) -> list[ExperimentSpec]:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).list_experiments(project_id)


@router.post("/projects/{project_id}/experiments", status_code=201, response_model=ExperimentSpec)
def create_experiment(project_id: str, body: ExperimentCreateIn, request: Request) -> ExperimentSpec:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).create_experiment(
            project_id=project_id,
            name=body.name,
            model_revision_id=body.model_revision_id,
            task_revision_id=body.task_revision_id,
            backend_id=body.backend_id,
            algorithm_profile_id=body.algorithm_profile_id,
            num_envs=body.num_envs,
            max_iterations=body.max_iterations,
            save_interval=body.save_interval,
            seed=body.seed,
        )


@router.get("/experiments/{experiment_id}", response_model=ExperimentSpec)
def get_experiment(experiment_id: str, request: Request) -> ExperimentSpec:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).get_experiment(experiment_id)


@router.get("/experiments/{experiment_id}/runs", response_model=list[ExperimentRun])
def list_runs(experiment_id: str, request: Request) -> list[ExperimentRun]:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).list_runs(experiment_id)


@router.post("/experiments/{experiment_id}/runs", status_code=201, response_model=ExperimentRun)
def create_run(experiment_id: str, body: RunCreateIn, request: Request) -> ExperimentRun:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).start_run(
            experiment_id=experiment_id,
            kind=body.kind,
            created_by=body.created_by,
            resume_checkpoint_id=body.resume_checkpoint_id,
            parent_run_id=body.parent_run_id,
            approve=body.approve,
        )


@router.post("/runs/{run_id}/approve", response_model=ExperimentRun)
def approve_run(run_id: str, request: Request) -> ExperimentRun:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).approve_run(run_id)


@router.post("/runs/{run_id}/pause", response_model=PauseOut)
def pause_run(run_id: str, request: Request) -> PauseOut:
    with session_scope(request.app.state.session_factory) as session:
        result = _service(request, session).pause_run(run_id)
        return PauseOut(run=result["run"], warning=result["warning"])


@router.post("/runs/{run_id}/resume", response_model=ExperimentRun)
def resume_run(run_id: str, request: Request) -> ExperimentRun:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).resume_run(run_id)


@router.post("/runs/{run_id}/stop", response_model=ExperimentRun)
def stop_run(run_id: str, request: Request) -> ExperimentRun:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).stop_run(run_id)


@router.get("/runs/{run_id}")
def get_run(run_id: str, request: Request) -> ExperimentRun:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).get_run(run_id)


@router.get("/runs/{run_id}/metrics")
def get_run_metrics(run_id: str, request: Request) -> dict[str, Any]:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).run_metrics(run_id)


@router.get("/runs/{run_id}/checkpoints", response_model=list[Checkpoint])
def list_checkpoints(run_id: str, request: Request) -> list[Checkpoint]:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).list_checkpoints(run_id)


@router.post("/runs/compare")
def compare_runs(body: CompareIn, request: Request) -> dict[str, Any]:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).compare_runs(body.run_ids)


def training_error_handler(_request: Request, exc: Exception):
    from orbit_backend.security import error_response

    assert isinstance(exc, TrainingError)
    return error_response(exc.http_status, exc.code, str(exc))

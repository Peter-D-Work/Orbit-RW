"""HTTP routes for Task Schema registry, creation, and model-contract validation."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from orbit_backend.db.engine import session_scope
from orbit_backend.domain import TaskComponentRef
from orbit_backend.tasks.registry import TASK_SECTIONS, TaskSection, list_components
from orbit_backend.tasks.service import TaskService

router = APIRouter(tags=["tasks"])


class ComponentParamOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str
    required: bool = False
    default: Any = None
    unit: str | None = None
    description: str = ""
    allow_star: bool = False


class BuiltinComponentOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    component_type: str
    section: TaskSection
    description: str
    params_schema: dict[str, ComponentParamOut]
    ref_params: dict[str, str]
    dim_mode: str
    dim_fixed: int | None = None
    output_unit: str | None = None


class TaskComponentIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    component_type: str
    params: dict[str, Any] = Field(default_factory=dict)
    weight: float | None = None


class TaskCreateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    control_dt: float = Field(gt=0)
    decimation: int = Field(ge=1)
    commands: list[TaskComponentIn] = Field(default_factory=list)
    observations: list[TaskComponentIn] = Field(default_factory=list)
    actions: list[TaskComponentIn] = Field(default_factory=list)
    rewards: list[TaskComponentIn] = Field(default_factory=list)
    terminations: list[TaskComponentIn] = Field(default_factory=list)
    events: list[TaskComponentIn] = Field(default_factory=list)
    randomization: list[TaskComponentIn] = Field(default_factory=list)
    curriculum: list[TaskComponentIn] = Field(default_factory=list)
    dry_run: bool = False


class TaskRevisionOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str
    revision_id: str
    name: str
    revision_number: int
    control_dt: float
    decimation: int
    commands: list[dict[str, Any]]
    observations: list[dict[str, Any]]
    actions: list[dict[str, Any]]
    rewards: list[dict[str, Any]]
    terminations: list[dict[str, Any]]
    events: list[dict[str, Any]]
    randomization: list[dict[str, Any]]
    curriculum: list[dict[str, Any]]
    content_sha256: str
    dry_run: bool = False


class ValidateTaskIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_revision_id: str


class ValidateTaskOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    diagnostics: list[dict[str, str]]
    observation_dim: int | None = None
    action_dim: int | None = None
    plugin_hashes: dict[str, str] = Field(default_factory=dict)


@router.get("/api/v1/task-components", response_model=list[BuiltinComponentOut])
def get_task_components(section: TaskSection | None = None) -> list[BuiltinComponentOut]:
    items = list_components(section=section)
    return [
        BuiltinComponentOut(
            component_type=item.component_type,
            section=item.section,
            description=item.description,
            params_schema={
                key: ComponentParamOut(
                    type=spec.type,
                    required=spec.required,
                    default=spec.default,
                    unit=spec.unit,
                    description=spec.description,
                    allow_star=spec.allow_star,
                )
                for key, spec in item.params_schema.items()
            },
            ref_params=dict(item.ref_params),
            dim_mode=item.dim_mode,
            dim_fixed=item.dim_fixed,
            output_unit=item.output_unit,
        )
        for item in items
    ]


@router.get("/api/v1/task-sections")
def get_task_sections() -> dict[str, list[str]]:
    return {"sections": list(TASK_SECTIONS)}


@router.post("/api/v1/projects/{project_id}/tasks", status_code=201, response_model=TaskRevisionOut)
def create_task(project_id: str, body: TaskCreateIn, request: Request) -> TaskRevisionOut:
    settings = request.app.state.settings
    with session_scope(request.app.state.session_factory) as session:
        service = TaskService(session, plugins_root=settings.plugins_root)
        try:
            result = service.create_task(
                project_id=project_id,
                name=body.name,
                control_dt=body.control_dt,
                decimation=body.decimation,
                commands=_to_refs(body.commands),
                observations=_to_refs(body.observations),
                actions=_to_refs(body.actions),
                rewards=_to_refs(body.rewards),
                terminations=_to_refs(body.terminations),
                events=_to_refs(body.events),
                randomization=_to_refs(body.randomization),
                curriculum=_to_refs(body.curriculum),
                dry_run=body.dry_run,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=f"project not found: {exc}") from exc
        return _to_task_response(result.task.name, result.revision, dry_run=result.dry_run)


@router.post(
    "/api/v1/tasks/{task_id}/revisions/{revision_id}/validate",
    response_model=ValidateTaskOut,
)
def validate_task(
    task_id: str,
    revision_id: str,
    body: ValidateTaskIn,
    request: Request,
) -> ValidateTaskOut:
    settings = request.app.state.settings
    with session_scope(request.app.state.session_factory) as session:
        service = TaskService(session, plugins_root=settings.plugins_root)
        try:
            result = service.validate_revision(
                task_id=task_id,
                revision_id=revision_id,
                model_revision_id=body.model_revision_id,
                artifact_store=request.app.state.artifact_store,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=f"resource not found: {exc}") from exc
        return ValidateTaskOut(
            status=result.status,
            diagnostics=[item.as_dict() for item in result.diagnostics],
            observation_dim=result.observation_dim,
            action_dim=result.action_dim,
            plugin_hashes=result.plugin_hashes,
        )


def _to_refs(items: list[TaskComponentIn]) -> list[TaskComponentRef]:
    return [
        TaskComponentRef(
            name=item.name,
            component_type=item.component_type,
            params=item.params,
            weight=item.weight,
        )
        for item in items
    ]


def _to_task_response(name: str, revision: Any, *, dry_run: bool) -> TaskRevisionOut:
    return TaskRevisionOut(
        task_id=revision.task_id,
        revision_id=revision.id,
        name=name,
        revision_number=revision.revision_number,
        control_dt=revision.control_dt,
        decimation=revision.decimation,
        commands=[item.model_dump() for item in revision.commands],
        observations=[item.model_dump() for item in revision.observations],
        actions=[item.model_dump() for item in revision.actions],
        rewards=[item.model_dump() for item in revision.rewards],
        terminations=[item.model_dump() for item in revision.terminations],
        events=[item.model_dump() for item in revision.events],
        randomization=[item.model_dump() for item in revision.randomization],
        curriculum=[item.model_dump() for item in revision.curriculum],
        content_sha256=revision.content_sha256,
        dry_run=dry_run,
    )

"""HTTP routes for Task Schema registry, creation, and model-contract validation."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from orbit_backend.agent.audit import record_audit, resolve_actor
from orbit_backend.db.engine import session_scope
from orbit_backend.domain import (
    ActionContract,
    ObservationContract,
    ObservationMapping,
    TaskComponentRef,
)
from orbit_backend.tasks.observations import resolve_observation_contracts
from orbit_backend.tasks.binding import BindingValidationError, TaskRoleBinding
from orbit_backend.tasks.debug import MAX_DEBUG_STEPS, TaskDebugError
from orbit_backend.tasks.registry import TASK_SECTIONS, TaskSection, list_components
from orbit_backend.tasks.scene import TaskScene
from orbit_backend.tasks.finite import NonFiniteParamError
from orbit_backend.tasks.service import TASK_TEMPLATES, TaskService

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
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: str
    component_type: str
    params: dict[str, Any] = Field(default_factory=dict)
    weight: float | None = None


class TaskCreateIn(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: str
    control_dt: float = Field(gt=0)
    decimation: int = Field(ge=1)
    commands: list[TaskComponentIn] = Field(default_factory=list)
    observations: list[TaskComponentIn] = Field(default_factory=list)
    observation_contracts: list[dict[str, Any]] = Field(default_factory=list)
    observation_mappings: list[dict[str, Any]] = Field(default_factory=list)
    action_contracts: list[dict[str, Any]] = Field(default_factory=list)
    actions: list[TaskComponentIn] = Field(default_factory=list)
    rewards: list[TaskComponentIn] = Field(default_factory=list)
    terminations: list[TaskComponentIn] = Field(default_factory=list)
    events: list[TaskComponentIn] = Field(default_factory=list)
    randomization: list[TaskComponentIn] = Field(default_factory=list)
    curriculum: list[TaskComponentIn] = Field(default_factory=list)
    scene: dict[str, Any] | None = None
    role_binding: dict[str, Any] | None = None
    dry_run: bool = False


class TaskRevisionCreateIn(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    parent_revision_id: str
    scene: dict[str, Any] | None = None
    role_binding: dict[str, Any] | None = None
    model_revision_id: str | None = None
    control_dt: float | None = Field(default=None, gt=0)
    decimation: int | None = Field(default=None, ge=1)
    commands: list[TaskComponentIn] | None = None
    observations: list[TaskComponentIn] | None = None
    observation_contracts: list[dict[str, Any]] | None = None
    observation_mappings: list[dict[str, Any]] | None = None
    action_contracts: list[dict[str, Any]] | None = None
    actions: list[TaskComponentIn] | None = None
    rewards: list[TaskComponentIn] | None = None
    terminations: list[TaskComponentIn] | None = None
    events: list[TaskComponentIn] | None = None
    randomization: list[TaskComponentIn] | None = None
    curriculum: list[TaskComponentIn] | None = None
    dry_run: bool = False


class TaskRevisionOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str
    revision_id: str
    name: str
    project_id: str
    revision_number: int
    parent_revision_id: str | None = None
    control_dt: float
    decimation: int
    commands: list[dict[str, Any]]
    observations: list[dict[str, Any]]
    observation_contracts: list[dict[str, Any]] = Field(default_factory=list)
    observation_mappings: list[dict[str, Any]] = Field(default_factory=list)
    action_contracts: list[dict[str, Any]] = Field(default_factory=list)
    resolved_observation_contracts: list[dict[str, Any]] = Field(default_factory=list)
    actions: list[dict[str, Any]]
    rewards: list[dict[str, Any]]
    terminations: list[dict[str, Any]]
    events: list[dict[str, Any]]
    randomization: list[dict[str, Any]]
    curriculum: list[dict[str, Any]]
    scene: dict[str, Any]
    role_binding: dict[str, Any]
    content_sha256: str
    dry_run: bool = False
    diff: dict[str, Any] | None = None


class TaskSummaryOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str
    name: str
    project_id: str
    latest_revision_id: str
    latest_revision_number: int
    content_sha256: str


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
    observation_contracts: list[dict[str, Any]] = Field(default_factory=list)


class TaskTemplateOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    description: str


class TaskFromTemplateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    template: str = "walking"
    base_body: str
    dry_run: bool = False


class SmokeTaskIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_revision_id: str
    steps: int = Field(default=16, ge=1, le=64)


class SmokeTaskOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    validation: ValidateTaskOut
    steps_run: int
    sim_time: float | None = None
    error: str | None = None


class RoleBindingStatusIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_revision_id: str
    role_binding: dict[str, Any] | None = None


class RoleBindingStatusOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    diagnostics: list[dict[str, str]]
    suggestions: dict[str, Any] = Field(default_factory=dict)
    observation_dim: int | None = None
    action_dim: int | None = None


class RoleBindingSuggestionsOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    suggestions: dict[str, Any]


class TaskDebugOpenIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_revision_id: str
    max_steps: int = Field(default=MAX_DEBUG_STEPS, ge=1, le=MAX_DEBUG_STEPS)


class TaskDebugStepIn(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    steps: int = Field(default=1, ge=1, le=MAX_DEBUG_STEPS)
    actions: list[float] | None = None


class TaskDebugSnapshotOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    task_id: str
    task_revision_id: str
    model_id: str
    model_revision_id: str
    status: str
    step: int
    sim_time: float
    max_steps: int
    commands: list[dict[str, Any]]
    observations: list[dict[str, Any]]
    observation_dim: int
    observation_vector: list[float]
    actions: list[dict[str, Any]]
    rewards: list[dict[str, Any]]
    terminations: list[dict[str, Any]]
    terminated: bool
    stop_reason: str | None = None
    non_finite_field: str | None = None


@router.get("/api/v1/task-templates", response_model=list[TaskTemplateOut])
def get_task_templates() -> list[TaskTemplateOut]:
    return [
        TaskTemplateOut(id=template_id, description=description)
        for template_id, description in TASK_TEMPLATES.items()
    ]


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


@router.get("/api/v1/projects/{project_id}/tasks", response_model=list[TaskSummaryOut])
def list_project_tasks(project_id: str, request: Request) -> list[TaskSummaryOut]:
    settings = request.app.state.settings
    with session_scope(request.app.state.session_factory) as session:
        service = TaskService(session, plugins_root=settings.plugins_root)
        try:
            items = service.list_tasks(project_id=project_id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=f"project not found: {exc}") from exc
        return [
            TaskSummaryOut(
                task_id=item.task.id,
                name=item.task.name,
                project_id=item.task.project_id,
                latest_revision_id=item.latest_revision.id,
                latest_revision_number=item.latest_revision.revision_number,
                content_sha256=item.latest_revision.content_sha256,
            )
            for item in items
        ]


@router.post(
    "/api/v1/projects/{project_id}/tasks/from-template",
    status_code=201,
    response_model=TaskRevisionOut,
)
def create_task_from_template(
    project_id: str,
    body: TaskFromTemplateIn,
    request: Request,
) -> TaskRevisionOut:
    settings = request.app.state.settings
    with session_scope(request.app.state.session_factory) as session:
        service = TaskService(session, plugins_root=settings.plugins_root)
        try:
            result = service.create_from_template(
                project_id=project_id,
                name=body.name,
                template_id=body.template,
                base_body=body.base_body,
                dry_run=body.dry_run,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=f"project not found: {exc}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _to_task_response(
            result.task.name,
            result.task.project_id,
            result.revision,
            dry_run=result.dry_run,
        )


@router.post("/api/v1/projects/{project_id}/tasks", status_code=201, response_model=TaskRevisionOut)
def create_task(project_id: str, body: TaskCreateIn, request: Request) -> TaskRevisionOut:
    settings = request.app.state.settings
    actor = resolve_actor(request, fallback="gui")
    bus = getattr(request.app.state, "event_bus", None)
    with session_scope(request.app.state.session_factory) as session:
        service = TaskService(session, plugins_root=settings.plugins_root)
        try:
            scene = _parse_scene(body.scene)
            role_binding = _parse_binding(body.role_binding)
            result = service.create_task(
                project_id=project_id,
                name=body.name,
                control_dt=body.control_dt,
                decimation=body.decimation,
                commands=_to_refs(body.commands),
                observations=_to_refs(body.observations),
                observation_contracts=_to_observation_contracts(body.observation_contracts),
                observation_mappings=_to_observation_mappings(body.observation_mappings),
                action_contracts=_to_action_contracts(body.action_contracts),
                actions=_to_refs(body.actions),
                rewards=_to_refs(body.rewards),
                terminations=_to_refs(body.terminations),
                events=_to_refs(body.events),
                randomization=_to_refs(body.randomization),
                curriculum=_to_refs(body.curriculum),
                scene=scene,
                role_binding=role_binding,
                dry_run=body.dry_run,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=f"project not found: {exc}") from exc
        except NonFiniteParamError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc
        task_diff = {
            "name": {"from": None, "to": body.name},
            "control_dt": {"from": None, "to": body.control_dt},
            "decimation": {"from": None, "to": body.decimation},
        }
        record_audit(
            session,
            actor=actor,
            tool="create_task",
            request_payload={"project_id": project_id, **body.model_dump(mode="json")},
            diff_summary={
                "project_id": project_id,
                "task_id": result.task.id,
                "revision_id": result.revision.id,
                "dry_run": result.dry_run,
                "diff": task_diff,
            },
            status="dry_run" if result.dry_run else "ok",
            event_bus=bus,
            request=request,
        )
        if not result.dry_run and bus is not None:
            bus.publish(
                "task.updated",
                {
                    "project_id": project_id,
                    "task_id": result.task.id,
                    "revision_id": result.revision.id,
                    "actor": actor,
                    "action": "create_task",
                },
            )
        return _to_task_response(
            result.task.name,
            result.task.project_id,
            result.revision,
            dry_run=result.dry_run,
            diff=task_diff,
        )


@router.get(
    "/api/v1/tasks/{task_id}/revisions/{revision_id}",
    response_model=TaskRevisionOut,
)
def get_task_revision(task_id: str, revision_id: str, request: Request) -> TaskRevisionOut:
    settings = request.app.state.settings
    with session_scope(request.app.state.session_factory) as session:
        service = TaskService(session, plugins_root=settings.plugins_root)
        try:
            task = service.get_task(task_id=task_id)
            revision = service.get_revision(task_id=task_id, revision_id=revision_id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=f"resource not found: {exc}") from exc
        return _to_task_response(task.name, task.project_id, revision, dry_run=False)


@router.post(
    "/api/v1/tasks/{task_id}/revisions",
    status_code=201,
    response_model=TaskRevisionOut,
)
def create_task_revision(
    task_id: str,
    body: TaskRevisionCreateIn,
    request: Request,
) -> TaskRevisionOut:
    settings = request.app.state.settings
    actor = resolve_actor(request, fallback="gui")
    bus = getattr(request.app.state, "event_bus", None)
    with session_scope(request.app.state.session_factory) as session:
        service = TaskService(session, plugins_root=settings.plugins_root)
        try:
            task = service.get_task(task_id=task_id)
            parent = service.get_revision(task_id=task_id, revision_id=body.parent_revision_id)
            scene = _parse_scene(body.scene) if body.scene is not None else None
            role_binding = _parse_binding(body.role_binding) if body.role_binding is not None else None
            revision = service.create_revision(
                task_id=task_id,
                parent_revision_id=body.parent_revision_id,
                scene=scene,
                role_binding=role_binding,
                validate_model_revision_id=body.model_revision_id,
                artifact_store=request.app.state.artifact_store,
                control_dt=body.control_dt,
                decimation=body.decimation,
                commands=_to_refs(body.commands) if body.commands is not None else None,
                observations=_to_refs(body.observations) if body.observations is not None else None,
                observation_contracts=(
                    _to_observation_contracts(body.observation_contracts)
                    if body.observation_contracts is not None
                    else None
                ),
                observation_mappings=(
                    _to_observation_mappings(body.observation_mappings)
                    if body.observation_mappings is not None
                    else None
                ),
                action_contracts=(
                    _to_action_contracts(body.action_contracts)
                    if body.action_contracts is not None
                    else None
                ),
                actions=_to_refs(body.actions) if body.actions is not None else None,
                rewards=_to_refs(body.rewards) if body.rewards is not None else None,
                terminations=_to_refs(body.terminations) if body.terminations is not None else None,
                events=_to_refs(body.events) if body.events is not None else None,
                randomization=_to_refs(body.randomization) if body.randomization is not None else None,
                curriculum=_to_refs(body.curriculum) if body.curriculum is not None else None,
                dry_run=body.dry_run,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=f"resource not found: {exc}") from exc
        except BindingValidationError:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc
        rev_diff = _task_revision_diff(parent, revision)
        record_audit(
            session,
            actor=actor,
            tool="update_task_revision",
            request_payload={"task_id": task_id, **body.model_dump(mode="json")},
            diff_summary={
                "project_id": task.project_id,
                "task_id": task.id,
                "parent_revision_id": body.parent_revision_id,
                "revision_id": revision.id,
                "dry_run": body.dry_run,
                "diff": rev_diff,
            },
            status="dry_run" if body.dry_run else "ok",
            event_bus=bus,
            request=request,
        )
        if not body.dry_run and bus is not None:
            bus.publish(
                "task.updated",
                {
                    "project_id": task.project_id,
                    "task_id": task.id,
                    "revision_id": revision.id,
                    "actor": actor,
                    "action": "update_task_revision",
                    "diff": rev_diff,
                },
            )
        return _to_task_response(
            task.name,
            task.project_id,
            revision,
            dry_run=body.dry_run,
            diff=rev_diff,
        )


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
            observation_contracts=list(result.observation_contracts or []),
        )


@router.post(
    "/api/v1/tasks/{task_id}/revisions/{revision_id}/smoke",
    response_model=SmokeTaskOut,
)
def smoke_task(
    task_id: str,
    revision_id: str,
    body: SmokeTaskIn,
    request: Request,
) -> SmokeTaskOut:
    settings = request.app.state.settings
    with session_scope(request.app.state.session_factory) as session:
        service = TaskService(session, plugins_root=settings.plugins_root)
        try:
            result = service.run_smoke(
                task_id=task_id,
                revision_id=revision_id,
                model_revision_id=body.model_revision_id,
                artifact_store=request.app.state.artifact_store,
                steps=body.steps,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=f"resource not found: {exc}") from exc
        return SmokeTaskOut(
            status=result.status,
            validation=ValidateTaskOut(
                status=result.validation.status,
                diagnostics=[item.as_dict() for item in result.validation.diagnostics],
                observation_dim=result.validation.observation_dim,
                action_dim=result.validation.action_dim,
                plugin_hashes=result.validation.plugin_hashes,
            ),
            steps_run=result.steps_run,
            sim_time=result.sim_time,
            error=result.error,
        )


@router.post(
    "/api/v1/tasks/{task_id}/revisions/{revision_id}/role-binding/status",
    response_model=RoleBindingStatusOut,
)
def role_binding_status(
    task_id: str,
    revision_id: str,
    body: RoleBindingStatusIn,
    request: Request,
) -> RoleBindingStatusOut:
    settings = request.app.state.settings
    with session_scope(request.app.state.session_factory) as session:
        service = TaskService(session, plugins_root=settings.plugins_root)
        try:
            binding = _parse_binding(body.role_binding) if body.role_binding is not None else None
            result = service.role_binding_status(
                task_id=task_id,
                revision_id=revision_id,
                model_revision_id=body.model_revision_id,
                artifact_store=request.app.state.artifact_store,
                binding=binding,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=f"resource not found: {exc}") from exc
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc
        return RoleBindingStatusOut(
            status=result.status,
            diagnostics=[item.as_dict() for item in result.diagnostics],
            suggestions=result.suggestions,
            observation_dim=result.observation_dim,
            action_dim=result.action_dim,
        )


@router.get(
    "/api/v1/model-revisions/{model_revision_id}/role-binding/suggestions",
    response_model=RoleBindingSuggestionsOut,
)
def role_binding_suggestions(model_revision_id: str, request: Request) -> RoleBindingSuggestionsOut:
    settings = request.app.state.settings
    with session_scope(request.app.state.session_factory) as session:
        service = TaskService(session, plugins_root=settings.plugins_root)
        try:
            suggestions = service.role_binding_suggestions(
                model_revision_id=model_revision_id,
                artifact_store=request.app.state.artifact_store,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=f"resource not found: {exc}") from exc
        return RoleBindingSuggestionsOut(suggestions=suggestions)


@router.post(
    "/api/v1/tasks/{task_id}/revisions/{revision_id}/debug/sessions",
    status_code=201,
    response_model=TaskDebugSnapshotOut,
)
def open_task_debug_session(
    task_id: str,
    revision_id: str,
    body: TaskDebugOpenIn,
    request: Request,
) -> TaskDebugSnapshotOut:
    settings = request.app.state.settings
    with session_scope(request.app.state.session_factory) as session:
        service = TaskService(session, plugins_root=settings.plugins_root)
        try:
            debug_session = service.open_debug_session(
                task_id=task_id,
                revision_id=revision_id,
                model_revision_id=body.model_revision_id,
                artifact_store=request.app.state.artifact_store,
                debug_store=request.app.state.task_debug_sessions,
                max_steps=body.max_steps,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=f"resource not found: {exc}") from exc
        except TaskDebugError:
            raise
        return TaskDebugSnapshotOut(**debug_session.snapshot())


@router.get(
    "/api/v1/task-debug/sessions/{session_id}",
    response_model=TaskDebugSnapshotOut,
)
def get_task_debug_session(session_id: str, request: Request) -> TaskDebugSnapshotOut:
    try:
        debug_session = request.app.state.task_debug_sessions.get(session_id)
    except TaskDebugError:
        raise
    return TaskDebugSnapshotOut(**debug_session.snapshot())


@router.post(
    "/api/v1/task-debug/sessions/{session_id}/reset",
    response_model=TaskDebugSnapshotOut,
)
def reset_task_debug_session(session_id: str, request: Request) -> TaskDebugSnapshotOut:
    try:
        debug_session = request.app.state.task_debug_sessions.get(session_id)
        snapshot = debug_session.reset()
    except TaskDebugError:
        raise
    return TaskDebugSnapshotOut(**snapshot)


@router.post(
    "/api/v1/task-debug/sessions/{session_id}/step",
    response_model=TaskDebugSnapshotOut,
)
def step_task_debug_session(
    session_id: str,
    body: TaskDebugStepIn,
    request: Request,
) -> TaskDebugSnapshotOut:
    try:
        debug_session = request.app.state.task_debug_sessions.get(session_id)
        snapshot = debug_session.step(steps=body.steps, actions=body.actions)
    except TaskDebugError:
        raise
    return TaskDebugSnapshotOut(**snapshot)


def _parse_scene(payload: dict[str, Any] | None) -> TaskScene | None:
    if payload is None:
        return None
    return TaskScene.model_validate(payload)


def _parse_binding(payload: dict[str, Any] | None) -> TaskRoleBinding | None:
    if payload is None:
        return None
    return TaskRoleBinding.model_validate(payload)


def _to_observation_contracts(items: list[dict[str, Any]]) -> list[ObservationContract]:
    return [ObservationContract.model_validate(item) for item in items]


def _to_observation_mappings(items: list[dict[str, Any]]) -> list[ObservationMapping]:
    return [ObservationMapping.model_validate(item) for item in items]


def _to_action_contracts(items: list[dict[str, Any]]) -> list[ActionContract]:
    return [ActionContract.model_validate(item) for item in items]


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


def _scene_dict(scene: Any) -> dict[str, Any]:
    if isinstance(scene, TaskScene):
        return scene.model_dump(mode="json")
    return TaskScene.model_validate(scene).model_dump(mode="json")


def _binding_dict(binding: Any) -> dict[str, Any]:
    if isinstance(binding, TaskRoleBinding):
        return binding.model_dump(mode="json")
    return TaskRoleBinding.model_validate(binding).model_dump(mode="json")


def _task_revision_diff(parent: Any, revision: Any) -> dict[str, Any]:
    diff: dict[str, Any] = {}
    for field in (
        "control_dt",
        "decimation",
        "commands",
        "observations",
        "observation_contracts",
        "observation_mappings",
        "action_contracts",
        "actions",
        "rewards",
        "terminations",
        "events",
        "randomization",
        "curriculum",
    ):
        before = getattr(parent, field)
        after = getattr(revision, field)
        if isinstance(before, list):
            before = [item.model_dump() for item in before]
            after = [item.model_dump() for item in after]
        if before != after:
            diff[field] = {"from": before, "to": after}
    if _scene_dict(parent.scene) != _scene_dict(revision.scene):
        diff["scene"] = {"from": _scene_dict(parent.scene), "to": _scene_dict(revision.scene)}
    if _binding_dict(parent.role_binding) != _binding_dict(revision.role_binding):
        diff["role_binding"] = {
            "from": _binding_dict(parent.role_binding),
            "to": _binding_dict(revision.role_binding),
        }
    return diff


def _to_task_response(
    name: str,
    project_id: str,
    revision: Any,
    *,
    dry_run: bool,
    diff: dict[str, Any] | None = None,
) -> TaskRevisionOut:
    return TaskRevisionOut(
        task_id=revision.task_id,
        revision_id=revision.id,
        name=name,
        project_id=project_id,
        revision_number=revision.revision_number,
        parent_revision_id=revision.parent_revision_id,
        control_dt=revision.control_dt,
        decimation=revision.decimation,
        commands=[item.model_dump() for item in revision.commands],
        observations=[item.model_dump() for item in revision.observations],
        observation_contracts=[item.model_dump(mode="json") for item in revision.observation_contracts],
        observation_mappings=[item.model_dump(mode="json") for item in revision.observation_mappings],
        action_contracts=[item.model_dump(mode="json") for item in revision.action_contracts],
        resolved_observation_contracts=[
            item.model_dump(mode="json") for item in resolve_observation_contracts(revision)
        ],
        actions=[item.model_dump() for item in revision.actions],
        rewards=[item.model_dump() for item in revision.rewards],
        terminations=[item.model_dump() for item in revision.terminations],
        events=[item.model_dump() for item in revision.events],
        randomization=[item.model_dump() for item in revision.randomization],
        curriculum=[item.model_dump() for item in revision.curriculum],
        scene=_scene_dict(revision.scene),
        role_binding=_binding_dict(revision.role_binding),
        content_sha256=revision.content_sha256,
        dry_run=dry_run,
        diff=diff,
    )

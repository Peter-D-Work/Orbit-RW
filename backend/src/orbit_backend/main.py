"""FastAPI application factory for the ORBIT backend."""

from __future__ import annotations

import platform
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.utils import get_openapi
from fastapi.responses import FileResponse, JSONResponse
from pydantic.json_schema import models_json_schema
from starlette.exceptions import HTTPException as StarletteHTTPException

from orbit_backend import __version__
from orbit_backend.agent.audit import install_audit_middleware
from orbit_backend.agent.events import EventBus
from orbit_backend.agent.routes import router as agent_router
from orbit_backend.blender.routes import router as blender_router
from orbit_backend.api import router
from orbit_backend.cloud.routes import router as cloud_router
from orbit_backend.cloud.service import CloudRequestError, CloudService
from orbit_backend.config import ConfigError, Settings
from orbit_backend.db.engine import make_engine, make_session_factory, session_scope
from orbit_backend.db.migrate import upgrade_to_head
from orbit_backend.db.seed import seed_reference_data
from orbit_backend.domain import DOMAIN_MODELS
from orbit_backend.mjcf.errors import MjcfImportError
from orbit_backend.mjcf.routes import router as models_router
from orbit_backend.models.routes import router as model_library_router
from orbit_backend.envdiag.routes import router as environment_router
from orbit_backend.projects.routes import router as projects_router
from orbit_backend.security import error_response, install_security
from orbit_backend.sim.errors import SimulationError
from orbit_backend.sim.routes import router as simulation_router
from orbit_backend.sim.store import SimulationSessionStore
from orbit_backend.storage.artifacts import ArtifactStore
from orbit_backend.storage.errors import ArtifactError
from orbit_backend.tasks.binding import BindingValidationError
from orbit_backend.tasks.debug import TaskDebugError, TaskDebugStore
from orbit_backend.tasks.routes import router as tasks_router
from orbit_backend.evaluation.errors import EvaluationError
from orbit_backend.evaluation.orchestrator import EvaluationOrchestrator
from orbit_backend.evaluation.routes import evaluation_error_handler
from orbit_backend.evaluation.routes import router as evaluation_router
from orbit_backend.policy.errors import PolicyError
from orbit_backend.policy.routes import policy_error_handler
from orbit_backend.policy.routes import router as policy_router
from orbit_backend.training.errors import TrainingError
from orbit_backend.training.gpu_lock import GpuLock
from orbit_backend.training.orchestrator import TrainingOrchestrator
from orbit_backend.teachers.errors import TeacherError
from orbit_backend.teachers.routes import router as teachers_router
from orbit_backend.teachers.routes import teacher_error_handler
from orbit_backend.training.routes import router as training_router
from orbit_backend.training.routes import training_error_handler


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the app. No disk access happens here; the lifespan prepares storage."""
    settings = settings if settings is not None else Settings.from_env()
    engine = make_engine(settings.db_url)
    session_factory = make_session_factory(engine)
    artifact_store = ArtifactStore(settings.artifacts_root)
    orchestrator = TrainingOrchestrator(
        session_factory=session_factory,
        artifact_store=artifact_store,
        gpu_lock=GpuLock(settings.workspace / "locks" / "gpu.lock"),
    )
    evaluation_orchestrator = EvaluationOrchestrator(
        session_factory=session_factory,
        artifact_store=artifact_store,
        gpu_lock=orchestrator.gpu_lock,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        settings.artifacts_root.mkdir(parents=True, exist_ok=True)
        settings.plugins_root.mkdir(parents=True, exist_ok=True)
        upgrade_to_head(settings.db_url)
        with session_scope(session_factory) as session:
            seed_reference_data(session)
        orchestrator.mark_interrupted_on_startup()
        evaluation_orchestrator.mark_interrupted_on_startup()
        try:
            yield
        finally:
            engine.dispose()

    app = FastAPI(title="ORBIT Backend", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.session_factory = session_factory
    app.state.artifact_store = artifact_store
    app.state.training_orchestrator = orchestrator
    app.state.evaluation_orchestrator = evaluation_orchestrator
    app.state.sim_sessions = SimulationSessionStore()
    app.state.task_debug_sessions = TaskDebugStore()
    app.state.event_bus = EventBus()
    app.state.cloud_service = CloudService(settings)

    install_audit_middleware(app)
    install_security(app, settings)
    app.include_router(router)
    app.include_router(projects_router)
    app.include_router(model_library_router)
    app.include_router(models_router)
    app.include_router(tasks_router)
    app.include_router(simulation_router)
    app.include_router(environment_router)
    app.include_router(cloud_router)
    app.include_router(training_router)
    app.include_router(evaluation_router)
    app.include_router(policy_router)
    app.include_router(teachers_router)
    app.include_router(agent_router)
    app.include_router(blender_router)
    app.add_exception_handler(ArtifactError, _artifact_error_handler)
    app.add_exception_handler(MjcfImportError, _mjcf_import_error_handler)
    app.add_exception_handler(SimulationError, _simulation_error_handler)
    app.add_exception_handler(BindingValidationError, _binding_error_handler)
    app.add_exception_handler(TaskDebugError, _task_debug_error_handler)
    app.add_exception_handler(TrainingError, training_error_handler)
    app.add_exception_handler(EvaluationError, evaluation_error_handler)
    app.add_exception_handler(PolicyError, policy_error_handler)
    app.add_exception_handler(TeacherError, teacher_error_handler)
    app.add_exception_handler(CloudRequestError, _cloud_request_error_handler)
    app.add_exception_handler(RequestValidationError, _validation_error_handler)
    app.add_exception_handler(StarletteHTTPException, _http_error_handler)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "orbit-backend",
            "version": __version__,
            "python_version": platform.python_version(),
            "platform": sys.platform,
        }

    _install_openapi(app)
    _install_frontend(app, settings)
    return app


_BACKEND_ONLY_PREFIXES = ("api", "health")
_BACKEND_ONLY_PATHS = frozenset({"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"})


def _install_frontend(app: FastAPI, settings: Settings) -> None:
    """Serve a built frontend from the backend origin when ORBIT_FRONTEND_DIR is set.

    Opt-in: when ``frontend_dir`` is unset nothing is mounted and routing is
    unchanged. When set, real files inside the directory are served directly and
    any other non-API GET path falls back to ``index.html`` for client-side
    routing. API health/unknown paths keep their JSON 404 responses.
    """
    if settings.frontend_dir is None:
        return
    root = settings.frontend_dir.resolve()
    index = root / "index.html"
    if not root.is_dir() or not index.is_file():
        raise ConfigError(f"ORBIT_FRONTEND_DIR must be a directory containing index.html: {root}")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_frontend(full_path: str) -> FileResponse:
        normalized = full_path.strip("/")
        first_segment = normalized.split("/", 1)[0] if normalized else ""
        if first_segment in _BACKEND_ONLY_PREFIXES or (full_path and f"/{normalized}" in _BACKEND_ONLY_PATHS):
            raise StarletteHTTPException(status_code=404)
        if normalized:
            try:
                candidate = (root / normalized).resolve()
            except (OSError, ValueError):
                candidate = None
            if (
                candidate is not None
                and candidate.is_relative_to(root)
                and candidate.is_file()
                and candidate != index
            ):
                return FileResponse(candidate)
        return FileResponse(index)


async def _artifact_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ArtifactError)
    return error_response(exc.http_status, exc.code, str(exc))


async def _mjcf_import_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, MjcfImportError)
    details = getattr(exc, "details", None)
    return error_response(exc.http_status, exc.code, str(exc), details=details or None)


async def _simulation_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, SimulationError)
    details = getattr(exc, "diagnostics", None)
    return error_response(exc.http_status, exc.code, str(exc), details=details or [])


async def _binding_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, BindingValidationError)
    return error_response(exc.http_status, exc.code, str(exc), details=exc.diagnostics)


async def _task_debug_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, TaskDebugError)
    return error_response(exc.http_status, exc.code, str(exc))


async def _cloud_request_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, CloudRequestError)
    return error_response(exc.status_code, exc.code, exc.message)


def _sanitize_validation_errors(request: Request, errors: list[Any]) -> list[Any]:
    cloud_path = request.url.path.startswith("/api/v1/cloud/")
    sanitized: list[Any] = []
    for error in errors:
        item = dict(error) if isinstance(error, dict) else {"msg": str(error)}
        loc = [str(part).lower() for part in (item.get("loc") or [])]
        if cloud_path or any(part in {"password", "passwd", "secret"} for part in loc):
            # Never echo request inputs (which may contain an SSH password).
            item.pop("input", None)
            item.pop("ctx", None)
        sanitized.append(item)
    return sanitized


async def _validation_error_handler(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    return error_response(
        422,
        "VALIDATION_ERROR",
        "Request validation failed",
        details=jsonable_encoder(_sanitize_validation_errors(request, list(exc.errors()))),
    )


_HTTP_ERROR_CODES = {400: "BAD_REQUEST", 404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED", 409: "CONFLICT"}


async def _http_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)
    return error_response(
        exc.status_code,
        _HTTP_ERROR_CODES.get(exc.status_code, "HTTP_ERROR"),
        str(exc.detail),
        headers=dict(exc.headers) if exc.headers else None,
    )


def _install_openapi(app: FastAPI) -> None:
    """Expose every domain model under components/schemas, not only those used by routes."""

    def custom_openapi() -> dict[str, Any]:
        if app.openapi_schema is not None:
            return app.openapi_schema
        schema = get_openapi(
            title=app.title,
            version=app.version,
            routes=app.routes,
            description=app.description,
        )
        _, definitions = models_json_schema(
            [(model, "validation") for model in DOMAIN_MODELS],
            ref_template="#/components/schemas/{model}",
        )
        components = schema.setdefault("components", {}).setdefault("schemas", {})
        for name, definition in definitions["$defs"].items():
            components.setdefault(name, definition)
        app.openapi_schema = schema
        return schema

    app.openapi = custom_openapi  # type: ignore[method-assign]


app = create_app()

"""HTTP routes for read-only environment diagnostics."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from orbit_backend.config import Settings
from orbit_backend.db.engine import session_scope
from orbit_backend.envdiag import service

router = APIRouter(prefix="/api/v1", tags=["environment"])


@router.get("/environment")
def get_environment(request: Request) -> dict[str, Any]:
    """Return machine diagnostics. Always HTTP 200 — CUDA failure is payload data."""
    settings: Settings = request.app.state.settings
    with session_scope(request.app.state.session_factory) as session:
        return service.collect_environment_report(
            session,
            engine_python=settings.engine_python,
            engine_root=settings.engine_root,
            timeout_s=settings.engine_check_timeout_s,
        )

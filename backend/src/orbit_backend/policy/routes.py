"""REST routes for the Policy / artifact library."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from orbit_backend.db.engine import session_scope
from orbit_backend.policy.errors import PolicyError
from orbit_backend.policy.service import PolicyService

router = APIRouter(prefix="/api/v1", tags=["policy"])


class PolicyCreateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)
    checkpoint_id: str
    notes: str = ""


class PolicyCompareIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy_ids: list[str] = Field(min_length=2, max_length=2)


def _service(session: Any) -> PolicyService:
    return PolicyService(session)


@router.post("/projects/{project_id}/policies", status_code=201)
def create_policy(project_id: str, body: PolicyCreateIn, request: Request) -> dict[str, Any]:
    with session_scope(request.app.state.session_factory) as session:
        return _service(session).create_policy(
            project_id=project_id,
            name=body.name,
            checkpoint_id=body.checkpoint_id,
            notes=body.notes,
        )


@router.get("/projects/{project_id}/policies")
def list_policies(
    project_id: str,
    request: Request,
    include_archived: bool = False,
) -> list[dict[str, Any]]:
    with session_scope(request.app.state.session_factory) as session:
        return _service(session).list_policies(
            project_id, include_archived=include_archived
        )


@router.get("/policies/{policy_id}")
def get_policy(policy_id: str, request: Request) -> dict[str, Any]:
    with session_scope(request.app.state.session_factory) as session:
        return _service(session).get_policy(policy_id)


@router.post("/policies/{policy_id}/archive")
def archive_policy(policy_id: str, request: Request) -> dict[str, Any]:
    with session_scope(request.app.state.session_factory) as session:
        return _service(session).archive_policy(policy_id)


@router.post("/policies/compare")
def compare_policies(body: PolicyCompareIn, request: Request) -> dict[str, Any]:
    with session_scope(request.app.state.session_factory) as session:
        return _service(session).compare_policies(body.policy_ids)


def policy_error_handler(_request: Request, exc: Exception):
    from orbit_backend.security import error_response

    assert isinstance(exc, PolicyError)
    return error_response(exc.http_status, exc.code, str(exc))

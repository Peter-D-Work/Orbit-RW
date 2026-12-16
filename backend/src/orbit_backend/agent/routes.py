"""REST, SSE, and WebSocket routes for AuditLog, Approvals, and Live Events."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from sqlalchemy import desc, select

from orbit_backend.agent.events import EventBus
from orbit_backend.db import schema
from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import AuditLog, CreatedBy, ExperimentRun, ExperimentSpec

router = APIRouter(prefix="/api/v1", tags=["agent"])


@router.get("/audit-logs", response_model=list[AuditLog])
def list_audit_logs(
    request: Request,
    actor: CreatedBy | None = Query(default=None),
    tool: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> list[AuditLog]:
    """Return audit records ordered newest-first, filterable by actor or tool."""
    table = schema.audit_logs
    with session_scope(request.app.state.session_factory) as session:
        query = select(table)
        if actor is not None:
            query = query.where(table.c.actor == actor)
        if tool is not None:
            query = query.where(table.c.tool == tool)
        query = query.order_by(desc(table.c.created_at), desc(table.c.id)).limit(limit).offset(offset)
        rows = session.execute(query).mappings().all()
        repo = Repository(session, AuditLog)
        return [repo._entity_for(row) for row in rows]  # noqa: SLF001


@router.get("/approvals")
def list_approvals(
    request: Request,
    status: str | None = Query(default=None),
    project_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> list[dict[str, Any]]:
    """Return runs that requested or passed through human approval."""
    with session_scope(request.app.state.session_factory) as session:
        runs = Repository(session, ExperimentRun).find(limit=10_000)
        specs = {
            spec.id: spec
            for spec in Repository(session, ExperimentSpec).find(limit=10_000)
        }
        items: list[dict[str, Any]] = []
        for run in runs:
            snap = run.spec_snapshot or {}
            approval = snap.get("_approval")
            if approval is None and run.status != "pending_approval":
                continue
            spec = specs.get(run.experiment_spec_id)
            run_project_id = snap.get("project_id") or (spec.project_id if spec else None)
            if project_id is not None and run_project_id != project_id:
                continue
            approval_status = (
                approval.get("status")
                if isinstance(approval, dict) and approval.get("status")
                else ("pending" if run.status == "pending_approval" else run.status)
            )
            if status is not None and approval_status != status and run.status != status:
                continue
            items.append(
                {
                    "run_id": run.id,
                    "experiment_spec_id": run.experiment_spec_id,
                    "experiment_name": snap.get("name") or (spec.name if spec else ""),
                    "project_id": run_project_id,
                    "run_status": run.status,
                    "approval_status": approval_status,
                    "approval_token": approval.get("token") if isinstance(approval, dict) else None,
                    "created_by": run.created_by,
                    "kind": run.kind,
                    "num_envs": snap.get("num_envs"),
                    "max_iterations": snap.get("max_iterations"),
                    "reason": approval.get("reason") if isinstance(approval, dict) else None,
                    "diff_summary": approval.get("diff_summary") if isinstance(approval, dict) else {},
                    "decided_by": approval.get("decided_by") if isinstance(approval, dict) else None,
                    "decided_at": approval.get("decided_at") if isinstance(approval, dict) else None,
                    "rejection_reason": approval.get("rejection_reason") if isinstance(approval, dict) else None,
                    "created_at": run.created_at.isoformat(),
                    "updated_at": run.updated_at.isoformat(),
                }
            )
        items.sort(key=lambda item: item["created_at"], reverse=True)
        return items[:limit]


@router.get("/events")
def list_recent_events(
    request: Request,
    after_seq: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
) -> list[dict[str, Any]]:
    bus: EventBus = request.app.state.event_bus
    return bus.recent(after_seq=after_seq, limit=limit)


@router.get("/events/stream")
async def stream_events(
    request: Request,
    after_seq: int = Query(default=0, ge=0),
    max_events: int | None = Query(default=None, ge=1, le=200),
    timeout_s: float = Query(default=15.0, ge=0.1, le=60.0),
) -> StreamingResponse:
    """Server-Sent Events (SSE) stream of state changes, approvals, and audits."""
    bus: EventBus = request.app.state.event_bus

    async def _generator():
        queue, backlog = bus.subscribe(after_seq=after_seq)
        sent = 0
        try:
            for item in backlog:
                yield _format_sse(item)
                sent += 1
                if max_events is not None and sent >= max_events:
                    return
            while True:
                if await request.is_disconnected():
                    return
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=timeout_s)
                except TimeoutError:
                    yield ": keepalive\n\n"
                    if max_events is not None:
                        return
                    continue
                yield _format_sse(event)
                sent += 1
                if max_events is not None and sent >= max_events:
                    return
        finally:
            bus.unsubscribe(queue)

    return StreamingResponse(
        _generator(),
        media_type="text/event-stream",
        headers={"X-Accel-Buffering": "no"},
    )


@router.websocket("/events/ws")
async def events_websocket(
    websocket: WebSocket,
    after_seq: int = Query(default=0, ge=0),
) -> None:
    """WebSocket stream mirroring ``GET /api/v1/events/stream``."""
    await websocket.accept()
    bus: EventBus = websocket.app.state.event_bus
    queue, backlog = bus.subscribe(after_seq=after_seq)
    try:
        for item in backlog:
            await websocket.send_json(item)
        while True:
            event = await queue.get()
            await websocket.send_json(event)
    except WebSocketDisconnect:
        pass
    finally:
        bus.unsubscribe(queue)


def _format_sse(event: dict[str, Any]) -> str:
    payload = json.dumps(event, ensure_ascii=True)
    return f"id: {event['seq']}\nevent: {event['type']}\ndata: {payload}\n\n"

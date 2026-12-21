"""REST, SSE, and WebSocket routes for AuditLog, Approvals, and Live Events."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from fastapi import APIRouter, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from sqlalchemy import desc, select

from orbit_backend.agent.events import EventBus
from orbit_backend.db import schema
from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import (
    AuditLog,
    Checkpoint,
    CreatedBy,
    Evaluation,
    ExperimentRun,
    ExperimentSpec,
    ModelRevision,
    Policy,
    Project,
    RobotModel,
    TaskDefinition,
    TaskRevision,
)

router = APIRouter(prefix="/api/v1", tags=["agent"])

_PATH_ID_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("project_id", re.compile(r"/projects/(prj_[0-9A-HJKMNP-TV-Z]{26})\b")),
    ("model_id", re.compile(r"/models/(mdl_[0-9A-HJKMNP-TV-Z]{26})\b")),
    ("model_revision_id", re.compile(r"/models/[^/]+/revisions/(mrev_[0-9A-HJKMNP-TV-Z]{26})\b")),
    ("task_id", re.compile(r"/tasks/(tsk_[0-9A-HJKMNP-TV-Z]{26})\b")),
    ("task_revision_id", re.compile(r"/tasks/[^/]+/revisions/(trev_[0-9A-HJKMNP-TV-Z]{26})\b")),
    ("experiment_id", re.compile(r"/experiments/(exp_[0-9A-HJKMNP-TV-Z]{26})\b")),
    ("run_id", re.compile(r"/runs/(run_[0-9A-HJKMNP-TV-Z]{26})\b")),
    ("checkpoint_id", re.compile(r"/checkpoints/(ckpt_[0-9A-HJKMNP-TV-Z]{26})\b")),
    ("evaluation_id", re.compile(r"/evaluations/(evl_[0-9A-HJKMNP-TV-Z]{26})\b")),
    ("policy_id", re.compile(r"/policies/(pol_[0-9A-HJKMNP-TV-Z]{26})\b")),
)


class _AssetLookup:
    """Read-only in-memory lookup built from existing domain tables."""

    def __init__(self, session: Any) -> None:
        self.projects = {item.id: item for item in Repository(session, Project).find(limit=10_000)}
        self.models = {item.id: item for item in Repository(session, RobotModel).find(limit=10_000)}
        self.model_revs = {item.id: item for item in Repository(session, ModelRevision).find(limit=10_000)}
        self.tasks = {item.id: item for item in Repository(session, TaskDefinition).find(limit=10_000)}
        self.task_revs = {item.id: item for item in Repository(session, TaskRevision).find(limit=10_000)}
        self.specs = {item.id: item for item in Repository(session, ExperimentSpec).find(limit=10_000)}
        self.runs = {item.id: item for item in Repository(session, ExperimentRun).find(limit=10_000)}
        self.checkpoints = {item.id: item for item in Repository(session, Checkpoint).find(limit=10_000)}
        self.evaluations = {item.id: item for item in Repository(session, Evaluation).find(limit=10_000)}
        self.policies = {item.id: item for item in Repository(session, Policy).find(limit=10_000)}


def _training_href(project_id: str | None, task_id: str | None, task_revision_id: str | None) -> str | None:
    if project_id and task_id and task_revision_id:
        return f"/projects/{project_id}/tasks/{task_id}/revisions/{task_revision_id}/training"
    if project_id:
        return f"/projects/{project_id}"
    return None


def _evaluation_href(project_id: str | None, task_id: str | None, task_revision_id: str | None) -> str | None:
    if project_id and task_id and task_revision_id:
        return f"/projects/{project_id}/tasks/{task_id}/revisions/{task_revision_id}/evaluation"
    if project_id:
        return f"/projects/{project_id}"
    return None


def _resolve_activity_entry(entry: AuditLog, lookup: _AssetLookup) -> dict[str, Any]:
    summary = entry.diff_summary if isinstance(entry.diff_summary, dict) else {}
    ids: dict[str, str] = {}

    path = summary.get("path")
    if isinstance(path, str):
        for key, pattern in _PATH_ID_PATTERNS:
            match = pattern.search(path)
            if match:
                ids[key] = match.group(1)

    for key in (
        "project_id",
        "model_id",
        "model_revision_id",
        "task_id",
        "task_revision_id",
        "experiment_id",
        "run_id",
        "checkpoint_id",
        "evaluation_id",
        "policy_id",
    ):
        val = summary.get(key)
        if isinstance(val, str) and val:
            ids[key] = val

    rev_id = summary.get("revision_id")
    if isinstance(rev_id, str) and rev_id:
        if rev_id.startswith("mrev_"):
            ids.setdefault("model_revision_id", rev_id)
        elif rev_id.startswith("trev_"):
            ids.setdefault("task_revision_id", rev_id)

    # Walk relations upward to populate project/model/task/experiment context.
    policy = lookup.policies.get(ids.get("policy_id", ""))
    if policy is not None:
        ids.setdefault("project_id", policy.project_id)
        ids.setdefault("checkpoint_id", policy.checkpoint_id)
        ids.setdefault("experiment_id", policy.experiment_spec_id)
        ids.setdefault("model_revision_id", policy.model_revision_id)
        ids.setdefault("task_revision_id", policy.task_revision_id)

    evaluation = lookup.evaluations.get(ids.get("evaluation_id", ""))
    if evaluation is not None:
        ids.setdefault("checkpoint_id", evaluation.checkpoint_id)

    checkpoint = lookup.checkpoints.get(ids.get("checkpoint_id", ""))
    if checkpoint is not None:
        ids.setdefault("run_id", checkpoint.run_id)

    run = lookup.runs.get(ids.get("run_id", ""))
    if run is not None:
        ids.setdefault("experiment_id", run.experiment_spec_id)
        snap = run.spec_snapshot or {}
        if isinstance(snap.get("project_id"), str):
            ids.setdefault("project_id", snap["project_id"])
        if isinstance(snap.get("model_revision_id"), str):
            ids.setdefault("model_revision_id", snap["model_revision_id"])
        if isinstance(snap.get("task_revision_id"), str):
            ids.setdefault("task_revision_id", snap["task_revision_id"])

    spec = lookup.specs.get(ids.get("experiment_id", ""))
    if spec is not None:
        ids.setdefault("project_id", spec.project_id)
        ids.setdefault("model_revision_id", spec.model_revision_id)
        ids.setdefault("task_revision_id", spec.task_revision_id)

    task_rev = lookup.task_revs.get(ids.get("task_revision_id", ""))
    if task_rev is not None:
        ids.setdefault("task_id", task_rev.task_id)

    task = lookup.tasks.get(ids.get("task_id", ""))
    if task is not None:
        ids.setdefault("project_id", task.project_id)

    model_rev = lookup.model_revs.get(ids.get("model_revision_id", ""))
    if model_rev is not None:
        ids.setdefault("model_id", model_rev.model_id)

    model = lookup.models.get(ids.get("model_id", ""))
    if model is not None:
        ids.setdefault("project_id", model.project_id)

    project = lookup.projects.get(ids.get("project_id", ""))

    tool = entry.tool
    project_id = ids.get("project_id")
    model_id = ids.get("model_id")
    model_revision_id = ids.get("model_revision_id")
    task_id = ids.get("task_id")
    task_revision_id = ids.get("task_revision_id")
    experiment_id = ids.get("experiment_id")
    run_id = ids.get("run_id")

    kind = "unknown"
    href: str | None = None
    label: str | None = None

    if tool in {
        "evaluate_checkpoint",
        "export_policy",
        "create_evaluation_protocol",
        "get_evaluation_protocol",
        "evaluate_protocol",
        "get_evaluation",
        "compare_protocol_regression",
    } or evaluation is not None:
        kind = "evaluation"
        href = _evaluation_href(project_id, task_id, task_revision_id)
        label = (spec.name if spec else None) or (task.name if task else None) or ids.get("evaluation_id") or ids.get("checkpoint_id")
    elif "policy" in tool or policy is not None:
        kind = "policy"
        href = f"/projects/{project_id}/policies" if project_id else None
        label = policy.name if policy is not None else (project.name if project else ids.get("policy_id"))
    elif run_id or experiment_id or tool in {
        "create_experiment",
        "start_training",
        "run_smoke_test",
        "approve_run",
        "reject_run",
        "pause_training",
        "resume_training",
        "stop_training",
    }:
        kind = "run" if run_id else "experiment"
        href = _training_href(project_id, task_id, task_revision_id)
        label = (spec.name if spec else None) or summary.get("name") or run_id or experiment_id
    elif task_id or task_revision_id or tool in {"create_task", "update_task_revision"}:
        kind = "task"
        if project_id and task_id and task_revision_id:
            href = f"/projects/{project_id}/tasks/{task_id}/revisions/{task_revision_id}"
        elif project_id:
            href = f"/projects/{project_id}"
        label = (task.name if task else None) or task_id
    elif model_id or model_revision_id or tool in {
        "import_model",
        "update_model_parameters",
        "rollback_model_revision",
    }:
        kind = "model"
        if model_id and model_revision_id:
            href = f"/models/{model_id}/revisions/{model_revision_id}"
        elif project_id:
            href = f"/projects/{project_id}"
        label = (model.name if model else None) or summary.get("name") or model_id
    elif project_id:
        kind = "project"
        href = f"/projects/{project_id}"
        label = (project.name if project else None) or project_id

    failure_reason: str | None = None
    for err_key in ("error", "failure_reason", "detail", "rejection_reason"):
        raw = summary.get(err_key)
        if isinstance(raw, str) and raw.strip():
            failure_reason = raw.strip()
            break
    if failure_reason is None and entry.status == "rejected":
        raw_reason = summary.get("reason")
        if isinstance(raw_reason, str) and raw_reason.strip():
            failure_reason = raw_reason.strip()
    if failure_reason is None and run is not None:
        snap = run.spec_snapshot or {}
        if entry.status == "failed" or run.status == "failed":
            runtime = snap.get("_runtime")
            if isinstance(runtime, dict) and isinstance(runtime.get("error"), str) and runtime["error"].strip():
                failure_reason = runtime["error"].strip()
        elif entry.status == "rejected":
            approval = snap.get("_approval")
            if isinstance(approval, dict) and isinstance(approval.get("rejection_reason"), str) and approval["rejection_reason"].strip():
                failure_reason = approval["rejection_reason"].strip()
    if failure_reason is None and (entry.status.startswith("error_") or entry.status == "failed"):
        http_status = summary.get("http_status")
        if http_status is not None:
            failure_reason = f"HTTP {http_status}"

    return {
        "id": entry.id,
        "actor": entry.actor,
        "tool": entry.tool,
        "request_hash": entry.request_hash,
        "diff_summary": summary,
        "status": entry.status,
        "failure_reason": failure_reason,
        "created_at": entry.created_at.isoformat(),
        "target": {
            "kind": kind,
            "project_id": project_id,
            "project_name": project.name if project else None,
            "model_id": model_id,
            "model_name": model.name if model else None,
            "model_revision_id": model_revision_id,
            "task_id": task_id,
            "task_name": task.name if task else None,
            "task_revision_id": task_revision_id,
            "experiment_id": experiment_id,
            "experiment_name": spec.name if spec else None,
            "run_id": run_id,
            "run_status": run.status if run else None,
            "label": label,
            "href": href,
        },
    }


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


@router.get("/activity")
def list_activity(
    request: Request,
    actor: CreatedBy | None = Query(default=None),
    project_id: str | None = Query(default=None),
    tool: str | None = Query(default=None),
    status: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> list[dict[str, Any]]:
    """Read-only activity view over ``audit_logs`` enriched with asset links and failure reasons."""
    table = schema.audit_logs
    with session_scope(request.app.state.session_factory) as session:
        query = select(table)
        if actor is not None:
            query = query.where(table.c.actor == actor)
        if tool is not None:
            query = query.where(table.c.tool == tool)
        if status is not None:
            query = query.where(table.c.status == status)
        query = query.order_by(desc(table.c.created_at), desc(table.c.id))
        if project_id is None:
            query = query.limit(limit).offset(offset)
        else:
            query = query.limit(2000)
        rows = session.execute(query).mappings().all()
        repo = Repository(session, AuditLog)
        entries = [repo._entity_for(row) for row in rows]  # noqa: SLF001
        lookup = _AssetLookup(session)
        resolved = [_resolve_activity_entry(entry, lookup) for entry in entries]
        if project_id is not None:
            resolved = [
                item for item in resolved if item["target"].get("project_id") == project_id
            ]
            return resolved[offset : offset + limit]
        return resolved


@router.get("/approvals")
def list_approvals(
    request: Request,
    status: str | None = Query(default=None),
    project_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> list[dict[str, Any]]:
    """Return runs that requested or passed through human approval."""
    from orbit_backend.agent.audit import resolve_actor

    human = resolve_actor(request) != "mcp"
    with session_scope(request.app.state.session_factory) as session:
        lookup = _AssetLookup(session)
        items: list[dict[str, Any]] = []
        for run in lookup.runs.values():
            snap = run.spec_snapshot or {}
            approval = snap.get("_approval")
            if approval is None and run.status != "pending_approval":
                continue
            spec = lookup.specs.get(run.experiment_spec_id)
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
            model_revision_id = snap.get("model_revision_id") or (spec.model_revision_id if spec else None)
            task_revision_id = snap.get("task_revision_id") or (spec.task_revision_id if spec else None)
            model_rev = lookup.model_revs.get(model_revision_id or "")
            model = lookup.models.get(model_rev.model_id) if model_rev else None
            task_rev = lookup.task_revs.get(task_revision_id or "")
            task = lookup.tasks.get(task_rev.task_id) if task_rev else None
            project = lookup.projects.get(run_project_id or "")
            items.append(
                {
                    "run_id": run.id,
                    "experiment_spec_id": run.experiment_spec_id,
                    "experiment_name": snap.get("name") or (spec.name if spec else ""),
                    "project_id": run_project_id,
                    "project_name": project.name if project else None,
                    "model_id": model.id if model else None,
                    "model_name": model.name if model else None,
                    "model_revision_id": model_revision_id,
                    "task_id": task.id if task else None,
                    "task_name": task.name if task else None,
                    "task_revision_id": task_revision_id,
                    "href": _training_href(run_project_id, task.id if task else None, task_revision_id),
                    "run_status": run.status,
                    "approval_status": approval_status,
                    "approval_token": approval.get("token") if human and isinstance(approval, dict) else None,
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
    after_seq: int | None = Query(default=None, ge=0),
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
    from orbit_backend.security import reject_reason

    if reject_reason(websocket, websocket.app.state.settings) is not None:
        await websocket.close(code=1008)
        return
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

"""AuditLog recording and HTTP write-operation audit middleware (ADR-006)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable
from typing import Any, cast

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import Response
from sqlalchemy.orm import Session

from orbit_backend.agent.events import EventBus
from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import AuditLog, CreatedBy

VALID_ACTORS = frozenset({"gui", "cli", "mcp"})
WRITE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
GEOMETRY_PATCH_BODY_LIMIT = 64 * 1024 * 1024 + 1024 * 1024 + 1024 * 1024
GEOMETRY_PATCH_JSON_LIMIT = 1024 * 1024 * 2 + 1024

# Read-only POST endpoints (comparisons / pure validation queries) do not mutate state.
_READ_ONLY_POST_SUFFIXES = (
    "/runs/compare",
    "/policies/compare",
    "/validate",
    "/role-binding/status",
)
_CLOUD_PATH_PREFIX = "/api/v1/cloud/"
_CLOUD_SECRET_KEYS = frozenset({"password", "passwd", "secret"})
_CLOUD_REDACTED = "<redacted>"


def _redact_cloud_body(path: str, body_bytes: bytes) -> bytes:
    """Strip secrets from cloud request bodies before they are hashed into the audit log.

    Cloud endpoints accept an SSH password; it must never reach the audit table,
    even indirectly as a hash. Non-JSON cloud bodies are replaced entirely.
    """
    if not path.startswith(_CLOUD_PATH_PREFIX) or not body_bytes:
        return body_bytes

    def strip(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: _CLOUD_REDACTED if str(key).lower() in _CLOUD_SECRET_KEYS else strip(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [strip(item) for item in value]
        return value

    try:
        parsed = json.loads(body_bytes.decode("utf-8"))
    except Exception:
        return _CLOUD_REDACTED.encode("utf-8")
    cleaned = strip(parsed)
    return json.dumps(cleaned, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def resolve_actor(request: Request, *, fallback: CreatedBy = "gui") -> CreatedBy:
    """Resolve ``gui|cli|mcp`` actor from ``X-Orbit-Actor`` header or fallback."""
    if getattr(request.state, "authenticated_actor", None) == "mcp":
        return "mcp"
    header = request.headers.get("x-orbit-actor", "").strip().lower()
    if header in VALID_ACTORS:
        return cast(CreatedBy, header)
    return fallback


def request_sha256(payload: Any) -> str:
    """Return a stable SHA-256 hex digest for structured or raw request payloads."""
    if isinstance(payload, bytes):
        data = payload
    elif isinstance(payload, str):
        data = payload.encode("utf-8")
    else:
        encoded = jsonable_encoder(payload)
        data = json.dumps(encoded, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def record_audit(
    session: Session,
    *,
    actor: CreatedBy,
    tool: str,
    request_payload: Any,
    diff_summary: dict[str, Any] | None = None,
    status: str = "ok",
    event_bus: EventBus | None = None,
    request: Request | None = None,
) -> AuditLog:
    """Persist an ``AuditLog`` entry and optionally publish an ``audit.recorded`` event."""
    entry = AuditLog(
        actor=actor,
        tool=tool[:120],
        request_hash=request_sha256(request_payload),
        diff_summary=jsonable_encoder(diff_summary or {}),
        status=status[:32],
    )
    Repository(session, AuditLog).add(entry)
    if request is not None:
        request.state.audit_recorded = True
    if event_bus is not None:
        event_bus.publish(
            "audit.recorded",
            {
                "audit_id": entry.id,
                "actor": entry.actor,
                "tool": entry.tool,
                "status": entry.status,
                "diff_summary": entry.diff_summary,
            },
        )
    return entry


class BodyTooLargeError(Exception):
    """Raised when a streamed request body crosses the configured cap."""


async def read_stream_capped(stream: Any, limit: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    async for chunk in stream:
        if not chunk:
            continue
        total += len(chunk)
        if total > limit:
            raise BodyTooLargeError()
        chunks.append(chunk)
    return b"".join(chunks)


def _is_audited_write(method: str, path: str) -> bool:
    if method.upper() not in WRITE_METHODS:
        return False
    if not path.startswith("/api/v1/"):
        return False
    if any(path.endswith(suffix) for suffix in _READ_ONLY_POST_SUFFIXES):
        return False
    return True


def install_audit_middleware(app: FastAPI) -> None:
    """Fallback middleware ensuring every API write leaves an AuditLog row."""

    @app.middleware("http")
    async def audit_write_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        if not _is_audited_write(request.method, request.url.path):
            return await call_next(request)

        normalized_path = request.url.path.rstrip("/").lower()
        is_geometry_patch = request.method.upper() == "POST" and normalized_path.endswith(
            "/geometry-patch"
        )
        if is_geometry_patch:
            from orbit_backend.security import error_response

            content_type = (request.headers.get("content-type") or "").lower()
            limit = (
                GEOMETRY_PATCH_JSON_LIMIT
                if content_type.startswith("application/json")
                else GEOMETRY_PATCH_BODY_LIMIT
            )
            content_length_header = request.headers.get("content-length")
            if content_length_header is not None:
                try:
                    content_length = int(content_length_header)
                except ValueError:
                    return error_response(400, "BAD_REQUEST", "invalid Content-Length header")
                if content_length > limit:
                    return error_response(
                        413,
                        "REQUEST_TOO_LARGE",
                        f"request body exceeds {limit} bytes",
                    )
            # Stream-accumulate with a running cap so oversized/chunked bodies are
            # rejected as soon as they cross the limit instead of being buffered.
            try:
                body_bytes = await read_stream_capped(request.stream(), limit)
            except BodyTooLargeError:
                return error_response(
                    413,
                    "REQUEST_TOO_LARGE",
                    f"request body exceeds {limit} bytes",
                )
            except Exception:
                return error_response(400, "BAD_REQUEST", "failed to read request body")
        else:
            body_bytes = await request.body()
        # Preserve body stream/cache for downstream route handlers.
        request._body = body_bytes  # noqa: SLF001
        async def _receive() -> dict[str, Any]:
            return {"type": "http.request", "body": body_bytes, "more_body": False}

        request._receive = _receive  # noqa: SLF001
        response = await call_next(request)

        if getattr(request.state, "audit_recorded", False):
            return response

        actor = resolve_actor(request, fallback=_actor_from_body(body_bytes))
        status_label = "ok" if 200 <= response.status_code < 400 else f"error_{response.status_code}"
        diff_summary: dict[str, Any] = {
            "method": request.method,
            "path": request.url.path,
            "http_status": response.status_code,
        }
        tool_name = f"{request.method.lower()}:{request.url.path}"
        audit_body = _redact_cloud_body(request.url.path, body_bytes)
        try:
            with session_scope(request.app.state.session_factory) as session:
                record_audit(
                    session,
                    actor=actor,
                    tool=tool_name,
                    request_payload=audit_body or request.url.path.encode("utf-8"),
                    diff_summary=diff_summary,
                    status=status_label,
                    event_bus=getattr(request.app.state, "event_bus", None),
                    request=request,
                )
        except Exception:
            # Never mask the original HTTP response if audit fallback fails.
            pass
        return response


def _actor_from_body(body_bytes: bytes) -> CreatedBy:
    if not body_bytes:
        return "gui"
    try:
        parsed = json.loads(body_bytes.decode("utf-8"))
    except Exception:
        return "gui"
    if isinstance(parsed, dict):
        candidate = str(parsed.get("created_by") or parsed.get("actor") or "").strip().lower()
        if candidate in VALID_ACTORS:
            return cast(CreatedBy, candidate)
    return "gui"

"""HTTP security middleware: loopback/Host/Origin checks, optional bearer token, safe headers.

Implements the controls in docs/architecture/security-and-reliability.md section 1.3:
- ``Host`` must be a strictly well-formed, allowed name (blocks DNS rebinding).
- ``Origin`` when present must be a strictly well-formed, allowed origin.
- ``Sec-Fetch-Site: cross-site`` requests are rejected.
- When ``ORW_ACCESS_TOKEN`` is configured, every route except ``/health`` requires
  ``Authorization: Bearer <token>``, compared in constant time.
- Responses carry ``X-Content-Type-Options: nosniff`` and ``Cache-Control: no-store``.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from hmac import compare_digest
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from orbit_backend.config import Settings

PUBLIC_PATHS = frozenset({"/health"})

# hostname or [ipv6], optional decimal port. Anything else (userinfo, spaces, suffixes) is malformed.
_HOST_HEADER = re.compile(
    r"(?:\[(?P<v6>[0-9a-f:.]+)\]|(?P<name>[a-z0-9](?:[a-z0-9.\-]*[a-z0-9])?))(?::(?P<port>[0-9]{1,5}))?"
)


def error_response(
    status_code: int,
    code: str,
    message: str,
    headers: dict[str, str] | None = None,
    details: list[Any] | None = None,
) -> JSONResponse:
    """Standard error envelope: ``{"error": {"code", "message", "details"}}``."""
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "details": details or []}},
        headers=headers,
    )


def host_name_from_header(value: str) -> str | None:
    """Return the bare host of a well-formed ``Host`` value, or ``None`` if malformed.

    ``localhost:8090`` -> ``localhost``; ``[::1]:8090`` -> ``::1``; ``localhost:80@evil.com`` -> ``None``.
    """
    match = _HOST_HEADER.fullmatch(value.strip().lower())
    if match is None:
        return None
    port = match.group("port")
    if port is not None and int(port) > 65535:
        return None
    return match.group("v6") or match.group("name")


def origin_host_name(origin: str) -> str | None:
    """Return the host of a well-formed ``http(s)`` origin, or ``None`` if malformed."""
    try:
        parts = urlsplit(origin)
        host = parts.hostname
        _ = parts.port  # raises ValueError for out-of-range or non-numeric ports
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not host:
        return None
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        return None
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        return None
    return host.lower()


def _reject_reason(request: Request, settings: Settings) -> Response | None:
    host = host_name_from_header(request.headers.get("host", ""))
    if host is None or host not in settings.allowed_hosts:
        return error_response(403, "HOST_NOT_ALLOWED", "Host header is not allowed")

    origin = request.headers.get("origin")
    if origin is not None:
        origin_host = origin_host_name(origin)
        if origin_host is None or origin_host not in settings.allowed_hosts:
            return error_response(403, "ORIGIN_NOT_ALLOWED", "Origin is not allowed")

    if request.headers.get("sec-fetch-site", "").strip().lower() == "cross-site":
        return error_response(403, "CROSS_SITE_REQUEST", "Cross-site requests are not allowed")

    token = settings.access_token
    if token is not None and request.url.path not in PUBLIC_PATHS:
        scheme, _, value = request.headers.get("authorization", "").partition(" ")
        authorized = scheme.lower() == "bearer" and compare_digest(
            value.strip().encode("utf-8"), token.encode("utf-8")
        )
        if not authorized:
            return error_response(
                401,
                "UNAUTHORIZED",
                "A valid bearer token is required",
                headers={"WWW-Authenticate": "Bearer"},
            )
    return None


def install_security(app: FastAPI, settings: Settings) -> None:
    @app.middleware("http")
    async def security_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = _reject_reason(request, settings)
        if response is None:
            response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        return response

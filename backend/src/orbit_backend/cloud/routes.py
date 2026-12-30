"""HTTP routes for cloud instance management from Environment diagnostics.

Access control (defense in depth on top of ``security.py``):
- Refuse every request when the backend binds a non-loopback address.
- Require a loopback TCP peer.
- Reject proxy/forwarding headers (``Forwarded``, ``Via``, ``X-Forwarded-*``,
  ``X-Real-IP``) and require ``Host`` to be localhost/127.0.0.1/[::1].
- When an ``Origin`` header is present it must be a loopback origin; state
  changing requests must carry an Origin header. This blocks a browser reaching
  a LAN-exposed Vite dev proxy (whose ``changeOrigin`` makes the backend peer and
  Host look loopback): the browser's Origin is the LAN address and is rejected.
- What remains: a local reverse proxy that strips forwarding headers and an
  Origin header (or a non-browser client that forges a loopback Origin) still
  looks like a loopback request; that is equivalent to local code execution as
  the same user. Keep Vite bound to 127.0.0.1 and never expose it to the LAN.
- A backend running on the cloud instance (``ORBIT_CLOUD_WORKBENCH=1``) never
  offers to manage itself: state reports the marker and all mutations are
  refused.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from orbit_backend.config import Settings, is_loopback
from orbit_backend.security import error_response, host_name_from_header, origin_host_name

router = APIRouter(prefix="/api/v1/cloud", tags=["cloud"])

LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
FORWARDED_HEADERS = (
    "forwarded",
    "via",
    "x-forwarded-for",
    "x-forwarded-host",
    "x-forwarded-proto",
    "x-forwarded-port",
    "x-real-ip",
    "x-client-ip",
    "true-client-ip",
)


def _peer_is_loopback(request: Request) -> bool:
    client = request.client
    if client is None:
        return False
    host = str(client.host).strip()
    lowered = host.lower()
    if lowered.startswith("::ffff:"):
        host = host[7:]
    return is_loopback(host)


def cloud_guard(request: Request, settings: Settings, *, mutation: bool) -> Any:
    """Return a JSONResponse when the request may not use cloud management."""
    if not is_loopback(settings.bind_host):
        return error_response(
            403,
            "CLOUD_LOOPBACK_REQUIRED",
            "Cloud management is disabled because the backend is bound to a non-loopback address",
        )
    if not _peer_is_loopback(request):
        return error_response(403, "CLOUD_LOOPBACK_REQUIRED", "Cloud management requires a loopback client")
    for header in FORWARDED_HEADERS:
        if header in request.headers:
            return error_response(
                403,
                "CLOUD_PROXY_NOT_ALLOWED",
                "Cloud management rejects proxied requests (forwarding headers are present)",
            )
    host = host_name_from_header(request.headers.get("host", ""))
    if host is None or host not in LOOPBACK_HOSTS:
        return error_response(403, "CLOUD_LOOPBACK_REQUIRED", "Cloud management requires a loopback Host")
    origin = request.headers.get("origin")
    if origin is not None:
        origin_host = origin_host_name(origin)
        if origin_host is None or origin_host not in LOOPBACK_HOSTS:
            return error_response(403, "CLOUD_ORIGIN_NOT_ALLOWED", "Origin is not a loopback origin")
    elif mutation:
        return error_response(403, "CLOUD_ORIGIN_REQUIRED", "Cloud management mutations require an Origin header")
    if request.headers.get("sec-fetch-site", "").strip().lower() == "cross-site":
        return error_response(403, "CROSS_SITE_REQUEST", "Cross-site requests are not allowed")
    if mutation and settings.cloud_workbench:
        return error_response(
            403,
            "CLOUD_SELF_MANAGEMENT_FORBIDDEN",
            "This is the cloud workbench running on the rented instance; manage instances from the local host",
        )
    return None


def cloud_settings(request: Request) -> Settings:
    return request.app.state.settings


class CloudUpRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ssh_command: str
    password: str | None = None
    local_port: int = Field(default=8190, ge=1, le=65535)
    remote_port: int = Field(default=8090, ge=1, le=65535)
    use_system_disk: bool = False


class CloudForgetHostRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ssh_command: str


class CloudConfirmRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirmation_id: str
    accept: bool
    fingerprint: str | None = None


@router.get("/state")
def get_cloud_state(request: Request) -> Any:
    rejected = cloud_guard(request, cloud_settings(request), mutation=False)
    if rejected is not None:
        return rejected
    return request.app.state.cloud_service.state_payload()


@router.post("/up", status_code=202)
def start_cloud_up(body: CloudUpRequest, request: Request) -> Any:
    rejected = cloud_guard(request, cloud_settings(request), mutation=True)
    if rejected is not None:
        return rejected
    return request.app.state.cloud_service.start_up(
        body.ssh_command,
        body.password,
        local_port=body.local_port,
        remote_port=body.remote_port,
        use_system_disk=body.use_system_disk,
    )


@router.post("/status", status_code=202)
def start_cloud_status(request: Request) -> Any:
    rejected = cloud_guard(request, cloud_settings(request), mutation=True)
    if rejected is not None:
        return rejected
    return request.app.state.cloud_service.start_status()


@router.post("/pull", status_code=202)
def start_cloud_pull(request: Request) -> Any:
    rejected = cloud_guard(request, cloud_settings(request), mutation=True)
    if rejected is not None:
        return rejected
    return request.app.state.cloud_service.start_pull()


@router.post("/down", status_code=202)
def start_cloud_down(request: Request) -> Any:
    rejected = cloud_guard(request, cloud_settings(request), mutation=True)
    if rejected is not None:
        return rejected
    return request.app.state.cloud_service.start_down()


@router.post("/forget-host", status_code=202)
def start_cloud_forget_host(body: CloudForgetHostRequest, request: Request) -> Any:
    rejected = cloud_guard(request, cloud_settings(request), mutation=True)
    if rejected is not None:
        return rejected
    return request.app.state.cloud_service.start_forget_host(body.ssh_command)


@router.get("/jobs/{job_id}")
def get_cloud_job(job_id: str, request: Request) -> Any:
    rejected = cloud_guard(request, cloud_settings(request), mutation=False)
    if rejected is not None:
        return rejected
    return request.app.state.cloud_service.get_job(job_id)


@router.post("/jobs/{job_id}/confirm")
def confirm_cloud_job(job_id: str, body: CloudConfirmRequest, request: Request) -> Any:
    rejected = cloud_guard(request, cloud_settings(request), mutation=True)
    if rejected is not None:
        return rejected
    return request.app.state.cloud_service.confirm_job(
        job_id,
        confirmation_id=body.confirmation_id,
        accept=body.accept,
        fingerprint=body.fingerprint,
    )


@router.post("/jobs/{job_id}/cancel")
def cancel_cloud_job(job_id: str, request: Request) -> Any:
    rejected = cloud_guard(request, cloud_settings(request), mutation=True)
    if rejected is not None:
        return rejected
    return request.app.state.cloud_service.cancel_job(job_id)

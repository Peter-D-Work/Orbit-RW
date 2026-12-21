import pytest
from fastapi.testclient import TestClient

from orbit_backend.config import ConfigError, Settings
from orbit_backend.main import create_app
from orbit_backend.security import host_name_from_header, origin_host_name

TOKEN = "t" * 32


def test_loopback_host_is_served(client: TestClient) -> None:
    assert client.get("/health").status_code == 200


def test_foreign_host_header_is_rejected(client: TestClient) -> None:
    response = client.get("/health", headers={"host": "evil.example"})
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "HOST_NOT_ALLOWED"


def test_foreign_origin_is_rejected(client: TestClient) -> None:
    response = client.get("/health", headers={"origin": "https://evil.example"})
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "ORIGIN_NOT_ALLOWED"


def test_opaque_null_origin_is_rejected(client: TestClient) -> None:
    assert client.get("/health", headers={"origin": "null"}).status_code == 403


def test_local_frontend_origin_is_allowed(client: TestClient) -> None:
    assert client.get("/health", headers={"origin": "http://localhost:5173"}).status_code == 200
    assert client.get("/health", headers={"origin": "http://127.0.0.1:5173"}).status_code == 200


def test_cross_site_fetch_is_rejected(client: TestClient) -> None:
    response = client.get("/health", headers={"sec-fetch-site": "cross-site"})
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "CROSS_SITE_REQUEST"
    assert client.get("/health", headers={"sec-fetch-site": "same-origin"}).status_code == 200


def test_safe_headers_are_set_on_every_response(client: TestClient) -> None:
    response = client.get("/health")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["cache-control"] == "no-store"
    rejected = client.get("/health", headers={"host": "evil.example"})
    assert rejected.headers["cache-control"] == "no-store"


def test_token_protects_routes_but_not_health(settings) -> None:  # type: ignore[no-untyped-def]
    guarded = Settings(workspace=settings.workspace, access_token=TOKEN)
    client = TestClient(create_app(guarded), base_url="http://localhost")

    assert client.get("/health").status_code == 200
    missing = client.get("/openapi.json")
    assert missing.status_code == 401
    assert missing.json()["error"]["code"] == "UNAUTHORIZED"
    assert client.get("/openapi.json", headers={"authorization": "Bearer wrong" + "x" * 27}).status_code == 401
    assert client.get("/openapi.json", headers={"authorization": f"Bearer {TOKEN}"}).status_code == 200


def test_non_loopback_bind_requires_token(settings) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ConfigError):
        Settings(workspace=settings.workspace, bind_host="0.0.0.0")
    with pytest.raises(ConfigError):
        Settings(workspace=settings.workspace, bind_host="0.0.0.0", access_token="short")
    ok = Settings(workspace=settings.workspace, bind_host="0.0.0.0", access_token=TOKEN)
    assert "0.0.0.0" in ok.allowed_hosts


def test_settings_from_env(tmp_path) -> None:  # type: ignore[no-untyped-def]
    loaded = Settings.from_env(
        {"ORBIT_WORKSPACE": str(tmp_path / "ws"), "ORBIT_HOST": "127.0.0.1", "ORW_ACCESS_TOKEN": ""}
    )
    assert loaded.workspace == (tmp_path / "ws").resolve()
    assert loaded.access_token is None
    assert loaded.db_url.endswith("/ws/orbit.db")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("localhost:8090", "localhost"),
        ("127.0.0.1", "127.0.0.1"),
        ("[::1]:8090", "::1"),
        ("[::1]", "::1"),
        ("evil.example:80", "evil.example"),
        # malformed values must not be silently truncated to an allowed name
        ("localhost:80@evil.com", None),
        ("localhost:abc", None),
        ("localhost:99999", None),
        ("[::1]@evil.com", None),
        ("::1", None),
        ("localhost localhost", None),
        ("", None),
    ],
)
def test_host_header_parsing(raw: str, expected: str | None) -> None:
    assert host_name_from_header(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("http://localhost:5173", "localhost"),
        ("http://[::1]:5173", "::1"),
        ("http://localhost/", "localhost"),
        ("null", None),
        ("ftp://localhost", None),
        ("http://evil.com@localhost", None),
        ("http://user:pw@localhost", None),
        ("http://localhost/path", None),
        ("http://localhost?x=1", None),
        ("http://localhost:99999", None),
    ],
)
def test_origin_parsing(raw: str, expected: str | None) -> None:
    assert origin_host_name(raw) == expected


def test_malformed_host_header_is_rejected_by_middleware(client: TestClient) -> None:
    response = client.get("/health", headers={"host": "localhost:80@evil.com"})
    assert response.status_code == 403


def test_userinfo_origin_is_rejected_by_middleware(client: TestClient) -> None:
    response = client.get("/health", headers={"origin": "http://evil.com@localhost"})
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "ORIGIN_NOT_ALLOWED"


def test_token_with_whitespace_is_rejected(settings) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ConfigError):
        Settings(workspace=settings.workspace, access_token="x" * 16 + " ")
    with pytest.raises(ConfigError):
        Settings(workspace=settings.workspace, access_token="ab cd" * 4)



def test_mcp_credential_and_ws(settings):
    from starlette.websockets import WebSocketDisconnect

    guarded = Settings(workspace=settings.workspace, access_token=TOKEN, mcp_access_token="m" * 32)
    with TestClient(create_app(guarded), base_url="http://localhost") as client:
        headers = {"authorization": "Bearer " + "m" * 32, "X-Orbit-Actor": "gui"}
        for decision in ["approve", "reject"]:
            response = client.post(f"/api/v1/runs/fake/{decision}", headers=headers, json={"actor": "gui"})
            assert response.status_code == 403
            assert response.json()["error"]["code"] == "APPROVAL_FORBIDDEN"
        for bad in [{}, {**headers, "origin": "https://foreign.example"}, {**headers, "host": "evil.example"}]:
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect("ws://localhost/api/v1/events/ws", headers=bad):
                    pytest.fail("accepted unauthorized connection")
        with client.websocket_connect("ws://localhost/api/v1/events/ws", headers=headers) as socket:
            assert socket.receive_json()

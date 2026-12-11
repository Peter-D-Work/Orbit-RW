"""Smoke tests for the health endpoint."""

from fastapi.testclient import TestClient

from orbit_backend.main import create_app


def test_health_endpoint(settings) -> None:  # type: ignore[no-untyped-def]
    client = TestClient(create_app(settings), base_url="http://localhost")
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "orbit-backend"
    assert payload["python_version"].startswith("3.12.")

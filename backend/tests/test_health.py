"""Smoke tests for ORBIT backend health endpoint."""

from fastapi.testclient import TestClient

from orbit_backend.main import app


def test_health_endpoint() -> None:
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "orbit-backend"
    assert payload["python_version"].startswith("3.12.")

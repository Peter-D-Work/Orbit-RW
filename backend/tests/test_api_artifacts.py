import hashlib
import os

from fastapi.testclient import TestClient

from orbit_backend import domain
from orbit_backend.api import MAX_ARTIFACT_BYTES
from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import DOMAIN_MODELS


def _post(client: TestClient, relative_path: str, content: str = "<mujoco/>", kind: str = "compiled_mjcf"):  # type: ignore[no-untyped-def]
    return client.post(
        "/api/v1/artifacts",
        json={"kind": kind, "relative_path": relative_path, "content_text": content},
    )


def test_create_artifact_writes_file_and_registers_row(client: TestClient) -> None:
    response = _post(client, "prj_demo/models/robot.xml")
    assert response.status_code == 201
    body = response.json()
    assert body["relative_path"] == "prj_demo/models/robot.xml"
    assert body["sha256"] == hashlib.sha256(b"<mujoco/>").hexdigest()
    assert body["id"].startswith("art_")

    root = client.app.state.artifact_store.root
    assert (root / "prj_demo" / "models" / "robot.xml").read_bytes() == b"<mujoco/>"

    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        rows = Repository(session, domain.Artifact).find(relative_path="prj_demo/models/robot.xml")
        assert len(rows) == 1
        assert rows[0].id == body["id"]


def test_traversal_returns_400(client: TestClient) -> None:
    for bad in ["../escape.xml", "a/../../escape.xml", "/etc/passwd", "C:/x.xml"]:
        response = _post(client, bad)
        assert response.status_code == 400, bad
        assert response.json()["error"]["code"] == "INVALID_PATH"


def test_symlink_escape_returns_403(client: TestClient, tmp_path) -> None:  # type: ignore[no-untyped-def]
    outside = tmp_path / "outside"
    outside.mkdir()
    root = client.app.state.artifact_store.root
    root.mkdir(parents=True, exist_ok=True)
    os.symlink(outside, root / "linked")

    response = _post(client, "linked/evil.xml")
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "PATH_CONTAINMENT_VIOLATION"
    assert list(outside.iterdir()) == []


def test_duplicate_path_returns_409(client: TestClient) -> None:
    assert _post(client, "dup/a.xml").status_code == 201
    response = _post(client, "dup/a.xml", content="different")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "ARTIFACT_EXISTS"


def test_oversized_content_returns_413(client: TestClient) -> None:
    response = _post(client, "big/a.txt", content="x" * (MAX_ARTIFACT_BYTES + 1))
    assert response.status_code == 413


def test_unknown_artifact_kind_returns_422_with_error_envelope(client: TestClient) -> None:
    response = _post(client, "k/a.xml", kind="not_a_kind")
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "VALIDATION_ERROR"
    assert isinstance(error["details"], list) and error["details"]


def test_unknown_route_returns_404_with_error_envelope(client: TestClient) -> None:
    response = client.get("/api/v1/does-not-exist")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"


def test_wrong_method_returns_405_with_error_envelope(client: TestClient) -> None:
    response = client.get("/api/v1/artifacts")
    assert response.status_code == 405
    assert response.json()["error"]["code"] == "METHOD_NOT_ALLOWED"


def test_index_conflict_returns_409_and_discards_written_file(client: TestClient) -> None:
    # Index row exists but the file does not (e.g. manually deleted). The write succeeds on disk,
    # the index insert then violates UNIQUE(relative_path), and the orphan file must be removed.
    factory = client.app.state.session_factory
    orphan = domain.Artifact(kind="compiled_mjcf", relative_path="ghost/a.xml", size_bytes=1, sha256="c" * 64)
    with session_scope(factory) as session:
        Repository(session, domain.Artifact).add(orphan)

    response = _post(client, "ghost/a.xml")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "ARTIFACT_EXISTS"
    root = client.app.state.artifact_store.root
    assert not (root / "ghost" / "a.xml").exists()


def test_openapi_schema_is_generated_with_all_domain_models(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert schema["openapi"].startswith("3.1")
    assert "/api/v1/artifacts" in schema["paths"]
    assert "/health" in schema["paths"]
    components = schema["components"]["schemas"]
    for model in DOMAIN_MODELS:
        assert model.__name__ in components, model.__name__

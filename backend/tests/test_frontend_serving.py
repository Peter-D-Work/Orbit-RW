"""Opt-in serving of a built frontend from the backend origin."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from orbit_backend.config import ConfigError, Settings
from orbit_backend.main import create_app


def _make_dist(tmp_path: Path) -> Path:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>ORBIT</title>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log('orbit');", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("do not serve", encoding="utf-8")
    return dist


def test_default_does_not_serve_frontend(settings: Settings) -> None:
    with TestClient(create_app(settings), base_url="http://localhost") as client:
        response = client.get("/")
    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/json")


def test_frontend_dir_from_env(tmp_path: Path) -> None:
    dist = _make_dist(tmp_path)
    loaded = Settings.from_env(
        {
            "ORBIT_WORKSPACE": str(tmp_path / "ws"),
            "ORBIT_FRONTEND_DIR": str(dist),
        }
    )
    assert loaded.frontend_dir == dist.resolve()


def test_serves_index_assets_and_spa_fallback(tmp_path: Path) -> None:
    settings = Settings(
        workspace=(tmp_path / "workspace").resolve(),
        frontend_dir=_make_dist(tmp_path).resolve(),
    )
    with TestClient(create_app(settings), base_url="http://localhost") as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "ORBIT" in root.text
        assert root.headers["x-content-type-options"] == "nosniff"

        asset = client.get("/assets/app.js")
        assert asset.status_code == 200
        assert "console.log" in asset.text

        spa = client.get("/projects/prj_test/tasks/tsk_test/revisions/trev_test/training")
        assert spa.status_code == 200
        assert "ORBIT" in spa.text

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["service"] == "orbit-backend"

        unknown_api = client.get("/api/v1/does-not-exist")
        assert unknown_api.status_code == 404
        assert unknown_api.headers["content-type"].startswith("application/json")

        traversal = client.get("/%2e%2e/secret.txt")
        assert traversal.status_code == 200
        assert "do not serve" not in traversal.text


def test_frontend_dir_missing_index_fails_fast(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    settings = Settings(workspace=(tmp_path / "workspace").resolve(), frontend_dir=empty)
    with pytest.raises(ConfigError):
        create_app(settings)

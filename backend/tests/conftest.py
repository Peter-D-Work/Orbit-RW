"""Shared fixtures: isolated workspace per test, migrated SQLite engine, HTTP client."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.engine import Engine

from orbit_backend.config import Settings
from orbit_backend.db.engine import make_engine
from orbit_backend.db.migrate import upgrade_to_head
from orbit_backend.main import create_app

BASE_URL = "http://localhost"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(workspace=(tmp_path / "workspace").resolve())


@pytest.fixture
def migrated_engine(settings: Settings) -> Iterator[Engine]:
    settings.workspace.mkdir(parents=True, exist_ok=True)
    upgrade_to_head(settings.db_url)
    engine = make_engine(settings.db_url)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    """Client with lifespan (migrations + seed) executed."""
    app = create_app(settings)
    with TestClient(app, base_url=BASE_URL) as test_client:
        yield test_client

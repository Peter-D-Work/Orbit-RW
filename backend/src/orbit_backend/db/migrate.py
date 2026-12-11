"""Programmatic Alembic migrations for the ORBIT metadata database."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config

# src/orbit_backend/db/migrate.py -> backend/migrations
MIGRATIONS_DIR = Path(__file__).resolve().parents[3] / "migrations"


def alembic_config(db_url: str) -> Config:
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    config.set_main_option("sqlalchemy.url", db_url.replace("%", "%%"))
    return config


def upgrade_to_head(db_url: str) -> None:
    command.upgrade(alembic_config(db_url), "head")

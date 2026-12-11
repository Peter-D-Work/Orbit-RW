"""Alembic environment. The database URL comes from the ``sqlalchemy.url`` option when
set (tests and ``create_app``), otherwise from ``ORBIT_WORKSPACE`` via ``Settings``."""

from __future__ import annotations

from alembic import context

from orbit_backend.config import Settings
from orbit_backend.db.engine import make_engine
from orbit_backend.db.schema import metadata

config = context.config


def _database_url() -> str:
    configured = config.get_main_option("sqlalchemy.url")
    if configured:
        return configured
    return Settings.from_env().db_url


def run_migrations_offline() -> None:
    context.configure(
        url=_database_url(),
        target_metadata=metadata,
        literal_binds=True,
        render_as_batch=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = make_engine(_database_url())
    try:
        with engine.connect() as connection:
            context.configure(
                connection=connection,
                target_metadata=metadata,
                render_as_batch=True,
            )
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()

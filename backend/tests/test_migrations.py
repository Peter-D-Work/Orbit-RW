from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext

from orbit_backend.db.schema import metadata


def test_migrations_match_sqlalchemy_metadata(migrated_engine) -> None:  # type: ignore[no-untyped-def]
    with migrated_engine.connect() as connection:
        context = MigrationContext.configure(connection)
        diff = compare_metadata(context, metadata)
    assert diff == []

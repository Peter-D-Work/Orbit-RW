"""model revision optional source bundle artifact (ORW-74)

Revision ID: 0012
Revises: 0011
Create Date: 2026-12-29 10:30:00.000000

"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0012"
down_revision: str | None = "0011"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _is_sqlite() -> bool:
    return op.get_bind().dialect.name == "sqlite"


def _set_sqlite_foreign_keys(enabled: bool) -> None:
    if not _is_sqlite():
        return
    with op.get_context().autocommit_block():
        op.execute(f"PRAGMA foreign_keys={'ON' if enabled else 'OFF'}")


def upgrade() -> None:
    # Additive only: existing revisions keep their content_sha256 and fall back to
    # their robot model's base asset bundle while source_bundle_artifact_id is NULL.
    # SQLite cannot add a FOREIGN KEY in place, and a batch table copy fails while
    # child tables (experiment_specs, evaluation_protocols, ...) reference revisions,
    # so foreign key enforcement is disabled on this connection for the copy.
    _set_sqlite_foreign_keys(False)
    try:
        with op.batch_alter_table("model_revisions") as batch_op:
            batch_op.add_column(
                sa.Column("source_bundle_artifact_id", sa.String(length=40), nullable=True)
            )
            batch_op.create_foreign_key(
                op.f("fk_model_revisions_source_bundle_artifact_id_artifacts"),
                "artifacts",
                ["source_bundle_artifact_id"],
                ["id"],
            )
    finally:
        _set_sqlite_foreign_keys(True)


def downgrade() -> None:
    _set_sqlite_foreign_keys(False)
    try:
        with op.batch_alter_table("model_revisions") as batch_op:
            batch_op.drop_constraint(
                op.f("fk_model_revisions_source_bundle_artifact_id_artifacts"),
                type_="foreignkey",
            )
            batch_op.drop_column("source_bundle_artifact_id")
    finally:
        _set_sqlite_foreign_keys(True)

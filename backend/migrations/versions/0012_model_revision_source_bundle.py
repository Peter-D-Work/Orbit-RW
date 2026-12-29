"""model revision optional source bundle artifact (ORW-74)

Revision ID: 0012
Revises: 0011
Create Date: 2026-12-29 10:30:00.000000

"""
from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0012"
down_revision: str | None = "0011"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Plain in-place ADD COLUMN: additive, no table rebuild, and existing rows keep
    # their content_sha256 with source_bundle_artifact_id NULL (base bundle fallback).
    op.execute(
        "ALTER TABLE model_revisions ADD COLUMN source_bundle_artifact_id "
        "VARCHAR(40) REFERENCES artifacts(id)"
    )


def downgrade() -> None:
    op.execute("ALTER TABLE model_revisions DROP COLUMN source_bundle_artifact_id")

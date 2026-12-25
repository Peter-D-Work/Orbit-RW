"""unique in-flight resume claim per source evaluation (ORW-68)

Revision ID: 0011
Revises: 0010
Create Date: 2026-12-25 10:30:00.000000

"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0011"
down_revision: str | None = "0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_index(
        "uq_evaluations_resumed_from_running",
        "evaluations",
        ["resumed_from_evaluation_id"],
        unique=True,
        sqlite_where=sa.text(
            "resumed_from_evaluation_id IS NOT NULL AND status = 'running'"
        ),
    )


def downgrade() -> None:
    op.drop_index("uq_evaluations_resumed_from_running", table_name="evaluations")

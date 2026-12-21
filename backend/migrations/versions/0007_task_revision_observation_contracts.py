"""task_revisions observation contract JSON columns

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-21 13:30:00.000000

"""
from __future__ import annotations

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "0007"
down_revision: str | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_COLUMNS = (
    "observation_contracts",
    "observation_mappings",
    "action_contracts",
)


def upgrade() -> None:
    with op.batch_alter_table("task_revisions") as batch_op:
        for name in _COLUMNS:
            batch_op.add_column(sa.Column(name, sa.JSON(), nullable=True))

    bind = op.get_bind()
    for name in _COLUMNS:
        bind.execute(
            sa.text(f"UPDATE task_revisions SET {name} = :empty WHERE {name} IS NULL"),
            {"empty": "[]"},
        )

    with op.batch_alter_table("task_revisions") as batch_op:
        for name in _COLUMNS:
            batch_op.alter_column(name, existing_type=sa.JSON(), nullable=False)


def downgrade() -> None:
    with op.batch_alter_table("task_revisions") as batch_op:
        for name in reversed(_COLUMNS):
            batch_op.drop_column(name)

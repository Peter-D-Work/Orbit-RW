"""project archived_at and active-name uniqueness

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-14 20:00:00.000000

"""
from __future__ import annotations

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("projects") as batch_op:
        batch_op.add_column(sa.Column("archived_at", sa.DateTime(), nullable=True))
        batch_op.drop_constraint(op.f("uq_projects_name"), type_="unique")

    op.create_index(
        "uq_projects_name_active",
        "projects",
        ["name"],
        unique=True,
        sqlite_where=sa.text("archived_at IS NULL"),
    )


def downgrade() -> None:
    op.drop_index("uq_projects_name_active", table_name="projects")
    with op.batch_alter_table("projects") as batch_op:
        batch_op.create_unique_constraint(op.f("uq_projects_name"), ["name"])
        batch_op.drop_column("archived_at")

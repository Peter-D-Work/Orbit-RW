"""robot model archived_at and active-name uniqueness

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-14 21:20:00.000000

"""
from __future__ import annotations

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("robot_models") as batch_op:
        batch_op.add_column(sa.Column("archived_at", sa.DateTime(), nullable=True))
        batch_op.drop_constraint("uq_robot_models_project_name", type_="unique")

    op.create_index(
        "uq_robot_models_project_name_active",
        "robot_models",
        ["project_id", "name"],
        unique=True,
        sqlite_where=sa.text("archived_at IS NULL"),
    )


def downgrade() -> None:
    op.drop_index("uq_robot_models_project_name_active", table_name="robot_models")
    with op.batch_alter_table("robot_models") as batch_op:
        batch_op.create_unique_constraint("uq_robot_models_project_name", ["project_id", "name"])
        batch_op.drop_column("archived_at")

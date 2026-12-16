"""policies table for named Checkpoint policies (ORW-23 / PET-58)

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-16 15:40:00.000000

"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "policies",
        sa.Column("id", sa.String(length=40), nullable=False),
        sa.Column("project_id", sa.String(length=40), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("checkpoint_id", sa.String(length=40), nullable=False),
        sa.Column("experiment_spec_id", sa.String(length=40), nullable=False),
        sa.Column("model_revision_id", sa.String(length=40), nullable=False),
        sa.Column("task_revision_id", sa.String(length=40), nullable=False),
        sa.Column("notes", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.Column("archived_at", sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(["checkpoint_id"], ["checkpoints.id"]),
        sa.ForeignKeyConstraint(["experiment_spec_id"], ["experiment_specs.id"]),
        sa.ForeignKeyConstraint(["model_revision_id"], ["model_revisions.id"]),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"]),
        sa.ForeignKeyConstraint(["task_revision_id"], ["task_revisions.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "uq_policies_project_name_active",
        "policies",
        ["project_id", "name"],
        unique=True,
        sqlite_where=sa.text("archived_at IS NULL"),
    )


def downgrade() -> None:
    op.drop_index("uq_policies_project_name_active", table_name="policies")
    op.drop_table("policies")

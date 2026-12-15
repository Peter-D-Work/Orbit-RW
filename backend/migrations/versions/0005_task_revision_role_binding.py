"""task_revisions.role_binding JSON column

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-15 18:00:00.000000

"""
from __future__ import annotations

import json
from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_DEFAULT_BINDING = {
    "model_revision_id": None,
    "base_body": None,
    "controlled_joints": [],
    "actuators": [],
    "contact_bodies": [],
    "pose_sensors": [],
    "target_sites": [],
}


def upgrade() -> None:
    with op.batch_alter_table("task_revisions") as batch_op:
        batch_op.add_column(sa.Column("role_binding", sa.JSON(), nullable=True))

    bind = op.get_bind()
    default_json = json.dumps(_DEFAULT_BINDING)
    bind.execute(
        sa.text("UPDATE task_revisions SET role_binding = :role_binding WHERE role_binding IS NULL"),
        {"role_binding": default_json},
    )

    with op.batch_alter_table("task_revisions") as batch_op:
        batch_op.alter_column("role_binding", existing_type=sa.JSON(), nullable=False)


def downgrade() -> None:
    with op.batch_alter_table("task_revisions") as batch_op:
        batch_op.drop_column("role_binding")

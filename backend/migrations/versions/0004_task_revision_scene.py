"""task_revisions.scene JSON column

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-15 16:00:00.000000

"""
from __future__ import annotations

import json
from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_DEFAULT_SCENE = {
    "ground": {"size_x": 10.0, "size_y": 10.0, "friction": 1.0},
    "robot_init": {
        "position": {"x": 0.0, "y": 0.0, "z": 0.0},
        "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
        "joint_positions": {},
    },
    "obstacles": [],
    "target": None,
    "reset": {"fall_height": -0.5, "max_episode_steps": None},
    "physics": {
        "gravity": {"x": 0.0, "y": 0.0, "z": -9.81},
        "timestep": 0.005,
    },
    "randomization": {
        "friction_range": None,
        "gravity_z_range": None,
        "robot_xy_range": None,
    },
}


def upgrade() -> None:
    with op.batch_alter_table("task_revisions") as batch_op:
        batch_op.add_column(sa.Column("scene", sa.JSON(), nullable=True))

    bind = op.get_bind()
    default_json = json.dumps(_DEFAULT_SCENE)
    bind.execute(
        sa.text("UPDATE task_revisions SET scene = :scene WHERE scene IS NULL"),
        {"scene": default_json},
    )

    with op.batch_alter_table("task_revisions") as batch_op:
        batch_op.alter_column("scene", existing_type=sa.JSON(), nullable=False)


def downgrade() -> None:
    with op.batch_alter_table("task_revisions") as batch_op:
        batch_op.drop_column("scene")

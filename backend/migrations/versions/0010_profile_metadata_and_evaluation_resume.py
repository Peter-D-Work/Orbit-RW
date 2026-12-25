"""algorithm profile metadata and resumable evaluations (ORW-68)

Revision ID: 0010
Revises: 0009
Create Date: 2026-12-25 09:00:00.000000

"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0010"
down_revision: str | None = "0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _content_sha256(algorithm: str, hyperparameters: object) -> str:
    canonical = json.dumps(
        {"algorithm": algorithm, "hyperparameters": hyperparameters},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def upgrade() -> None:
    op.add_column("algorithm_profiles", sa.Column("version", sa.Integer(), nullable=True))
    op.add_column("algorithm_profiles", sa.Column("parent_profile_id", sa.String(length=64), nullable=True))
    op.add_column("algorithm_profiles", sa.Column("content_sha256", sa.String(length=64), nullable=True))
    op.add_column("algorithm_profiles", sa.Column("created_at", sa.DateTime(), nullable=True))
    op.add_column(
        "evaluations",
        sa.Column("resumed_from_evaluation_id", sa.String(length=40), nullable=True),
    )

    # Existing rows predate profile metadata. Record version 1 and the content hash
    # without inventing a created_at timestamp.
    connection = op.get_bind()
    rows = connection.execute(
        sa.text("SELECT id, algorithm, hyperparameters FROM algorithm_profiles")
    ).fetchall()
    for row_id, algorithm, raw_hyperparameters in rows:
        hyperparameters = json.loads(raw_hyperparameters) if isinstance(raw_hyperparameters, str) else raw_hyperparameters
        digest = _content_sha256(algorithm, hyperparameters)
        connection.execute(
            sa.text(
                "UPDATE algorithm_profiles SET version = 1, content_sha256 = :digest WHERE id = :id"
            ),
            {"digest": digest, "id": row_id},
        )


def downgrade() -> None:
    with op.batch_alter_table("evaluations") as batch_op:
        batch_op.drop_column("resumed_from_evaluation_id")
    with op.batch_alter_table("algorithm_profiles") as batch_op:
        batch_op.drop_column("created_at")
        batch_op.drop_column("content_sha256")
        batch_op.drop_column("parent_profile_id")
        batch_op.drop_column("version")

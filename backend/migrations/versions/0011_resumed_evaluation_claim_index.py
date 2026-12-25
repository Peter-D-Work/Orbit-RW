"""unique in-flight resume claim per source evaluation (ORW-68)

Revision ID: 0011
Revises: 0010
Create Date: 2026-12-25 10:30:00.000000

"""
from __future__ import annotations

import json
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0011"
down_revision: str | None = "0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    connection = op.get_bind()
    rows = connection.execute(
        sa.text(
            """
            SELECT id, resumed_from_evaluation_id, summary_metrics
            FROM evaluations
            WHERE status = 'running' AND resumed_from_evaluation_id IS NOT NULL
            ORDER BY resumed_from_evaluation_id, created_at DESC, id DESC
            """
        )
    ).fetchall()
    seen_sources: set[str] = set()
    for row_id, source_id, raw_summary in rows:
        if source_id not in seen_sources:
            seen_sources.add(source_id)
            continue
        try:
            summary = json.loads(raw_summary) if isinstance(raw_summary, str) else dict(raw_summary or {})
        except (TypeError, ValueError):
            summary = {}
        if not isinstance(summary, dict):
            summary = {}
        summary.update(
            {
                "interrupted": True,
                "resumable": True,
                "error": "interrupted by server restart",
            }
        )
        connection.execute(
            sa.text(
                "UPDATE evaluations SET status = 'interrupted', summary_metrics = :summary "
                "WHERE id = :id"
            ),
            {"summary": json.dumps(summary), "id": row_id},
        )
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

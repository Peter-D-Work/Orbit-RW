"""evaluation protocols and protocol-capable evaluations (PET-112)

Revision ID: 0009
Revises: 0008
Create Date: 2026-12-21 17:00:00.000000

"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0009"
down_revision: str | None = "0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "evaluation_protocols",
        sa.Column("id", sa.String(length=40), nullable=False),
        sa.Column("project_id", sa.String(length=40), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("model_revision_id", sa.String(length=40), nullable=False),
        sa.Column("task_revision_id", sa.String(length=40), nullable=False),
        sa.Column("seeds", sa.JSON(), nullable=False),
        sa.Column("scenes", sa.JSON(), nullable=False),
        sa.Column("num_episodes", sa.Integer(), nullable=False),
        sa.Column("max_steps", sa.Integer(), nullable=False),
        sa.Column("metrics", sa.JSON(), nullable=False),
        sa.Column("regression_thresholds", sa.JSON(), nullable=False),
        sa.Column("pass_criteria", sa.JSON(), nullable=True),
        sa.Column("content_sha256", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["model_revision_id"], ["model_revisions.id"]),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"]),
        sa.ForeignKeyConstraint(["task_revision_id"], ["task_revisions.id"]),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_table(
        "evaluations_new",
        sa.Column("id", sa.String(length=40), nullable=False),
        sa.Column("checkpoint_id", sa.String(length=40), nullable=True),
        sa.Column("policy_artifact_id", sa.String(length=40), nullable=True),
        sa.Column("protocol_id", sa.String(length=40), nullable=True),
        sa.Column("num_episodes", sa.Integer(), nullable=False),
        sa.Column("seed", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("summary_metrics", sa.JSON(), nullable=False),
        sa.Column("protocol_result", sa.JSON(), nullable=True),
        sa.Column("trajectory_artifact_id", sa.String(length=40), nullable=True),
        sa.Column("video_artifact_id", sa.String(length=40), nullable=True),
        sa.Column("forensics_artifact_id", sa.String(length=40), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["checkpoint_id"], ["checkpoints.id"]),
        sa.ForeignKeyConstraint(["forensics_artifact_id"], ["artifacts.id"]),
        sa.ForeignKeyConstraint(["policy_artifact_id"], ["policy_artifacts.id"]),
        sa.ForeignKeyConstraint(["protocol_id"], ["evaluation_protocols.id"]),
        sa.ForeignKeyConstraint(["trajectory_artifact_id"], ["artifacts.id"]),
        sa.ForeignKeyConstraint(["video_artifact_id"], ["artifacts.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.execute(
        """
        INSERT INTO evaluations_new (
            id, checkpoint_id, policy_artifact_id, protocol_id, num_episodes, seed,
            status, summary_metrics, protocol_result, trajectory_artifact_id,
            video_artifact_id, forensics_artifact_id, created_at
        )
        SELECT
            id, checkpoint_id, NULL, NULL, num_episodes, seed,
            status, summary_metrics, NULL, trajectory_artifact_id,
            video_artifact_id, NULL, created_at
        FROM evaluations
        """
    )
    op.drop_table("evaluations")
    op.rename_table("evaluations_new", "evaluations")


def downgrade() -> None:
    op.create_table(
        "evaluations_old",
        sa.Column("id", sa.String(length=40), nullable=False),
        sa.Column("checkpoint_id", sa.String(length=40), nullable=False),
        sa.Column("num_episodes", sa.Integer(), nullable=False),
        sa.Column("seed", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("summary_metrics", sa.JSON(), nullable=False),
        sa.Column("trajectory_artifact_id", sa.String(length=40), nullable=True),
        sa.Column("video_artifact_id", sa.String(length=40), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["checkpoint_id"], ["checkpoints.id"]),
        sa.ForeignKeyConstraint(["trajectory_artifact_id"], ["artifacts.id"]),
        sa.ForeignKeyConstraint(["video_artifact_id"], ["artifacts.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.execute(
        """
        INSERT INTO evaluations_old (
            id, checkpoint_id, num_episodes, seed, status, summary_metrics,
            trajectory_artifact_id, video_artifact_id, created_at
        )
        SELECT
            id, checkpoint_id, num_episodes, seed, status, summary_metrics,
            trajectory_artifact_id, video_artifact_id, created_at
        FROM evaluations
        WHERE checkpoint_id IS NOT NULL
        """
    )
    op.drop_table("evaluations")
    op.rename_table("evaluations_old", "evaluations")
    op.drop_table("evaluation_protocols")

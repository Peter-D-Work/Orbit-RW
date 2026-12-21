"""policy artifacts, teacher-student mappings, student initializations (PET-111)

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-21 14:50:00.000000

"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0008"
down_revision: str | None = "0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "policy_artifacts",
        sa.Column("id", sa.String(length=40), nullable=False),
        sa.Column("project_id", sa.String(length=40), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("model_identity", sa.String(length=40), nullable=False),
        sa.Column("model_revision_id", sa.String(length=40), nullable=False),
        sa.Column("observation_contract", sa.JSON(), nullable=False),
        sa.Column("action_contract", sa.JSON(), nullable=False),
        sa.Column("normalization", sa.JSON(), nullable=False),
        sa.Column("network_architecture", sa.JSON(), nullable=False),
        sa.Column("checkpoint_artifact_id", sa.String(length=40), nullable=False),
        sa.Column("checkpoint_relative_path", sa.String(length=512), nullable=False),
        sa.Column("source_experiment_id", sa.String(length=40), nullable=True),
        sa.Column("source_checkpoint_id", sa.String(length=40), nullable=True),
        sa.Column("source_kind", sa.String(length=32), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("file_hash", sa.String(length=64), nullable=False),
        sa.Column("compatibility_status", sa.String(length=16), nullable=False),
        sa.Column("frozen", sa.Boolean(), nullable=False),
        sa.Column("parent_artifact_id", sa.String(length=40), nullable=True),
        sa.Column("lineage", sa.JSON(), nullable=False),
        sa.Column("role", sa.String(length=16), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["checkpoint_artifact_id"], ["artifacts.id"]),
        sa.ForeignKeyConstraint(["model_identity"], ["robot_models.id"]),
        sa.ForeignKeyConstraint(["model_revision_id"], ["model_revisions.id"]),
        sa.ForeignKeyConstraint(["parent_artifact_id"], ["policy_artifacts.id"]),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"]),
        sa.ForeignKeyConstraint(["source_checkpoint_id"], ["checkpoints.id"]),
        sa.ForeignKeyConstraint(["source_experiment_id"], ["experiment_specs.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "project_id",
            "file_hash",
            "version",
            name="uq_policy_artifacts_project_hash_version",
        ),
    )
    op.create_table(
        "teacher_student_mappings",
        sa.Column("id", sa.String(length=40), nullable=False),
        sa.Column("project_id", sa.String(length=40), nullable=False),
        sa.Column("teacher_artifact_id", sa.String(length=40), nullable=False),
        sa.Column("teacher_observation_contract", sa.JSON(), nullable=False),
        sa.Column("student_observation_contract", sa.JSON(), nullable=False),
        sa.Column("teacher_action_contract", sa.JSON(), nullable=False),
        sa.Column("student_action_contract", sa.JSON(), nullable=False),
        sa.Column("compatibility_status", sa.String(length=16), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"]),
        sa.ForeignKeyConstraint(["teacher_artifact_id"], ["policy_artifacts.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "student_initializations",
        sa.Column("id", sa.String(length=40), nullable=False),
        sa.Column("project_id", sa.String(length=40), nullable=False),
        sa.Column("student_experiment_id", sa.String(length=40), nullable=False),
        sa.Column("policy_artifact_id", sa.String(length=40), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["policy_artifact_id"], ["policy_artifacts.id"]),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"]),
        sa.ForeignKeyConstraint(["student_experiment_id"], ["experiment_specs.id"]),
        sa.PrimaryKeyConstraint("id"),
    )


def downgrade() -> None:
    op.drop_table("student_initializations")
    op.drop_table("teacher_student_mappings")
    op.drop_table("policy_artifacts")

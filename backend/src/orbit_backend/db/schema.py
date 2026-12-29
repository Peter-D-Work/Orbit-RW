"""SQLAlchemy Core table definitions for ORBIT metadata (ADR-005).

Column names match the Pydantic field names in ``orbit_backend.domain`` one-to-one;
a unit test enforces this parity.
"""

from __future__ import annotations

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    text,
)

NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

metadata = MetaData(naming_convention=NAMING_CONVENTION)

ID = String(40)


def _id() -> Column:
    return Column("id", ID, primary_key=True)


def _ts(name: str) -> Column:
    return Column(name, DateTime, nullable=False)


projects = Table(
    "projects",
    metadata,
    _id(),
    Column("name", String(200), nullable=False),
    Column("description", Text, nullable=False),
    _ts("created_at"),
    _ts("updated_at"),
    Column("archived_at", DateTime, nullable=True),
    Index(
        "uq_projects_name_active",
        "name",
        unique=True,
        sqlite_where=text("archived_at IS NULL"),
    ),
)

artifacts = Table(
    "artifacts",
    metadata,
    _id(),
    Column("kind", String(32), nullable=False),
    Column("relative_path", String(512), nullable=False, unique=True),
    Column("size_bytes", Integer, nullable=False),
    Column("sha256", String(64), nullable=False),
    Column("owner_type", String(32), nullable=True),
    Column("owner_id", ID, nullable=True),
    _ts("created_at"),
)

robot_models = Table(
    "robot_models",
    metadata,
    _id(),
    Column("project_id", ID, ForeignKey("projects.id"), nullable=False),
    Column("name", String(200), nullable=False),
    Column("base_asset_bundle_id", ID, ForeignKey("artifacts.id"), nullable=True),
    _ts("created_at"),
    _ts("updated_at"),
    Column("archived_at", DateTime, nullable=True),
    Index(
        "uq_robot_models_project_name_active",
        "project_id",
        "name",
        unique=True,
        sqlite_where=text("archived_at IS NULL"),
    ),
)

model_revisions = Table(
    "model_revisions",
    metadata,
    _id(),
    Column("model_id", ID, ForeignKey("robot_models.id"), nullable=False),
    Column("revision_number", Integer, nullable=False),
    Column("parent_revision_id", ID, ForeignKey("model_revisions.id"), nullable=True),
    Column("overrides", JSON, nullable=False),
    Column("compiled_mjcf_artifact_id", ID, ForeignKey("artifacts.id"), nullable=True),
    Column("source_bundle_artifact_id", ID, ForeignKey("artifacts.id"), nullable=True),
    Column("validation_status", String(16), nullable=False),
    Column("diagnostics", JSON, nullable=False),
    Column("content_sha256", String(64), nullable=False),
    Column("created_by", String(8), nullable=False),
    _ts("created_at"),
    UniqueConstraint("model_id", "revision_number", name="uq_model_revisions_model_revision"),
)

task_definitions = Table(
    "task_definitions",
    metadata,
    _id(),
    Column("project_id", ID, ForeignKey("projects.id"), nullable=False),
    Column("name", String(200), nullable=False),
    _ts("created_at"),
    _ts("updated_at"),
    UniqueConstraint("project_id", "name", name="uq_task_definitions_project_name"),
)

_TASK_COMPONENT_COLUMNS = (
    "commands",
    "observations",
    "actions",
    "rewards",
    "terminations",
    "events",
    "randomization",
    "curriculum",
)

task_revisions = Table(
    "task_revisions",
    metadata,
    _id(),
    Column("task_id", ID, ForeignKey("task_definitions.id"), nullable=False),
    Column("revision_number", Integer, nullable=False),
    Column("parent_revision_id", ID, ForeignKey("task_revisions.id"), nullable=True),
    Column("control_dt", Float, nullable=False),
    Column("decimation", Integer, nullable=False),
    *[Column(name, JSON, nullable=False) for name in _TASK_COMPONENT_COLUMNS],
    Column("observation_contracts", JSON, nullable=False),
    Column("observation_mappings", JSON, nullable=False),
    Column("action_contracts", JSON, nullable=False),
    Column("scene", JSON, nullable=False),
    Column("role_binding", JSON, nullable=False),
    Column("content_sha256", String(64), nullable=False),
    _ts("created_at"),
    UniqueConstraint("task_id", "revision_number", name="uq_task_revisions_task_revision"),
)

simulation_backends = Table(
    "simulation_backends",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("display_name", String(120), nullable=False),
    Column("requires_gpu", Boolean, nullable=False),
    Column("default_gl", String(16), nullable=False),
)

algorithm_profiles = Table(
    "algorithm_profiles",
    metadata,
    Column("id", String(64), primary_key=True),
    Column("algorithm", String(32), nullable=False),
    Column("hyperparameters", JSON, nullable=False),
    Column("version", Integer, nullable=True),
    Column("parent_profile_id", String(64), nullable=True),
    Column("content_sha256", String(64), nullable=True),
    Column("created_at", DateTime, nullable=True),
)

experiment_specs = Table(
    "experiment_specs",
    metadata,
    _id(),
    Column("project_id", ID, ForeignKey("projects.id"), nullable=False),
    Column("name", String(200), nullable=False),
    Column("model_revision_id", ID, ForeignKey("model_revisions.id"), nullable=False),
    Column("task_revision_id", ID, ForeignKey("task_revisions.id"), nullable=False),
    Column("backend_id", String(32), ForeignKey("simulation_backends.id"), nullable=False),
    Column("algorithm_profile_id", String(64), ForeignKey("algorithm_profiles.id"), nullable=False),
    Column("num_envs", Integer, nullable=False),
    Column("max_iterations", Integer, nullable=False),
    Column("save_interval", Integer, nullable=False),
    Column("seed", Integer, nullable=False),
)

experiment_runs = Table(
    "experiment_runs",
    metadata,
    _id(),
    Column("experiment_spec_id", ID, ForeignKey("experiment_specs.id"), nullable=False),
    Column("kind", String(8), nullable=False),
    Column("status", String(24), nullable=False),
    Column("parent_run_id", ID, ForeignKey("experiment_runs.id"), nullable=True),
    # No FK by design: experiment_runs <-> checkpoints would be circular. Validated in services.
    Column("resume_checkpoint_id", ID, nullable=True),
    Column("spec_snapshot", JSON, nullable=False),
    Column("dependency_versions", JSON, nullable=False),
    Column("created_by", String(8), nullable=False),
    _ts("created_at"),
    _ts("updated_at"),
)

checkpoints = Table(
    "checkpoints",
    metadata,
    _id(),
    Column("run_id", ID, ForeignKey("experiment_runs.id"), nullable=False),
    Column("iteration", Integer, nullable=False),
    Column("artifact_id", ID, ForeignKey("artifacts.id"), nullable=False),
    Column("metrics_snapshot", JSON, nullable=False),
    Column("verified_finite", Boolean, nullable=False),
    _ts("created_at"),
    UniqueConstraint("run_id", "iteration", name="uq_checkpoints_run_iteration"),
)

evaluation_protocols = Table(
    "evaluation_protocols",
    metadata,
    _id(),
    Column("project_id", ID, ForeignKey("projects.id"), nullable=False),
    Column("name", String(200), nullable=False),
    Column("model_revision_id", ID, ForeignKey("model_revisions.id"), nullable=False),
    Column("task_revision_id", ID, ForeignKey("task_revisions.id"), nullable=False),
    Column("seeds", JSON, nullable=False),
    Column("scenes", JSON, nullable=False),
    Column("num_episodes", Integer, nullable=False),
    Column("max_steps", Integer, nullable=False),
    Column("metrics", JSON, nullable=False),
    Column("regression_thresholds", JSON, nullable=False),
    Column("pass_criteria", JSON, nullable=True),
    Column("twist_override", JSON, nullable=True),
    Column("content_sha256", String(64), nullable=False),
    _ts("created_at"),
)

evaluations = Table(
    "evaluations",
    metadata,
    _id(),
    Column("checkpoint_id", ID, ForeignKey("checkpoints.id"), nullable=True),
    Column("policy_artifact_id", ID, ForeignKey("policy_artifacts.id"), nullable=True),
    Column("protocol_id", ID, ForeignKey("evaluation_protocols.id"), nullable=True),
    Column("resumed_from_evaluation_id", ID, nullable=True),
    Column("num_episodes", Integer, nullable=False),
    Column("seed", Integer, nullable=False),
    Column("status", String(16), nullable=False),
    Column("summary_metrics", JSON, nullable=False),
    Column("protocol_result", JSON, nullable=True),
    Column("trajectory_artifact_id", ID, ForeignKey("artifacts.id"), nullable=True),
    Column("video_artifact_id", ID, ForeignKey("artifacts.id"), nullable=True),
    Column("forensics_artifact_id", ID, ForeignKey("artifacts.id"), nullable=True),
    _ts("created_at"),
    Index(
        "uq_evaluations_resumed_from_running",
        "resumed_from_evaluation_id",
        unique=True,
        sqlite_where=text(
            "resumed_from_evaluation_id IS NOT NULL AND status = 'running'"
        ),
    ),
)

policies = Table(
    "policies",
    metadata,
    _id(),
    Column("project_id", ID, ForeignKey("projects.id"), nullable=False),
    Column("name", String(200), nullable=False),
    Column("checkpoint_id", ID, ForeignKey("checkpoints.id"), nullable=False),
    Column("experiment_spec_id", ID, ForeignKey("experiment_specs.id"), nullable=False),
    Column("model_revision_id", ID, ForeignKey("model_revisions.id"), nullable=False),
    Column("task_revision_id", ID, ForeignKey("task_revisions.id"), nullable=False),
    Column("notes", Text, nullable=False),
    _ts("created_at"),
    _ts("updated_at"),
    Column("archived_at", DateTime, nullable=True),
    Index(
        "uq_policies_project_name_active",
        "project_id",
        "name",
        unique=True,
        sqlite_where=text("archived_at IS NULL"),
    ),
)

policy_artifacts = Table(
    "policy_artifacts",
    metadata,
    _id(),
    Column("project_id", ID, ForeignKey("projects.id"), nullable=False),
    Column("name", String(200), nullable=False),
    Column("model_identity", ID, ForeignKey("robot_models.id"), nullable=False),
    Column("model_revision_id", ID, ForeignKey("model_revisions.id"), nullable=False),
    Column("observation_contract", JSON, nullable=False),
    Column("action_contract", JSON, nullable=False),
    Column("normalization", JSON, nullable=False),
    Column("network_architecture", JSON, nullable=False),
    Column("checkpoint_artifact_id", ID, ForeignKey("artifacts.id"), nullable=False),
    Column("checkpoint_relative_path", String(512), nullable=False),
    Column("source_experiment_id", ID, ForeignKey("experiment_specs.id"), nullable=True),
    Column("source_checkpoint_id", ID, ForeignKey("checkpoints.id"), nullable=True),
    Column("source_kind", String(32), nullable=False),
    Column("version", Integer, nullable=False),
    Column("file_hash", String(64), nullable=False),
    Column("compatibility_status", String(16), nullable=False),
    Column("frozen", Boolean, nullable=False),
    Column("parent_artifact_id", ID, ForeignKey("policy_artifacts.id"), nullable=True),
    Column("lineage", JSON, nullable=False),
    Column("role", String(16), nullable=False),
    _ts("created_at"),
    _ts("updated_at"),
    UniqueConstraint("project_id", "file_hash", "version", name="uq_policy_artifacts_project_hash_version"),
)

teacher_student_mappings = Table(
    "teacher_student_mappings",
    metadata,
    _id(),
    Column("project_id", ID, ForeignKey("projects.id"), nullable=False),
    Column("teacher_artifact_id", ID, ForeignKey("policy_artifacts.id"), nullable=False),
    Column("teacher_observation_contract", JSON, nullable=False),
    Column("student_observation_contract", JSON, nullable=False),
    Column("teacher_action_contract", JSON, nullable=False),
    Column("student_action_contract", JSON, nullable=False),
    Column("compatibility_status", String(16), nullable=False),
    _ts("created_at"),
)

student_initializations = Table(
    "student_initializations",
    metadata,
    _id(),
    Column("project_id", ID, ForeignKey("projects.id"), nullable=False),
    Column("student_experiment_id", ID, ForeignKey("experiment_specs.id"), nullable=False),
    Column("policy_artifact_id", ID, ForeignKey("policy_artifacts.id"), nullable=False),
    _ts("created_at"),
)

audit_logs = Table(
    "audit_logs",
    metadata,
    _id(),
    Column("actor", String(8), nullable=False),
    Column("tool", String(120), nullable=False),
    Column("request_hash", String(64), nullable=False),
    Column("diff_summary", JSON, nullable=False),
    Column("status", String(32), nullable=False),
    _ts("created_at"),
)

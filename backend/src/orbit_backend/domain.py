"""Core ORBIT domain schemas (Pydantic v2).

Mirrors docs/architecture/domain-model.md. Revisions, checkpoints and artifacts are
immutable (``frozen``). Models forbid unknown fields so typos fail loudly.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from functools import partial
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_serializer

from orbit_backend.ids import id_pattern, new_id
from orbit_backend.storage.paths import validate_relative_path


def utcnow() -> datetime:
    return datetime.now(UTC)


def _id_type(prefix: str) -> Any:
    return Annotated[str, StringConstraints(pattern=id_pattern(prefix))]


ProjectId = _id_type("prj")
ModelId = _id_type("mdl")
ModelRevisionId = _id_type("mrev")
TaskId = _id_type("tsk")
TaskRevisionId = _id_type("trev")
ExperimentId = _id_type("exp")
RunId = _id_type("run")
CheckpointId = _id_type("ckpt")
EvaluationId = _id_type("evl")
EvaluationProtocolId = _id_type("epr")
ArtifactId = _id_type("art")
PolicyId = _id_type("pol")
PolicyArtifactId = _id_type("par")
TeacherMappingId = _id_type("tmap")
StudentInitId = _id_type("sini")
AuditId = _id_type("aud")

Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
AlgorithmId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_\-]{0,63}$")]
Name = Annotated[str, StringConstraints(min_length=1, max_length=200)]

ValidationStatus = Literal["pending", "valid", "invalid"]
CreatedBy = Literal["gui", "cli", "mcp"]
RunKind = Literal["smoke", "train"]
RunStatus = Literal[
    "pending_approval",
    "starting",
    "running",
    "paused",
    "stopping",
    "stopped",
    "completed",
    "failed",
    "interrupted",
]
EvaluationStatus = Literal["running", "completed", "failed", "interrupted"]
# Derived display states for named policies. Never includes hardware verification.
PolicyLifecycleStatus = Literal["unevaluated", "evaluated", "sim_accepted", "exported"]
CompatibilityStatus = Literal["compatible", "incompatible", "unknown"]
PolicyArtifactSource = Literal["workspace_checkpoint", "external_file"]
ArtifactKind = Literal[
    "mjcf_bundle",
    "compiled_mjcf",
    "checkpoint_pt",
    "policy_onnx",
    "eval_video",
    "trajectory",
    "export_bundle",
    "eval_forensics",
    "deployment_file",
]
BackendId = Literal["mujoco_cpu", "mjlab_warp"]
ParameterTargetType = Literal["body", "joint", "geom", "site", "actuator", "sensor", "option"]


class DomainModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ImmutableDomainModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Project(DomainModel):
    id: ProjectId = Field(default_factory=partial(new_id, "prj"))
    name: Name
    description: str = ""
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    archived_at: datetime | None = None


class RobotModel(DomainModel):
    id: ModelId = Field(default_factory=partial(new_id, "mdl"))
    project_id: ProjectId
    name: Name
    base_asset_bundle_id: ArtifactId | None = None
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    archived_at: datetime | None = None


class ParameterOverride(DomainModel):
    target_type: ParameterTargetType
    target_name: str
    attribute: str
    value: Any
    previous_value: Any | None = None


class ModelRevision(ImmutableDomainModel):
    id: ModelRevisionId = Field(default_factory=partial(new_id, "mrev"))
    model_id: ModelId
    revision_number: int = Field(ge=1)
    parent_revision_id: ModelRevisionId | None = None
    overrides: list[ParameterOverride] = Field(default_factory=list)
    compiled_mjcf_artifact_id: ArtifactId | None = None
    # Optional self-contained asset bundle for this revision (ORW-74). Unset means
    # the revision compiles from the robot model's base bundle.
    source_bundle_artifact_id: ArtifactId | None = None
    validation_status: ValidationStatus = "pending"
    diagnostics: list[dict[str, Any]] = Field(default_factory=list)
    content_sha256: Sha256
    created_by: CreatedBy
    created_at: datetime = Field(default_factory=utcnow)

    @model_serializer(mode="wrap")
    def _omit_unset_optional_sections(self, handler: Any) -> Any:
        # Unset source bundles serialize exactly like revisions from before ORW-74;
        # legacy content_sha256 values must not change.
        data = handler(self)
        if isinstance(data, dict) and data.get("source_bundle_artifact_id") is None:
            data.pop("source_bundle_artifact_id", None)
        return data


class TaskDefinition(DomainModel):
    id: TaskId = Field(default_factory=partial(new_id, "tsk"))
    project_id: ProjectId
    name: Name
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


class TaskComponentRef(DomainModel):
    name: str
    component_type: str
    params: dict[str, Any] = Field(default_factory=dict)
    weight: float | None = None


ObservationRole = Literal["student", "critic", "teacher", "privileged", "evaluation"]
MissingValuePolicy = Literal["reject"]
NormalizationMode = Literal["none", "independent"]


class ObservationNormalization(DomainModel):
    """Per-policy normalization statistics. Never shared across contracts."""

    mode: NormalizationMode = "none"
    mean: list[float] = Field(default_factory=list)
    std: list[float] = Field(default_factory=list)
    count: int = Field(default=0, ge=0)
    # Optional denominator offset: (x - mean) / (std + eps). Unset = legacy / std.
    eps: float | None = None

    @field_validator("eps", mode="before")
    @classmethod
    def _finite_non_negative_eps(cls, value: Any) -> float | None:
        if value is None:
            return None
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) < 0.0
        ):
            raise ValueError("normalization eps must be a finite number >= 0")
        numeric = float(value)
        # Explicit 0.0 is identical to unset legacy behavior (divide by std);
        # normalize to None so serialization/content hashes stay unchanged.
        return None if numeric == 0.0 else numeric

    @model_serializer(mode="wrap")
    def _omit_unset_eps(self, handler: Any) -> dict[str, Any]:
        data = handler(self)
        if isinstance(data, dict) and data.get("eps") is None:
            data.pop("eps", None)
        return data


class ObservationContract(DomainModel):
    """One policy input: fields, units, frames, timestep, and normalization."""

    contract_id: str
    role: ObservationRole
    policy_id: str
    fields: list[TaskComponentRef] = Field(default_factory=list)
    source: str = ""
    timestep: str = ""
    units: dict[str, str] = Field(default_factory=dict)
    frames: dict[str, str] = Field(default_factory=dict)
    normalization: ObservationNormalization = Field(default_factory=ObservationNormalization)
    declared_dimension: int | None = None
    # Derived relative joint_pos semantics + resolved HOME; omitted when unset.
    joint_pos_semantics: dict[str, Any] | None = None

    @model_serializer(mode="wrap")
    def _omit_unset_joint_pos_semantics(self, handler: Any) -> dict[str, Any]:
        data = handler(self)
        if isinstance(data, dict) and data.get("joint_pos_semantics") is None:
            data.pop("joint_pos_semantics", None)
        return data


class ObservationFieldMap(DomainModel):
    source_field: str
    target_field: str


class ObservationMapping(DomainModel):
    """Declared correspondence between two observation contracts."""

    mapping_id: str
    source_contract_id: str
    target_contract_id: str
    source: str = ""
    timestep: str = ""
    unit: str = ""
    frame: str = ""
    field_map: list[ObservationFieldMap] = Field(default_factory=list)
    normalization: str = "independent"
    missing: MissingValuePolicy = "reject"


class ActionJointActuatorMap(DomainModel):
    joint: str
    actuator: str


class ActionContract(DomainModel):
    """Action dimension, semantic, mapping and target transform for one policy.

    ``action_clip``, ``runtime_scale_range`` and ``joint_target_limits`` describe how raw
    policy actions become joint position targets (clamp, per-episode scale range, hardware
    hard limits). Unset fields mean the legacy contract with no such transform.
    """

    policy_id: str
    dimension: int = Field(ge=0)
    semantic: str
    joint_actuator_mapping: list[ActionJointActuatorMap] = Field(default_factory=list)
    action_clip: dict[str, list[float]] | None = None
    runtime_scale_range: list[float] | None = None
    joint_target_limits: dict[str, list[float]] | None = None


def _default_task_scene() -> Any:
    from orbit_backend.tasks.scene import default_task_scene

    return default_task_scene()


def _coerce_task_scene(value: Any) -> Any:
    from orbit_backend.tasks.scene import TaskScene, default_task_scene

    if value is None or value == {}:
        return default_task_scene()
    if isinstance(value, TaskScene):
        return value
    return TaskScene.model_validate(value)


def _default_task_role_binding() -> Any:
    from orbit_backend.tasks.binding import default_task_role_binding

    return default_task_role_binding()


def _coerce_task_role_binding(value: Any) -> Any:
    from orbit_backend.tasks.binding import TaskRoleBinding, default_task_role_binding

    if value is None or value == {}:
        return default_task_role_binding()
    if isinstance(value, TaskRoleBinding):
        return value
    return TaskRoleBinding.model_validate(value)


class TaskRevision(ImmutableDomainModel):
    id: TaskRevisionId = Field(default_factory=partial(new_id, "trev"))
    task_id: TaskId
    revision_number: int = Field(ge=1)
    parent_revision_id: TaskRevisionId | None = None
    control_dt: float = Field(gt=0)
    decimation: int = Field(ge=1)
    commands: list[TaskComponentRef] = Field(default_factory=list)
    observations: list[TaskComponentRef] = Field(default_factory=list)
    observation_contracts: list[ObservationContract] = Field(default_factory=list)
    observation_mappings: list[ObservationMapping] = Field(default_factory=list)
    action_contracts: list[ActionContract] = Field(default_factory=list)
    actions: list[TaskComponentRef] = Field(default_factory=list)
    rewards: list[TaskComponentRef] = Field(default_factory=list)
    terminations: list[TaskComponentRef] = Field(default_factory=list)
    events: list[TaskComponentRef] = Field(default_factory=list)
    randomization: list[TaskComponentRef] = Field(default_factory=list)
    curriculum: list[TaskComponentRef] = Field(default_factory=list)
    # Nested TaskScene (see orbit_backend.tasks.scene); Any avoids import cycle at class body.
    scene: Any = Field(default_factory=_default_task_scene)
    # Nested TaskRoleBinding (see orbit_backend.tasks.binding); Any avoids import cycle.
    role_binding: Any = Field(default_factory=_default_task_role_binding)
    content_sha256: Sha256
    created_at: datetime = Field(default_factory=utcnow)

    @field_validator("scene", mode="before")
    @classmethod
    def _coerce_scene(cls, value: Any) -> Any:
        return _coerce_task_scene(value)

    @field_validator("role_binding", mode="before")
    @classmethod
    def _coerce_role_binding(cls, value: Any) -> Any:
        return _coerce_task_role_binding(value)


class SimulationBackend(DomainModel):
    id: BackendId
    display_name: str
    requires_gpu: bool
    default_gl: Literal["egl", "osmesa", "glfw"] = "egl"


class AlgorithmProfile(DomainModel):
    """Immutable algorithm configuration; a change creates a new versioned profile.

    Metadata fields added in ORW-68 are optional and omitted from serialized JSON
    when unset, so legacy/seeded profiles serialize exactly as before.
    """

    id: AlgorithmId
    algorithm: str
    hyperparameters: dict[str, Any]
    version: int | None = Field(default=None, ge=1)
    parent_profile_id: AlgorithmId | None = None
    content_sha256: Sha256 | None = None
    created_at: datetime | None = None

    @model_serializer(mode="wrap")
    def _omit_unset_optional_sections(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict):
            for key in ("version", "parent_profile_id", "content_sha256", "created_at"):
                if data.get(key) is None:
                    data.pop(key, None)
        return data


class ExperimentSpec(DomainModel):
    id: ExperimentId = Field(default_factory=partial(new_id, "exp"))
    project_id: ProjectId
    name: Name
    model_revision_id: ModelRevisionId
    task_revision_id: TaskRevisionId
    backend_id: BackendId
    algorithm_profile_id: AlgorithmId
    num_envs: int = Field(ge=1, le=65536)
    max_iterations: int = Field(ge=1)
    save_interval: int = Field(ge=1)
    seed: int = 42


class ExperimentRun(DomainModel):
    id: RunId = Field(default_factory=partial(new_id, "run"))
    experiment_spec_id: ExperimentId
    kind: RunKind
    status: RunStatus
    parent_run_id: RunId | None = None
    # Deliberately no DB-level FK (Run <-> Checkpoint would be circular); validated in services.
    resume_checkpoint_id: CheckpointId | None = None
    spec_snapshot: dict[str, Any]
    dependency_versions: dict[str, str]
    created_by: CreatedBy
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


class Checkpoint(ImmutableDomainModel):
    id: CheckpointId = Field(default_factory=partial(new_id, "ckpt"))
    run_id: RunId
    iteration: int = Field(ge=0)
    artifact_id: ArtifactId
    metrics_snapshot: dict[str, float] = Field(default_factory=dict)
    verified_finite: bool = False
    created_at: datetime = Field(default_factory=utcnow)


class EvaluationProtocolMetric(DomainModel):
    metric_id: str = Field(min_length=1, max_length=120)
    group: Literal["locomotion", "recovery"]
    kind: Literal[
        "mean_reward",
        "episode_return",
        "survival_rate",
        "terminated_episode_rate",
        "field_threshold_rate",
    ]
    reward_term: str | None = None
    observation_contract_id: str | None = None
    field_name: str | None = None
    threshold: float | None = None
    comparison: Literal["gt", "gte", "lt", "lte"] | None = None


class EvaluationProtocolScene(DomainModel):
    scene_id: str = Field(min_length=1, max_length=120)
    scene: dict[str, Any]
    inherit_task_scene: bool = False

    @model_serializer(mode="wrap")
    def _omit_unset_optional_sections(self, handler: Any) -> Any:
        # Default replacement scenes omit the flag so legacy payloads and
        # content_sha256 values stay byte-identical.
        data = handler(self)
        if isinstance(data, dict) and not data.get("inherit_task_scene"):
            data.pop("inherit_task_scene", None)
        return data


class EvaluationProtocolPassCriterion(DomainModel):
    metric_id: str = Field(min_length=1, max_length=120)
    op: Literal["gte", "lte"]
    threshold: float


class EvaluationProtocol(ImmutableDomainModel):
    """Immutable evaluation recipe. A change always creates a new protocol id."""

    id: EvaluationProtocolId = Field(default_factory=partial(new_id, "epr"))
    project_id: ProjectId
    name: Name
    model_revision_id: ModelRevisionId
    task_revision_id: TaskRevisionId
    seeds: list[int] = Field(min_length=1)
    scenes: list[EvaluationProtocolScene] = Field(min_length=1)
    num_episodes: int = Field(ge=1, le=16)
    max_steps: int = Field(ge=1, le=10_000)
    metrics: list[EvaluationProtocolMetric] = Field(min_length=2)
    regression_thresholds: dict[str, float]
    pass_criteria: list[EvaluationProtocolPassCriterion] | None = None
    twist_override: dict[str, Any] | None = None
    content_sha256: Sha256
    created_at: datetime = Field(default_factory=utcnow)

    @model_serializer(mode="wrap")
    def _omit_unset_optional_sections(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict) and data.get("twist_override") is None:
            data.pop("twist_override", None)
        return data


class Evaluation(DomainModel):
    id: EvaluationId = Field(default_factory=partial(new_id, "evl"))
    checkpoint_id: CheckpointId | None = None
    policy_artifact_id: PolicyArtifactId | None = None
    protocol_id: EvaluationProtocolId | None = None
    resumed_from_evaluation_id: EvaluationId | None = None
    num_episodes: int = Field(ge=1)
    seed: int
    status: EvaluationStatus
    summary_metrics: dict[str, Any] = Field(default_factory=dict)
    protocol_result: dict[str, Any] | None = None
    trajectory_artifact_id: ArtifactId | None = None
    video_artifact_id: ArtifactId | None = None
    forensics_artifact_id: ArtifactId | None = None
    created_at: datetime = Field(default_factory=utcnow)

    @model_serializer(mode="wrap")
    def _omit_unset_optional_sections(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict) and data.get("resumed_from_evaluation_id") is None:
            data.pop("resumed_from_evaluation_id", None)
        return data


class Artifact(ImmutableDomainModel):
    id: ArtifactId = Field(default_factory=partial(new_id, "art"))
    kind: ArtifactKind
    relative_path: str
    size_bytes: int = Field(ge=0)
    sha256: Sha256
    owner_type: str | None = None
    owner_id: str | None = None
    created_at: datetime = Field(default_factory=utcnow)

    @field_validator("relative_path")
    @classmethod
    def _path_must_be_contained(cls, value: str) -> str:
        return validate_relative_path(value).as_posix()


class Policy(DomainModel):
    """Named pointer to a Checkpoint within a project (ORW-23).

    Stores references only — does not copy experiment training config.
    Archiving sets ``archived_at`` and never deletes Checkpoint files.
    """

    id: PolicyId = Field(default_factory=partial(new_id, "pol"))
    project_id: ProjectId
    name: Name
    checkpoint_id: CheckpointId
    experiment_spec_id: ExperimentId
    model_revision_id: ModelRevisionId
    task_revision_id: TaskRevisionId
    notes: str = ""
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    archived_at: datetime | None = None


class NetworkArchitecture(DomainModel):
    """Actor/critic widths recorded on a Policy Artifact."""

    actor_hidden_dims: list[int] = Field(min_length=1)
    critic_hidden_dims: list[int] = Field(default_factory=list)
    activation: str = "elu"


class PolicyArtifact(DomainModel):
    """Frozen teacher or deployable policy with contracts, hash, and lineage.

    Distinct from ``Policy`` (a named checkpoint pointer) and from run-bound
    ``Checkpoint`` files used for Resume.
    """

    id: PolicyArtifactId = Field(default_factory=partial(new_id, "par"))
    project_id: ProjectId
    name: Name
    model_identity: ModelId
    model_revision_id: ModelRevisionId
    observation_contract: dict[str, Any]
    action_contract: dict[str, Any]
    normalization: dict[str, Any]
    network_architecture: dict[str, Any]
    checkpoint_artifact_id: ArtifactId
    checkpoint_relative_path: str
    source_experiment_id: ExperimentId | None = None
    source_checkpoint_id: CheckpointId | None = None
    source_kind: PolicyArtifactSource
    version: int = Field(ge=1)
    file_hash: Sha256
    compatibility_status: CompatibilityStatus
    frozen: bool = True
    parent_artifact_id: PolicyArtifactId | None = None
    lineage: list[str] = Field(default_factory=list)
    role: Literal["teacher"] = "teacher"
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)

    @field_validator("checkpoint_relative_path")
    @classmethod
    def _path_must_be_contained(cls, value: str) -> str:
        return validate_relative_path(value).as_posix()


class TeacherStudentMapping(ImmutableDomainModel):
    """Declared teacher/student observation and action contracts. No silent conversion."""

    id: TeacherMappingId = Field(default_factory=partial(new_id, "tmap"))
    project_id: ProjectId
    teacher_artifact_id: PolicyArtifactId
    teacher_observation_contract: dict[str, Any]
    student_observation_contract: dict[str, Any]
    teacher_action_contract: dict[str, Any]
    student_action_contract: dict[str, Any]
    compatibility_status: CompatibilityStatus
    created_at: datetime = Field(default_factory=utcnow)


class StudentInitialization(ImmutableDomainModel):
    """Records that a student may warm-start from a Policy Artifact. Does not train."""

    id: StudentInitId = Field(default_factory=partial(new_id, "sini"))
    project_id: ProjectId
    student_experiment_id: ExperimentId
    policy_artifact_id: PolicyArtifactId
    created_at: datetime = Field(default_factory=utcnow)


class AuditLog(DomainModel):
    id: AuditId = Field(default_factory=partial(new_id, "aud"))
    actor: CreatedBy
    tool: str = Field(min_length=1, max_length=120)
    request_hash: Sha256
    diff_summary: dict[str, Any] = Field(default_factory=dict)
    status: str
    created_at: datetime = Field(default_factory=utcnow)


DOMAIN_MODELS: tuple[type[BaseModel], ...] = (
    Project,
    RobotModel,
    ParameterOverride,
    ModelRevision,
    TaskDefinition,
    TaskComponentRef,
    ObservationNormalization,
    ObservationContract,
    ObservationFieldMap,
    ObservationMapping,
    ActionJointActuatorMap,
    ActionContract,
    TaskRevision,
    SimulationBackend,
    AlgorithmProfile,
    ExperimentSpec,
    ExperimentRun,
    Checkpoint,
    EvaluationProtocolMetric,
    EvaluationProtocolScene,
    EvaluationProtocolPassCriterion,
    EvaluationProtocol,
    Evaluation,
    Artifact,
    Policy,
    NetworkArchitecture,
    PolicyArtifact,
    TeacherStudentMapping,
    StudentInitialization,
    AuditLog,
)

# ORBIT 核心领域模型（Domain Schema）

本文件定义 ORBIT 的核心数据实体、ID 与版本规则、依赖关系及 Pydantic v2 / JSON Schema 规范。所有实体均采用不可变版本（Revision）或运行快照（Snapshot）设计，确保实验 100% 可复现。

---

## 1. ID 与版本规则

- **实体 ID 格式**：`<prefix>_<ulid>`（如 `prj_01J...`、`mdl_01J...`、`tsk_01J...`、`exp_01J...`、`run_01J...`、`ckpt_01J...`、`evl_01J...`、`epr_01J...`、`art_01J...`），按时间有序、全局唯一、URL 安全。
- **Revision 规则**：
  - `ModelRevision` 与 `TaskRevision` 一旦创建即**不可变**，包含自增整型 `revision_number`（1, 2, 3...）、`parent_revision_id` 与内容摘要 `content_sha256`。
  - 任何参数修改均生成新 Revision（支持草稿态 `draft` 与提交态 `committed`）。
- **实验快照规则**：
  - `ExperimentRun` 启动时必须冻结 `ModelRevision`、`TaskRevision`、`AlgorithmProfile`、`SimulationBackend` 与 `dependency_lock_snapshot`（Python/mjlab/torch/warp 版本及 `uv.lock` SHA-256），后续模型或任务更新不影响历史实验。

---

## 2. 实体关系总览

| 实体 | 职责 | 关键引用 |
|---|---|---|
| `Project` | 逻辑工作空间，组织模型、任务与实验 | — |
| `RobotModel` | 机器人模型逻辑容器（绑定不可变原始 MJCF 包） | `project_id`, `base_asset_bundle_id` |
| `ModelRevision` | 基于原始 MJCF 的结构化参数覆写版本 + 编译校验结果 | `model_id`, `parent_revision_id` |
| `TaskDefinition` | 训练任务逻辑容器 | `project_id` |
| `TaskRevision` | 不可变 MDP 配置（Commands/Obs/Act/Rewards/Terms/Rand/Curr） | `task_id`, `parent_revision_id` |
| `SimulationBackend` | 仿真后端配置描述（`mujoco_cpu`, `mjlab_warp` 等） | — |
| `AlgorithmProfile` | RL 算法与超参配置。`algorithm` 为 Registry 种类字段（`rsl_rl_ppo` / `distillation`） | — |
| `ExperimentSpec` | 可复用的实验配方：`ModelRevision + TaskRevision + Algorithm + Backend` | 四大组件 ID |
| `ExperimentRun` | 一次具体执行记录（Smoke 或 Train），含状态机、进度与环境快照 | `experiment_spec_id`, `parent_run_id?`, `resume_checkpoint_id?` |
| `Checkpoint` | 训练产出的权重快照（`.pt`），含迭代数、指标与完整性哈希 | `run_id`, `artifact_id` |
| `EvaluationProtocol` | 不可变评估协议：固定场景、seed、步数、分项指标和回归阈值 | `project_id`, `model_revision_id`, `task_revision_id`, `content_sha256` |
| `Evaluation` | 独立于训练的策略评估记录。旧入口绑定 Checkpoint；协议评估可指向 Checkpoint 或 Policy Artifact | `checkpoint_id?`, `policy_artifact_id?`, `protocol_id?` |
| `Artifact` | 大文件索引（MJCF/Mesh/PT/ONNX/MP4/Trajectory/Export ZIP） | `owner_type`, `owner_id`, `relative_path`, `sha256` |
| `PolicyArtifact` | 冻结教师或可部署策略。含模型身份、修订、观测/动作契约、归一化、网络、checkpoint、来源、版本、哈希和兼容性状态 | `project_id`, `model_identity`, `file_hash`, `version`, `frozen` |
| `TeacherStudentMapping` | 教师与学生的 Observation / Action Contract 对照。动作不一致时拒绝 | `teacher_artifact_id` |
| `StudentInitialization` | 记录学生可以从哪个 Policy Artifact warm start。本阶段不启动蒸馏 | `student_experiment_id`, `policy_artifact_id` |

---

## 3. Pydantic v2 Schema 示例

```python
from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, Field


class Project(BaseModel):
    id: str = Field(pattern=r"^prj_[0-9A-HJKMNP-TV-Z]{26}$")
    name: str
    description: str = ""
    created_at: datetime
    updated_at: datetime


class ParameterOverride(BaseModel):
    target_type: Literal["body", "joint", "geom", "site", "actuator", "sensor", "option"]
    target_name: str
    attribute: str          # e.g. "mass", "damping", "gear", "timestep"
    value: Any
    previous_value: Any | None = None


class ModelRevision(BaseModel):
    id: str = Field(pattern=r"^mrev_[0-9A-HJKMNP-TV-Z]{26}$")
    model_id: str
    revision_number: int = Field(ge=1)
    parent_revision_id: str | None = None
    overrides: list[ParameterOverride] = Field(default_factory=list)
    compiled_mjcf_artifact_id: str | None = None
    source_bundle_artifact_id: str | None = None  # 可选：版本自带资产包；未设置时沿用模型原始包
    validation_status: Literal["pending", "valid", "invalid"] = "pending"
    diagnostics: list[dict[str, Any]] = Field(default_factory=list)
    content_sha256: str
    created_by: Literal["gui", "cli", "mcp"]
    created_at: datetime


class TaskComponentRef(BaseModel):
    name: str
    component_type: str     # 内置注册表 ID 或受控 plugin://<module>:<symbol>
    params: dict[str, Any] = Field(default_factory=dict)
    weight: float | None = None


class TaskRevision(BaseModel):
    id: str = Field(pattern=r"^trev_[0-9A-HJKMNP-TV-Z]{26}$")
    task_id: str
    revision_number: int = Field(ge=1)
    parent_revision_id: str | None = None
    control_dt: float = Field(gt=0)
    decimation: int = Field(ge=1)
    commands: list[TaskComponentRef] = Field(default_factory=list)
    observations: list[TaskComponentRef] = Field(default_factory=list)
    actions: list[TaskComponentRef] = Field(default_factory=list)
    rewards: list[TaskComponentRef] = Field(default_factory=list)
    terminations: list[TaskComponentRef] = Field(default_factory=list)
    events: list[TaskComponentRef] = Field(default_factory=list)
    randomization: list[TaskComponentRef] = Field(default_factory=list)
    curriculum: list[TaskComponentRef] = Field(default_factory=list)
    content_sha256: str
    created_at: datetime


class SimulationBackend(BaseModel):
    id: Literal["mujoco_cpu", "mjlab_warp"]
    display_name: str
    requires_gpu: bool
    default_gl: Literal["egl", "osmesa", "glfw"] = "egl"


class AlgorithmProfile(BaseModel):
    id: str
    algorithm: str  # registry kind: rsl_rl_ppo | distillation
    hyperparameters: dict[str, Any]  # per-algorithm config; PPO and Distillation keys differ


class ExperimentSpec(BaseModel):
    id: str = Field(pattern=r"^exp_[0-9A-HJKMNP-TV-Z]{26}$")
    project_id: str
    name: str
    model_revision_id: str
    task_revision_id: str
    backend_id: Literal["mujoco_cpu", "mjlab_warp"]
    algorithm_profile_id: str
    num_envs: int = Field(ge=1, le=65536)
    max_iterations: int = Field(ge=1)
    save_interval: int = Field(ge=1)
    seed: int = 42


class ExperimentRun(BaseModel):
    id: str = Field(pattern=r"^run_[0-9A-HJKMNP-TV-Z]{26}$")
    experiment_spec_id: str
    kind: Literal["smoke", "train"]
    status: Literal[
        "pending_approval", "starting", "running", "paused",
        "stopping", "stopped", "completed", "failed", "interrupted"
    ]
    parent_run_id: str | None = None
    resume_checkpoint_id: str | None = None
    spec_snapshot: dict[str, Any]           # 冻结的完整配置
    dependency_versions: dict[str, str]     # python, mjlab, torch, warp, rsl_rl, uv_lock_sha256
    created_by: Literal["gui", "cli", "mcp"]
    created_at: datetime
    updated_at: datetime


class Checkpoint(BaseModel):
    id: str = Field(pattern=r"^ckpt_[0-9A-HJKMNP-TV-Z]{26}$")
    run_id: str
    iteration: int = Field(ge=0)
    artifact_id: str
    metrics_snapshot: dict[str, float] = Field(default_factory=dict)
    verified_finite: bool = False
    created_at: datetime


class EvaluationProtocol(BaseModel):
    id: str = Field(pattern=r"^epr_[0-9A-HJKMNP-TV-Z]{26}$")
    project_id: str
    name: str
    model_revision_id: str
    task_revision_id: str
    seeds: list[int]
    scenes: list[dict]
    num_episodes: int
    max_steps: int
    metrics: list[dict]
    regression_thresholds: dict[str, float]
    pass_criteria: list[dict] | None = None
    content_sha256: str
    created_at: datetime


class Evaluation(BaseModel):
    id: str = Field(pattern=r"^evl_[0-9A-HJKMNP-TV-Z]{26}$")
    checkpoint_id: str | None = None
    policy_artifact_id: str | None = None
    protocol_id: str | None = None
    num_episodes: int = Field(ge=1)
    seed: int
    status: Literal["running", "completed", "failed"]
    summary_metrics: dict[str, float] = Field(default_factory=dict)
    protocol_result: dict | None = None
    trajectory_artifact_id: str | None = None
    video_artifact_id: str | None = None
    forensics_artifact_id: str | None = None
    created_at: datetime


class Artifact(BaseModel):
    id: str = Field(pattern=r"^art_[0-9A-HJKMNP-TV-Z]{26}$")
    kind: Literal[
        "mjcf_bundle", "compiled_mjcf", "checkpoint_pt",
        "policy_onnx", "eval_video", "trajectory", "export_bundle",
        "eval_forensics"
    ]
    relative_path: str       # 严格限制在 workspace artifacts 根目录内
    size_bytes: int = Field(ge=0)
    sha256: str
    created_at: datetime
```

---

## 4. Training Lifecycle：Checkpoint 操作

`max_iterations` 表示该次实验声明的目标 iteration 预算。Resume 只补完尚未完成的训练，不再额外跑满额次数。

| 操作 | 恢复什么 | 不恢复什么 |
|---|---|---|
| Resume | 模型权重、optimizer、可用的 scheduler / 自适应学习率、observation normalization 统计、iteration、训练 lineage。从 checkpoint 的 `iter` 继续跑到目标 `max_iterations` | 不把标记为教师的产物当作可续训对象 |
| Warm Start | 仅模型权重（含开启时的网络内 normalization 统计） | optimizer、旧 iteration、旧学习率。新实验从 iteration 0 和新 optimizer 开始 |
| Teacher Import | 把 checkpoint 登记为冻结教师产物 | 不启动学生训练。教师产物不能被 Resume 或 Warm Start 入口加载 |
| Student Distillation | 学生初始化走 Warm Start 语义，教师保持冻结。启动字段为 `teachers`、`expert_rule_config` 和可选 `warm_start_checkpoint_id` | 不复用 Resume 的完整状态恢复。教师产物不能作为 Warm Start 来源 |

Resume 迭代语义：checkpoint 停在 rsl_rl `iter = 7`、目标 `max_iterations = 10` 时，只再运行 3 次。结果中的 `iterations` 等于本次实际运行次数。

RNG 状态不在本契约内保存。

## 5. Artifact 存储路径约定

所有大文件统一存放于 `<ORBIT_WORKSPACE>/artifacts/` 下，按项目与实体分层，严禁出现 `..` 或绝对路径越界：

```text
<ORBIT_WORKSPACE>/
├── orbit.db                                # SQLite 元数据库（WAL 模式）
└── artifacts/
    └── <project_id>/
        ├── models/<model_id>/
        │   ├── original/                   # 只读原始 MJCF 与 Mesh/Texture
        │   └── revisions/<mrev_id>/        # 编译后的 MJCF 与校验报告；自带资产包时含 original/
        ├── runs/<run_id>/
        │   ├── checkpoints/model_<iter>.pt
        │   ├── logs/stdout.log
        │   └── metrics/scalars.jsonl
        ├── evaluations/<evl_id>/
        │   ├── trajectory.npz
        │   └── rollout.mp4
        ├── teachers/<policy_artifact_id>/v<version>/
        │   └── checkpoint.pt          # 冻结教师权重，导入时复制，不改写源 checkpoint
        └── exports/<export_id>/
            ├── policy.onnx
            ├── manifest.json
            └── bundle.zip
```

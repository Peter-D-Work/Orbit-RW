# ORBIT Agent-Native 接口设计（REST / OpenAPI / CLI / MCP）

## 1. 核心原则

1. **单一业务真源**：Web GUI、`orw` CLI 与 `orw-mcp` Server 全部调用同一套 FastAPI REST API（OpenAPI 3.1），不各自实现业务逻辑。
2. **禁止任意 Shell 绕过**：Agent 只能调用白名单工具，绝不允许通过拼接 Shell 命令操作进程、文件系统或 GPU。
3. **读写分离与安全门控**：
   - **Read 工具**：无副作用，可直接执行。
   - **Write（低风险）工具**：支持 `dry_run=true` 返回变更预览与结构化 Diff。
   - **High-Cost / Destructive 工具**（如正式 GPU 训练启动、删除项目/模型）：返回 `pending_approval` 状态与确认令牌，需用户在 GUI 或终端显式批准后方可执行。
4. **全量审计**：每次调用记录 `actor (gui|cli|mcp)`、`tool/endpoint`、`request_hash`、`diff_summary`、`status` 与时间戳。

---

## 2. 核心 API 与 MCP 工具映射

| 类别 | MCP Tool / CLI (`orw ...`) | REST Endpoint | 权限等级 | 说明 |
|---|---|---|---|---|
| **Model** | `import_model` | `POST /api/v1/projects/{pid}/models` | Write | 导入 MJCF 及资产包，校验路径安全并生成 `mrev_1`。 |
| **Model** | `inspect_model` | `GET /api/v1/models/{mid}/revisions/{rid}` | Read | 返回模型树、物理属性摘要与校验状态。 |
| **Model** | `validate_model` | `POST /api/v1/models/{mid}/revisions/{rid}/validate` | Read/Compute | 针对指定后端执行 MuJoCo 编译与兼容性诊断。 |
| **Model** | `update_model_parameters` | `POST /api/v1/models/{mid}/revisions` | Write (`dry_run`) | 提交 Structured Overrides，返回参数 Diff 与新 Revision（或预览）。 |
| **Model** | `compare_model_versions` | `GET /api/v1/models/{mid}/diff?from=r1&to=r2` | Read | 返回两个 Revision 的结构化参数 Diff。 |
| **Task** | `create_task` | `POST /api/v1/projects/{pid}/tasks` | Write (`dry_run`) | 创建或更新结构化 `TaskRevision`。 |
| **Task** | `validate_task` | `POST /api/v1/tasks/{tid}/revisions/{rid}/validate` | Read | 校验维度、类型、单位、关节/传感器引用。 |
| **Task** | `run_smoke_test` | `POST /api/v1/experiments/{eid}/runs` (`kind=smoke`) | Compute (Low) | 运行固定小规模（64 envs / 5 iters）短试跑验证链路。蒸馏实验同时提交 `teachers`、`expert_rule_config`，可选 `warm_start_checkpoint_id`。 |
| **Training** | `list_algorithm_profiles` / CLI `list-algorithm-profiles` | `GET /api/v1/algorithm-profiles` | Read | 列出已注册算法与 AlgorithmProfile（含 version、content_sha256）。 |
| **Training** | `get_algorithm_profile` / CLI `get-algorithm-profile` | `GET /api/v1/algorithm-profiles/{id}` | Read | 读取单个 AlgorithmProfile。 |
| **Training** | `create_algorithm_profile` / CLI `create-algorithm-profile` | `POST /api/v1/algorithm-profiles` | Write (`dry_run`) | 校验并创建不可变 AlgorithmProfile；body 为 `algorithm`、`hyperparameters`，可选 `id`（省略自动生成）、`parent_profile_id`（创建新版本 `version = parent.version + 1`、记录 lineage）、`dry_run`。同 id 同内容幂等返回 200，不同内容返回 409 冲突；计算 `content_sha256`，写操作记审计。 |
| **Training** | `create_experiment` | `POST /api/v1/projects/{pid}/experiments` | Write | 绑定 ModelRevision + TaskRevision + Algorithm + Backend。 |
| **Training** | `start_training` | `POST /api/v1/experiments/{eid}/runs` (`kind=train`) | **High-Cost (需确认)** | 创建正式训练任务；若由 Agent 发起且超过资源阈值，进入 `pending_approval`。蒸馏启动字段与 smoke 相同；蒸馏拒绝 `resume_checkpoint_id`。MCP 不能自审批。 |
| **Training** | `pause_training` | `POST /api/v1/runs/{rid}/pause` | Write | 发送 Linux 进程组 `SIGSTOP`（保留显存）。 |
| **Training** | `resume_training` | `POST /api/v1/runs/{rid}/resume` | Write | 暂停态发送 `SIGCONT`；停止态基于选定 Checkpoint 创建续训 Run。 |
| **Training** | `stop_training` | `POST /api/v1/runs/{rid}/stop` | Write | 终止进程组并保留已落盘 Checkpoint。 |
| **Training** | `get_training_metrics` | `GET /api/v1/runs/{rid}/metrics` | Read | 获取结构化训练曲线、资源读数与日志尾部。 |
| **Training** | `compare_experiments` | `POST /api/v1/runs/compare` | Read | 对比多组实验的配置 Diff 与关键指标曲线。 |
| **Eval/Export** | `evaluate_checkpoint` | `POST /api/v1/checkpoints/{cid}/evaluations` | Compute | 旧入口：单 seed、单场景和 `mean_reward`。不走 Evaluation Protocol。 |
| **Eval/Export** | `create_evaluation_protocol` | `POST /api/v1/projects/{pid}/evaluation-protocols` | Write | 创建不可变 Evaluation Protocol。字段为 `name`、`model_revision_id`、`task_revision_id`、`seeds`、`scenes`、`num_episodes`、`max_steps`、`metrics`、`regression_thresholds`、可选 `pass_criteria`。`scene_id` 必须匹配 `^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$` 且不含 `..`。每个 scene 可设 `inherit_task_scene=true` 继承任务场景（深度合并，未提供的部分沿用 TaskRevision scene）；未继承且省略任务场景中非默认的字段（如 `actuator_models`、`terrain`）时返回明确校验错误。 |
| **Eval/Export** | `get_evaluation_protocol` | `GET /api/v1/evaluation-protocols/{id}` | Read | 读取协议。修改必须新建 protocol id。 |
| **Eval/Export** | `evaluate_protocol` | `POST /api/v1/evaluation-protocols/{id}/evaluations` | Compute | body 含 `checkpoint_id` 或 `policy_artifact_id`，二选一。启动前核对 Model、Task、Observation Contract、Algorithm Snapshot。 |
| **Eval/Export** | `get_evaluation` | `GET /api/v1/evaluations/{id}` | Read | 读取评估详情。协议评估包含分项 cells、aggregates 和 forensics。 |
| **Eval/Export** | `resume_evaluation` / CLI `resume-evaluation` | `POST /api/v1/evaluations/{id}/resume` | Compute | 续跑未完成的协议评估：每个 (scene, seed) 单元结果已落盘到 `cells/`，续跑创建新 Evaluation 并记录 `resumed_from_evaluation_id`，已完成单元不重算。服务重启时协议评估标记为 `interrupted` 而非 `failed`。 |
| **Eval/Export** | `compare_protocol_regression` | `POST /api/v1/evaluation-protocols/{id}/regressions` | Read | 比较同一协议下两次结果，标出超出阈值的分项。 |
| **Eval/Export** | `export_policy` | `POST /api/v1/checkpoints/{cid}/exports` | Compute | 导出 ONNX/PT 与 Manifest，并校验 PT/ONNX 数值一致性。 |
| **Teacher** | `import_teacher` | `POST /api/v1/projects/{pid}/teachers/import` | Write（外部权重需确认） | 导入本仓库或外部 checkpoint，校验契约后登记为冻结 Policy Artifact。 |
| **Teacher** | `list_teachers` | `GET /api/v1/projects/{pid}/teachers` | Read | 列出项目中的教师 Policy Artifact。 |
| **Teacher** | `get_teacher` | `GET /api/v1/teachers/{id}` | Read | 读取单个教师 Policy Artifact。 |
| **Teacher** | `freeze_teacher` | `POST /api/v1/teachers/{id}/freeze` | Write | 标记教师为冻结。 |
| **Teacher** | `map_teacher_student` | `POST /api/v1/teachers/mappings` | Write | 记录 Teacher-Student 观测与动作契约。动作不一致时拒绝。 |
| **Teacher** | `record_student_initialization` | `POST /api/v1/teachers/student-initializations` | Write | 记录学生可以从哪个 Policy Artifact warm start。不启动蒸馏。 |

---

## 3. 统一响应与错误契约

- 所有成功响应返回结构化 JSON，包含 `data` 与可选 `meta`（如 `dry_run`, `diff`, `approval_required`）。
- 所有错误返回标准结构：`{"error": {"code": "VALIDATION_ERROR", "message": "...", "details": [...]}}`，HTTP 状态码严格语义化（400/401/403/404/409/422）。
- GUI 通过 WebSocket/SSE（`GET /api/v1/events/stream`）实时接收 Agent 触发的模型修改、审批请求与训练状态变更，保证多端状态一致。

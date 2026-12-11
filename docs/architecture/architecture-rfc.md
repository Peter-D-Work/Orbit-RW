# ORBIT 系统总体架构 RFC

- **状态**：Proposed（Phase 0 架构评审中）
- **项目**：ORBIT (`obit_robot_workshop`, 前缀 `ORW` / `orw`)
- **日期**：2026-12-11

---

## 1. 架构目标与核心解耦

ORBIT 采用**本地优先、前后端分离、内核-适配器解耦、GUI 与 Agent 同源**的分层架构：

```
RobotModel (Revision) ──┐
TaskDefinition (Rev)  ──┼──► ExperimentSpec ──► ExperimentRun ──► Checkpoint ──► Evaluation / Artifact
AlgorithmProfile      ──┤         │
SimulationBackend     ──┘         └──► Backend Adapter (mjlab) + Algorithm Adapter (RSL-RL PPO)
```

四大核心解耦边界：
1. **Model ≠ Task**：`RobotModel` 仅描述物理结构与执行器/传感器；`TaskDefinition` 仅声明抽象接口需求（如关节角色、传感器类型），通过绑定检查连接。
2. **Task ≠ Algorithm**：`TaskDefinition` 定义 MDP 语义，不包含学习率/PPO clip 等算法超参。
3. **Algorithm ≠ Backend**：`SimulationBackend` 负责环境步进与并行仿真，`AlgorithmAdapter` 负责策略更新与 Checkpoint 读写。
4. **Control Plane ≠ Compute Plane**：FastAPI 控制面常驻轻量运行（CPU 即可启动），GPU 并行训练与评估作为受控子进程按需拉起。

---

## 2. 分层架构设计

### 2.1 接入层（Access Layer）
- **Web GUI**（React + TypeScript + Three.js）：多面板工作台（Model Studio / Task Studio / Training Studio / Evaluation Lab），通过 REST + WebSocket/SSE 与后端同步状态（含 Agent 触发的变更）。
- **REST API + OpenAPI 3.1**：FastAPI 自动生成机器可读 Schema，作为所有客户端的唯一入口。
- **CLI (`orw`)**：基于同一 REST API 的命令行工具，支持脚本化与终端操作。
- **MCP Server (`orw-mcp`)**：轻量薄封装层，将受控工具映射到后端 REST API，不直接接触数据库或 Shell。

### 2.2 应用服务层（Application Services）
- **ModelService**：MJCF 导入、资产哈希存储、MuJoCo `MjSpec`/`MjModel` 解析、Structured Overrides 合并、重新编译校验、Diff 与版本回滚。
- **TaskService**：Task Schema 校验、组件注册表查询、受控 Python Plugin 加载、维度/引用检查、短时 Smoke Test。
- **TrainingOrchestrator**：实验组装、短试跑门控、GPU 互斥锁、Linux 进程组 `SIGSTOP/SIGCONT/SIGTERM` 管理、结构化指标收集、系统资源监控（`/proc` + `nvidia-smi`）。
- **EvaluationService**：独立单环境/小批量策略推理、轨迹与 Reward 分解录制、MP4 视频生成、ONNX/PT 导出与数值一致性校验。
- **Audit & Approval Service**：记录所有写操作（来源 GUI/CLI/MCP、参数 Diff、结果），对高成本训练启动执行人工确认门控。

### 2.3 适配器层（Adapters）
- **SimulationBackendAdapter**：
  - `MuJoCoCpuAdapter`：用于 Model Studio 编译校验、基础物理检查、单环境评估与无 GPU 降级。
  - `MjlabWarpAdapter`（首期主训练后端）：通过 `uv run --frozen --no-sync --offline` 驱动 Python 3.12 的 `mjlab==1.3.0 + mujoco-warp`。
  - 未来扩展点：`IsaacLabAdapter` / `NewtonAdapter`（不在第一阶段实现）。
- **AlgorithmAdapter**：
  - `RslRlPpoAdapter`（首期主算法）：对接 `rsl-rl-lib 5.0.1` 的 `OnPolicyRunner`、Checkpoint 恢复与 ONNX 导出。

### 2.4 持久化层（Persistence）
- **SQLite（WAL 模式）**：存储 Project、Model/Task 版本元数据、ExperimentSpec/Run、Checkpoint 索引、Evaluation 指标、AuditLog。
- **内容寻址/分层文件系统**：存储原始 MJCF、Mesh/Texture 资产、编译产物、`.pt` Checkpoint、轨迹 Parquet/NPZ、MP4 视频与导出 ZIP。

---

## 3. 核心技术栈总览

| 层级 | 选型 | 说明 |
|---|---|---|
| 后端框架 | **Python 3.12 + FastAPI + Pydantic v2 + Uvicorn** | 自动生成 OpenAPI 3.1，强类型 Schema，天然对接 MuJoCo/Python 生态。 |
| 持久化 | **SQLite (SQLAlchemy / aiosqlite) + 本地文件系统** | 零运维、单用户本地优先、支持事务与复杂查询。 |
| 仿真与训练 | **MuJoCo (CPU) + `mjlab==1.3.0` + `mujoco-warp` + `rsl-rl-lib` + `torch==2.9.1`** | 沿用 `microduck-replica` 已验证的 WSL2 GPU 锁定组合，`uv` 独立环境隔离。 |
| 前端与 3D | **React 19 + TypeScript + Vite + Three.js (R3F/原生引擎封装)** | 适合大型 Model Tree、多面板布局、数值 Inspector 与实时曲线（详见 ADR-004）。 |
| Agent 接口 | **OpenAPI + `orw` CLI (Typer) + MCP Server (Python MCP SDK)** | 全部经由同一 REST API，确保权限与审计一致。 |

---

## 4. 架构决策索引

- [ADR-001: Simulation Backend](adr/ADR-001-simulation-backend.md)
- [ADR-002: Model Data Architecture](adr/ADR-002-model-data-architecture.md)
- [ADR-003: Task Schema](adr/ADR-003-task-schema.md)
- [ADR-004: Frontend & Viewer](adr/ADR-004-frontend-and-viewer.md)
- [ADR-005: Persistence & Experiment Management](adr/ADR-005-persistence-and-experiment-management.md)
- [ADR-006: Agent Integration](adr/ADR-006-agent-integration.md)

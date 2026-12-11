# ORBIT (`obit_robot_workshop`)

> **Robot Training Workbench (RTW)** — 面向机器人开发的通用可视化建模、物理仿真、强化学习训练、策略评估与 Agent-Native 工作台。
> 项目代号：**ORBIT** · 仓库/包名：`obit_robot_workshop` · 统一前缀：`ORW` / `orw`

## 项目定位

ORBIT 是一个**通用、可复现、Agent-Native** 的机器人强化学习训练工作台，旨在让工程师与 AI Agent 通过同一套后端服务和数据 Schema 完成：

1. **Model Studio**：导入任意有效 MJCF 机器人模型、可视化检查结构树与 3D 视图、非破坏式修改物理参数、Diff 与版本回滚。
2. **Task Studio**：脱离硬编码 Python 文件，通过结构化 Task Schema + 可控 Python Plugin 定义 Commands / Observations / Actions / Rewards / Terminations / Randomization / Curriculum，并执行校验与 Smoke Test。
3. **Training Studio**：基于 `Robot Model + Task + Algorithm + Backend` 动态组装实验，驱动 GPU 并行训练（首期聚焦 `mjlab + MuJoCo Warp + RSL-RL PPO`），提供实时曲线、日志、资源监控、Pause/Resume/Stop 与 Checkpoint 管理。
4. **Evaluation Lab**：独立于训练进程的策略评估环境，支持单环境 3D 回放、轨迹与关节/IMU/接触可视化、Reward 分解、视频录制及 PT/ONNX 导出。
5. **Agent Interface**：原生提供 REST API（OpenAPI）、`orw` CLI 与 MCP Server，所有 GUI 与 Agent 操作共享同一业务层、权限边界与审计日志。

## 核心设计原则

- **模型不绑定任务**：`RobotModel` 与 `TaskDefinition` 解耦，通过显式绑定与维度/关节契约校验建立关联。
- **任务不绑定算法**：`TaskDefinition` 描述 MDP，与 `AlgorithmProfile`（PPO 等）分离。
- **算法不绑定仿真后端**：通过 `SimulationBackend` Adapter 隔离 MuJoCo / `mjlab` / 未来 Isaac Lab + Newton。
- **GUI 与 Agent 同源**：同一套 Domain Schema、Service 层、鉴权与审计机制，禁止 Agent 绕过服务直接执行任意 Shell。
- **全链路可追踪与可复现**：模型版本、任务版本、实验快照、依赖锁文件版本、Checkpoint 与 Artifact 全部可溯源。

## 文档导航

| 类别 | 文档 | 说明 |
|---|---|---|
| 调研 | [`docs/research/replica-architecture-audit.md`](docs/research/replica-architecture-audit.md) | `microduck-replica` 源码级架构与许可证审查报告 |
| 产品 | [`docs/product/product-vision.md`](docs/product/product-vision.md) | 产品愿景、五大模块边界与非目标 |
| 架构 | [`docs/architecture/architecture-rfc.md`](docs/architecture/architecture-rfc.md) | ORBIT 系统总体架构 RFC |
| 架构 | [`docs/architecture/system-context.md`](docs/architecture/system-context.md) | 系统上下文与外部依赖边界 |
| 架构 | [`docs/architecture/domain-model.md`](docs/architecture/domain-model.md) | 核心 Domain Schema（Pydantic / JSON Schema） |
| 架构 | [`docs/architecture/backend-compatibility.md`](docs/architecture/backend-compatibility.md) | 仿真后端能力与 MJCF 特性兼容矩阵 |
| 架构 | [`docs/architecture/agent-api-design.md`](docs/architecture/agent-api-design.md) | REST / OpenAPI / CLI (`orw`) / MCP 接口设计 |
| 架构 | [`docs/architecture/security-and-reliability.md`](docs/architecture/security-and-reliability.md) | 安全边界、子进程治理与可靠性设计 |
| 环境 | [`docs/architecture/wsl2-development.md`](docs/architecture/wsl2-development.md) | WSL2 Ubuntu 26.04 开发与 GPU 部署方案 |
| ADR | [`docs/architecture/adr/`](docs/architecture/adr/) | ADR-001 至 ADR-006 架构决策记录 |
| 架构图 | [`docs/diagrams/`](docs/diagrams/) | 系统架构、数据流、训练生命周期与 Agent 工作流 Mermaid 图 |
| 规划 | [`docs/project-management/roadmap.md`](docs/project-management/roadmap.md) | Phase 0–6 研发路线图与里程碑 |

## 参考基准

- 参考工程：[fanhao375/microduck-replica](https://github.com/fanhao375/microduck-replica)（仅作架构借鉴与 Apache-2.0 代码参考，不复制 CC BY-NC-SA 模型资产）
- 通用模型测试集：[google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie)
- 3D 面板交互参考：[Foxglove 3D Panel](https://docs.foxglove.dev/docs/visualization/panels/3d)
- GPU 仿真特性：[google-deepmind/mujoco_warp](https://github.com/google-deepmind/mujoco_warp)
- MJCF 建模规范：[MuJoCo Modeling Documentation](https://mujoco.readthedocs.io/en/stable/modeling.html)

## 当前状态

本项目目前处于 **Phase 0（架构设计与项目初始化）**，尚未进入生产代码开发阶段。所有研发任务已按依赖关系拆分至 Linear 项目 **ORBIT (obit_robot_workshop)**。

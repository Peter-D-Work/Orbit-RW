# ORBIT (`obit_robot_workshop`) 研发路线图与里程碑

- **项目名称**：ORBIT (`obit_robot_workshop`)
- **前缀**：`ORW` / `orw`
- **研发模式**：Architect（架构与规划）→ Builder（按 Linear Issue 逐步实现）→ Reviewer（独立验收）

---

## 阶段规划（Phase 0 – Phase 6）

| 阶段 | 目标 | 核心交付物 | 对应里程碑 |
|---|---|---|---|
| **Phase 0: Research & Architecture** | 完成参考仓库审查、技术选型、系统架构、Domain Schema、ADR 与 WSL2 环境方案 | 架构 RFC、6 份 ADR、Domain Schema、审查报告、Linear Project & Issues | **M0 Architecture Approved** |
| **Phase 1: Model Studio** | 打通 MJCF 导入、安全资产管理、MuJoCo 解析、3D Viewer、Physics Inspector、Overrides/Diff 与版本回滚 | ModelService + React/Three.js Model Studio（CPU 模式全功能可用） | **M1 Model Import & Inspection** |
| **Phase 2: Task Studio** | 实现通用声明式 Task Schema、内置组件注册表、受控 Python Plugin、可视化表单编辑与静态/Smoke 校验 | TaskService + Task Studio 表单与校验面板 | — |
| **Phase 3: Training Studio** | 封装 `mjlab + MuJoCo Warp + RSL-RL PPO` Adapter、训练编排、GPU 互斥、实时指标/资源与 Checkpoint 管理 | MjlabWarpAdapter + TrainingOrchestrator + Training Studio UI | **M2 First End-to-End Training** |
| **Phase 4: Evaluation Lab** | 实现独立于训练的策略回放、轨迹与关节/IMU/接触/Reward 分析、视频导出及 PT/ONNX 导出一致性校验 | EvaluationService + Evaluation Lab UI + Export Bundle | **M2 First End-to-End Training** |
| **Phase 5: Agent-Native** | 完善 OpenAPI 3.1、`orw` CLI、`orw-mcp` Server、`dry-run`/Diff、高成本审批门控与审计日志 | `orw` CLI + `orw-mcp` + 审批流与实时 GUI 同步 | **M3 Agent Operability** |
| **Phase 6: Multi-Robot Validation** | 使用两种不同结构的机器人（Microduck 基线 + Saturn 试点，辅以 `mujoco_menagerie` 公开模型）完成端到端真实验证 | 双机器人端到端验收报告（模型导入 → 训练 → 评估 → 导出） | **M4 Multi-Robot Validation** |

---

## 里程碑定义

- **M0 Architecture Approved**：架构文档、ADR、Domain Schema 与 WSL2 方案获人工确认，Linear 项目与 Issue 集建立完成。
- **M1 Model Import & Inspection**：任意有效 MJCF（含 `mujoco_menagerie` 示例）可在 CPU 模式下导入、3D 渲染（视觉/碰撞分离）、编辑物理参数、查看 Diff 并回滚。
- **M2 First End-to-End Training**：在 WSL2 RTX 4060 上完成从 ModelRevision + TaskRevision 动态组装实验、GPU 训练、Pause/Resume/Stop、独立评估回放与 ONNX 导出。
- **M3 Agent Operability**：AI Agent 可通过 `orw-mcp` / `orw` CLI 完成模型检查、参数 `dry-run` Diff 修改、任务校验、受审批的训练启动与实验对比。
- **M4 Multi-Robot Validation**：在 Microduck 基线与 Saturn 试点两个不同拓扑结构的机器人上跑通全流程，验证平台通用性。

---

## 首期不纳入范围（Future Backlog）

- Isaac Lab + Newton / MuJoCo Playground 仿真后端实现（已通过 `SimulationBackendAdapter` 预留接口）。
- 多租户账户体系、云端计费与多人协作。
- Node Graph 节点式任务编辑器。

---

## 部署导出适配器信任边界（ORW-62）

- 部署导出适配器（`deployment_adapters.json` 服务器端白名单）以服务器用户身份运行，属于受信任代码；`deployment_adapters.json` 是信任边界，只能列出受信任的适配器。
- 适配器不得派生脱离进程组的后台进程（如 `os.setsid`）；进程组终止（`killpg`）仅为尽力而为，脱离进程组的孙进程可能在适配器返回、核心产物复验之后继续改写 `policy.onnx` / `manifest.json`。

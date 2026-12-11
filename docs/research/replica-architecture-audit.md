# Microduck Replica 架构与许可证审查报告

- **审查对象**：`https://github.com/fanhao375/microduck-replica`（WSL 本地克隆 `/home/taeja/microduck-replica`）
- **基线提交**：`456964aeb986ab01074838fd3ad0f993e2755d39`（`master` 分支源码基线，工作区干净）
- **审查日期**：2026-12-11
- **审查原则**：仅以仓库实际源码与文档为准，不将未实现能力描述为已有功能，不修改原仓库。

---

## 1. 总体架构现状

`microduck-replica` 中与训练和可视化直接相关的代码分布在三个独立子目录：

1. **`software/training-studio/`**：基于 Python 3.12 标准库 `ThreadingHTTPServer` 的独立 HTTP 服务 + 无构建步骤的 Preact/htm 前端（`web/`）。通过 `subprocess` + `uv run --frozen --no-sync --offline` 驱动相邻的 `software/training/`，本身不引入第三方 Python 依赖。
2. **`software/training/`**：上游 `pollen-robotics/microduck_rl` 的源码快照加上 HD1910 适配。使用 `uv` 锁定 Python `>=3.12,<3.13`、`mjlab==1.3.0`、`warp-lang==1.12.0`、`torch==2.9.1`、`rsl-rl-lib 5.0.1`、`better-actuator-models`（BAM）与 `onnxruntime`。任务通过 `mjlab.tasks` entry-point 注册，全部硬编码在 `src/mjlab_microduck/tasks/*_env_cfg.py`。
3. **`software/studio/web/`**：机器人网页中控前端，提供 vendored 的 Preact、htm 3.1.1、Three.js 0.160.0 及专用 3D 查看器 `duck3d.js` + `model-worker.js`（加载预编译量化二进制 `model.json` + `meshes.bin`）。

---

## 2. 核心模块审查矩阵

| 现有模块 | 实际实现 | 可复用程度 | 改造需求 |
|---|---|---|---|
| **Training Service** (`training_studio/service.py`, `commands.py`, `server.py`, `environment.py`, `resources.py`) | 标准库 `ThreadingHTTPServer`；单一活跃 GPU 任务互斥锁；argv 列表构造命令（杜绝 shell 注入）；Linux 进程组 `SIGSTOP`/`SIGCONT` 暂停恢复；`atomic_json` + `fsync` 持久化；Host/Origin/CSP/Token 与路径越界防护（`safe_file`）；`/proc` + `nvidia-smi` 资源监控；`MUJOCO_GL=egl` 统一环境预检。 | **高（设计模式与安全/进程治理机制可直接复用）** | 1. 移除 `RECIPES`/`BALANCE_RECIPE`/`VELSTAND_RECIPE` 硬编码；<br>2. 从标准库 HTTP 升级为 FastAPI + OpenAPI，支持结构化 Schema 与 Agent API；<br>3. 将日志正则解析（`parse_metric`）升级为结构化事件流/指标读取；<br>4. 引入资源预算与高成本训练确认门控。 |
| **Experiment Manager** (`training_studio/service.py`, `state/runs/<id>/run.json`) | 每个 Run 存一个 `run.json`（保留最近 400 行日志、2000 条指标），引擎原始日志与 `.pt` Checkpoint 留在 `../training/logs/rsl_rl/`；支持 `smoke_family` 短试跑门控、重启后将未结束任务标为 `interrupted`、同任务实验对比。 | **中（状态机与短试跑门控思路可复用）** | 1. 升级为 SQLite（元数据/索引/关系）+ 文件系统（大 Artifact）混合持久化；<br>2. 显式关联 `ModelRevision`、`TaskRevision`、`AlgorithmProfile` 与依赖锁版本快照；<br>3. 解决状态目录与引擎日志目录分裂、无法高效检索的问题。 |
| **Model Viewer** (`studio/web/duck3d.js`, `model-worker.js`, `studio/web/model/`) | Three.js 0.160.0 + OrbitControls + RoomEnvironment；Web Worker 解码量化 `model.json`/`meshes.bin` 并计算折边法线；按需重绘；硬编码 15 个 Microduck 关节名（`JOINT_NAMES`）与固定配色表。 | **低（仅按需重绘、Worker 解码和相机交互理念可复用）** | 1. **不可直接复用**于通用机器人；<br>2. 需重写为通用 MJCF 场景渲染器，支持动态加载任意 STL/OBJ/Primitive/Texture；<br>3. 增加视觉几何/碰撞几何分离、Model Tree 联动选中、隐藏/定位、Gizmo/坐标系显示。 |
| **Model Parser** | **尚未实现**。`training-studio` 仅支持导入 `microduck-studio-duck-profile/v1` JSON 做归档核对，明确不解析 MJCF、不修改物理参数。 | **无（需全新构建）** | 全新设计：基于 MuJoCo `MjSpec` / `MjModel` 解析任意有效 MJCF，提取 Body/Joint/Geom/Site/Actuator/Sensor/Tendon 树与物理属性，并支持非破坏式 Structured Overrides。 |
| **Task Registry** (`training/src/mjlab_microduck/tasks/__init__.py`, `*_env_cfg.py`) | 通过 `pyproject.toml` 的 `[project.entry-points."mjlab.tasks"]` 注册静态 Python 任务（如 `Mjlab-Velocity-Flat-MicroDuck-HD1910` 等）；`training-studio/config.py` 硬编码 5 个 HD1910 配方。 | **低（仅 `mjlab` entry-point 加载机制可参考）** | 1. 取消 HD1910 配方硬编码；<br>2. 设计声明式通用 `TaskDefinition` Schema（Commands/Observations/Actions/Rewards/Terminations/Events/Randomization/Curriculum）；<br>3. 增加维度/引用校验与受控 Python Plugin 扩展点。 |
| **Training Engine** (`software/training/`, `pyproject.toml`, `uv.lock`, `train_cli.py`) | `uv` 管理 Python 3.12 隔离环境；`mjlab==1.3.0` + `warp-lang==1.12.0` + `torch==2.9.1` + `rsl-rl-lib 5.0.1` + BAM 执行器模型；已通过 WSL2 GPU 短试跑与 PT/ONNX 一致性验证。 | **高（验证过的依赖组合与 `uv` 锁定模式可复用）** | 1. 封装为 `SimulationBackend`（`mjlab` Adapter）与 `AlgorithmAdapter`（RSL-RL PPO）；<br>2. 动态注入用户选择的 `ModelRevision` 编译后 MJCF 与 `TaskRevision` 配置，而非静态 import `mjlab_microduck`。 |
| **Evaluation** (`training/scripts/export.py`, `training_studio/service.py`) | 训练停止后对选定 Checkpoint 启动独立子进程，使用 `ManagerBasedRlEnv` + `VideoRecorder` 运行固定步数推理（如 250 步），输出 H.264 MP4 视频；无交互式 3D 回放与轨迹/奖励逐项分析。 | **中（离线视频录制与独立评估子进程模式可复用）** | 1. 扩展为独立 Evaluation Lab；<br>2. 增加轨迹录制、关节状态/IMU/接触力/Reward 分解数据导出与前端交互式回放；<br>3. 支持与训练进程完全隔离的单环境/小批量推理。 |
| **Export** (`training/scripts/export.py`, `training_studio/service.py`) | 调用 `scripts/export.py` 导出带内置观测归一化的 `policy.onnx`，与 Checkpoint、配置、来源记录打包为 ZIP；已验证 PT/ONNX 推理误差 `< 1e-5`。 | **高（ONNX 导出与一致性校验链路可直接借鉴）** | 1. 移除 `BALANCE_TASK_ID` / `balance_config` 专用分支；<br>2. 标准化导出清单（Manifest），包含模型版本、任务契约、观测/动作维度、归一化参数与 SHA-256 校验值。 |

---

## 3. 许可证与合规边界（关键）

经核查根目录 `LICENSE`、`NOTICE.md`、`software/training-studio/NOTICE.md` 与 `software/training/UPSTREAM.md`，`microduck-replica` 采用**双许可证**：

| 资产类别 | 具体路径 | 许可证 | ORBIT 合规策略 |
|---|---|---|---|
| 原创代码与工具 | `software/training-studio/` 代码、`software/studio/` 代码（不含 `web/model/`）、`software/training/` 代码与配置 | **Apache-2.0** | 可参考设计模式或按 Apache-2.0 署名复用代码逻辑，不直接复制 Microduck 品牌与专用业务代码。 |
| 第三方前端库 | `software/studio/web/vendor/`（Preact、Three.js 为 MIT；htm 为 Apache-2.0） | **MIT / Apache-2.0** | ORBIT 前端独立通过 npm/pnpm 管理依赖，不依赖相邻仓库的 vendored 目录。 |
| 第三方训练依赖 | `mjlab`、`rsl-rl-lib`、`Rhoban/BAM`（Apache-2.0）、`mujoco-warp`、`torch` | 各自开源许可 | 通过 `uv` 锁文件规范声明依赖。 |
| **Microduck 3D 模型与网格** | `software/training/` 内 STL/网格、`software/studio/web/model/`、渲染图、文档 | **CC BY-NC-SA 4.0（禁止商业使用 + 相同方式共享）** | **严禁复制到 ORBIT 仓库！** ORBIT 测试与演示模型应使用开源许可清晰的模型（如 `mujoco_menagerie` 中 Apache-2.0/BSD 许可的模型）或用户本地导入的自有模型。 |

---

## 4. 关键工程发现（对 ORBIT 的直接启示）

1. **Python 版本锁定极其关键**：当前 WSL2 Ubuntu 26.04 系统 Python 为 `3.14.4`，而 `mjlab==1.3.0` 与 `better-actuator-models` 严格要求 `Python >=3.12, <3.13`。ORBIT 必须由 `uv` 托管 Python 3.12 虚拟环境。
2. **冷启动与图形后端预检**：`microduck-replica` 实测发现 `mjlab` 任务冷导入可达 24 秒，且预检必须与训练进程使用完全一致的 `MUJOCO_GL=egl` 环境变量；ORBIT 需将预检超时设为 >=60s 并提供无头/CPU 降级路径。
3. **进程组与安全实践成熟**：`training-studio` 的 `argv` 白名单、非回环强制 Token、Host/Origin 校验、`safe_file` 路径 containment、`SIGSTOP/SIGCONT` 进程组管理与重启中断恢复机制均经过真实 Linux 信号测试，是 ORBIT 后端必须继承的安全与可靠性基线。

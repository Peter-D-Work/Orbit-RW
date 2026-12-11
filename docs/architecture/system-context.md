# ORBIT 系统上下文（System Context）

## 1. 参与方与外部系统

| 角色 / 系统 | 交互方式 | 职责与边界 |
|---|---|---|
| **机器人工程师（Browser GUI）** | Windows 浏览器访问 `http://localhost:<port>`（WSL2 端口转发） | 可视化建模、任务配置、训练监控、策略评估与模型导出。 |
| **AI Agent（Cursor / Claude / 自动化脚本）** | MCP Server / `orw` CLI / REST API | 通过受控工具读取模型/任务/指标、提议参数修改（Diff）、触发校验与受确认的训练/评估。 |
| **ORBIT Core Service** | 运行于 WSL2 Ubuntu 26.04 Linux 原生进程 | 唯一业务真相源：管理项目、模型编译、任务校验、子进程生命周期、持久化与审计。 |
| **MuJoCo CPU Engine** | 进程内 / 短生命周期校验子进程 | MJCF 解析、物理校验、几何网格提取、单环境评估与无 GPU 降级验证。 |
| **mjlab + MuJoCo Warp + RSL-RL** | `uv` 隔离的 Python 3.12 GPU 子进程 | 大规模并行强化学习训练、Checkpoint 写入与 ONNX 导出。 |
| **本地存储（SQLite + Filesystem）** | WSL2 Linux 原生文件系统（如 `~/orbit-workspace`） | SQLite 存储结构化元数据与审计记录；文件系统存储原始 MJCF、Mesh、Checkpoint、视频与 ONNX。 |
| **外部模型测试集** | 用户手动导入（如 `mujoco_menagerie`） | 提供通用机器人 MJCF 验证基准，不自动联网拉取未受控代码。 |

## 2. 部署与网络边界

- **运行环境**：WSL2 Ubuntu 26.04 LTS（Linux 原生文件系统），禁止将代码、虚拟环境或训练数据置于 `/mnt/c`。
- **网络监听**：默认仅监听回环地址 `127.0.0.1`（Windows 浏览器通过 `localhost` 访问）；若需非回环监听，强制启用访问令牌（`ORW_ACCESS_TOKEN`）及 Host/Origin 校验。
- **进程隔离**：Web/API 服务进程与 GPU 训练/评估子进程严格隔离。关闭浏览器不影响训练；服务重启后不盲目接管孤儿 PID，而是标记为 `interrupted` 并支持从 Checkpoint 恢复。

## 3. 系统上下文图

详见 [`docs/diagrams/system-architecture.mmd`](../diagrams/system-architecture.mmd)。

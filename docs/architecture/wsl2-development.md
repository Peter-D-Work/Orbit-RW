# WSL2 Ubuntu 开发与运行环境方案

本文档基于 **2026-12-11 本机实测结果** 制定，用于指导 Phase 0/1 环境初始化。本阶段仅检查环境与制定方案，不擅自修改系统驱动或安装大量依赖。

---

## 1. 本机实测环境基线

| 项目 | 实测结果 | 架构影响与注意事项 |
|---|---|---|
| **WSL 发行版** | `Ubuntu-26.04.1 LTS` (Resolute Raccoon), WSL2 | Linux 原生运行环境，内核 `6.18.58.1-microsoft-standard-WSL2`。 |
| **GPU 与驱动** | `NVIDIA GeForce RTX 4060`, Driver `610.60`, **8188 MiB VRAM** | 支持 CUDA；8GB 显存需注意并行环境数预算与单 GPU 任务互斥。 |
| **WSL CUDA 库** | `/usr/lib/wsl/lib/libcuda.so.1` 存在 | WSL CUDA 直通正常。 |
| **图形后端 (GL/EGL)** | `/dev/dri/card0`, `/dev/dri/renderD128`, `libEGL.so.1`, `libEGL_mesa.so.0`, `libGL.so.1` 均存在；`DISPLAY=:0`, `WAYLAND_DISPLAY=wayland-0` | 默认使用 `MUJOCO_GL=egl`；同时保留 `osmesa` / CPU 无渲染降级路径，不假设 WSLg 必然可用。 |
| **系统 Python** | `/usr/bin/python3` → **Python 3.14.4** | **关键风险**：`mjlab==1.3.0` 与 `better-actuator-models` 要求 `Python >=3.12, <3.13`，不可使用系统 Python 3.14！ |
| **`uv` 包管理器** | `/home/taeja/.local/bin/uv` → **`uv 0.13.13`** | 已安装，用于托管 Python 3.12 与严格锁定依赖。 |
| **Node.js (前端)** | Linux 原生 `node` **未安装**（当前 PATH 泄漏了 Windows 的 `/mnt/d/Nodejs//npm`） | 需在 WSL2 中安装原生 Linux Node.js（如通过 `fnm` 或 `nvm` 安装 Node 22 LTS），避免跨文件系统性能与路径问题。 |
| **Linux 磁盘空间** | `/` (`/dev/sdd`) 可用 **945 GiB** | 空间充足，所有代码、`.venv` 与训练数据必须放在 `~/` 下，**禁止放在 `/mnt/c` 或 `/mnt/d`**。 |

---

## 2. 推荐目录布局（WSL2 原生文件系统）

```text
/home/<user>/
├── orbit/                          # ORBIT 主仓库（obit_robot_workshop）
│   ├── backend/                    # FastAPI 控制面 + Model/Task/Orchestrator (Python 3.12, uv)
│   ├── engine-mjlab/               # 独立隔离的 mjlab GPU 训练引擎环境 (Python 3.12, uv.lock)
│   └── frontend/                   # React + TypeScript + Three.js 前端 (Linux Node 22)
└── orbit-workspace/                # 运行时数据目录（orbit.db + artifacts/）
```

> **为什么拆分 `backend/` 与 `engine-mjlab/` 两个 `uv` 环境？**
> 1. 控制面（FastAPI + MuJoCo CPU + SQLite）可在无 GPU 机器上秒级安装和启动；
> 2. `mjlab==1.3.0 + torch==2.9.1 + warp-lang==1.12.0` 依赖树庞大且对 `protobuf`/`onnx`/`zmq` 有特殊 override（已在 `microduck-replica/software/training/pyproject.toml` 证实），隔离后互不冲突，且便于未来新增其他仿真后端环境。

---

## 3. 图形后端降级策略

ORBIT 启动与预检按以下顺序探测图形能力，绝不假设 WSLg 一定可用：
1. **首选**：`MUJOCO_GL=egl`（利用 NVIDIA/Mesa EGL 无头离屏渲染，适合 GPU 训练与评估视频录制）。
2. **降级 1**：`MUJOCO_GL=osmesa`（纯软件离屏渲染，用于无 EGL 环境生成评估视频）。
3. **降级 2**：无渲染纯物理模式（跳过视频录制，但 Model Studio 的 MJCF 解析、物理校验、Task 校验与浏览器端 Three.js 3D 渲染完全不受影响）。

---

## 4. 网络与跨端访问

- 后端监听 `127.0.0.1:8090`（或配置端口），前端开发服务器监听 `127.0.0.1:5173`。
- WSL2 默认将 `localhost` 端口自动转发至 Windows 11，用户在 Windows 浏览器直接访问 `http://localhost:5173`（开发）或 `http://localhost:8090`（生产）即可。
- **关于 Docker**：当前单机 WSL2 + `uv` 锁文件已能提供充分的 Python/依赖隔离，且避免了 WSL2 内嵌套 Docker + NVIDIA Container Toolkit 的额外复杂度，因此**第一阶段不强制使用 Docker**。

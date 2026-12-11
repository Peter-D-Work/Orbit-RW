# ADR-001: Simulation Backend 选型与分层策略

- **状态**：Accepted
- **日期**：2026-12-11

## 决策

ORBIT 采用**双层仿真后端架构 + 统一 `SimulationBackendAdapter` 接口**：
1. **模型编辑、物理校验与轻量评估**：使用 **Native MuJoCo (CPU)**。
2. **首期 GPU 并行 RL 训练**：沿用 `microduck-replica` 已验证的 **`mjlab==1.3.0` + `mujoco-warp` + `rsl-rl-lib` (PPO)** 路线，运行在独立 `uv` 锁定的 Python 3.12 环境中。

## 为什么选

- **经实测验证**：`microduck-replica` 已在 WSL2 + NVIDIA GPU 上跑通 `mjlab==1.3.0 + warp-lang==1.12.0 + torch==2.9.1 + rsl-rl-lib 5.0.1` 的训练、Checkpoint 保存、视频评估与 ONNX 导出（PT/ONNX 最大误差 `< 2e-6`）。
- **天然契合 MJCF**：Native MuJoCo 与 `mjlab` 同源使用 MJCF，避免 URDF/USD 转换损耗。
- **职责清晰**：CPU 模式即可完成 Model Studio 与 Task Studio 的全部编辑与基础校验，不强依赖 GPU。

## 为什么不选其他方案

- **MuJoCo Playground (MJX/JAX)**：需要引入整套 JAX/XLA 工具链，与现有 PyTorch + RSL-RL 生态割裂，且 JAX 编译冷启动开销高。
- **Isaac Lab + Newton**：首期引入 Omniverse/USD/Isaac Sim 栈部署成本极高，且与 MJCF 优先路线存在资产格式转换成本。
- **纯 Native MuJoCo 多进程训练**：CPU 并行吞吐远低于 GPU Warp，无法满足复杂双足/四足步态的高效迭代。

## 成本与风险

- **成本**：需要维护 `backend/` 与 `engine-mjlab/` 两个独立 `uv` 环境。
- **风险**：`mjlab` 与 `mujoco-warp` 仍在快速演进，部分 MJCF 高级特性（如复杂 spatial tendon、flexcomp）在 Warp 端受限；通过 `backend-compatibility.md` 矩阵在校验阶段提前拦截。

## 未来扩展空间

通过 `SimulationBackendAdapter`（`validate_model`, `build_env_config`, `launch_train`, `evaluate_checkpoint`, `export_onnx`）抽象，未来可平滑接入 **Isaac Lab + Newton** 或 **MuJoCo Playground**，无需改动 Domain Schema 或前端界面。

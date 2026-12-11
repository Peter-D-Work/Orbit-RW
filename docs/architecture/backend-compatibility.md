# 仿真后端能力与 MJCF 特性兼容矩阵

为避免“模型在 Model Studio 中能打开，但进入 GPU 训练时静默失败或报错”的问题，ORBIT 明确区分四类仿真工作负载，并在模型校验阶段依据目标后端输出兼容性诊断。

---

## 1. 四类工作负载与后端分工

| 工作负载 | 首期默认后端 | 运行环境 | 职责说明 |
|---|---|---|---|
| **模型解析与物理校验** | Native MuJoCo (CPU) | CPU 即可 | 解析 MJCF、`MjSpec` 覆写、编译检查、几何提取、单步动力学验证。 |
| **GPU 并行强化学习训练** | `mjlab==1.3.0` + `mujoco-warp` + `rsl-rl-lib` | WSL2 Linux + NVIDIA CUDA | 大规模并行环境（64–4096 envs）PPO 训练与 Checkpoint 生成。 |
| **策略评估与视频录制** | Native MuJoCo / `mjlab` 单环境 play 模式 | GPU（EGL）或 CPU（OSMesa 降级） | 与训练解耦的单环境/小批量推理、轨迹录制、Reward 分解与视频导出。 |
| **未来扩展** | Isaac Lab + Newton / MuJoCo Playground | 未来阶段 | 通过 `SimulationBackendAdapter` 接入，首期不实现。 |

---

## 2. Backend Compatibility Matrix（MJCF 特性支持边界）

| MJCF / 物理特性 | Native MuJoCo (CPU) | `mjlab` + `mujoco-warp` (GPU) | 诊断级别与处理策略 |
|---|---|---|---|
| 基本刚体树 (`worldbody`, `body`, `inertial`) | 完全支持 | 完全支持 | 必须合法，否则 `ERROR` 阻断。 |
| 关节 (`hinge`, `slide`, `free`, `ball`) | 完全支持 | `hinge`/`slide`/`free` 稳定支持；复杂 `ball`/约束需检查 | 遇到高风险关节组合输出 `WARNING`。 |
| 基础碰撞几何 (`box`, `sphere`, `capsule`, `cylinder`, `plane`) | 完全支持 | 完全支持（GPU 性能最优） | 推荐作为碰撞体。 |
| 复杂网格碰撞 (`mesh` concave / 高面数 STL) | 支持 | 支持但显存/碰撞对开销大；建议凸包简化或基础几何替代 | 高面数碰撞网格在 RTX 4060 (8GB) 上触发 `WARNING` 并提示显存风险。 |
| 视觉几何 (`contype="0" conaffinity="0"`) | 完全支持 | 完全支持（不参与碰撞） | Model Studio 支持视觉/碰撞分离显示。 |
| 常规执行器 (`motor`, `position`, `velocity`, `general`) | 完全支持 | 支持（`mjlab` 通过 ActuatorCfg 映射，含 BAM 等扩展） | 校验 `ctrlrange` 与 `TaskRevision` 动作维度一致。 |
| 传感器 (`gyro`, `accelerometer`, `framequat`, `touch`, `jointpos`, `jointvel`) | 完全支持 | 部分传感器需映射为 `mjlab` SensorCfg / 观测项 | 未映射传感器在绑定 `mjlab` 时给出 `WARNING` 或 `ERROR`。 |
| 肌腱 (`tendon`: fixed / spatial) | 完全支持 | 受限（部分 spatial tendon / wrap 在 Warp 早期版本受限） | 检测到复杂 `tendon` 时标记 `WARNING` 并在 Smoke Test 实测。 |
| 柔体 / 流体 (`flexcomp`, `fluid`) | 支持 | `mujoco-warp` 当前不保证完整支持 | 目标后端为 `mjlab_warp` 时标记 `ERROR`（不支持）。 |
| 多文件 `<include>` 与外部 `<asset>` 路径 | 支持 | 支持（需先打包/扁平化到受控 Revision 目录） | 导入阶段校验路径不越界并重映射相对路径。 |

---

## 3. 硬件显存预算参考（针对当前开发环境）

当前实测 WSL2 GPU 为 **NVIDIA GeForce RTX 4060 (8188 MiB VRAM)**：
- **Smoke Run 默认值**：`num_envs = 64`，`iterations = 5`，确保在 8GB 显存下快速验证链路且不 OOM。
- **正式训练建议**：根据机器人自由度与碰撞体数量，默认从 `num_envs = 512 ~ 2048` 起步；若用户设置过高并行数，Training Orchestrator 需在启动前给出显存风险提示。

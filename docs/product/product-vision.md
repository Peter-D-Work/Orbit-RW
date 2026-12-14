# ORBIT 产品愿景与核心能力定义

- **项目名称**：ORBIT (`obit_robot_workshop`)
- **简称 / 前缀**：`ORW` / `orw`
- **产品定位**：面向机器人研发的通用可视化建模、物理仿真、强化学习训练、策略评估与 Agent-Native 工作台（Robot Training Workbench）。

---

## 1. 产品愿景

解决当前机器人强化学习开发中“**模型修改靠手改 XML、任务配置硬编码在 Python、训练监控靠翻终端、策略评估靠写临时脚本、AI Agent 无法安全介入**”的割裂现状。

ORBIT 让机器人工程师与 AI Agent 通过同一套结构化数据与后端服务，在本地 Linux/WSL2 工作站上完成从 **MJCF 模型导入 → 物理参数调优 → 任务定义 → GPU 并行训练 → 策略评估 → 可部署模型导出** 的完整闭环。

## 2. 通用性边界声明

- **我们承诺的通用性**：支持任意有效 MJCF 机器人动力学模型的导入、结构解析、3D 可视化与物理参数编辑；支持通过统一 Schema 组合不同机器人的 RL 训练任务。
- **我们不承诺的黑盒魔法**：ORBIT 不声称“上传任意模型即可一键自动学会走路”。真正可训练的实验仍需要明确的控制接口、观测空间、动作空间与 MDP 任务定义。

## 3. 五大核心模块

### Module A: Model Studio（模型工作台）
- **输入**：标准 MJCF（含关联 Mesh/STL/OBJ/Texture 资产）。
- **核心能力**：
  - 左侧 **Model Tree**（World / Body / Joint / Geom / Site / Actuator / Sensor / Tendon）
  - 中间 **3D Viewport**（支持选择、隐藏/显示、定位、视觉几何与碰撞几何分离）
  - 右侧 **Properties Inspector**（质量、惯量、质心、关节轴/限位/阻尼/摩擦/电枢、执行器齿轮比/增益/控制范围、重力、步长等）
  - 底部 **Validation / Diagnostics**（MuJoCo 编译校验与后端兼容性诊断）
  - **非破坏式编辑**：保留原始 MJCF，采用 Structured Overrides + Undo/Redo + 参数 Diff + 版本回滚；每次修改后触发重新编译验证。

### Module B: Task Studio（任务工作台）
- **核心能力**：将 MDP 拆解为可组合的结构化模块：`Commands`、`Observations`、`Actions`、`Rewards`、`Terminations`、`Events`、`Randomization`、`Curriculum`。
- **交互选型**：首期采用**表单式 / 模块式结构化配置**（而非复杂 Node Graph），确保人类易理解、静态易校验、AI Agent 易生成与 Diff。
- **扩展与校验**：支持内置组件注册表 + 受控 Python Plugin；提供维度、数据类型、单位、关节/传感器引用检查与快速 Smoke Test。

### Module C: Training Studio（训练工作台）
- **核心能力**：基于 `RobotModel(Revision) + TaskDefinition(Revision) + AlgorithmProfile + SimulationBackend` 动态创建实验。
- **保留并升级的优秀能力**：实验管理、基础/进阶参数折叠、GPU/CPU/内存实时监控、训练曲线与日志、Pause/Resume/Stop、Checkpoint 管理、实验对比、短试跑（Smoke Run）门控。
- **首期引擎**：`MuJoCo` + `mjlab` + `MuJoCo Warp` + `RSL-RL PPO`，通过 Adapter 保留未来扩展空间。

### Module D: Evaluation Lab（评估实验室）
- **核心能力**：与大规模并行训练完全解耦的独立评估环境（单环境或小批量）。
- **分析与导出**：Checkpoint 选择、策略推理、3D 回放、轨迹录制、关节状态/IMU/接触信息可视化、Reward 分解、评估指标汇总、视频导出与 PT/ONNX 导出。

### Module E: Agent Interface（Agent 原生接口）
- **核心能力**：统一提供 REST API（OpenAPI 3.1）、`orw` CLI 与 MCP Server，与 GUI 共享同一业务层。
- **治理原则**：读写分离、支持 `dry-run` 与变更 Diff 预览、高成本训练启动需用户确认、全量审计日志、禁止 Agent 通过任意 Shell 绕过权限边界。

## 4. 工作空间入口

浏览器工作空间的默认入口是**项目列表**（`/`）：用户在此创建、打开、重命名与归档项目，并从项目 Overview 进入后续建模与训练流程。

工作空间**不以**手填 Model / Revision URL（例如 `/models/{modelId}/revisions/{revisionId}`）作为日常起点。Model Studio 修订页仍然可用，但它是打开已有修订后的工作室视图，而不是空白工作空间的首页。

## 5. 首期非目标（Non-Goals）

- 不开发多租户账户体系、云端计费或多人实时协作。
- 不在首期同时实现 Isaac Lab / Newton / 多套 RL 算法（仅预留 Adapter 接口）。
- 不在首期引入 Node Graph 节点式任务编辑器。
- 不直接复制 Microduck 的品牌标识、鸭子专用 UI 或 CC BY-NC-SA 3D 模型资产。
- UI 视觉细节待用户提供截图参考后再最终定稿。

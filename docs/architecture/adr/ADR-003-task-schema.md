# ADR-003: Task Schema（声明式通用任务架构）

- **状态**：Accepted
- **日期**：2026-12-11

## 决策

采用 **声明式结构化 Task Schema（表单/模块式配置）+ 组件注册表 + 受控 Python Plugin**，替代 `microduck-replica` 中硬编码在 Python 文件里的任务定义。

- `TaskRevision` 将 MDP 拆分为 8 个标准段落：`commands`、`observations`、`actions`、`rewards`、`terminations`、`events`、`randomization`、`curriculum`。
- 首期 UI 采用**模块式表单编辑器**，暂不引入 Node Graph 节点编辑器。

## 为什么选

- **人类与 Agent 双友好**：结构化 JSON/YAML 易于表单渲染、静态 Schema 校验、Git/版本 Diff，也极易被 AI Agent 生成与精确修改。
- **强静态校验**：在启动 GPU 之前即可校验观测/动作维度、单位、关节/传感器名称是否存在于目标 `ModelRevision`。
- **兼顾灵活性**：标准项通过内置组件注册表零代码配置；复杂研究型 Reward/Command 通过受控 `plugin://<module>:<symbol>` 扩展，不把系统锁死。

## 为什么不选其他方案

- **Node Graph 节点式编辑器**：开发与维护成本高，对于 10+ 个 Reward 项和大量随机化参数的 RL 任务而言，连线图反而比结构化列表更难阅读、难以 Diff，且对 AI Agent 不友好。
- **继续纯 Python 文件编写**：无法在 GUI 中安全编辑参数，难以做结构化版本对比与 Agent 受控调用。

## 成本与风险

- **成本**：需要编写 `TaskRevision` → `mjlab` `ManagerBasedRlEnvCfg` 的动态编译器（Translator）。
- **风险**：Python Plugin 存在执行任意代码的风险；通过白名单目录、SHA-256 锁定与隔离在子进程中执行来控制边界。

## 未来扩展空间

Task Schema 本身不绑定 `mjlab` 或 `RSL-RL`，未来新增后端时只需编写新的 Translator；若后续确有复杂状态机/课程编排需求，可在同一 Schema 之上叠加可选的可视化视图。

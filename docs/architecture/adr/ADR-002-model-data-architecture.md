# ADR-002: Model Data Architecture（非破坏式模型数据架构）

- **状态**：Accepted
- **日期**：2026-12-11

## 决策

采用 **Original MJCF（只读基线）+ Structured Overrides（结构化参数覆写）+ MuJoCo `MjSpec` 编译管线** 的混合架构。

- 导入的原始 MJCF 及 Mesh/Texture 资产以只读方式归档（`original/`）。
- 用户或 Agent 的所有参数修改（质量、惯量、关节阻尼、执行器增益等）记录为结构化 `ParameterOverride` 列表，形成不可变 `ModelRevision`。
- 每次修改或提交时，后端使用 MuJoCo `MjSpec` 将 `Original MJCF + Overrides` 应用并编译为 `MjModel`，同时输出编译后的 `compiled.xml` 与校验诊断。

## 为什么选

- **无损保留原文件**：绝不破坏用户原始 MJCF 的注释、`<include>` 组织、`<default>` 类层次与外部资产引用。
- **天然支持 Diff、Undo/Redo 与版本回滚**：`ParameterOverride` 是细粒度的 JSON 结构，前端与 AI Agent 均能直接阅读、生成、对比 Diff 并做 `dry-run` 预览。
- **物理真值保证**：借助 MuJoCo 官方 `MjSpec` API 在每次修改后重新编译 `MjModel`，杜绝“GUI 显示改了但物理引擎未生效或报错”的假象。

## 为什么不选其他方案

- **直接文本/XML 修改原始 MJCF**：容易破坏 `<default>` 继承与注释，难以精确回滚和做语义级参数 Diff，且 Agent 直接改 XML 极易引入语法错误。
- **完全以 `MjSpec` 序列化输出替代原文件**：MuJoCo `MjSpec` 导出 XML 时会规范化/展开部分结构，无法保证 100% 文本级无损往返（round-trip）。

## 成本与风险

- **成本**：需要维护一份 `ParameterOverride` 到 `MjSpec` 属性的映射层（覆盖 Body/Joint/Geom/Site/Actuator/Sensor/Option）。
- **风险**：极端复杂的 MJCF `<default>` 级联或宏定义可能在覆盖后表现非预期；通过每次覆盖后重新编译 `MjModel` 并将实际生效的物理值回显到 Inspector 来规避。

## 未来扩展空间

未来若需支持结构级编辑（增删 Body/Joint/Geom 或导入 URDF/USD 自动转 MJCF），只需在 `ModelRevision` 中扩展 `StructuralOp` 操作列表，保持版本链与只读基线模型不变。

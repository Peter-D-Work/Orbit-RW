# ADR-004: Frontend & 3D Viewer 技术选型

- **状态**：Accepted
- **日期**：2026-12-11

## 决策

ORBIT 前端采用 **React 19 + TypeScript + Vite + Three.js（原生 Three.js 渲染核心封装为 React 组件）**，不直接沿用 `microduck-replica` 的无构建 Preact + htm。

## 为什么选

- **多面板复杂工作台需求**：ORBIT 包含 Model Studio（左 Model Tree + 中 3D Viewport + 右数值 Properties Inspector + 底 Diagnostics）、Task Studio、Training Studio 实时曲线与 Evaluation Lab 轨迹分析，需要强类型（TypeScript）、成熟的状态管理（如 Zustand）、虚拟列表（大型 Model Tree）与可拖拽多面板布局。
- **通用 3D Viewer 性能可控**：参考 Foxglove 3D Panel 与 `duck3d.js` 的优秀实践（按需重绘、Web Worker 网格解码），将 Three.js 渲染循环与 React 状态解耦，支持动态加载任意 MJCF 几何（STL/OBJ/Primitive）、视觉/碰撞图层切换、Raycasting 选中与相机定位。
- **Agent 状态实时同步**：通过 WebSocket/SSE 驱动前端统一 Store，当 AI Agent 修改模型或提交审批请求时，GUI 自动刷新并高亮变更。

## 为什么不选其他方案

- **沿用 Preact + htm（无构建步骤）**：适合 `microduck-replica` 轻量级单任务页面，但在 ORBIT 这种大型 IDE 级工作台场景下，缺乏 TypeScript 编译期校验、模块化打包与成熟的数据表格/图表/多面板生态，长期维护成本高。
- **桌面端 Electron / Qt**：增加跨平台打包与 WSL2 图形转发复杂度；Web 应用可从 Windows 浏览器通过 `localhost` 直接访问 WSL2 服务，零客户端安装成本。

## 成本与风险

- **成本**：需要在 WSL2 中安装 Linux 原生 Node.js（如 Node 22 LTS）并引入 Vite 构建流程。
- **风险**：高面数机器人网格在浏览器端可能导致内存或帧率压力；通过 Web Worker 解码、按需重绘（仅相机移动或姿态更新时 render）及可选 LOD/简化碰撞显示缓解。

## 未来扩展空间

清晰隔离的 Three.js 场景引擎层未来可扩展支持实时评估轨迹回放、接触力矢量可视化、IMU 姿态指示器与多机器人同屏对比。

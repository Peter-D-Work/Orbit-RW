# ADR-006: Agent Integration（Agent 原生集成架构）

- **状态**：Accepted
- **日期**：2026-12-11

## 决策

采用 **统一 FastAPI REST API（OpenAPI 3.1）为唯一内核入口，`orw` CLI 与 `orw-mcp` Server 作为无状态薄客户端** 的三层接入架构：

```
Web GUI ──────┐
orw CLI ──────┼──► ORBIT REST API (FastAPI + OpenAPI 3.1) ──► Application Services ──► SQLite / Adapters
orw-mcp ──────┘                                                     │
                                                              Audit & Approval
```

## 为什么选

- **权限与审计绝对一致**：无论操作来自 GUI、CLI 还是 MCP Agent，全部经过同一套 Pydantic 校验、权限分级、高成本确认门控与审计日志，不存在“后门通道”。
- **职责清晰**：
  - **REST + OpenAPI**：稳定、语言无关的机器可读契约，也是前端与外部脚本的标准接口。
  - **CLI (`orw`)**：面向开发者终端、自动化脚本与 CI 流水线。
  - **MCP Server (`orw-mcp`)**：面向 Cursor / Claude 等 AI Agent，直接暴露带清晰描述和 `dry_run` 支持的结构化工具。
- **实时联动**：所有写操作通过后端事件总线广播至 WebSocket/SSE，用户在浏览器中可实时看到 Agent 发起的变更或审批请求。

## 为什么不选其他方案

- **让 MCP Server 直接导入 Python 内部服务或直连 SQLite**：容易与正在运行的 Web 服务产生 SQLite 锁冲突、GPU 任务互斥锁失效（跨进程内存锁不可见）以及 UI 状态不同步。
- **让 Agent 通过 Shell 命令或浏览器自动化操作 GUI**：脆弱、不可审计、极易绕过安全与资源预算控制。

## 成本与风险

- **成本**：需要保持 MCP Tool Schema、CLI 参数与 OpenAPI Spec 的同步（可通过 OpenAPI 自动生成或共享 Pydantic 模型降低维护成本）。
- **风险**：长时间运行的训练/评估不适合同步阻塞 MCP 调用；所有耗时操作均设计为异步提交（立即返回 `run_id` / `evaluation_id`）+ 轮询状态/指标接口。

## 未来扩展空间

基于标准 OpenAPI 与 MCP 协议，未来可无缝接入多 Agent 协同调参（如自动奖励调优循环），同时始终受控于 ORBIT 的预算与人工审批门控。

# ADR-005: Persistence & Experiment Management（持久化与实验管理）

- **状态**：Accepted
- **日期**：2026-12-11

## 决策

采用 **SQLite（WAL 模式，单一本地库 `orbit.db`）+ 本地分层文件系统（`artifacts/`）** 的混合持久化架构。

- **SQLite**：存储所有结构化元数据（Project、RobotModel、ModelRevision、TaskDefinition、TaskRevision、ExperimentSpec、ExperimentRun、Checkpoint 索引、Evaluation 汇总、Artifact 索引、AuditLog）。
- **文件系统**：存储大体积不可变/追加型文件（原始 MJCF 与 Mesh、编译后 XML、`.pt` Checkpoint、训练日志与 `scalars.jsonl`、轨迹 `.npz`、评估 `.mp4`、导出 `.zip`）。

## 为什么选

- **解决 `microduck-replica` 的分裂痛点**：`microduck-replica` 将 `run.json` 放在 `state/runs/` 而把 `.pt` 留在 `../training/logs/rsl_rl/`，跨实验查询、对比和完整性校验困难。SQLite 提供 ACID 事务、外键约束与毫秒级多维查询。
- **零运维、本地单用户最优**：无需部署 PostgreSQL / MinIO / Redis 等外部服务，单目录 `<ORBIT_WORKSPACE>` 即可完整备份与迁移。
- **强可复现性**：`ExperimentRun` 在 SQLite 中冻结完整 `spec_snapshot` 与 `dependency_versions`（含 `uv.lock` SHA-256），并与所有 Artifact 的 SHA-256 绑定。

## 为什么不选其他方案

- **纯 JSON 文件存储**：并发读写易产生竞态，缺乏关系查询与索引能力，无法高效支撑多模型/多任务/多实验的交叉检索与审计日志。
- **PostgreSQL + S3/MinIO**：对于本地 WSL2 单用户工作台属于过度设计，显著增加安装与运维门槛。

## 成本与风险

- **成本**：需引入轻量级 Schema 迁移工具（如 Alembic）管理 `orbit.db` 版本演进。
- **风险**：SQLite 索引与文件系统 Artifact 可能因异常断电出现不一致；通过“先写文件 + fsync + 算 SHA-256，再提交 SQLite 事务”的两阶段写入顺序及启动时一致性检查避免脏引用。

## 未来扩展空间

使用标准 SQLAlchemy/Repository 接口隔离数据访问层，未来若演进为团队版，可平滑切换至 PostgreSQL + 对象存储而不影响业务服务层。

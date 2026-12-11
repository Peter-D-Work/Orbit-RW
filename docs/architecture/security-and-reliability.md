# ORBIT 安全边界与可靠性设计

本项目默认本地单用户部署，暂不引入多租户账户体系与云端计费，但仍须建立严格的工程级安全与可靠性基线（继承并强化 `microduck-replica` 的已验证实践）。

---

## 1. 安全边界

### 1.1 MJCF XML 与外部资产导入安全
- **XXE / 实体扩展防护**：解析 MJCF XML 时禁用外部 DTD 与实体扩展（使用 `defusedxml` 或严格配置 `lxml`）。
- **Asset Path Traversal 防护**：所有 `<include>`、`<mesh file="...">`、`<texture file="...">` 路径必须在导入阶段规范化并校验 `resolved_path.is_relative_to(bundle_root)`，拒绝任何 `..`、绝对路径或符号链接逃逸。
- **文件大小与数量限制**：限制单次导入包体积与文件数，防止压缩炸弹（Zip Bomb）。

### 1.2 Python Plugin 执行边界
- Task Studio 允许高级用户注册自定义 Python Plugin（如自定义 Reward/Observation 函数），但必须满足：
  - 仅从项目白名单目录（`<workspace>/plugins/`）加载，禁止从任意路径或网络 URL 动态 `exec`。
  - Plugin 注册时记录代码 SHA-256，并在运行快照中锁定。
  - Plugin 仅在隔离的仿真/校验子进程中执行，不污染常驻的 FastAPI 控制面进程。

### 1.3 Agent API 与网络访问控制
- **回环优先**：默认仅绑定 `127.0.0.1`；非回环监听强制要求 `ORW_ACCESS_TOKEN`，使用常量时间比对（`hmac.compare_digest`）。
- **CSRF / DNS Rebinding 防护**：校验 `Host`、`Origin` 与 `Sec-Fetch-Site`；API 响应附带 `X-Content-Type-Options: nosniff`、`Cache-Control: no-store`。
- **高成本操作确认门控**：Agent 调用 `start_training` 且超出资源阈值（如 `num_envs > 64` 或 `max_iterations > 20`）时，不立即拉起 GPU 进程，而是创建 `pending_approval` 状态并推送至 GUI/CLI 等待用户确认。

---

## 2. 可靠性与子进程治理

### 2.1 长生命周期子进程管理
- **Argv 白名单构造**：所有 `uv run` 训练/评估子进程均以参数列表（`list[str]`）启动，绝不拼接 `shell=True`。
- **独立进程组（`start_new_session=True`）**：
  - `pause`：`os.killpg(pgid, signal.SIGSTOP)`（明确提示用户暂停仍占用显存）。
  - `resume`：`os.killpg(pgid, signal.SIGCONT)`。
  - `stop`：先 `SIGTERM`，超时后 `SIGKILL` 清理整个进程组，防止子进程孤儿占用 GPU。
- **服务重启恢复**：服务启动时扫描 SQLite 中处于 `starting/running/paused/stopping` 的 Run，统一标记为 `interrupted`（不凭历史 PID 误杀无关系统进程），允许用户从最后一个已校验的 Checkpoint 续训。

### 2.2 GPU 互斥与资源预算
- 同一本地工作站默认采用**单活跃 GPU 任务锁**（同时仅允许一个 GPU 训练或 GPU 评估任务运行），避免在 8GB 显存（RTX 4060）上发生 OOM 互踩。
- 后台资源监控以约 2–3 秒间隔采集 `/proc` 与带超时的 `nvidia-smi`，缺失指标优雅降级为 `null` 并说明原因。

### 2.3 Checkpoint 与数据完整性
- **原子落盘**：配置文件与元数据使用临时文件 + `fsync` + `os.replace`；SQLite 开启 `WAL` 模式与外键约束。
- **Checkpoint 完整性校验**：检测到新 `.pt` 文件后等待写入稳定窗口（如 1s），计算 SHA-256，并在可用时校验张量有限性（无 `NaN`/`Inf`）；若训练指标出现 `NaN`/`Inf`，立即标记异常而非静默视为成功。

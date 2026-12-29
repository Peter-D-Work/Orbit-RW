# Blender ↔ MJCF 工具链嫁接到 Orbit-RW 的评估

日期：2026-12-28。依据：Orbit-RW `main`（`a43c13a`）与 `microduck-replica/.../lyn_duck_pg/` 的源码阅读，加两项本机 MuJoCo 小实验。
原型脚本我只读了关键部分，没有重跑它的测试，也没有在 Blender 里运行。

## 结论

可行，建议做。Phase 1 可以很小：Orbit-RW 导出工作包，Blender 改完回传一个改动包，服务端负责写回和校验。
两处需要先改 Orbit-RW 本身：模型版本只支持参数覆盖（放不下换网格），场景提取忽略 `euler`/`fromto`。

## 1. 架构契合度

### 能直接用的
| 现有能力 | 位置 | 用途 |
| --- | --- | --- |
| ZIP 导入，含路径越界、符号链接、XXE、压缩比防护 | `mjcf/package.py`、`mjcf/security.py` | 接收新模型包和改动包 |
| `MjSpec` 编译与诊断 | `mjcf/service.py` | 写回后的自检 |
| body/geom 提取，按 `contype`/`conaffinity` 判定 visual | `mjcf/scene.py` | 通用 `scene_manifest.json` 的起点 |
| 模型库、版本链、归档、审计、事件 | `models/`、`mjcf/routes.py` | 版本管理 |
| 前端 STL/OBJ 加载 | `modelStudio/Viewport.tsx` | 改完直接预览 |

### 冲突点
1. **版本模型只有参数覆盖。** `ModelRevision` 只有 `overrides`，所有版本都从模型的同一份 `original/` 重新编译。换网格或改刚体树放不进去。ADR-002 预留了 `StructuralOp` 扩展。
   - 任务、训练、评估绑定的是 `model_revision_id`。每次换壳新建一个 `RobotModel` 虽然零改动可行，但会丢掉血缘，任务要重新绑定。
   - 建议：给 `ModelRevision` 增加可选的 `source_bundle_artifact_id`（未设置时沿用模型原始包，旧哈希不变）。改动产生同一模型下的新版本。比回放 `StructuralOp` 列表简单，Blender 的改动本来就是整批结果。
2. **覆盖项和任务按名字引用。** 换件删掉有名字的 geom/site 后，旧覆盖项、任务里的观测和接触引用会悬空。写回时要做引用检查并给出清单。
3. **场景提取有现存缺陷（实测）。** `extract_scene` 读 `spec.body.quat` / `geom.quat`。用 `euler` 写的朝向在 spec 里仍是单位四元数（编译后是 `[0.707, 0, 0, 0.707]`），`fromto` 胶囊在 spec 里 pos/长度也是空的。这类模型现在在查看器里就会显示错位。manifest 不能照此构建。
   - 修法：朝向按 spec 的 alt 表达换算，或从编译后的模型读取并扣除网格居中偏移。
4. **manifest 缺字段。** 现在没有 joint、site、camera、inertial、网格 `scale`。
5. **导入上限。** 单文件 16 MB、总计 64 MB、128 个文件。duck 的 `assets/` 已有 94 个文件、26 MB。分件后容易超过 128，需要提高到约 512。

### URDF
仓库目前**不支持** URDF 导入：上传只接受 `.xml`/`.zip`。直接用 MuJoCo 编译 URDF 也不够，实测结果：
- 基座与 `world` 焊死，没有 free joint；
- `fixed` 关节的子连杆被合并掉；
- visual 几何被丢弃；
- 没有任何执行器，`mimic` 被忽略。

所以 URDF 需要单独的导入转换步骤（保留 visual 和固定连杆、补 free joint、按 effort/velocity 生成执行器草案、输出丢失项报告）。
MJCF → URDF 是有损的（执行器、site、传感器、闭链、ball 关节无法表达），建议不做。

## 2. 复用与重构边界

五个脚本约 5600 行，HD1910 特化出现得很分散（按行匹配：插件 61，打包 26，导出 18，写回 15，惯量 3）。

| 脚本 | 可抽成通用核心 | 必须变成配置或重写 |
| --- | --- | --- |
| `blender_hd1910_swap.py` | 层级重建、角色标签、变换与缩放校验、盒体代理、STL 写出、删除件识别、UNC 路径处理 | 刚体列表、默认碰撞策略、硬件件清单、面板命名；2000 行单文件应拆成包 |
| `export_hd1910_assembly.py` | manifest 结构、分组网格导出 | 固定的 walk/allcollisions 双文件；用 ElementTree 按 `class` 名判断角色，遇到 `<include>` 和 default 继承会错。改为基于 `MjSpec`，放到服务端 |
| `apply_mjcf_replacements.py` | 写回流程、运动学不变量校验、编译自检、只读源保护 | 脚掌唯一碰撞、头部碰撞上限、14 关节假设 → 规则文件 |
| `recompute_mjcf_inertia.py` | 刚体矩合并、平行轴、残差分解、惯量合法性检查 | 材质组和硬件质量表保留为每机器人配置；依赖 `trimesh`（后端目前没有），且要求网格水密 |
| `package_blender_addon.py` | 几乎全部 | 插件 ID 和名称 |

建议的规则文件 `robot_profile.json`，随模型版本存储：
```json
{
  "protected_parts": ["<mesh 名或通配>"],
  "collision_rules": [{"body": "ankle_*", "exactly": 1, "name": "{side}_foot_collision"}],
  "variants": [{"id": "walk", "root": "robot_walk.xml"}, {"id": "allcollisions", "root": "robot_allcollisions.xml"}],
  "materials": {"pla": {"density_kg_m3": 1240, "infill_factor": 0.35}},
  "hardware_mass_kg": {"<mesh 名>": 0.021}
}
```
没有规则文件时只做通用校验（能编译、关节不变、质量为正、惯量合法）。

许可证：原型代码我抽查到的文件头标注 Peter_D 版权，移植问题不大。duck 的网格是 CC BY-NC-SA，测试夹具必须用自建的简单模型。

## 3. 关键难点与风险

### 从零新建
Blender 的 Empty 树只能表达一棵树。下表是建议的支持边界。

| 内容 | 难度 | 建议 |
| --- | --- | --- |
| hinge / slide / ball / free，轴、限位 | 低 | Phase 3 首批 |
| 一个刚体多个关节（顺序有意义） | 中 | 面板里用有序列表 |
| 执行器、传感器 | 中 | 只给模板（position/motor，IMU、接触），参数留给 Orbit-RW 任务侧 |
| 闭链（`equality connect/weld`） | 高 | 用“约束对象”引用两个刚体；首版不做 |
| tendon、flex、复杂 default 级联 | 高 | 不做；导入含这些的模型时原样保留、不可编辑 |
| 碰撞 | 中 | MuJoCo 对网格碰撞取凸包，凹件要拆分或用基本体；面板应提示 |
| 自碰撞过滤（`contype`、`<exclude>`） | 中 | 给默认值（相邻刚体排除），提供可视化检查 |
| 惯量 | 中 | 网格不水密时回退到包围盒或手填质量，并在报告里标出；不要静默估算 |
| 初始姿态（HOME） | 中 | 作为包的一部分导出；相对关节观测（ORW-71）依赖它 |

“物理体检”建议项：编译通过、总质量和重心、惯量三角不等式、初始姿态穿插对数、无控制静置若干秒不发散。

### 写回方式
- XML 打补丁：保留注释和结构，diff 小；遇到 `<include>`/default 时逻辑复杂。
- `MjSpec` 重新序列化：通用；实测会丢注释（保留 `class`），文本不能无损往返。
- 建议：局部换壳用 XML 补丁（原型已有），结构性改动用 `MjSpec`。原始包始终不改。

### 跨端桥接
| 方案 | 优点 | 缺点 | 建议 |
| --- | --- | --- | --- |
| ZIP 下载 / 上传 | 不依赖路径和网络，Blender 在任何机器都行 | 手动两步 | **Phase 1** |
| 插件调本地 HTTP API | 一键推拉；WSL 镜像网络下 `127.0.0.1` 可达 | 要做版本握手和鉴权（现有 `security.py` 的要求我没有细查） | Phase 2 |
| UNC 直读 WSL 目录 | 原型已支持 | 性能和权限不稳定，绑定发行版名称 | 仅作后备 |

无论哪种方式，**写回和校验都放在服务端**。插件只产出 `replacement_spec.json` 和米制局部 STL，避免两套校验逻辑。
工作包和改动包里带 `model_revision_id` 与源哈希，服务端拒绝基于过期版本的改动。
改动包是不可信输入：沿用现有 ZIP 防护，并对 spec 里的名字和路径做白名单校验。

### 其他风险
- 原型仍在开发（惯量脚本今天还在改，整个目录未提交）。移植前应先冻结一个版本。
- Blender 3.6–4.5 兼容只能人工验证；CI 只能覆盖纯 Python 部分。
- 训练引擎实际读取哪份 MJCF（原始包加覆盖，还是 `compiled.xml`）要在 Phase 1 开始时确认，否则新版本可能不进训练。

## 4. 分阶段落地

通用核心放一个无 `bpy`、无后端依赖的包（建议 `tools/orbit_blender/`），插件和后端共用。

### Phase 1：任意 MJCF 局部换壳
1. 修 `extract_scene` 的朝向/`fromto` 缺陷，补网格 scale。
2. `ModelRevision.source_bundle_artifact_id`（含迁移、哈希兼容测试）。
3. 通用 manifest v2 与 `GET …/revisions/{id}/blender-workspace`（ZIP：manifest、网格、profile）。
4. `POST …/revisions/{id}/geometry-patch`（支持 dry-run：返回 diff、引用悬空清单、编译结果）。
5. 插件去硬编码；Model Studio 加“导出到 Blender”“导入修改包”“下载插件”。

验收：duck 换头壳、换脚底全流程通过；另一个非 duck 模型（自建夹具）同样通过。
规模：约 5 个 PR。按本次会话的实际节奏（每个 PR 含评审返工约 2–3 小时），代理运行约 10–15 小时，不含你在 Blender 里的手工验收。

### Phase 2：运动学微调与自动惯量
移动 `<body>` Empty 写回 pos/quat（关节名和数量不变）；惯量重算接入服务端并给出前后对比；插件直连 HTTP API。
注意：改运动学后，原有策略和教师不再适用，界面要明确提示。
规模：约 4 个 PR，代理运行约 8–12 小时。

### Phase 3：从零新建
插件里的刚体/关节/执行器/site 面板，导出标准机器人包，物理体检报告；URDF 导入转换（可并行独立做）。
不含闭链和 tendon。
规模：约 6–8 个 PR，代理运行约 15–25 小时。范围不确定性最大，建议 Phase 1 用过之后再细化。

## 需要你决定
1. 版本模型是否接受“版本自带资产包”（本文建议），还是做 `StructuralOp` 列表。
2. Phase 1 是否要求保留原 MJCF 的注释和结构（影响写回方式）。
3. URDF 导入是否排进当前里程碑。建议不排，避免拖住 duck 迁移（ORW-69）。

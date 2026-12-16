# Orbit Studio 设计系统

PET-62 基于 `78dce38` 更新。后续 Studio 必须从 [design](../../frontend/src/design/index.ts) 引入组件。全局入口只加载一次 orbit.css。新增语义先扩展 [tokens.css](../../frontend/src/design/tokens.css)，页面样式只处理布局和组件组合。

## 视觉变量

| 用途 | 变量与取值 | 使用规则 |
| --- | --- | --- |
| 工作面 | --ink #17171B、--plate #24252A、--key #34353C | 背景、信息行、次要操作 |
| 文本 | --paper #EDEDEE、--muted #ADAEB7 | 标签和读数优先于 ID、摘要和时间 |
| 主强调 | --lime #C0EF00 | Signal Lime 是唯一主强调色，用于主操作、焦点、当前修订及检查通过标识，搭配深色文字 |
| 辅助编码 | --mint、--blue、--violet | 分别区分模型、任务、实验，保留图标与文字 |
| 状态 | --yellow、--danger | 待配置和错误必须有文字说明 |
| 字体 | --display Michroma、--mono IBM Plex Mono | 拉丁标题与导航用宽体，正文、参数和标识符用等宽。中文使用随应用分发的 --cjk Noto Sans SC 可变字体，系统黑体作为备用 |
| 字号 | --title 23–38、--section 16、--body 15、--control 14、--caption 12 px | ID 允许换行，数值右对齐 |
| 间距 | --space-1/2/3/4/6 | 4、8、12、16、24 px，分别用于细节、控件间隙、行内边距、面板、分区 |
| 边界 | --rule、--radius、--panel-radius | 1px 只用于输入与必要边界。控件 4px、分组外角 8px，品牌标记两端圆弧 |
| 层级 | --layer-base、--layer-nav、--layer-dialog | 0、10、20。固定导航和弹窗才需要提升层级 |

## 双语排版与尺寸

字体按用途选，控件按操作选。两种语言共用栅格、点击区、选中底色与图标位置。数字、参数名和 ID 保留 IBM Plex Mono。中文标题与按钮使用实字重，禁止用描边模拟粗体。Noto Sans SC 的 woff2 文件按字符范围由浏览器加载，运行时无需请求第三方字体服务。

| 元素 | 英文 | 简体中文 | 尺寸约束 |
| --- | --- | --- | --- |
| 顶部导航 | Michroma 12px 大写 | Noto Sans SC 14px、700 | 行高 18px，最小高度 34px |
| 常规操作 | IBM Plex Mono 13–14px | 13–14px、600 | 行高 21px，最小高度 37px |
| 编辑器保存、仿真入口 | Michroma 12px | 14px、700 | 最小高度 46px |
| 辅助信息 | 数据 12px、正文 15px | 字段 13px、正文 15px | 长说明自然换行，数值与输入框对齐 |

- 紧凑的导航和行内操作使用 `ActionLabel`。英文原文与当前译文占据同一格，按英文预留宽度，辅助技术只读当前语言。图标通过 icon 属性与可见文字一起居中。占满列宽的按钮由网格控制宽度。
- 550px 及以下导航改用等分列，窄屏允许按分组重排。高密度表单先让说明换行、拆分字段组，再调整列数。不能因语言缩小点击区或裁掉操作名称。
- 亮底整行表示当前对象，右侧独立计数格只放实际数量。状态条显示结果，短读数靠右。只有可比较的同层内容才并列成卡片。只有具有真实依赖关系的数据才需要路线图。

## 页面结构与操作顺序

所有页面复用同一份 [公共样式](../../frontend/src/design/orbit.css)。用留白、底色和对齐区分区域，标题下不加横线，表单外不再套描边卡片。选中导航用白底深字和 `aria-current`，主要提交使用 Signal Lime。导航与主操作的英文使用 Michroma 大写 12px，中文 14px。焦点为独立的 2px 荧光轮廓，焦点与选中状态可以同时存在。

| 页面 | 结构 | 操作与反馈 |
| --- | --- | --- |
| 列表 | AppFrame + ws-home，左侧创建、右侧已有项目 | 名称与打开进入同一项目。重命名和归档作为次要操作，归档前确认。空态链接聚焦名称输入框 |
| 项目概览 | ws-overview 顶部一排 MetricRow，下面是任务和模型库 | 模型文件和可选名称紧邻导入。先展示可打开的修订，再展示可收起的就绪检查。任务名打开编辑器，同一行提供场景、绑定、调试入口 |
| 任务详情 | StudioHeader + TaskNav，左侧索引随滚动高亮当前分区，中间编辑，右侧固定保存与校验 | 切换工具保留项目、任务和当前修订。保存产生新修订。运行检查也会先保存，修改配置后清除旧报告。失败保留草稿 |
| 绑定与调试 | 左侧设置输入，右侧状态或单步读数 | 建议写入草稿，保存入口与状态检查放在右侧。调试会话使用返回的动作维度。换模型后清除上个会话读数 |
| 环境诊断 | 能力、主机、仿真依赖和图形环境分别分组 | CPU 和 GPU 独立说明。保留实际版本、路径、诊断信息和重新检查入口 |

## 组件约定

- `AppFrame` 用于标准页。自定义编辑页用 `StudioHeader`，全屏编辑器用 `Brand` 与 `ProjectNav`。设置由 ProjectNav 统一提供。`TaskNav` 使用现有 URL 构造函数，当前页不触发重新加载。
- `Form` 默认用于行内操作，垂直表单加 `orbit-stack`，使用本地网格组织字段。`Button` 默认 type 为 button，提交显式指定 submit。外部保存按钮用 form 属性关联表单，不能遮挡可编辑内容。
- `NumericInput` 必须有可访问的 label。检查器支持 Enter 和失焦提交。可编辑名称不能作为 React 列表项的 key，以免打字时焦点丢失。
- `DataTable` 要求表名和列名，行标题用 scope="row"，窄屏表内滚动。`Badge`、`MetricRow`、`CheckRow` 见[组件示例](../../frontend/src/design/README.md)。同组使用交替行底色，长诊断字符串可换行。
- `Feedback` 使用 loading、empty 或 error。空态给出下一步，失败时保留返回或重试路径。错误用 alert，其余用 status。请求错误传 request 属性，按当前语言显示本地说明，保留服务端技术细节。

## 界面语言

根节点的 `LanguageProvider` 默认简体中文。设置使用原生 dialog 和单选框，选择即时生效，不刷新或重挂编辑器，Esc 关闭并归还焦点。`orbit.language` 保存 `zh-CN` 或 `en`。存储不可用时只在当前文档内生效。

后续页面必须在 [messages.ts](../../frontend/src/i18n/messages.ts) 增加英文原文键和简体中文值，组件用 `useT()`。标题、按钮、标签、aria-label、提示、加载与错误说明均需双语。动态值用编号占位符，如 `t("Hide {0}", node.name)`。模型名称、关节、ID、参数键、枚举和后端诊断按原值显示。新增文案须通过占位符一致性测试。

~~~tsx
const t = useT();
<Form onSubmit={onCreate}>
  <input aria-label={t("Project name")} value={name} onChange={onNameChange} />
  <Button type="submit" variant="primary" disabled={busy || !name.trim()}>{t("Create")}</Button>
</Form>
<NumericInput label={t("Damping")} defaultValue={0.15} onBlur={onCommit} />
<Feedback kind="empty">{t("Import a model to run checks.")}</Feedback>
~~~

## 三维视口

- `--stage` 为画布底色，`--overlay` 为 90% 不透明的工作面。桌面视口占满导航和工具栏之间的区域。结构树叠在左侧，类别可折叠，眼睛按钮提供含节点名的可访问标签。仿真、检查器、历史和标识符合用右侧滚动区。底栏放图层、取景、撤销与重做、显隐和诊断。
- 模型按 MuJoCo 的 Z 轴向上显示。首次适配避开两侧面板，忽略无限地面。几何体和刚体可聚焦，其余选择可恢复整体取景。隐藏面板只改变显示，保留选择和仿真。场景编辑使用地面网格、起点和障碍物图例，预览中心向可用区域偏移。
- 760px 及以下模型画布在前，树与工具并排置于其下。900px 及以下场景预览在表单上方。850px 及以下任务详情为单列，索引可直达校验区。检查 390px 双语长文案、键盘焦点、滚动和保存动作。

## 视觉回归

运行 frontend 下的 npm run test:e2e。语言测试对同一份数据切换中英文，等待字体加载后，分别在 1440×900 和 390×844 比较按钮与导航尺寸。桌面还检查字段、分区索引与视口。窄屏检查横向溢出以及模型画布与结构树的顺序。新增工具须纳入双语对照，检查长名称、失焦、空态和错误恢复。

[PET-62 中英文实机截图](pet-62/README.md)

## 图表和遥测

横轴明确时间或步数，纵轴标注量纲。主要序列用 Signal Lime 实线，参考值用灰色虚线。缺测断开并显示缺测，不能补零。显示采样间隔、最后采样时间和数值精度。警告同时显示符号与文本。

### 组件示例 · 静态遥测

以下为合成数据，采样间隔 1 秒，无接口调用或跳转。

![关节速度与参考线](telemetry-example.svg)

## PET-62 验收

在 `frontend` 运行 `npm test`、`npm run build` 和 `CI=1 npm run test:e2e`。使用独立临时工作区。英文测试覆盖项目管理、参数覆写和 CPU 冒烟，中文测试覆盖语言持久化、模型、场景修订、绑定、调试和诊断。运行截图保存在 `frontend/test-results`，见 [PET-62](https://linear.app/peter-d-work/issue/PET-62)。四足模型来自前端 [MJCF 测试样本](../../frontend/e2e/fixtures/q4.xml)。

## PET-60 历史对照

Chromium 1440 × 900，独立临时工作区，相同 arm XML 与 shoulder 选中状态。模型库是 Overview 的实际区域。基线为 66d0def。每次运行的 ID、时间不同。

| 页面 | Before | After |
| --- | --- | --- |
| 项目 | [查看](pet-60/before/home.png) | [查看](pet-60/after/home.png) |
| Overview | [查看](pet-60/before/overview.png) | [查看](pet-60/after/overview.png) |
| 模型库 | [查看](pet-60/before/library.png) | [查看](pet-60/after/library.png) |
| Model Studio | [查看](pet-60/before/studio.png) | [查看](pet-60/after/studio.png) |

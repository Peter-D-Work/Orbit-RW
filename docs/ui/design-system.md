# Orbit Studio 设计系统

后续 Studio 必须从 [design](../../frontend/src/design/index.ts) 引入组件。全局入口只加载一次 orbit.css。新增语义先扩展 [tokens.css](../../frontend/src/design/tokens.css)，页面样式只处理布局和组件组合。

## 视觉变量

| 用途 | 变量与取值 | 使用规则 |
| --- | --- | --- |
| 工作面 | --ink #17171B、--plate #24252A、--key #34353C | 背景、信息行、次要操作 |
| 文本 | --paper #EDEDEE、--muted #ADAEB7 | 标签和读数优先于 ID、摘要和时间 |
| 主强调 | --lime #C0EF00 | Signal Lime 是唯一主强调色，用于主操作、焦点、当前修订及检查通过标识，搭配深色文字 |
| 辅助编码 | --mint、--blue、--violet | 分别区分模型、任务、实验，保留图标与文字 |
| 状态 | --yellow、--danger | 待配置和错误必须有文字说明 |
| 字体 | --display Michroma、--mono IBM Plex Mono | 宽体标题，等宽正文、参数和标识符，字体随前端构建 |
| 字号 | --title 23–38、--section 16、--body 15、--control 14、--caption 12 px | ID 允许换行，数值右对齐 |
| 间距 | --space-1/2/3/4/6 | 4、8、12、16、24 px，分别用于细节、控件间隙、行内边距、面板、分区 |
| 边界 | --rule、--radius、--panel-radius | 1px 实线、控件 4px、分组外角 8px |
| 层级 | --layer-base、--layer-nav、--layer-dialog | 0、10、20。固定导航和弹窗才需要提升层级 |

## 组件约定

- AppFrame 包含 Brand 与 ProjectNav。项目列表为根入口。编辑器读取场景中的 project_id 返回当前项目，保留原有修订 URL。
- Form 使用原生提交语义。Button 默认 type 为 button，提交需显式指定 submit。用 disabled 阻止重复操作，禁用态使用灰色和边框。
- NumericInput 需要可访问的 label。提交与校验由 Inspector 处理，保留 Enter 和失焦提交行为。
- DataTable 要求表名和列名，行标题使用 scope="row"。窄屏在表内滚动。Badge、MetricRow、CheckRow 的用法见[组件示例](../../frontend/src/design/README.md)。
- Feedback 使用 loading、empty 或 error。加载期间显示进度，空态提供下一步，失败时保留返回路径。错误使用 alert，其余使用 status。

~~~tsx
<Form onSubmit={onCreate}>
  <input aria-label="Project name" value={name} onChange={onNameChange} />
  <Button type="submit" variant="primary" disabled={busy || !name.trim()}>Create</Button>
</Form>
<NumericInput label="Damping" defaultValue={0.15} onBlur={onCommit} />
<Feedback kind="empty">Choose a model to begin.</Feedback>
~~~

## 三维视口

机器人占中央可伸缩区域，结构树、检查器、版本和诊断位于矩形工程面板。选择使用白底和荧光边条，焦点框独立可见。禁止装饰性 HUD、浮动营销内容和遮挡模型的状态条。宽度不超过 1050px 时右栏上下排列，760px 以下视口移至顶部，树和参数并排。显隐、拾取、变换和参数提交由现有模块负责。

## 图表和遥测

横轴明确时间或步数，纵轴标注量纲。主要序列用 Signal Lime 实线，参考值用灰色虚线。缺测断开并显示缺测，不能补零。显示采样间隔、最后采样时间和数值精度。警告同时显示符号与文本。

### 组件示例 · 静态遥测

以下为合成数据，采样间隔 1 秒，无接口调用或跳转。

![关节速度与参考线](telemetry-example.svg)

## 实测对照

Chromium 1440 × 900，独立临时工作区，相同 arm XML 与 shoulder 选中状态。模型库是 Overview 的实际区域。基线为 66d0def。每次运行的 ID、时间不同。

| 页面 | Before | After |
| --- | --- | --- |
| 项目 | [查看](pet-60/before/home.png) | [查看](pet-60/after/home.png) |
| Overview | [查看](pet-60/before/overview.png) | [查看](pet-60/after/overview.png) |
| 模型库 | [查看](pet-60/before/library.png) | [查看](pet-60/after/library.png) |
| Model Studio | [查看](pet-60/before/studio.png) | [查看](pet-60/after/studio.png) |

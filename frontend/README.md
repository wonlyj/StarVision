# StarVision 前端

独立的 React + TypeScript 前端，复刻 StarVision 的两个运行状态：

- `/`：未处理任务 / 新建遥感任务
- `/tasks/:taskId`：任务执行中

## 视觉素材来源

`public/local-assets/` 是用户本地素材目录 `C:\Users\密码1234\Desktop\挑战杯\前端设计图纸\首页图标` 的项目内副本。品牌、卫星横幅、等高线、地球背景、上传区域、证据插图和功能图标均从该本地目录复制：不从网络检索、不使用 Figma 导出图、也不使用整张设计稿作为页面贴图。

原始素材文件不会被修改。页面的顶部栏、左侧导航、三栏布局、卡片、按钮、输入区、任务时间线与证据面板均由 React/HTML/CSS 组件构成；独立的遥感卫星图、等高线纹理、右侧地球背景与证据插图作为位图素材嵌入，因此仍可输入、缩放、键盘聚焦并根据后端状态更新。

## 首页交互

- 可从左侧场景入口或首页能力卡选择变化分析、目标计数和影像问答；“新建遥感任务”会重置任务类型、指令、已选影像与结果。
- 变化分析必须按“前时相、后时相”的顺序提供两张时间证据，可一次选择两张影像，也可分别点击两个上传槽位依次上传；目标计数与影像问答各使用一张输入影像。
- 顶部“资源舱”可打开资源状态面板，显示当前任务、已选影像数量和模型接入状态。
- 当前直接连通的真实模型仅为 `image_captioning`、`change_captioning`、`change_detection`；`visual_qa`、`visual_grounding`、`object_counting` 的界面与结果展示契约已预留，但仍等待模型端点接入。

## 后端对接

| 前端操作 | 后端接口 | 状态 |
| --- | --- | --- |
| 发送自然语言任务 | `POST /api/v1/conversations/{conversation_id}/messages` | 已实现 |
| 获取任务快照 | `GET /api/v1/tasks/{task_id}` | 已实现 |
| 接收任务事件 | `GET /api/v1/tasks/{task_id}/events` | 已实现，`fetch` 解析 SSE 并携带 `X-Session-ID` |
| 停止任务 | `POST /api/v1/tasks/{task_id}/cancel` | 已实现 |
| 场景快捷入口 | 写入预置自然语言指令 | 已实现 |
| 选择本地文件 | 本地选取并展示名称 | 已实现；后端暂未提供影像上传接口 |

所有 API 请求均带后端要求的 `X-Session-ID`；`client_request_id` 由浏览器生成 UUID，避免重试导致重复建任务。

## 本地启动

```powershell
Copy-Item .env.example .env.local
npm install
npm run dev
```

开发服务将 `/api` 代理至 `VITE_API_PROXY_TARGET`（默认 `http://127.0.0.1:8000`）。如需真实任务联调，另启后端 API 和 Worker：

```powershell
python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
python -m backend.worker.main
```

## 验证

```powershell
npm test
npm run build
```

## 本地任务联调

首页会先将影像上传至 `POST /api/v1/assets`，再通过显式模块执行接口或
`POST /api/v1/conversations/{conversation_id}/messages` 创建异步任务，并跳转至任务页。
任务页面以 `GET /api/v1/tasks/{task_id}` 快照和 SSE 事件流更新状态；模型权重由后端
配置及 Worker 负责加载，前端不再直连任何模型测试接口。

## 结果工作台与八类任务展示

上传文件后，右侧“影像与证据”会立即显示原始单景影像；选择两张文件时会按“前时相 / 后时相”并排展示。提交成功后，模型结论会出现在中间任务栏，底部输入框保留为后续补充或追问入口，不再把模型结果渲染在聊天框下方。

结果展示层已兼容八类遥感任务的标准 `ModuleResult` 字段：

- `change_detection`：文本、指标与变化掩膜；掩膜叠加在右侧影像上。
- `change_captioning`：双时相影像与变化描述文本。
- `image_captioning`：单景影像与描述文本。
- `visual_qa`：问题、回答与可回答性标记。
- `visual_grounding`：文本与归一化框/点标注；双时相返回应携带 `imageIndex` 指明标注属于前图还是后图。
- `object_counting`：目标数量指标与归一化框/点标注；双时相返回应携带 `imageIndex`。
- `scene_classification`：场景标签、置信度与 Top-K 候选。
- `semantic_segmentation`：语义分割掩膜、类别像素统计与占比。

所有模块均通过后端统一的异步任务契约返回 `module_name`、`status`、`summary`、`data` 与 `artifacts`。前端仅显示后端返回的文字、指标、标注与受控产物，不会伪造这些结果。

浏览器通常不能直接解码 GeoTIFF/TIFF。此类文件仍可提交给后端模型；若浏览器预览失败，右栏会保留文件名并明确提示，而不会显示误导性的空白影像。

## 目录

```text
frontend/
├─ public/local-assets/  # 从“前端设计图纸/首页图标”复制的独立素材
├─ src/components/       # DOM 页面结构和交互组件
├─ src/lib/              # REST / SSE 后端契约客户端
├─ README.md
└─ 待完成接口与联调事项.md
```

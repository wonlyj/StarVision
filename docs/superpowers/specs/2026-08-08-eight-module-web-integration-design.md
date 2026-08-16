# 八模块前后端联调设计

## 目标

将 StarVision 前端从旧的三模块 `/api/v1/model-test/infer` 直连，迁移至当前后端 v1 的受控资产、异步任务和 SSE 协议；同时覆盖八个已登记模块，保持现有首页、影像证据栏和结果工作台的视觉结构。

## 入口设计

系统提供两条互补路径。

1. **自动编排**：用户输入自然语言并点击“自动选择模型”后，前端上传影像资产，再调用 `POST /api/v1/conversations/{conversation_id}/messages`。后端 Orchestrator 根据指令规划单模块或组合任务。
2. **显式模块执行**：用户在任务编辑区选择八个模块之一，前端依据 `GET /api/v1/modules` 返回的能力目录生成必填参数输入，并调用 `POST /api/v1/modules/{module_name}/executions`。这用于可确定模块的任务，避免目标类型、指代表达等参数被自然语言误解。

现有“变化分析、视觉问答、目标计数”快捷入口保留，分别预选变化类、视觉问答、目标计数任务。其余模块通过同一模块选择控件进入：影像描述、视觉定位、场景分类、语义分割。变化类可以选择“变化描述”或“变化检测”。

## 前端数据流

1. 应用启动时创建或恢复 Session：`POST /api/v1/sessions`；随后创建当前 Conversation：`POST /api/v1/conversations`。
2. 用户选择每张影像后，前端本地预览仍直接使用 `URL.createObjectURL`；提交时才将文件逐张上传至 `POST /api/v1/assets`，获得 `asset_id` 和安全 `preview_url`。
3. 前端根据任务模式将资产标为 `image`，或双时相的 `image_t1`、`image_t2`。
4. 显式模式提交 `assets`、动态参数和 `client_request_id`；自动模式提交自然语言、资产和 `client_request_id`。
5. 收到 `202 Accepted` 后，前端用 `GET /api/v1/tasks/{task_id}` 获取快照，并连接 `GET /api/v1/tasks/{task_id}/events`。断线时携带最近 `Last-Event-ID` 重连；终态以快照为准。
6. 结果区将后端 `result.results` 中的标准化模块结果渲染为文字、数值、Top-K、框/点标注或 Artifact 图片。Artifact 一律通过授权后的 `/api/v1/artifacts/{artifact_id}/content` 读取，不暴露服务器路径和 Base64。

## 八模块参数与结果映射

| 模块 | 影像 | 显式参数 | 前端结果 |
| --- | --- | --- | --- |
| `change_detection` | 双时相 | 阈值、是否返回掩膜 | 变化摘要、掩膜 Artifact、对象数据 |
| `change_captioning` | 双时相 | 语言、详细程度 | 变化描述文本 |
| `image_captioning` | 单景 | 语言、描述风格 | 影像描述文本 |
| `visual_qa` | 单景 | 问题、问题类型、语言 | 回答、置信度/拒答状态 |
| `visual_grounding` | 单景 | 指代表达 | 原图上的 bbox 或点标注 |
| `object_counting` | 单景 | 目标类型、区域、计数模式 | 数量、置信度、检测细节 |
| `scene_classification` | 单景 | Top-K | 主类别、置信度、候选类别 |
| `semantic_segmentation` | 单景 | 无 | 分割掩膜 Artifact、类别统计 |

## 组件边界

- `frontend/src/lib/api.ts`：v1 HTTP、Session、Conversation、Asset、任务与 SSE 客户端；不包含组件状态。
- `frontend/src/lib/module-contract.ts`：八模块能力、参数默认值、资产角色和结果适配类型。
- `frontend/src/lib/task-state.ts`：任务状态、终态判定、SSE 事件到快照的状态归并。
- `frontend/src/components/HomeArtboard.tsx`：本地上传槽、任务模式、参数表单、提交与状态切换。
- `frontend/src/components/EvidencePreview.tsx`：本地预览、安全预览 URL、框/点/掩膜叠加层。
- `frontend/src/components/ResultWorkbench.tsx`：以标准化 `ModuleResult` 渲染八类结果，不依赖旧 `ModelTestResult`。

## 错误与降级

- 上传、参数校验、限流、队列已满、Worker 未就绪、任务失败、SSE 中断均显示后端 `ErrorEnvelope.message`，不显示内部路径或堆栈。
- `image_captioning` 适配器已从交付目录复制到 `modules/image_captioning/weights/lora_adapter`；启动前仍调用真实 Worker 的注册校验，缺失任一权重只禁用对应模块，不误路由到其他模型。
- 前端开发联调可以运行 Fake Worker；真实权重验收仅在 `--mode real` Worker 下进行。

## 验收

- 可通过前端上传单景或双时相影像，形成正确的 `asset_id` 与角色。
- 八模块均可在显式模式提交、收到 `202`、通过 SSE 到达终态并展示结果或受控错误。
- 自动编排入口不绕过异步任务协议。
- 任务取消、重试与浏览器刷新后的快照恢复不重复执行同一 `client_request_id`。
- 旧 `/api/v1/model-test/infer` 不再是前端生产调用路径。

# StarVision 前端状态与结果 DTO 附录

> 范围：仅覆盖 Figma 中的“首页（未工作）”和“任务执行中（工作状态）”两张页面。
>
> 目的：冻结前端展示所需的数据语义，区分**当前 API 已实现字段**与**后端待补字段**。前端不得把静态设计数值当作后端事实。

## 1. 对接原则

1. 浏览器只访问 `/api/v1` 与 SSE；不读取本机绝对路径，不直接加载模型。
2. 任务创建、取消和重试使用 REST；任务进度、步骤和结果状态使用 SSE 增量事件，页面刷新后以任务快照校正。
3. `task_id` 是 Web 任务 ID；计划内部的步骤使用 `step_id`，不得混用。
4. 所有时间使用 ISO 8601 UTC 字符串；浏览器负责按本地时区格式化。
5. 所有影像、掩膜、缩略图和导出文件均以受控 `asset_id` / `artifact_id` / URL 表示，不把 base64 或本机文件路径放入任务快照。

## 2. 实现状态总览

| 能力 | 首页 | 执行页 | 当前状态 |
|---|---|---|---|
| 创建自然语言任务 | 指令输入、发送任务 | 任务标题与编号 | 已实现基础版本 |
| 双时相角色 | 上传 1–2 张影像 | 前/后时相证据槽 | 请求角色已实现；上传服务待补 |
| 任务快照 | 最近任务入口 | 标题、阶段、终态 | 已实现基础版本 |
| SSE 事件流 | 服务状态 | 时间线、步骤、进度 | 已实现基础事件与续传；步骤事件待补 |
| 取消任务 | — | 停止任务 | 已实现请求取消；真实 Worker 协作取消待补 |
| 模型自动路由 | 自动选择模型 | 执行信息 | 编排器有能力；Web Worker 桥接待补 |
| 掩膜、框、双时相证据 | 证据说明 | 并排/叠加/变化掩膜 | 产物存储与读取待补 |
| 会话列表、资源舱 | 最近对话、资源舱 | SSE/运行信息 | 待补 |

## 3. 首页 DTO 与交互约定

### 3.1 资产上传（待实现）

首页的“上传影像 / 选择文件”必须先完成上传，再创建任务。建议接口：

```http
POST /api/v1/assets
Content-Type: multipart/form-data
X-Session-ID: <session-id>
```

```json
{
  "asset_id": "ast_01J...",
  "media_type": "image/tiff",
  "original_name": "before_2025-03.tif",
  "byte_size": 18273452,
  "sha256": "...",
  "preview_url": "/api/v1/assets/ast_01J.../preview",
  "width": 4096,
  "height": 4096
}
```

前端规则：

- 单图任务提交 `image`；双时相任务按用户选择顺序提交 `image_t1`、`image_t2`。
- “双时相变化分析”未拥有两张有效资产时，发送按钮禁用并说明原因。
- GeoTIFF、PNG、JPG 的支持范围、最大字节数、最大像素、预览失败提示必须由上传接口返回的错误码驱动。
- 当前后端尚无该接口；联调期间只能使用后端预置的测试 `asset_id`，不得把浏览器本机路径传给消息接口。

### 3.2 创建任务（当前已实现）

```http
POST /api/v1/conversations/{conversation_id}/messages
X-Session-ID: <session-id>
Content-Type: application/json
```

```json
{
  "content": "比较这两张港区影像，标出新增建筑并说明主要变化。",
  "assets": [
    {"asset_id": "ast_before", "role": "image_t1"},
    {"asset_id": "ast_after", "role": "image_t2"}
  ],
  "client_request_id": "uuid-v4-per-click"
}
```

```json
{
  "task_id": "tsk_...",
  "state": "queued",
  "snapshot_url": "/api/v1/tasks/tsk_...",
  "events_url": "/api/v1/tasks/tsk_.../events"
}
```

前端必须为每次首次点击发送生成稳定的 `client_request_id`；网络重试复用同一个值，用户修改指令后再生成新值。

### 3.3 场景快捷入口

| Figma 入口 | 预填指令/资产规则 | 模块映射 |
|---|---|---|
| 双时相变化分析 | 强制 `image_t1 + image_t2` | `change_detection`，必要时后接 `change_captioning` |
| 目标定位与计数 | 单图；目标描述写入 `content` | `visual_grounding` + `object_counting` |
| 影像问答 | 单图；问题写入 `content` | `visual_qa` |

“自动选择模型”在前端只表示“允许 Agent 路由”，不发送模型绝对路径、权重名或 CUDA 设备参数。若以后允许人工选择，应增加可选 `routing_hint`，并由后端验证。

### 3.4 最近对话与服务状态（待实现）

建议会话摘要 DTO：

```json
{
  "conversation_id": "conv_...",
  "title": "港区变化检测",
  "last_message_at": "2026-07-24T08:12:00Z",
  "latest_task": {"task_id": "tsk_...", "state": "running"}
}
```

首页“服务已连接”不得只依据浏览器是否能打开页面。建议显示优先级：`ready` > `degraded` > `offline`，数据来自 `/health/ready` 与未来的 `/system/runtime`。当前 `/health/ready` 在没有 Worker 心跳时会返回 `not_ready`，因此不得显示为“模型已就绪”。

## 4. 任务快照 DTO

### 4.1 当前 API 快照（已实现）

```json
{
  "task_id": "tsk_...",
  "conversation_id": "conv_...",
  "content": "...",
  "assets": [{"asset_id": "ast_before", "role": "image_t1"}],
  "state": "running",
  "stage": "step_running",
  "cancel_requested": false,
  "created_at": "2026-07-24T08:12:00Z",
  "updated_at": "2026-07-24T08:12:03Z",
  "result": null
}
```

### 4.2 执行页扩展快照（后端待补）

```json
{
  "task_id": "tsk_...",
  "state": "running",
  "stage": "step_running",
  "progress": {
    "percent": 68,
    "estimated_remaining_seconds": 18,
    "queue_position": null
  },
  "steps": [
    {
      "step_id": "step_04",
      "tool_name": "change_detection",
      "label": "执行变化检测",
      "status": "running",
      "started_at": "2026-07-24T08:12:04Z",
      "ended_at": null,
      "duration_ms": null,
      "detail": "GPU Worker 正在生成变化掩膜"
    }
  ],
  "runtime": {
    "worker_id": "gpu-0",
    "device": "cuda:0",
    "model_module": "change_detection",
    "execution_mode": "real"
  },
  "result": null
}
```

说明：Figma 中的 `68%`、`预计剩余 18 秒`、`GPU Worker`、`change_detection` 都必须从本 DTO 驱动；没有字段时显示 `—` 或“暂不可估计”，不得硬编码成事实。

## 5. 状态与阶段映射

### 5.1 任务主状态

| 后端 `state` | 首页/执行页表现 | 用户可执行操作 |
|---|---|---|
| `accepted` | 已接收，准备校验 | 等待 |
| `validating` | 校验影像与参数 | 可取消 |
| `queued` | 正在排队 | 可取消 |
| `running` | 正在执行任务 | 请求停止 |
| `cancel_requested` | 正在停止，等待安全检查点 | 禁止重复停止 |
| `completed` | 已完成 | 查看结果、创建后续任务、重试 |
| `partial` | 部分完成 | 查看可用证据、重试 |
| `failed` / `rejected` | 失败/无法执行 | 查看可恢复原因、重试或修改指令 |
| `cancelled` | 已取消 | 查看已保留证据、重试 |
| `interrupted` | Worker 异常中断 | 重新获取快照后重试 |

### 5.2 阶段与时间线

建议 `stage` 值：

```text
received → validating → intent_parsing → planning → queued
→ runtime_preparing → adapter_switching → step_running
→ postprocessing → composing → completed | partial | failed | cancelled
```

Figma 时间线映射：

| UI 标签 | 后端来源 |
|---|---|
| 接收任务 | `stage=received` |
| 校验影像与参数 | `stage=validating` |
| 解析意图并生成执行计划 | `stage=intent_parsing` 或 `planning` |
| 执行变化检测 | 当前 `step.status=running` 且 `tool_name=change_detection` |
| 生成变化描述 | `step.tool_name=change_captioning` |
| 整理结果与证据 | `stage=postprocessing` 或 `composing` |

当前基础后端实际会产生 `task_received`、`task_queued`、`task_started`、`task_completed`、`task_failed` 等基础事件；步骤、百分比、ETA 与计划细节属于待补能力。

## 6. SSE 事件 DTO

### 6.1 公共事件封套

```json
{
  "schema_version": 1,
  "event_id": 12,
  "task_id": "tsk_...",
  "type": "step_updated",
  "timestamp": "2026-07-24T08:12:06Z",
  "state": "running",
  "stage": "step_running"
}
```

浏览器应使用 `Last-Event-ID` 重连；连接恢复后先消费缺失事件，再以 `GET /tasks/{task_id}` 的权威快照校正页面。

### 6.2 建议事件类型

| 事件 | 必填增量字段 | 页面动作 |
|---|---|---|
| `task_received` | `state`, `stage` | 创建时间线首项 |
| `task_queued` | `state`, `stage`, `queue_position?` | 显示排队状态 |
| `task_started` | `state`, `stage`, `worker_id?` | 切换为执行中 |
| `stage_changed` | `stage`, `label`, `detail?`, `progress?` | 更新当前步骤提示 |
| `step_updated` | `step`, `progress?` | 更新时间线节点和百分比 |
| `artifact_ready` | `artifact` | 刷新右侧证据区 |
| `task_cancel_requested` | `state=cancel_requested` | 显示“正在停止” |
| `task_completed` / `task_partial` | `result_summary`, `artifact_ids?` | 固化结果并关闭事件流 |
| `task_failed` | `error_code`, `message`, `recoverable` | 显示可恢复错误 |
| `task_cancelled` / `task_interrupted` | `state` | 关闭事件流，提供下一步操作 |

SSE 仅发送事实状态、用户可读标签和安全摘要；禁止传递完整 Prompt、隐式推理、权重绝对路径或敏感堆栈。

## 7. 证据与结果 DTO（待实现）

```json
{
  "result_summary": {
    "status": "success",
    "answer": "港区东北侧发现新增建筑和泊位变化。"
  },
  "comparison": {
    "mode": "side_by_side",
    "before": {"asset_id": "ast_before", "preview_url": "/..."},
    "after": {"asset_id": "ast_after", "preview_url": "/..."},
    "alignment": {"crs": "EPSG:4326", "is_registered": true}
  },
  "artifacts": [
    {
      "artifact_id": "art_mask_...",
      "kind": "change_mask",
      "preview_url": "/api/v1/artifacts/art_mask_.../preview",
      "download_url": "/api/v1/artifacts/art_mask_...",
      "width": 4096,
      "height": 4096
    }
  ],
  "metrics": {
    "detected_count": 17,
    "total_count": 24,
    "threshold": 0.45,
    "unit": "object"
  }
}
```

右侧标签页约定：

- **并排对比**：使用 `comparison.before/after.preview_url`。
- **叠加视图**：需要同坐标系影像和前端可控的 `opacity`；不满足 `is_registered=true` 时禁用。
- **变化掩膜**：显示 `kind=change_mask` 的 artifact；没有产物时显示空态而非旧结果。
- **变化框/目标框**：统一使用图像像素坐标 `x,y,width,height`，并包含 `image_width`、`image_height`、`label`、`score`。

## 8. 运行信息与资源舱 DTO（待实现）

```json
{
  "api": {"status": "ready"},
  "worker": {"status": "running", "worker_id": "gpu-0", "last_seen_at": "..."},
  "queue": {"pending_count": 1, "running_task_id": "tsk_..."},
  "runtime": {"device": "cuda:0", "precision": "bf16", "base_model_loaded": true},
  "modules": [
    {"name": "change_detection", "enabled": true, "acceptance_status": "verified"}
  ]
}
```

UI 规则：

- `execution_mode=mock` 必须显著标注“模拟结果”；不能以“真实任务”呈现。
- `worker.status` 不可用时，顶部状态显示“服务降级”，而非“服务已连接”。
- 资源舱数据只读，推荐 5–15 秒轮询；任务进度仍以单任务 SSE 为准。

## 9. 错误、空态与降级规则

| 场景 | 前端表现 |
|---|---|
| 上传失败 | 保留本地文件名与错误原因；不生成任务 |
| SSE 断线 | 显示“连接中断，正在恢复”；不可把任务标为失败 |
| 快照与事件冲突 | 以最新 `updated_at` 的权威快照为准 |
| 无进度百分比/ETA | 展示阶段和运行时长；百分比显示 `—` |
| 无证据产物 | 显示“结果生成后将在此展示”，不显示伪变化框 |
| 取消已请求 | 禁用停止按钮；等待 `cancelled` 或其他终态 |
| 模块失败但有部分结果 | 使用 `partial`，保留可用 artifact 并说明未完成步骤 |
| 任务终态 | 关闭 SSE；提供“查看结果 / 新建后续任务 / 重试” |

## 10. 实施优先级

1. **P0：可联调闭环**：资产上传、创建任务、快照、SSE、取消、统一错误码。
2. **P1：执行页真实化**：步骤事件、`progress.percent`、运行信息、协作式取消令牌。
3. **P2：证据与工作台完整化**：artifact 服务、对比/叠加/掩膜、会话列表、资源舱与重试。

## 11. 代码与文档依据

- 当前创建/快照/取消/SSE：`backend/api/app.py`。
- 当前请求与快照字段：`backend/api/schemas.py`。
- 当前状态、事件和队列迁移：`backend/domain/models.py`、`backend/infrastructure/sqlite_store.py`。
- 当前未实现上传、真实 Worker、产物服务与运行时健康：`backend/README.md`。
- 目标接口与阶段语义：`frontend-prd/StarVision_前端产品需求文档_PRD.md`、`StarVision_后端设计指南(1).md`。

# StarVision 前端状态与结果合同

> 状态日期：2026-08-17
> 范围：记录当前已经实现的浏览器状态、任务结果和 Artifact 消费边界。HTTP 字段以
> `backend/openapi-v1.json` 为唯一版本化事实源；本文件不复制完整 OpenAPI Schema。

## 1. 当前实现状态

| 能力 | 当前实现 | 事实源 |
| --- | --- | --- |
| Session | 优先恢复 HttpOnly Cookie Session，仅在 401/404 时创建 | Session v1 API |
| Conversation | 创建、恢复当前 Conversation，并在当前 Session 中读取任务历史 | Conversation/Task API |
| Asset | 浏览器上传受控图像；本地 Object URL 仅用于上传前即时预览 | Asset API |
| 自动路由 | 自然语言、1–2 张图像和 `response_language` 交给后端 Agent 路由 | Message API |
| 显式模块 | 八模块公开参数由前端合同校验后提交 | Module execution API |
| Task | 快照、取消、终态回读、失败安全消息和刷新恢复 | Task API |
| SSE | 使用递增事件 ID 和 `Last-Event-ID`；终态后关闭并回读快照 | Task events API |
| Artifact | 读取受 Session 保护的结果文件；不接受服务器路径、任意 URL 或 Base64 | Artifact API |
| 资源舱 | 展示模块状态、当前 Session 任务和可验证证据 | Modules/Task/Asset API |
| Readiness | 顶部状态来自 `/api/v1/health/ready`，不使用固定成功文案 | Health API |

## 2. 页面状态

前端保持单页 pathname `/`，在同一个工作台内切换以下状态：

1. **编辑态**：选择自动路由或显式模块、上传证据、填写公开参数。
2. **提交/运行态**：展示后端任务主状态和安全阶段文本，不伪造百分比或 ETA。
3. **终态**：根据权威快照显示成功、部分成功、失败、取消或中断结果。
4. **恢复态**：刷新后选择当前 Session 最近的非终态任务，重新获取快照并连接 SSE。

任务主状态、阶段和事件枚举不得从 Figma 文案反推，必须使用 OpenAPI DTO 与
`frontend/src/lib/task-state.ts` 的映射。没有后端事实字段时显示中性文案或 `—`。

## 3. 输入与模块映射

- 自动路由只提交用户自然语言和证据角色，不在浏览器猜测模块。
- 单图证据使用公开 `image` 语义；双时相证据明确区分 `image_t1` 和 `image_t2`。
- 显式模块公开参数以 `docs/api-request-mapping.md` 和 `/api/v1/modules` 为准。
- `question_type`、`counting_mode`、`return_mask_image` 等内部模块字段不得由 Web 前端发送。
- 每次首次提交生成新的 `client_request_id`；同一网络重试必须复用该值。

## 4. 结果合同

前端只消费任务步骤中的标准 `ModuleResult`：

```json
{
  "module_name": "semantic_segmentation",
  "status": "success",
  "summary": "...",
  "data": {},
  "artifacts": [
    {
      "artifact_id": "artifact-id",
      "kind": "segmentation_overlay",
      "media_type": "image/png",
      "download_url": "/api/v1/artifacts/artifact-id/content"
    }
  ]
}
```

主要可视化 Artifact：

| 模块 | 展示 Artifact | 浏览器职责 |
| --- | --- | --- |
| `visual_grounding` | `grounding_overlay` | 直接显示后端带框原图，不重绘 bbox |
| `object_counting` | `counting_overlay` | 直接显示后端带框原图，结构化数量只用于解释 |
| `semantic_segmentation` | `segmentation_overlay`，可选 `segmentation_preview` | 直接显示彩色结果；索引 mask 仅用于下载/机器处理 |
| `change_detection` | `change_mask` | 与双时相输入对照展示，保持独立合同 |

相对 `download_url` 必须基于配置的 API Origin 解析。开发 Header 模式只允许配置 API Origin
下的 Asset 预览与 Artifact 内容路径；来源切换或组件卸载必须中止请求并释放 Blob URL。

## 5. 结果来源与错误

- 只有 `result.mock === true` 可以标记为模拟结果；其他值使用中性“模型结果”。
- 失败消息读取 `snapshot.result.message`，不得读取 OpenAPI 中不存在的顶层错误对象。
- Fake Worker 只证明浏览器—API—任务—SSE—Artifact 闭环，不证明模型质量或生产就绪。
- SSE 断线不是任务失败；前端先尝试续连，再以权威快照校正。
- 任务取消请求与最终 `cancelled` 必须区分。

## 6. 尚未产品化的字段

当前合同没有承诺以下能力，前端不得伪造：

- 精确进度百分比、ETA、队列位置和逐步骤 GPU 耗时；
- 跨 Session 的全局资产库、全文检索和产品化分页；
- 明确的后续追问任务语义；
- 受控 `real` 执行来源标志、显存用量和模型加载阶段；
- 配准 CRS、可验证的前端可调透明度叠加。

如果后续增加这些字段，必须先更新后端 Schema、OpenAPI 快照和合同测试，再由前端消费。

## 7. 发布验收边界

当前自动化测试和 Fake Worker 浏览器闭环已经完成。发布前仍须执行：

1. 最终 CUDA/基座/八模块权重下的逐模块浏览器到 Real Worker E2E；
2. 受控输入、任务 ID、结果快照、Artifact、代码身份、设备和耗时留证；
3. HTTPS、Secure Cookie、Origin/Host、反向代理和 SSE 透传验证；
4. 系统级冷启动、延迟、峰值显存、存储增长和发布包大小测量。

## 8. 相关事实源

- `backend/openapi-v1.json`
- `docs/api-request-mapping.md`
- `docs/runtime-visualization-and-color-filtering.md`
- `frontend/README.md`
- `frontend/联调指南.md`
- `frontend/src/lib/api.ts`
- `frontend/src/lib/task-state.ts`
- `frontend/src/lib/result-presentation.ts`

本文件替代 2026-07 阶段“上传、真实 Worker、Artifact 和资源舱待实现”的历史草案；历史内容
仍可通过 Git 记录和 `docs/superpowers/specs/` 追溯，不再作为当前状态入口。

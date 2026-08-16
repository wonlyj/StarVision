# PR #46/#47 前端契约对齐设计

## 目标

前端以 `backend/openapi-v1.json` 和 `docs/api-request-mapping.md` 为事实合同，适配 PR #46、PR #47 的公开请求参数、输出语言和可视化 Artifact。所有实现仅发生在 `codex/frontend` 分支；本设计不修改 `backend/`、`modules/` 或 `orchestrator/`。

## 请求合同

- `change_detection` 只公开 `confidence_threshold`，不再发送 `return_mask_image`。
- `visual_qa` 从自然语言生成 `question`，可发送 `language`，不再发送 `question_type`。
- `object_counting` 必填 `object_type`，可发送 `region`；不再发送 `counting_mode`。中文目标类型原样交给后端归一化。
- `scene_classification.top_k` 默认值为 `1`。
- 自动路由请求增加 `response_language: auto|zh|en`，默认 `auto`。

## 结果合同

`ModuleResult.artifacts[]` 直接保留后端的 `download_url`。前端只允许当前 API Origin 下 `/api/v1/artifacts/{id}/content` 形式的受控 URL。

- `visual_grounding`：显示 `grounding_overlay`。
- `object_counting`：显示 `counting_overlay`。
- `semantic_segmentation`：输入图与 `segmentation_overlay` 并排；`segmentation_preview` 可作为结构化结果中的附属产物，`segmentation_mask` 不作为普通预览。
- 上述三个模块不使用 `bbox`、`detection_details`、`annotations` 或掩膜数据在浏览器重绘框/点/分割层。
- `change_detection` 保留现有 `change_mask` 叠加及变化区域标注逻辑。

## 组件边界

- `module-contract.ts` 负责公开表单字段和默认值。
- `api.ts` 负责序列化 `response_language` 和后端 DTO。
- `result-presentation.ts` 负责按 Artifact kind 选择后端结果图 URL，并只为变化检测保留可绘制标注。
- `EvidencePreview.tsx` 负责保持输入影像不变，并为定位、计数、语义分割显示独立的后端结果图。

## 验收

1. 三个已退出 Web API 的参数不再出现在提交 JSON。
2. 自动路由请求包含 `response_language`。
3. 三个视觉模块使用 Artifact `download_url`，不出现浏览器框/点/掩膜重绘层。
4. 语义分割保持输入/输出并排，变化检测现有叠加行为不回归。
5. 前端聚焦测试、全量测试和生产构建通过；`backend/` 无本轮未提交修改。

# 运行时可视化与颜色条件设计

本文记录 2026-08 的三个用户可见运行时增强。模块 JSON Schema 是字段事实源，Web 前端以
`backend/openapi-v1.json` 和 `/api/v1/modules` 返回的能力目录为准。

## 语义分割

`mask_png_base64` 继续保存 0–5 的无损类别索引，供评测和机器处理使用。类别值很小，不能直接
作为普通灰度预览，否则看起来近似全黑。

模块同时生成：

- `preview_png_base64`：使用 ISPRS Potsdam 六类标准调色板的 RGB PNG；
- `overlay_png_base64`：将彩色结果以 45% 不透明度叠加到原图。

Worker 分别将三者外置为 `segmentation_mask`、`segmentation_preview` 和
`segmentation_overlay` Artifact。彩色产物只用于展示，不得代替类别索引掩膜参与指标计算。

## 目标计数

### 嵌套框抑制

冻结检测器原有 IoU NMS 之后增加部署后处理：若低置信度框与已保留框的交集占较小框面积达到
0.8，则将其视为跨尺度嵌套重复框并删除。这样能够覆盖“一个框完全包含另一个框，但 IoU 小于
0.5”的情况，同时避免直接下调全局 IoU 阈值而误删密集相邻目标。

该规则位于独立运行时文件，不修改第二轮训练执行包锁定的解码器、默认配置或历史评测脚本。

### 颜色条件

请求可以增加可选参数：

```json
{
  "object_type": "vehicle",
  "attribute_filters": {"color": "red"}
}
```

支持 `red`、`white`、`blue`、`black`、`yellow`、`green`、`gray` 和 `silver`。执行顺序为目标
检测、嵌套框抑制、区域过滤、检测框中心区域颜色估计、属性过滤和重新计数。未传入颜色条件时，
保持原计数语义。

这是确定性像素过滤，不是重新训练的颜色识别模型。阴影、低分辨率、伪彩色影像、颜色偏移和
背景混入可能降低可靠性。历史 MME 受控压力测试仍是原候选的冻结证据，不得覆盖。颜色条件使用
独立入口 `python -m modules.object_counting.scripts.evaluate_mme_color` 评测；它只选择含受支持颜色词的
计数题，并将 `attribute_filters.color` 传入模块。正式指标必须在具备 MME 数据集的环境中重新测量。

计数模块输出 `annotated_image_base64`，Worker 将其外置为 `counting_overlay` Artifact。

## 视觉定位

视觉定位继续遵循 VRSBench Referring 的单目标契约：一条 `referring_expression` 对应一个
`bbox`。输出中的 `referring_expression` 是输入文本的原样回显，不是重新生成的图像描述。

模块输出 `annotated_image_base64`，Worker 将其外置为 `grounding_overlay` Artifact。`horizontal`
模式绘制水平矩形；`oriented` 模式会使用输出的 `angle` 绘制旋转矩形。坐标字段是机器可读事实源，
标注图只用于展示。

## 前端消费规则

模块产生的 Base64 只存在于 Worker 内部边界。后端会持久化 PNG，并从任务 JSON 和 SSE 中删除
Base64。前端应读取每个步骤结果中的：

```json
{
  "artifacts": [
    {
      "kind": "counting_overlay",
      "media_type": "image/png",
      "download_url": "/api/v1/artifacts/<artifact_id>/content"
    }
  ]
}
```

前端根据 `kind` 选择主要展示图，并保留坐标、计数、类别统计和置信度等结构化数据。

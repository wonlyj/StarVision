# 运行时可视化与颜色条件设计

本文记录 2026-08 的用户可见运行时增强。模块 JSON Schema 是字段事实源，Web 前端以
`backend/openapi-v1.json` 和 `/api/v1/modules` 返回的能力目录为准。

截至 2026-08-17，PR #48 前端已按本约定直接显示受控 Artifact，并对跨 Origin URL、开发
Session Header 和 Blob URL 生命周期进行校验；浏览器未恢复定位框、计数框或分割掩膜重绘。
2026-08-26 灾害评估已进入后端结果适配和前端实现；当前只有 Fake Worker/自动化证据，真实
head/LoRA 与 Real Worker 验收尚未完成。

## 变化检测

部署模型输出二分类类别索引：`0=background`、`1=change`。类别统计继续保留该索引语义，供
后端判断是否存在变化；展示用 `mask_base64` 则映射为 `0/255` 灰度 PNG，避免类别值 1 在
浏览器中看起来全黑。模型不能区分道路与建筑，因此展示层不得伪造 LEVIR-MCI 的道路/建筑
彩色类别。

Worker 将 PNG 外置为 `change_mask` Artifact。任务结果的“主要发现”根据 `change` 类像素数
返回“是”或“否”，不再使用固定的完成提示代替检测结论。

## 语义分割

`mask_png_base64` 继续保存 0–5 的无损类别索引，供评测和机器处理使用。类别值很小，不能直接
作为普通灰度预览，否则看起来近似全黑。

模块同时生成：

- `preview_png_base64`：使用 ISPRS Potsdam 六类标准调色板的 RGB PNG；
- `overlay_png_base64`：将彩色结果以 45% 不透明度叠加到原图。

Worker 分别将三者外置为 `segmentation_mask`、`segmentation_preview` 和
`segmentation_overlay` Artifact。彩色产物只用于展示，不得代替类别索引掩膜参与指标计算。

## 目标计数

### 大图自动分块

生产模式会先读取原图尺寸。默认在任一边超过 2048 像素时启用自动分块推理；分块尺寸为
1280 像素、重叠率为 0.2，并以 120 个分块作为安全上限。每个分块独立推理后，检测框会映射
回整图归一化坐标，再执行一次全局 NMS 和嵌套框抑制。请求若提供 `region_bbox`，系统只生成与
该归一化区域相交的分块，避免把显式区域问题退化为整幅超大影像扫描。

输出中的 `inference_strategy`（`direct` 或 `tiled`）与 `processed_tiles` 用于前端提示和运行诊断；
它们不是精度指标。可通过模块配置调整 `large_image_threshold`、`tile_size`、`tile_overlap` 和
`max_tiles`，但正式测评必须记录所用配置。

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
检测、嵌套框抑制、区域过滤、检测框中心区域颜色估计、属性过滤和重新计数。每个候选框会输出
`color_confidence`，并以检测置信度和颜色置信度的几何平均值形成 `combined_confidence`；
`color_filter_summary` 记录候选数、命中数和颜色阈值。未传入颜色条件时保持原计数语义。

这是确定性软颜色评分，不是重新训练的颜色识别模型。阴影、低分辨率、伪彩色影像、颜色偏移和
背景混入仍可能降低可靠性。历史 MME 受控压力测试是原候选的冻结证据，不得覆盖。颜色条件使用
独立入口 `python -m modules.object_counting.scripts.evaluate_mme_color` 评测；入口只接受目标短语中
直接出现受支持颜色词、且不包含复杂空间关系的计数题，按“对象类别 + 颜色”分层并使用固定随机
种子抽样，同时逐样本记录问题、区域、目标数、预测数和绝对误差。`non-white`、参考对象颜色以及
“建筑物下方车辆”等需要关系定位的问题不会被误记为颜色计数能力。正式指标必须在完整数据集上
按固定协议重新测量。

### 显式区域

`regional` 请求既可使用自然语言 `region`，也可传入归一化 `region_bbox=[x1,y1,x2,y2]`。
后端能力目录会校验坐标位于 0–1 且 `x2>x1`、`y2>y1`；编排器可把“右下角”等粗粒度方位转换
为区域框。规则兜底会明确拒绝“建筑物下方车辆”等复杂指代计数，不能把粗粒度象限框声明为
关系理解能力；后续只有在编排流程能够表达关系方向变换时，才能安全接入“视觉定位 → 区域变换
→ 目标计数”的复合任务。

计数模块输出 `annotated_image_base64`，Worker 将其外置为 `counting_overlay` Artifact。

## 视觉定位

视觉定位继续遵循 VRSBench Referring 的单目标契约：一条 `referring_expression` 对应一个
`bbox`。输出中的 `referring_expression` 是输入文本的原样回显，不是重新生成的图像描述。

当前 Grounding Head 的文本词表来自 VRSBench 英文指代表达。对只包含一个已知目标类别和
粗粒度方位的中文输入，模块会在内部规范化为 VRSBench 风格英文后再编码，例如“图像右侧的
篮球场”映射为 `The basketball court located on the right-hand side of the image.`。输出仍回显
原始中文。包含多个目标类别或复杂参照关系的中文表达不会被规则擅自改写，后续需以多语训练
数据扩充模型能力。

模块输出 `annotated_image_base64`，Worker 将其外置为 `grounding_overlay` Artifact。`horizontal`
模式绘制水平矩形；`oriented` 模式会使用输出的 `angle` 绘制旋转矩形。坐标字段是机器可读事实源，
标注图只用于展示。

## 灾害评估

`disaster_assessment` 同时生成三张 PNG：

- `affected_mask_png_base64`：0/1 无损受影响区域索引掩膜；
- `damage_mask_png_base64`：0–4 无损建筑损伤等级索引掩膜；
- `overlay_png_base64`：后时相影像与灾害证据颜色图的主要展示叠加图。

Worker 分别外置为 `disaster_affected_mask`、`disaster_damage_mask` 和
`disaster_assessment_overlay`。前两者用于下载、核查和机器处理，第三个用于主要结果展示。
彩色叠加图不得代替索引 mask 参与 mIoU、Dice 或损伤等级指标计算。

前端布局保留前、后时相两张输入，再显示一个主要证据叠加图；两张索引 mask 通过受控 URL
查看或下载。`quality_warnings` 中的 `coarse_spatial_evidence` 等限制必须与图像同时可见，不能
因为有彩色叠加图就暗示测绘级精度。

三个 Artifact kind 的后端外置、Session 权限校验和前端安全 URL 测试已经落地。该软件闭环
不能代替真实权重、空间指标、报告事实一致性或浏览器到 Real Worker 的证据。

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

这是强制的职责边界：`visual_grounding`、`object_counting` 和 `semantic_segmentation` 的最终
可视化均由模块生成并由后端保存为 Artifact；灾害评估接入后遵循同一边界。前端只负责读取
`download_url` 和显示图像，禁止
依据 `bbox`、`detection_details` 或类别索引掩膜自行绘制定位框、计数框或分割着色结果。

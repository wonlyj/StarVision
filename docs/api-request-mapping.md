# Web API 请求映射与结果展示约定

> 状态日期：2026-08-26。PR #48 前端已经消费原有八模块合同；HTTP 字段的唯一版本化事实源
> 仍是 `backend/openapi-v1.json`。`disaster_assessment` 当前仅为已冻结设计合同，尚未进入
> OpenAPI、后端能力目录或前端 `ModuleName`。

本文面向前端与后端联调。HTTP 字段以 `backend/openapi-v1.json` 为准，模块内部 Schema 以
`docs/schemas/` 为准。Web API 只公开用户确实需要控制的参数；用于模型执行的内部参数由后端
推导或采用模块默认值。

## 自动路由与输出语言

`POST /api/v1/conversations/{conversation_id}/messages` 接受
`response_language=auto|zh|en`：

- `auto`：依据用户问题的主要语言选择输出语言；
- `zh`：文本型模块必须输出中文；
- `en`：文本型模块必须输出英文。

该设置会传递给图像描述、变化描述和视觉问答。灾害评估接入后也必须消费同一语言合同。系统不仅
回显语言字段，还会检查实际生成文本；
若任务适配器生成了错误语言，则复用同一个基础 MLLM 做忠实翻译。翻译不得增加或删除对象、数量、
空间关系及不确定性信息；无法得到目标语言文本时任务应明确失败，不能把英文结果标记为中文成功。

## 公开参数：八个现有模块与灾害评估设计合同

| 模块 | 必填业务参数 | 可选公开参数 | 后端行为 |
| --- | --- | --- | --- |
| `change_detection` | 两张图像 | `confidence_threshold` | 掩膜输出始终生成，不公开 `return_mask_image` |
| `change_captioning` | 两张图像 | `language`, `detailed` | 校验实际输出语言 |
| `image_captioning` | 一张图像 | `language`, `style` | 校验实际输出语言 |
| `visual_qa` | 一张图像、`question` | `language` | `question_type` 由模块推断，不要求前端填写 |
| `visual_grounding` | 一张图像、`referring_expression` | 无 | 单指代表达式对应单框；模块生成带框结果图 |
| `object_counting` | 一张图像、`object_type` | `region`, `region_bbox`, `attribute_filters.color` | 中英文目标名归一化；计数模式由区域参数推导；模块生成带框结果图 |
| `scene_classification` | 一张图像 | `top_k`（高级选项，默认 `1`） | `top_k` 是候选类别数量，不是假设图像中有多类场景 |
| `semantic_segmentation` | 一张图像 | 无 | 模块始终生成索引掩膜、彩色预览和原图叠加图 |
| `disaster_assessment`（设计） | 两张已配准、时间顺序明确的图像 | `language`, `detailed`, `confidence_threshold` | 同时生成灾种候选、受影响区域/建筑损伤索引掩膜和证据约束报告；低置信度输出 unknown |

`question_type`、`counting_mode` 和 `return_mask_image` 可继续存在于独立模块的内部 Schema，供评测
脚本或直接模块调用使用，但不属于 Web API 请求映射。前端不得依赖这些内部字段。

灾害评估的 `image_t1`/`image_t2` 属于 Asset role，不放入公开 `parameters`；前端必须按双时相
顺序提交。配准算法、taxonomy 次序、损失权重和 LoRA 生成参数属于内部配置，不向 Web 暴露。

本次 Web 输入契约变更后的能力目录版本为：`change_detection=1.1`、`visual_qa=1.1`、
`object_counting=1.2`、`scene_classification=1.1`。灾害评估计划使用
`input_schema_version=1.0`、`output_schema_version=1.0`，但只有代码和 OpenAPI 同步落地后才成为
运行时事实。前端应读取 `/api/v1/modules` 返回的版本，不能把旧参数集合硬编码为长期不变的合同。

## 结果图像契约

`visual_grounding`、`object_counting`、`semantic_segmentation` 的可视化由模块完成。灾害评估
接入后同样由模块生成三张结果图。Worker 将
Base64 图像持久化为受 Session 保护的 Artifact，并在任务步骤中返回 `kind`、`media_type` 和
`download_url`。前端必须直接显示对应 URL，禁止根据坐标、检测框或类别掩膜自行重绘结果图。

主要 Artifact 类型：

- `grounding_overlay`：视觉定位带框原图；
- `counting_overlay`：目标计数带框原图；
- `segmentation_overlay`：语义分割原图叠加；
- `segmentation_preview`：语义分割彩色类别图；
- `segmentation_mask`：无损类别索引掩膜，供下载、评测和机器处理，不作为普通预览图。
- `disaster_affected_mask`（设计）：灾害受影响区域无损二值索引掩膜；
- `disaster_damage_mask`（设计）：建筑损伤等级无损索引掩膜；
- `disaster_assessment_overlay`（设计）：后时相影像与灾害证据的主要展示叠加图。

灾害评估的三个 Artifact kind 目前只在文档中冻结。后端 `result_adapter`、OpenAPI 快照和前端
受控 URL 消费全部完成前，不得假设运行时已经返回这些 Artifact。

前端可以同时展示坐标、数量、置信度和类别统计等结构化数据，但这些字段仅用于解释、下载和后续
处理，不应取代模块已经生成的可视化图像。

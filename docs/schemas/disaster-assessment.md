# 灾害评估模块 — JSON Schema

> **模块名**：`disaster_assessment`
> **实现状态**：EBD-only 训练代码与 Round 2 执行包已就绪；尚未在 4090 完成 R0、真实训练或验收
> **当前训练数据**：仅本地 EBD 与其 RSCC 描述；不使用未补齐的 xBD
> **首要指标**：灾害分类 Macro-F1、建筑损伤 Macro-F1/mIoU、报告事实一致率与禁止结论率

---

## 功能描述

输入同一区域、已经配准且时间顺序明确的前后时相遥感影像，输出灾害类型候选、建筑损伤等级
索引掩膜、可视化叠加图，以及由结构化证据约束的中英文灾害评估报告。EBD-only 部署不输出广义
受影响区域索引掩膜或比例。

模块必须复用进程内唯一 Qwen 基座：分类与分割证据由共享 Qwen 视觉 token 上的双时相适配器
和轻量任务头产生，报告由同一基座上的 `disaster_assessment` LoRA 生成。模块不得调用变化检测、
语义分割、变化描述或其他任务模块，也不得加载第二套 Qwen。

当前文档是实现与验收阶段的规范事实源。`DisasterAssessmentModule.input_schema` 和
`output_schema` 与下列两个 JSON 代码块保持逐字段一致。

## EBD-only 运行时差异

当模块配置 `ebd_only: true`（Round 2 的唯一允许生产配置）时，运行时从下方通用成功输出中移除
`affected_mask_png_base64` 与 `affected_ratio`，并新增必填字段：

```text
"capabilities": {
  "affected_area": "unavailable",
  "building_damage": "available"
}
```

EBD 没有经许可的广义受影响区域像素标注，因此上述字段绝不能以全零图、建筑 footprint 或模型猜测
替代。`damage_mask_png_base64` 仅表示建筑损伤等级；它不是 `affected_area`，也不得被前端、评测或
下游模块重新命名为受影响区域。未开启 `ebd_only` 的通用 Schema 只保留给未来具有独立授权像素监督
的数据版本，不能用于本轮训练或发布。

---

## 输入 Schema

```json
{
  "type": "object",
  "required": ["image_t1", "image_t2"],
  "properties": {
    "image_t1": {
      "type": "string",
      "minLength": 1,
      "description": "灾害发生前或较早时相的遥感影像路径"
    },
    "image_t2": {
      "type": "string",
      "minLength": 1,
      "description": "灾害发生后或较晚时相的遥感影像路径"
    },
    "language": {
      "type": "string",
      "enum": ["zh", "en"],
      "default": "zh",
      "description": "评估报告的实际输出语言"
    },
    "detailed": {
      "type": "boolean",
      "default": true,
      "description": "是否生成包含主要判断、空间证据和局限性的详细报告"
    },
    "confidence_threshold": {
      "type": "number",
      "minimum": 0.0,
      "maximum": 1.0,
      "default": 0.5,
      "description": "灾害标签判定阈值；低于阈值时输出 other_or_unknown"
    }
  },
  "additionalProperties": false
}
```

---

## 输出 Schema

```json
{
  "type": "object",
  "required": [
    "status",
    "module",
    "module_version",
    "inference_time_ms"
  ],
  "properties": {
    "status": {
      "type": "string",
      "enum": ["success", "error"]
    },
    "module": {
      "type": "string"
    },
    "module_version": {
      "type": "string"
    },
    "inference_time_ms": {
      "type": "number",
      "minimum": 0.0
    },
    "primary_hazard": {
      "type": "string",
      "minLength": 1,
      "description": "最高置信度灾害标签；低置信度或能力范围外时为 other_or_unknown"
    },
    "hazard_confidence": {
      "type": "number",
      "minimum": 0.0,
      "maximum": 1.0
    },
    "hazards": {
      "type": "array",
      "minItems": 1,
      "items": {
        "type": "object",
        "required": ["label", "confidence", "detected"],
        "properties": {
          "label": {
            "type": "string",
            "minLength": 1
          },
          "confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0
          },
          "detected": {
            "type": "boolean"
          }
        },
        "additionalProperties": false
      }
    },
    "taxonomy_id": {
      "type": "string",
      "minLength": 1,
      "description": "灾害标签表身份，例如 starvision-disaster-hazards-v1"
    },
    "affected_mask_png_base64": {
      "type": "string",
      "minLength": 1,
      "description": "无损 8-bit PNG 类别索引掩膜；0=背景，1=受影响区域"
    },
    "damage_mask_png_base64": {
      "type": "string",
      "minLength": 1,
      "description": "无损 8-bit PNG 建筑损伤等级索引掩膜"
    },
    "overlay_png_base64": {
      "type": "string",
      "minLength": 1,
      "description": "后时相影像与灾害证据颜色图的展示叠加 PNG"
    },
    "mask_width": {
      "type": "integer",
      "minimum": 1
    },
    "mask_height": {
      "type": "integer",
      "minimum": 1
    },
    "affected_ratio": {
      "type": "number",
      "minimum": 0.0,
      "maximum": 1.0,
      "description": "受影响像素占整幅输出掩膜的比例"
    },
    "damage_classes": {
      "type": "array",
      "minItems": 1,
      "items": {
        "type": "object",
        "required": ["class_id", "label", "pixel_count", "ratio"],
        "properties": {
          "class_id": {
            "type": "integer",
            "minimum": 0
          },
          "label": {
            "type": "string",
            "minLength": 1
          },
          "pixel_count": {
            "type": "integer",
            "minimum": 0
          },
          "ratio": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0
          }
        },
        "additionalProperties": false
      }
    },
    "label_map_id": {
      "type": "string",
      "minLength": 1,
      "description": "建筑损伤类别表身份，例如 xbd-building-damage-5class-v1"
    },
    "report": {
      "type": "string",
      "minLength": 1,
      "description": "由分类/分割结构化证据约束的灾害评估报告"
    },
    "language": {
      "type": "string",
      "enum": ["zh", "en"]
    },
    "quality_warnings": {
      "type": "array",
      "uniqueItems": true,
      "items": {
        "type": "string",
        "enum": [
          "low_hazard_confidence",
          "suspected_pair_misalignment",
          "coarse_spatial_evidence",
          "out_of_taxonomy"
        ]
      }
    },
    "evidence_consistency": {
      "type": "boolean",
      "description": "报告中的结构化关键事实是否与证据头输出一致"
    },
    "model_identity": {
      "type": "object",
      "required": ["base_model_id", "head_checkpoint_id", "lora_adapter_id"],
      "properties": {
        "base_model_id": {
          "type": "string",
          "minLength": 1
        },
        "head_checkpoint_id": {
          "type": "string",
          "minLength": 1
        },
        "lora_adapter_id": {
          "type": "string",
          "minLength": 1
        }
      },
      "additionalProperties": false
    },
    "error": {
      "type": "string"
    },
    "error_type": {
      "type": "string"
    }
  },
  "allOf": [
    {
      "if": {
        "properties": {
          "status": {
            "const": "success"
          }
        },
        "required": ["status"]
      },
      "then": {
        "required": [
          "primary_hazard",
          "hazard_confidence",
          "hazards",
          "taxonomy_id",
          "affected_mask_png_base64",
          "damage_mask_png_base64",
          "overlay_png_base64",
          "mask_width",
          "mask_height",
          "affected_ratio",
          "damage_classes",
          "label_map_id",
          "report",
          "language",
          "quality_warnings",
          "evidence_consistency",
          "model_identity"
        ]
      },
      "else": {
        "required": ["error", "error_type"]
      }
    }
  ]
}
```

---

## 字段语义

### 输入前置条件

| 条件 | 合同行为 |
| --- | --- |
| 两期影像覆盖不同区域 | 返回 `error`，不得生成灾害结论 |
| 两期尺寸或 Qwen token 网格不同 | 返回 `error`，不得隐式裁剪或拉伸 |
| 影像疑似未配准但仍满足尺寸合同 | 输出 `suspected_pair_misalignment`，像素结论降置信度 |
| `image_t1`、`image_t2` 时间顺序不明 | 调用方负责纠正；接口约定 `t1` 早于 `t2` |

### 灾害分类

候选 `taxonomy_id=starvision-disaster-hazards-v1` 的初始标签为：

- `flood`
- `wildfire`
- `earthquake`
- `storm`
- `volcanic_eruption`
- `tsunami`
- `no_material_disaster_change`
- `other_or_unknown`

标签顺序最终由 checkpoint 元数据锁定，不能只依赖代码常量。`hazards` 返回所有标签的概率与
阈值判定结果；`primary_hazard` 是最高置信度且通过阈值的标签。没有标签通过阈值时必须返回
`other_or_unknown`，不能强制选择一个已知灾种。

### 像素证据

通用合同中的 `affected_mask_png_base64` 是背景/受影响区域二分类索引图，在 EBD-only 中不可用。
`damage_mask_png_base64` 的候选
`label_map_id=xbd-building-damage-5class-v1` 为：

| class_id | label | 语义 |
| --- | --- | --- |
| 0 | `background` | 非建筑或不参与损伤分级区域 |
| 1 | `no_visible_damage` | 未观察到明显建筑损伤 |
| 2 | `minor_damage` | 轻微损伤 |
| 3 | `major_damage` | 严重损伤 |
| 4 | `destroyed` | 毁坏 |

索引掩膜用于评测、下载和机器处理；`overlay_png_base64` 仅用于展示。三张图在模块原始输出中
使用 Base64，是为了遵循现有模块合同；进入 Web Worker 后必须转换为 Session 保护的 Artifact，
并从浏览器可见 `data` 中移除 Base64。

### 报告与限制

`report` 必须只陈述原图与结构化证据支持的内容。禁止根据遥感影像推断人员伤亡、经济损失、
救援优先级、震级、风级或唯一外部成因。`language` 是实际文本语言合同，不是展示标签。

EBD-only 灾害 LoRA 的主生成语言是英文，与通过审计的 RSCC `change_caption` 对齐。请求 `en` 时直接
返回主生成；请求 `zh` 时沿用系统共享 Qwen 的本地化机制，翻译不符合目标语言则返回错误而非伪造成功。

首版 Qwen 空间 token 较粗，`coarse_spatial_evidence` 可以作为正常成功输出的限制提示。只有在
事件隔离测试集上通过专门边界指标后，才允许移除该提示或宣传建筑轮廓级能力。

---

## Web Artifact 映射

模块原始字段与 Web Artifact 的映射如下：

| 原始字段 | Artifact kind | 浏览器用途 |
| --- | --- | --- |
| `affected_mask_png_base64` | `disaster_affected_mask` | 仅未来具备范围监督的数据版本；EBD-only 不产生 |
| `damage_mask_png_base64` | `disaster_damage_mask` | 下载/查看建筑损伤索引图 |
| `overlay_png_base64` | `disaster_assessment_overlay` | 主要可视化结果 |

上述 Artifact kind 已由后端结果适配器外置，并由前端通过受控 URL 消费。Fake Worker 只能证明
合同与展示闭环；真实 head/LoRA 未交付前不能据此声明模型效果或 Real Worker 可用。

---

> **相关文档**：
> - [BaseModule 接口规范](../interface-spec.md)
> - [灾害评估模块详细设计](../modules/disaster-assessment.md)
> - [Web API 请求映射](../api-request-mapping.md)
> - [主架构设计决策](../superpowers/specs/2026-08-26-disaster-assessment-mllm-design.md)

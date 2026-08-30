# 洪灾变化描述模块 JSON Schema

> 模块名：`flood_change_captioning`
> 类名：`FloodChangeCaptioningModule`
> Schema：JSON Schema Draft-07
> 当前阶段：设计合同，尚未实现

## 1. 功能合同

输入为同一区域的灾前与灾后遥感影像。调用方已经确认影像对来自洪灾事件范围；模块只描述可见的
洪灾相关变化，不执行灾种分类。模块不输出洪水范围 mask、精确受淹比例、损失等级、伤亡或经济损失。

## 2. 输入 Schema

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "FloodChangeCaptioningInput",
  "type": "object",
  "required": ["image_t1", "image_t2"],
  "properties": {
    "image_t1": {
      "type": "string",
      "minLength": 1,
      "description": "较早时相、通常为洪灾前的遥感影像路径"
    },
    "image_t2": {
      "type": "string",
      "minLength": 1,
      "description": "较晚时相、通常为洪灾后的遥感影像路径"
    },
    "language": {
      "type": "string",
      "enum": ["zh", "en"],
      "default": "zh",
      "description": "最终 caption 的实际输出语言"
    },
    "detailed": {
      "type": "boolean",
      "default": true,
      "description": "是否在可见证据允许时描述对象、方向和大致范围"
    }
  },
  "additionalProperties": false
}
```

## 3. 输出 Schema

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "FloodChangeCaptioningOutput",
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
      "minimum": 0
    },
    "caption": {
      "type": "string",
      "minLength": 1,
      "description": "基于双时相影像和结构化洪灾证据生成的自然变化描述"
    },
    "language": {
      "type": "string",
      "enum": ["zh", "en"]
    },
    "word_count": {
      "type": "integer",
      "minimum": 1
    },
    "flood_evidence": {
      "type": "object",
      "required": [
        "water_changes",
        "affected_objects",
        "spatial_directions",
        "spatial_extent",
        "obscured_or_missing_objects",
        "confidence"
      ],
      "properties": {
        "water_changes": {
          "type": "array",
          "uniqueItems": true,
          "items": {
            "type": "string",
            "enum": [
              "new_water",
              "expanded_water",
              "water_color_or_turbidity_change",
              "no_visible_water_change"
            ]
          }
        },
        "affected_objects": {
          "type": "array",
          "uniqueItems": true,
          "items": {
            "type": "string",
            "enum": ["buildings", "roads", "farmland", "vegetation", "other"]
          }
        },
        "spatial_directions": {
          "type": "array",
          "uniqueItems": true,
          "items": {
            "type": "string",
            "enum": [
              "north",
              "south",
              "east",
              "west",
              "northeast",
              "northwest",
              "southeast",
              "southwest",
              "center",
              "widespread",
              "uncertain"
            ]
          }
        },
        "spatial_extent": {
          "type": "string",
          "enum": ["localized", "partial", "widespread", "uncertain", "not_visible"]
        },
        "obscured_or_missing_objects": {
          "type": "array",
          "uniqueItems": true,
          "items": {
            "type": "string",
            "enum": ["buildings", "roads", "farmland", "vegetation", "other"]
          }
        },
        "confidence": {
          "type": "number",
          "minimum": 0,
          "maximum": 1
        }
      },
      "additionalProperties": false
    },
    "quality_warnings": {
      "type": "array",
      "uniqueItems": true,
      "items": {
        "type": "string",
        "enum": [
          "low_evidence_confidence",
          "suspected_pair_misalignment",
          "limited_spatial_precision",
          "no_visible_flood_change",
          "out_of_training_distribution"
        ]
      }
    },
    "evidence_consistency": {
      "type": "boolean",
      "description": "caption 是否与结构化洪灾证据一致且未包含禁止结论"
    },
    "model_identity": {
      "type": "object",
      "required": [
        "base_model_id",
        "evidence_head_checkpoint_id",
        "lora_adapter_id"
      ],
      "properties": {
        "base_model_id": {
          "type": "string",
          "minLength": 1
        },
        "evidence_head_checkpoint_id": {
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
        "properties": {"status": {"const": "success"}},
        "required": ["status"]
      },
      "then": {
        "required": [
          "caption",
          "language",
          "word_count",
          "flood_evidence",
          "quality_warnings",
          "evidence_consistency",
          "model_identity"
        ]
      },
      "else": {
        "required": ["error", "error_type"]
      }
    }
  ],
  "additionalProperties": false
}
```

## 4. 字段语义与组合约束

### 4.1 输入前置条件

- `image_t1` 必须早于 `image_t2`；
- 两张图应覆盖同一区域并已完成必要配准；
- 调用方负责确认任务属于洪灾事件范围；
- 模块仍需依据像素判断当前 tile 是否存在可见洪灾变化，不能无条件声称发生淹没。

### 4.2 `flood_evidence`

- `no_visible_water_change` 不得与其他 `water_changes` 标签同时出现；
- `not_visible` 空间范围要求 `water_changes` 为空或仅含 `no_visible_water_change`；
- `spatial_directions` 是粗粒度影像方位，不是地理坐标或测绘边界；
- `obscured_or_missing_objects` 只表示灾后不可见或难以辨认，不等于已毁坏；
- 低置信度属性不应写入数组，应通过 `low_evidence_confidence` 表达限制。

### 4.3 `caption`

caption 应为自然的 1 至 3 句描述，优先覆盖图像实际支持的水体变化、对象、方向和范围。禁止输出：

- 人员伤亡、死亡人数或救援优先级；
- 经济损失、作物损失金额或建筑价值；
- `Disaster Level`、洪灾等级或其他未经外部数据确认的等级；
- 精确水深、流速、受淹面积或持续时间；
- 把被水遮挡、不可见直接表述为永久毁坏；
- 把可见相关性表述为已确定的唯一成因。

英文是 LoRA 原生生成语言。`language=zh` 时，允许通过共享 Qwen 做忠实翻译，但翻译前后
`flood_evidence` 和事实边界必须保持不变。语言校验失败时返回 `error`。

### 4.4 错误行为

以下情况返回标准错误输出：

- 任一图像缺失、不可读或不是有效 RGB 图像；
- 两期尺寸或视觉 token 网格不能对齐；
- 输出为空；
- 两次生成仍包含禁止结论或与证据矛盾；
- 请求语言不受支持或翻译后语言不匹配；
- 生产模式缺少证据 head checkpoint 或洪灾 LoRA。

## 5. 调度中心接口说明

模块必须继承 `BaseModule`，使用 `module_name="flood_change_captioning"`，不得覆写
`BaseModule.__call__`。调度中心只需传入 Schema 声明字段；任何跨任务结果必须通过标准
`input_bindings` 映射为 `image_t1`、`image_t2`，不得注入 Schema 外隐藏字段。

本 Schema 只定义模块合同，不修改中央注册表、后端 OpenAPI 或前端 DTO。

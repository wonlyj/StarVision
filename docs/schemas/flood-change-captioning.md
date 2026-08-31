# 洪灾变化描述模块 JSON Schema

> 模块名：`flood_change_captioning`
> 类名：`FloodChangeCaptioningModule`
> Schema：JSON Schema Draft-07
> 当前阶段：实施与 R0 数据审计进行中，尚未启动真实训练

## 1. 功能合同

输入为同一区域的灾前与灾后遥感影像。调用方已经确认影像对来自洪灾事件范围；模块只描述可见的
洪灾相关变化，不执行灾种分类。模块不输出洪水范围 mask、精确受淹比例、人员伤亡或精确受淹面积；
在证据或训练文本支持时可在自然 caption 中描述灾害等级、经济损失、因果和永久毁坏。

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
        "flood_specific",
        "water_changes",
        "affected_objects",
        "spatial_directions",
        "spatial_extent",
        "obscured_or_missing_objects",
        "visible_structural_damage_objects",
        "confidence"
      ],
      "properties": {
        "flood_specific": {
          "type": "boolean",
          "description": "是否存在超过冻结 dev 阈值的水体特异证据"
        },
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
        "visible_structural_damage_objects": {
          "type": "array",
          "uniqueItems": true,
          "items": {
            "type": "string",
            "enum": ["buildings", "roads", "other"]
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
          "possible_cloud_or_shadow_change",
          "possible_seasonal_or_illumination_change",
          "suspected_pair_misalignment",
          "change_evidence_not_flood_specific",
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
- `flood_specific=true` 要求至少存在一个超过冻结 dev 阈值的水体特异标签；二值变化、建设/拆除、
  对象单纯消失或全局色差均不能单独满足该条件；
- `flood_specific=true` 时，`water_changes` 至少包含 `new_water`、`expanded_water` 或
  `water_color_or_turbidity_change` 之一，且不得包含 `no_visible_water_change`；
- `flood_specific=false` 时，`water_changes` 必须为空或仅含 `no_visible_water_change`，受影响对象、
  方向、遮挡对象和可见结构损坏数组必须为空，`spatial_extent` 必须为 `not_visible`；
- `not_visible` 空间范围要求 `water_changes` 为空或仅含 `no_visible_water_change`；
- `spatial_directions` 是粗粒度影像方位，不是地理坐标或测绘边界；
- `obscured_or_missing_objects` 只表示灾后不可见或难以辨认，不等于已毁坏；
- `visible_structural_damage_objects` 只允许记录灾后影像中直接可见的结构破坏；不得从对象消失、
  水体遮挡或建筑损伤 mask 推断；
- 建设/拆除与其他非洪灾变化仅用于内部门禁，不得出现在公开 `flood_evidence`；
- 低置信度属性不应写入数组，应通过 `low_evidence_confidence` 表达限制。

### 4.3 `quality_warnings` 与生成路径

- `possible_cloud_or_shadow_change`：部分候选变化可能来自云、阴影或云影；
- `possible_seasonal_or_illumination_change`：部分候选变化可能来自季节、光照或整体颜色差异；
- `suspected_pair_misalignment`：存在视差、裁切或配准偏移风险；
- `change_evidence_not_flood_specific`：检测到变化，但没有足够的水体特异证据；
- `flood_specific=false` 必须包含 `no_visible_flood_change`；若同时检测到候选变化，还必须包含
  `change_evidence_not_flood_specific`；
- warning 只表达质量限制，不能单独否决 `flood_specific=true` 的洪灾描述；只有没有水体特异证据时
  才进入保守路径。

### 4.4 `caption`

caption 应为自然的 1 至 3 句描述，优先覆盖图像实际支持的水体变化、对象、方向和范围。禁止输出：

- 人员伤亡、死亡人数或救援优先级；
- 精确水深、流速、受淹面积或持续时间；
- 把仅被水遮挡、不可见直接表述为永久毁坏；
- 建设、拆除或其他非洪灾变化；若它们是唯一变化，只能返回保守句；
- 把阴影、云/云影、季节性植被、光照/整体色差、视差或配准偏移描述为洪灾变化；
- 把可见相关性表述为唯一且排他的成因。

灾害等级、经济损失、因果和永久毁坏在用户授权后可以描述；这些结论必须来自可用证据或训练文本，
不得由对象暂时不可见、单一二值变化或伪变化干扰单独触发。

当 `flood_specific=false` 时，caption 必须是语言对应的确定性保守句：

- `zh`：`未观察到明确的洪灾相关变化。`
- `en`：`No clear flood-related change is visible.`

该句仅用于推理回退，不得作为批量改写后的训练目标。当 `flood_specific=true` 时，caption 应继续
自然、具体地描述有证据的洪灾变化；warning 可以同时存在，不得导致有证据样本退化为统一模板。

英文是 LoRA 原生生成语言。`language=zh` 时，允许通过共享 Qwen 做忠实翻译，但翻译前后
`flood_evidence` 和事实边界必须保持不变。语言校验失败时返回 `error`。

### 4.5 错误行为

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

# 目标计数模块 — JSON Schema

> **模块名**: `object_counting`  
> **负责人**: 队员D  
> **训练数据集**: VRSBench + MME-RealWorld RS
> **压力评测**: XLRS-Bench（仅评测，不参与训练或调参）
> **评测指标**: Accuracy, MAE, RMSE  

---

## 功能描述

统计遥感图像中特定类型目标的数量。支持三种计数模式：整图计数（overall）、区域计数（regional）和需推理的计数（with_reasoning）。

---

## 输入 Schema

```json
{
  "type": "object",
  "required": ["image", "object_type"],
  "properties": {
    "image": {"type": "string", "description": "遥感图像路径"},
    "object_type": {
      "type": "string",
      "description": "目标类型，如 'vehicle', 'ship', 'building', 'aircraft', 'harbor'"
    },
    "region": {
      "type": "string",
      "description": "可选：指定区域（自然语言描述），不填则计数整张图像"
    },
    "counting_mode": {
      "type": "string",
      "enum": ["overall", "regional", "with_reasoning"],
      "default": "overall",
      "description": "overall=整图计数, regional=区域计数, with_reasoning=需推理的计数"
    },
    "attribute_filters": {
      "type": "object",
      "properties": {
        "color": {
          "type": "string",
          "enum": ["red", "white", "blue", "black", "yellow", "green", "gray", "silver"]
        }
      },
      "required": ["color"],
      "additionalProperties": false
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
    "inference_time_ms",
    "count",
    "object_type"
  ],
  "properties": {
    "status": {"type": "string", "enum": ["success", "error"]},
    "module": {"type": "string"},
    "module_version": {"type": "string"},
    "inference_time_ms": {"type": "number"},
    "count": {
      "type": "integer",
      "minimum": 0,
      "description": "目标数量"
    },
    "object_type": {"type": "string"},
    "confidence": {
      "type": "number",
      "minimum": 0.0,
      "maximum": 1.0
    },
    "counting_mode": {"type": "string"},
    "detection_details": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "bbox": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 4,
            "maxItems": 4
          },
          "confidence": {"type": "number"}
        }
      },
      "description": "逐目标检测详情（可选）"
    },
    "applied_attribute_filters": {
      "type": "object",
      "properties": {"color": {"type": "string"}},
      "additionalProperties": false
    },
    "annotated_image_base64": {"type": "string"},
    "error": {"type": "string"},
    "error_type": {"type": "string"}
  },
  "allOf": [{
    "if": {"properties": {"status": {"const": "success"}}},
    "then": {"required": ["annotated_image_base64"]}
  }]
}
```

---

## Schema 使用说明

### 必填输入字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `image` | string | 遥感图像路径 |
| `object_type` | string | 目标类型：vehicle, ship, building, aircraft, harbor 等 |

### 计数模式

| counting_mode | 说明 |
|---------------|------|
| `overall` | 整张图像中目标的总数 |
| `regional` | 仅计数指定区域内的目标（需填 `region` 字段） |
| `with_reasoning` | 需推理的计数（如"有遮挡的建筑"） |

### 核心输出字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `count` | integer | 目标数量 |
| `confidence` | number | 计数置信度 |
| `detection_details` | array | 逐目标检测框（可选） |

---

> **相关文档**:
> - [接口规范](../interface-spec.md)
> - [目标计数模块详细设计](../modules/object-counting.md)

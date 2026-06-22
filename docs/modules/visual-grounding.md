# 视觉定位模块 — 详细设计

> **模块名**: `visual_grounding`  
> **负责人**: 队员D  
> **核心数据集**: VRSBench Referring  
> **主要指标**: Acc@0.5, Acc@0.7  

---

## 1. 模块概览

| 属性 | 值 |
|------|-----|
| **功能** | 根据自然语言描述，在遥感图像中定位特定目标 |
| **输入** | 图像 + 目标指代文本 |
| **输出** | 边界框坐标 [x1, y1, x2, y2]（归一化到[0,1]） |
| **训练数据** | VRSBench Referring (52,472条指代 + 边界框) |
| **目标 Acc@0.5** | > 40% |
| **目标参数量** | < 20M |

---

## 2. 接口定义

```python
class VisualGroundingModule(BaseModule):
    module_name = "visual_grounding"
    description = (
        "Locate specific objects in remote sensing images based on "
        "natural language referring expressions. Returns bounding box coordinates."
    )
    version = "0.1.0"

    input_schema = {
        "type": "object",
        "required": ["image", "referring_expression"],
        "properties": {
            "image": {"type": "string"},
            "referring_expression": {
                "type": "string",
                "description": "Natural language description of the target object",
                "example": "The tennis court on the left side of the image, surrounded by a brownish surface"
            }
        }
    }

    output_schema = {
        "type": "object",
        "required": ["status", "bbox", "iou_confidence"],
        "properties": {
            "status": {"type": "string"},
            "bbox": {
                "type": "array",
                "minItems": 4,
                "maxItems": 4,
                "items": {"type": "number"},
                "description": "[x1, y1, x2, y2] normalized to [0, 1]"
            },
            "bbox_type": {
                "type": "string",
                "enum": ["horizontal", "oriented"],
                "description": "HBB or OBB"
            },
            "angle": {
                "type": "number",
                "description": "Rotation angle in degrees (only for OBB)"
            },
            "iou_confidence": {"type": "number"},
            "is_unique_target": {
                "type": "boolean",
                "description": "Whether the target is unique in its category"
            },
            "inference_time_ms": {"type": "number"}
        }
    }

    supported_datasets = ["VRSBench"]
    weight_files = {"grounding_head": "weights/grounding_head.pth"}
```

---

## 3. 实现方案

视觉定位需要一个**独立的 Grounding Head**（轻量检测头），配合 MLLM 的视觉特征完成定位：

```
 输入: 图像 + "The tennis court on the left side"
       │
       ├──→ MLLM Vision Encoder → 视觉特征 F_vis
       │
       ├──→ MLLM Text Encoder → 文本特征 F_text
       │
       ▼
  ┌─────────────────────────┐
  │  跨模态融合模块           │
  │  F_fused = CrossAttn(    │
  │    Q=F_text, K/V=F_vis  │
  │  )                       │
  └───────────┬─────────────┘
              ▼
  ┌─────────────────────────┐
  │  Grounding Head          │
  │  - 边界框回归 (4通道)     │
  │  - IoU 置信度            │
  │  - 唯一性判断             │
  └───────────┬─────────────┘
              ▼
 输出: bbox=[0.15, 0.32, 0.48, 0.65], iou_conf=0.87
```

---

## 4. 知识蒸馏 / 跨任务迁移

> 视觉定位不采用传统"大模型作教师"的蒸馏方式，而是利用 GeoPix 模型的跨任务迁移来增强 Grounding Head。

### 迁移方案：GeoPix → Grounding Head

```
训练阶段                                        系统部署
┌────────────────────────────┐        ┌──────────────────────┐
│ GeoPix (跨任务教师)          │        │ Grounding Head (学生) │
│ 像素级遥感 MLLM              │  迁移  │ ~20M 参数             │
│ 含 Mask Predictor           │ ────▶ │ ~40MB (FP16)          │
│ 训练后删除 ❌                │        │ 进入系统 ✅            │
└────────────────────────────┘        └──────────────────────┘
```

### 迁移策略

| 要素 | 说明 |
|------|------|
| 软标签迁移 | 用 GeoPix 在 VRSBench Referring 上生成 bbox 伪标签 |
| 特征增强 | 复用 GeoPix CLM 模块的地理上下文特征（可选） |
| 数据增强 | GeoPixInstruct 数据集可作为额外训练样本 |

### 教师模型获取

- **GeoPix**：HuggingFace `Norman-ou/GeoPix-ft-sior_rsicap`，含预训练权重
- **GeoPixInstruct 数据集**：65,463 张图像，可筛选 Referring 子集用于训练

---

## 5. 评测指标

| 指标 | 说明 | 目标值 |
|------|------|--------|
| Acc@0.5 | IoU ≥ 0.5 的预测占比 | > 40% |
| Acc@0.7 | IoU ≥ 0.7 的预测占比 | > 25% |
| Mean IoU | 平均交并比 | > 0.45 |

---

> **相关文档**:
> - [视觉定位 JSON Schema](../schemas/visual-grounding.md)
> - [接口规范](../interface-spec.md)

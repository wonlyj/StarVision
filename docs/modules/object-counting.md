# 目标计数模块 — 详细设计

> **模块名**: `object_counting`  
> **负责人**: 队员D  
> **核心数据集**: VRSBench + MME-RealWorld RS + XLRS-Bench  
> **主要指标**: Accuracy, MAE, RMSE  

---

## 1. 模块概览

| 属性 | 值 |
|------|-----|
| **功能** | 统计遥感图像中特定类型目标的数量（整体或区域） |
| **输入** | 图像 + 目标类型描述 + （可选）区域描述 |
| **输出** | 计数值 |
| **训练数据** | VRSBench VQA (Quantity类6,374个) + MME-RealWorld RS (Counting子任务) + XLRS-Bench (OC+RC+CCR 3类计数共2,314个) |
| **目标参数量** | < 5M |
| **目标 Accuracy** | > 85% |

---

## 2. 实现策略

目标计数有两种实现路径：

```python
# 路径A: MLLM 直接计数（适合目标较大、数量较少的场景）
# 依赖 MLLM 的视觉理解能力直接输出数值

# 路径B: 专用轻量计数模块（推荐，适合XLRS-Bench级别的密集小目标）
# 使用 YOLO-Nano 检测 → 统计检测框数量 → 返回计数值

class ObjectCountingModule(BaseModule):
    module_name = "object_counting"
    description = "Count objects of specified types in remote sensing images."

    input_schema = {
        "type": "object",
        "required": ["image", "object_type"],
        "properties": {
            "image": {"type": "string"},
            "object_type": {
                "type": "string",
                "description": "Type of object to count",
                "example": "vehicle, ship, building, aircraft"
            },
            "region": {
                "type": "string",
                "description": "Optional: count only in a specific region",
                "example": "top left corner of the image"
            },
            "counting_mode": {
                "type": "string",
                "enum": ["overall", "regional", "with_reasoning"],
                "default": "overall"
            }
        }
    }

    output_schema = {
        "type": "object",
        "required": ["status", "count", "object_type"],
        "properties": {
            "status": {"type": "string"},
            "count": {"type": "integer"},
            "object_type": {"type": "string"},
            "confidence": {"type": "number"},
            "detection_details": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "bbox": {"type": "array", "items": {"type": "number"}},
                        "confidence": {"type": "number"}
                    }
                },
                "description": "Per-object detection details (optional)"
            },
            "inference_time_ms": {"type": "number"}
        }
    }

    supported_datasets = ["VRSBench", "MME-RealWorld", "XLRS-Bench"]
    weight_files = {"detector": "weights/object_detector.pth"}
```

---

## 3. 计数模式详解

| 模式 | 说明 | 数据集覆盖 |
|------|------|-----------|
| `overall` | 整张图像中指定类型的总数 | VRSBench Quantity, MME-RealWorld Counting |
| `regional` | 仅计数自然语言描述的区域内的目标 | XLRS-Bench RC |
| `with_reasoning` | 需推理的计数（如"功能正常的车辆数量"） | XLRS-Bench CCR |

---

## 4. 推荐方案：YOLO-Nano + 规则后处理

```
 输入: 图像 + object_type="vehicle"
       │
       ▼
  ┌─────────────────────┐
  │  YOLO-Nano 检测器    │  ← 轻量检测backbone (~5M)
  │  多类别目标检测       │
  └──────────┬──────────┘
             ▼
  ┌─────────────────────┐
  │  目标过滤 + 去重     │  ← 按 object_type 过滤
  │  + 区域限定（如适用） │  ← 按 region bbox 裁剪
  └──────────┬──────────┘
             ▼
  ┌─────────────────────┐
  │  计数统计             │
  │  count = len(dets)   │
  └──────────┬──────────┘
             ▼
 输出: count=15, confidence=0.92
```

---

## 5. 知识蒸馏方案

> 教师模型仅在训练阶段使用，训练完成后删除，不进入最终系统。

### 蒸馏路径：YOLOv8-L → YOLO-Nano

```
训练阶段（离线）                              系统部署
┌──────────────────────────┐         ┌─────────────────┐
│ YOLOv8-L (教师)           │         │ YOLO-Nano (学生) │
│ ~44M 参数                │  蒸馏   │ ~5M 参数         │
│ mAP50 52.3% (COCO)       │ ──────▶ │ ~10MB (INT8)     │
│ 训练后删除 ❌             │         │ 进入系统 ✅       │
└──────────────────────────┘         └─────────────────┘
```

### 蒸馏策略

| 策略要素 | 说明 |
|---------|------|
| 输出蒸馏 | KL 散度：教师 soft label vs 学生预测 |
| 特征蒸馏 | FPN 中间层特征图对齐（可选，β=0.05） |
| 温度参数 | T=3.0（检测任务通常用较低温度） |
| 损失权重 | α=0.5 硬标签 + 0.5 软标签 |

### 教师模型获取

- **YOLOv8-L**：Ultralytics 官方预训练权重，在 RS 检测数据（DOTA/DIOR）上微调 ~4h
- **备选教师**：YOLOv8-X（~68M，更高精度但训练更慢）

---

## 6. 评测指标

| 指标 | 说明 | 目标值 |
|------|------|--------|
| Accuracy | 精确匹配率（计数值==真值） | > 85% |
| MAE | 平均绝对误差 | < 1.5 |
| RMSE | 均方根误差 | < 3.0 |

### 分数据集目标

| 数据集 | 计数子任务 | 目标 Accuracy |
|--------|-----------|--------------|
| VRSBench | Quantity (6,374题) | > 85% |
| MME-RealWorld RS | Counting子任务 | > 80% |
| XLRS-Bench | OC (1,330题) | > 75% |
| XLRS-Bench | RC (502题) | > 70% |
| XLRS-Bench | CCR (482题) | > 65% |

---

> **相关文档**:
> - [目标计数 JSON Schema](../schemas/object-counting.md)
> - [接口规范](../interface-spec.md)

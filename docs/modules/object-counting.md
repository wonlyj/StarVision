# 目标计数模块 — 详细设计

> **模块名**: `object_counting`  
> **负责人**: 队员D  
> **训练数据集**: VRSBench + MME-RealWorld RS
> **压力评测**: XLRS-Bench（仅评测）
> **主要指标**: Accuracy, MAE, RMSE  

---

## 1. 模块概览

| 属性 | 值 |
|------|-----|
| **功能** | 统计遥感图像中特定类型目标的数量（整体或区域） |
| **输入** | 图像 + 目标类型描述 + （可选）区域描述 |
| **输出** | 计数值 |
| **训练数据** | VRSBench VQA Quantity + MME-RealWorld RS Counting |
| **目标参数量** | < 5M |
| **目标 Accuracy** | > 85% |

---

## 2. 实现策略

目标计数有两种实现路径：

```python
# 路径A: MLLM 直接计数（适合目标较大、数量较少的场景）
# 依赖 MLLM 的视觉理解能力直接输出数值

# 路径B: 专用轻量计数模块（推荐，用 XLRS-Bench 仅作压力评测）
# 使用 YOLO-Nano 检测 → 统计检测框数量 → 返回计数值

class ObjectCountingModule(BaseModule):
    module_name = "object_counting"
    # input_schema/output_schema 必须与对应 Schema 文档逐字段一致。
    supported_datasets = ["VRSBench", "MME-RealWorld"]
    weight_files = {"detector": "weights/object_detector.pth"}
```

输入/输出字段的唯一事实源是
[`docs/schemas/object-counting.md`](../schemas/object-counting.md)。模块不得复制或扩展
Schema，也不得覆写 `BaseModule.__call__`。

当前队长本机的 2026-07-09 训练交付中，`object_counting_delivery` 同时包含监督基线和
蒸馏两套产物，队长已将其确认为本模块第一轮训练结束标志。对比结果显示监督基线在
Accuracy、MAE、RMSE 上均优于 yolov8x-obb 蒸馏结果；若近期要集成展示，应优先采用监督基线
`supervised_baseline/weights/object_detector_best.pth`。项目默认生产路径仍是
`modules/object_counting/weights/object_detector.pth`，当前该默认路径尚未放入权重。第一轮
Accuracy 偏低，第二轮改进方向由队长和模块负责人后续确定。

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
> 当前一轮 yolov8x-obb 伪标签蒸馏未超过监督基线，因此蒸馏结果应作为对比证据保留，
> 不能在没有新证据时覆盖监督基线作为默认部署权重。

### 蒸馏路径：高精度 RS 检测教师 → 轻量学生

```
训练阶段（离线）                              系统部署
┌──────────────────────────┐         ┌─────────────────┐
│ RS 检测教师               │         │ 轻量学生          │
│ 固定划分上高精度          │  蒸馏   │ 目标 <5M 参数     │
│ mAP50 52.3% (COCO)       │ ──────▶ │ ~10MB (INT8)     │
│ 训练后删除 ❌             │         │ 进入系统 ✅       │
└──────────────────────────┘         └─────────────────┘
```

### 蒸馏策略

| 策略要素 | 说明 |
|---------|------|
| 输出蒸馏 | 分类、objectness/置信度和边界框分布 |
| 特征蒸馏 | FPN 中间层特征图对齐（按验证收益选用） |
| 计数一致性 | 教师与学生按类别/区域聚合后的计数差异 |
| 温度参数 | T=3.0（检测任务通常用较低温度） |
| 损失权重 | α=0.5 硬标签 + 0.5 软标签 |

### 教师模型获取

- **Ultralytics OBB**：在项目锁定版本中选择可用的 DOTA 预训练检查点，例如官方
  `yolo26x-obb.pt`；最大模型只是候选，必须先验证许可证、显存和目标数据性能。
- **MMRotate**：可使用 Oriented R-CNN 等 Apache-2.0 实现，在目标标签空间微调。
- 教师必须与学生使用相同训练/验证划分，并在固定验证集上显著优于学生基线。

XLRS-Bench 不得用于教师微调、伪标签生成、阈值选择或超参数搜索。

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

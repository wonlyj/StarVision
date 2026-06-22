# 变化检测模块 — 详细设计

> **模块名**: `change_detection`  
> **负责人**: 队员B  
> **核心数据集**: LEVIR-MCI  
> **主要指标**: MIoU  

---

## 1. 模块概览

| 属性 | 值 |
|------|-----|
| **功能** | 输入双时相遥感图像，输出像素级变化区域掩码 |
| **输入** | 两张同区域不同时期的遥感图像 (256×256 或更大) |
| **输出** | 变化掩码图 + 变化目标列表 + 逐类IoU |
| **模型选项** | 学生: TinyCD (5M) / ChangeFormer-Lite (5M)；教师: MCINet (50M) / SkySense (backbone 600M) / MTKD-CD |
| **训练数据** | LEVIR-MCI (10,077对双时相图像 + 掩码) |
| **目标参数量** | < 10M (轻量版) |
| **目标 MIoU** | > 80% |

---

## 2. 接口定义

```python
# modules/change_detection/src/module.py

class ChangeDetectionModule(BaseModule):
    module_name = "change_detection"
    description = (
        "Detect pixel-level changes between two remote sensing images "
        "of the same location taken at different times. Outputs a change "
        "mask with classes: 0=background, 1=changed_road, 2=changed_building."
    )
    version = "0.1.0"

    input_schema = {
        "type": "object",
        "required": ["image_t1", "image_t2"],
        "properties": {
            "image_t1": {
                "type": "string",
                "description": "Path to the first temporal image (earlier time)"
            },
            "image_t2": {
                "type": "string",
                "description": "Path to the second temporal image (later time)"
            },
            "return_mask_image": {
                "type": "boolean",
                "description": "Whether to return the mask as a base64-encoded image",
                "default": True
            },
            "confidence_threshold": {
                "type": "number",
                "description": "Confidence threshold for change classification",
                "default": 0.5,
                "minimum": 0.0,
                "maximum": 1.0
            }
        }
    }

    output_schema = {
        "type": "object",
        "required": ["status", "change_mask"],
        "properties": {
            "status": {"type": "string"},
            "change_mask": {
                "type": "string",
                "description": "Base64-encoded PNG of the change mask "
                               "(0=unchanged, 1=changed_road, 2=changed_building)"
            },
            "changed_objects": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "class": {"type": "string", "enum": ["road", "building"]},
                        "count": {"type": "integer"},
                        "bbox_list": {
                            "type": "array",
                            "items": {
                                "type": "array",
                                "minItems": 4,
                                "maxItems": 4,
                                "items": {"type": "number"}
                            }
                        },
                        "total_area_pixels": {"type": "integer"}
                    }
                }
            },
            "class_iou": {
                "type": "object",
                "description": "Estimated per-class IoU (model confidence)",
                "properties": {
                    "background": {"type": "number"},
                    "road": {"type": "number"},
                    "building": {"type": "number"}
                }
            },
            "miou": {"type": "number", "description": "Estimated Mean IoU"},
            "inference_time_ms": {"type": "number"}
        }
    }

    supported_datasets = ["LEVIR-MCI"]
    weight_files = {"detector": "weights/change_detector.pth"}
```

---

## 3. 推荐模型架构

### 方案A（轻量，推荐用于比赛）: TinyCD

```
  Input (T1, T2)
       │
       ├──────────┐
       ▼          ▼
  ┌─────────┐ ┌─────────┐
  │ ConvNeXt │ │ ConvNeXt │  共享权重的轻量CNN
  │  Tiny    │ │  Tiny    │
  └────┬────┘ └────┬────┘
       │          │
       ▼          ▼
  ┌──────────────────────┐
  │  差分特征计算          │
  │  Diff = |F2 - F1|     │
  └──────────┬───────────┘
             ▼
  ┌──────────────────────┐
  │  多尺度特征融合        │
  │  FPN + 注意力门控     │
  └──────────┬───────────┘
             ▼
  ┌──────────────────────┐
  │  变化分类头            │
  │  Conv1x1 → 3通道输出   │
  │  (背景/道路/建筑)      │
  └──────────────────────┘

  参数量: ~5M
  训练时间: ~2小时 (单张RTX 4090, 200 epochs)
  MIoU目标: > 80%
```

### 方案B（高精度，可选蒸馏教师）: MCINet

参考 LEVIR-CC 论文的 MCI 模型结构：
- Siamese Segformer-B1 backbone
- BI3 (Bi-temporal Iterative Interaction) layers
- LPE (Local Perception Enhancement) + GDFA (Global Difference Fusion Attention)
- 多尺度变化检测头

| 指标 | 值 |
|------|-----|
| 参数量 | ~50M |
| 训练时间 | ~8小时 (单张RTX 4090) |
| MIoU | 86.43% (论文报告) |

---

## 4. 知识蒸馏流程

```python
# modules/change_detection/scripts/distill.py

"""
变化检测知识蒸馏：MCINet (教师 ~50M, MIoU 86.43%) → TinyCD (学生 ~5M)

蒸馏策略：
  - 输出层蒸馏：KL散度损失 + 硬标签交叉熵损失的加权组合
  - 特征层蒸馏（可选）：中间层特征图对齐

损失函数:
  L_total = α * L_CE(y_student, y_true)           # 硬标签损失
          + (1-α) * L_KL(y_student, y_teacher)    # 软标签损失
          + β * L_feat(F_student, F_teacher)       # 特征对齐损失（可选）

其中:
  α = 0.3  (硬标签权重)
  β = 0.1  (特征损失权重)
  Temperature T = 4.0  (软化教师输出的温度参数)
"""

def train_student_with_distillation(
    teacher_model,      # 预训练的 MCINet
    student_model,      # 待训练的 TinyCD
    train_loader,       # LEVIR-MCI 训练数据
    epochs=200,
    alpha=0.3,
    temperature=4.0,
):
    for epoch in range(epochs):
        for batch in train_loader:
            img_t1, img_t2, mask_gt = batch

            # 教师模型前向（不更新梯度）
            with torch.no_grad():
                teacher_logits = teacher_model(img_t1, img_t2)
                teacher_soft = F.softmax(teacher_logits / temperature, dim=1)

            # 学生模型前向
            student_logits = student_model(img_t1, img_t2)
            student_soft = F.log_softmax(student_logits / temperature, dim=1)

            # 计算损失
            loss_hard = F.cross_entropy(student_logits, mask_gt)
            loss_soft = F.kl_div(student_soft, teacher_soft, reduction='batchmean')
            loss_soft = loss_soft * (temperature ** 2)  # 温度缩放补偿

            loss = alpha * loss_hard + (1 - alpha) * loss_soft

            loss.backward()
            optimizer.step()
```

---

### 备选教师模型

除 MCINet 外，以下模型也可作为蒸馏教师（训练后删除，不进入系统）：

| 教师模型 | 规模 | MIoU/F1 | 来源 | 适用场景 |
|---------|------|---------|------|---------|
| **SkySense backbone** | ~600M (SwinV2-H) | 多任务 SOTA | CVPR 2024, 权重已开源 | 特征蒸馏：抽取 backbone 特征监督 TinyCD 中间层 |
| **MTKD-CD** | 多教师集成 | 比赛第1名 | IEEE TGRS 2026, 权重已开源 | 多教师框架：3个按变化面积分区的教师联合蒸馏 |
| **ChangeFormer** | ~85M | F1 90.5% | GitHub 开源 | 备选教师：比 MCINet 更重但可能更高精度 |
| **DEO (CVPR 2026)** | 双教师 | +1.2pp vs baseline | 项目页 open | 对比蒸馏：多光谱+光学 VFM 双教师 |

> **推荐策略**（按优先级）：
> 1. 首选 MCINet → TinyCD（已验证路径，MIoU 86%→80%）
> 2. 如果精度不足，加入 SkySense backbone 作为第二教师（多教师蒸馏，**MTKD-CD 框架**可直接复用）
> 3. ChangeFormer 作为 MCINet 推理失败时的替补教师

---
> - [变化检测 JSON Schema](../schemas/change-detection.md)
> - [接口规范](../interface-spec.md)

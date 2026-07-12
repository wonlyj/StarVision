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
| **模型选项** | 学生: TinyCD / ChangeFormer-Lite；教师候选: MCI model / ChangeMamba / SkySense 特征 |
| **训练数据** | LEVIR-MCI (10,077对双时相图像 + 掩码) |
| **目标参数量** | < 10M (轻量版) |
| **目标 MIoU** | > 80% |

---

## 2. 接口契约

输入/输出字段的唯一事实源是
[`docs/schemas/change-detection.md`](../schemas/change-detection.md)。不得在实现中使用旧字段
`change_mask`、`class_iou` 或 `miou`；当前规范字段包括
`change_mask_data`、`changed_objects` 和 `estimated_miou`。

```python
# modules/change_detection/src/module.py

class ChangeDetectionModule(BaseModule):
    module_name = "change_detection"
    version = "0.1.0"
    # input_schema/output_schema 必须与对应 Schema 文档逐字段一致。
    supported_datasets = ["LEVIR-MCI"]
    weight_files = {"detector": "weights/change_detector.pth"}
```

当前队长本机的 2026-07-09 训练交付中，实际落位文件为
`modules/change_detection/weights/change_detector_best.pth` 和
`modules/change_detection/weights/change_detector_ca_best_distill.pth`。其中
`change_detector_ca_best_distill.pth` 是当前推荐的 Change-Agent 蒸馏 best checkpoint。队长已将
这组监督/蒸馏产物确认为本模块第一轮训练结束标志，但 Macro MIoU 距训练方案目标仍有距离。
若要按默认 `weight_files` 或 `configs/default.yaml` 直接运行，需要复制/重命名推荐权重为
`change_detector.pth`，或显式设置 `modules.change_detection.checkpoint`。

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

### 方案B（高精度，可选蒸馏教师）: MCI model

参考 LEVIR-CC 论文的 MCI 模型结构：
- Siamese Segformer-B1 backbone
- BI3 (Bi-temporal Iterative Interaction) layers
- LPE (Local Perception Enhancement) + GDFA (Global Difference Fusion Attention)
- 多尺度变化检测头

| 指标 | 值 |
|------|-----|
| 参数量 | ~50M |
| 训练时间 | ~8小时 (单张RTX 4090) |
| MIoU | 以官方论文结果为参考，必须在本项目固定划分上重新复现 |

---

## 4. 知识蒸馏流程

```python
# modules/change_detection/scripts/distill.py

"""
变化检测知识蒸馏：MCI model（教师）→ TinyCD（学生）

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
    teacher_model,      # 在相同数据划分上复现的 MCI model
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

除 MCI model 外，以下模型也可作为教师候选（训练后删除，不进入系统）：

| 教师模型 | 规模 | MIoU/F1 | 来源 | 适用场景 |
|---------|------|---------|------|---------|
| **ChangeMamba** | 以官方配置为准 | 官方代码/检查点 | 变化检测专用模型 | 输出或特征教师候选 |
| **SkySense backbone** | 以官方配置为准 | CVPR 2024 官方仓库 | 遥感基础模型 | 仅在同数据划分微调后作为特征教师 |
| **ChangeFormer** | 以官方配置为准 | 官方/作者仓库 | 变化检测模型 | 备选输出教师 |
| **MTKD-CD** | 框架，不是单一模型 | 2025 预印本与官方代码 | 多教师知识蒸馏 | 可借鉴教师划分和联合蒸馏流程 |

> **推荐策略**（按优先级）：
> 1. 首选 MCI model → TinyCD，并先完成学生、教师的同划分基线。
> 2. 只有教师在固定验证集上显著优于学生时才开始蒸馏。
> 3. 精度不足时再评估 ChangeMamba 或 SkySense 特征教师；MTKD-CD 仅作为流程参考，不能当作可直接下载的单一教师检查点。
> 4. 至少交付学生基线、教师基线和蒸馏结果；消融实验为建议项。

---
> - [变化检测 JSON Schema](../schemas/change-detection.md)
> - [接口规范](../interface-spec.md)

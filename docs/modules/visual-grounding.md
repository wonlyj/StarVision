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

## 2. 接口契约

### 当前部署状态

队长已批准第二轮 seed3407 best-mean-IoU checkpoint，默认路径为
`modules/visual_grounding/weights/grounding_head.pth`。训练交付完整 val、本机固定 100 条
部署测评和默认路径真实验收均已归档到 `docs/second-round-evaluation/visual_grounding/`。

输入/输出字段的唯一事实源是
[`docs/schemas/visual-grounding.md`](../schemas/visual-grounding.md)。模块不得复制或扩展
Schema，也不得覆写 `BaseModule.__call__`。

部署 Grounding Head 的词表来自 VRSBench 英文指代表达。简单中文“目标类别 + 图像粗方位”
会在模块内部规范化为 VRSBench 风格英文再编码，结构化输出仍原样回显用户输入。规则只覆盖
单一已知类别、颜色/大小修饰词和左、右、上、下、中心及四角方位；包含多个目标类别或复杂
参照关系的表达保持原样，不能把规则转换宣称为完整中文视觉定位能力。

```python
class VisualGroundingModule(BaseModule):
    module_name = "visual_grounding"
    version = "0.1.0"
    # input_schema/output_schema 必须与对应 Schema 文档逐字段一致。
    supported_datasets = ["VRSBench"]
    weight_files = {"grounding_head": "weights/grounding_head.pth"}
```

---

## 3. 实现方案

视觉定位需要一个**独立的 Grounding Head**（轻量检测头），可通过
`shared/vision_encoder.py` 抽象复用 MLLM 视觉特征。模块不得导入
`orchestrator`，配置文件只保存编码器类型、模型路径等可序列化参数；单元测试应注入或
mock 共享编码器行为。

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

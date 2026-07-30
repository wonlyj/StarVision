# 图像描述模块 — 详细设计

> **模块名**: `image_captioning`  
> **负责人**: 队员C  
> **核心数据集**: VRSBench  
> **主要指标**: BLEU-4, METEOR, ROUGE_L, CIDEr, CHAIR  

---

## 1. 模块概览

| 属性 | 值 |
|------|-----|
| **功能** | 输入单张遥感图像，输出3-7句详细描述 |
| **输入** | 单张遥感图像 (512×512) |
| **输出** | 详细英文/中文描述（目标50词以上） |
| **训练数据** | VRSBench Caption (29,614条验证描述) |
| **目标 CIDEr** | > 30 |

---

## 2. 接口契约

### 当前部署状态

`image_captioning` 未参加 2026-07 的五模块第二轮训练，继续使用
`modules/image_captioning/weights/lora_adapter` 下的第一轮 adapter。第一轮默认路径真实验收
保存在 `docs/first-round-evaluation/acceptance/image_captioning.json`。

输入/输出字段的唯一事实源是
[`docs/schemas/image-captioning.md`](../schemas/image-captioning.md)。模块不得复制或扩展
Schema，也不得覆写 `BaseModule.__call__`。

```python
class ImageCaptioningModule(BaseModule):
    module_name = "image_captioning"
    version = "0.1.0"
    # input_schema/output_schema 必须与对应 Schema 文档逐字段一致。
    supported_datasets = ["VRSBench"]
    weight_files = {"adapter": "weights/lora_adapter"}
```

`_load_model()` 必须返回
`get_shared_mllm_handle(self.config, adapter_name=..., adapter_path=...)`，
不得在模块内再次加载 Qwen2-VL 基座。调用句柄的 `processor` 和 `generate()` 时，
运行时会按需加载并在完整推理期间锁定本模块 adapter。

CHAIR 是离线评测指标，不是模块应自行估计的输出字段；其数值表示幻觉率，越低越好。
VRSBench 人工描述是监督金标准。教师生成描述只能作为软标签或额外样本，并记录模型、
版本、Prompt、置信度和过滤规则。

---

## 3. 训练数据格式（VRSBench Caption）

VRSBench 的描述**已通过人工验证**，比纯 GPT 生成的数据更可靠。

```json
{
  "image": "vrsbench_000001.png",
  "caption": "The high-resolution aerial image from GoogleEarth shows a waterfront scene with residential areas and harbor facilities. Three distinct harbors can be seen, one located on the left side and another on the right side of the image. Between them, there are homes with different colored rooftops, green lawns, and driveways. A ship is docked in the central part of the bottom edge, and the water body exhibits gentle ripples. Various small vehicles are scattered throughout the residential area, parked near the houses."
}
```

---

## 4. 输出风格说明

| style | 说明 | 示例词数 |
|-------|------|---------|
| `detailed` | 详细描述，覆盖物体类型、数量、颜色、位置、场景特征 | 50-200词 |
| `concise` | 简洁描述，1-2句话概括 | 10-30词 |
| `bullet_points` | 要点列表格式 | 3-8条要点 |

---

## 5. 评测指标

| 指标 | 说明 | 目标值 |
|------|------|--------|
| BLEU-4 | 4-gram 精确匹配率 | > 40% |
| METEOR | 同义词/词形变化的召回率 | > 35% |
| ROUGE_L | 最长公共子序列 F1 | > 50% |
| CIDEr | 基于 TF-IDF 的共识度 | > 30 |
| CHAIR | 幻觉率（越低越好） | < 15% |

---

> **相关文档**:
> - [图像描述 JSON Schema](../schemas/image-captioning.md)
> - [接口规范](../interface-spec.md)
> - [基础 MLLM 选型与教师模型报告](../基础MLLM选型与教师模型研究报告.html) — GeoPix 数据增强参考
- [训练指南](../training-guide.md) — 8-bit QLoRA 训练环境、代码、调试

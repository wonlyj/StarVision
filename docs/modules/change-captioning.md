# 变化描述模块 — 详细设计

> **模块名**: `change_captioning`  
> **负责人**: 队员B  
> **核心数据集**: LEVIR-MCI  
> **主要指标**: BLEU-4, METEOR, ROUGE_L, CIDEr-D  

---

## 1. 模块概览

| 属性 | 值 |
|------|-----|
| **功能** | 输入双时相遥感图像，输出描述变化内容的自然语言 |
| **输入** | 两张同区域不同时期的遥感图像 |
| **输出** | 1-3句英文/中文描述变化内容的文本 |
| **实现方式** | 复用 MLLM 的文本生成能力（通过指令微调获得变化描述能力） |
| **训练数据** | LEVIR-MCI (每对图像5条参考描述) |
| **目标 BLEU-4** | > 60% |

---

## 2. 实现方案

变化描述模块**不单独加载模型**，而是作为 MLLM 调度中心的一个"技能"。通过指令微调，MLLM 学会在看到双时相图像时生成变化描述。

```python
# modules/change_captioning/src/module.py

class ChangeCaptioningModule(BaseModule):
    """
    变化描述模块。

    注意：此模块依赖 MLLM 调度中心的文本生成能力。
    它本身不加载独立模型，而是将任务委托给 MLLM。
    """
    module_name = "change_captioning"
    description = (
        "Generate natural language descriptions of changes between "
        "two remote sensing images of the same location."
    )
    version = "0.1.0"

    input_schema = {
        "type": "object",
        "required": ["image_t1", "image_t2"],
        "properties": {
            "image_t1": {"type": "string"},
            "image_t2": {"type": "string"},
            "language": {
                "type": "string",
                "enum": ["en", "zh"],
                "default": "zh"
            },
            "detailed": {
                "type": "boolean",
                "description": "Whether to generate detailed descriptions",
                "default": True
            }
        }
    }

    output_schema = {
        "type": "object",
        "required": ["status", "caption"],
        "properties": {
            "status": {"type": "string"},
            "caption": {"type": "string", "description": "Change description text"},
            "bleu4_estimate": {"type": "number"},
            "inference_time_ms": {"type": "number"}
        }
    }

    supported_datasets = ["LEVIR-MCI"]
    weight_files = {}  # 无独立权重，使用 MLLM

    def _load_model(self):
        # 不加载独立模型
        return None

    def __call__(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        变化描述通过 MLLM 的 instruct 能力实现。
        此模块作为 MLLM 的 "prompt wrapper"。
        """
        # 构建指令
        prompt = self._build_captioning_prompt(
            inputs["image_t1"],
            inputs["image_t2"],
            inputs.get("language", "zh"),
            inputs.get("detailed", True),
        )

        # 委托给 MLLM（通过全局引用或依赖注入）
        # 实际调用由调度中心完成
        return {
            "status": "success",
            "module": self.module_name,
            "caption": "",  # 由 MLLM 填充
            "prompt_for_mllm": prompt,
        }

    def _build_captioning_prompt(self, img1, img2, lang, detailed):
        if lang == "zh":
            base = "请仔细观察以下两张同区域的遥感图像，"
            if detailed:
                base += "详细描述两时相之间的地表变化，包括变化的物体类型、数量、空间位置关系等。"
            else:
                base += "用1-2句话概括主要变化。"
        else:
            base = "Observe the two remote sensing images of the same location. "
            if detailed:
                base += "Describe the changes in detail, including object types, counts, and spatial relationships."
            else:
                base += "Summarize the main changes in 1-2 sentences."
        return base
```

---

## 3. 训练数据格式

LEVIR-MCI 每对图像有 **5条** 参考描述，全部可用于训练。

```json
{
  "image_t1": "train_000001_A.png",
  "image_t2": "train_000001_B.png",
  "conversations": [
    {
      "role": "user",
      "content": "请描述这两张遥感图像之间的变化。"
    },
    {
      "role": "assistant",
      "content": "一些房屋整齐地建在两条道路的两侧。"
    }
  ]
}
```

---

## 4. 评测指标

| 指标 | 说明 | 目标值 |
|------|------|--------|
| BLEU-4 | 4-gram 精确匹配率 | > 60% |
| METEOR | 同义词/词形变化的召回率 | > 40% |
| ROUGE_L | 最长公共子序列的 F1 | > 65% |
| CIDEr-D | 基于 TF-IDF 的共识度 | > 120 |

---

> **相关文档**:
> - [变化描述 JSON Schema](../schemas/change-captioning.md)
> - [接口规范](../interface-spec.md)
> - [基础 MLLM 选型与教师模型报告](../../基础MLLM选型与教师模型研究报告.html) — GeoPix 数据增强参考
- [训练指南](../training-guide.md) — 8-bit QLoRA 训练环境、代码、调试

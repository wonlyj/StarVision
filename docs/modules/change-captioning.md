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
| **实现方式** | Qwen2-VL 基座 + 本模块 LoRA adapter |
| **训练数据** | LEVIR-MCI (每对图像5条参考描述) |
| **目标 BLEU-4** | > 60% |

---

## 2. 实现方案与接口契约

输入/输出字段的唯一事实源是
[`docs/schemas/change-captioning.md`](../schemas/change-captioning.md)。本设计文档不复制
Schema，避免字段漂移。

变化描述是独立任务模块。它可以复用与调度中心相同的 Qwen2-VL 基座文件，但必须自行加载本模块的 LoRA adapter，并从 `_load_model()` 返回可推理模型。模块不得导入或回调调度中心，也不得覆写 `BaseModule.__call__`。

当前 `LazyModuleLoader` 负责模块级按需加载和卸载，并避免同一模块重复调用 `_load_model()`；它尚不保证多个 LoRA 模块共享同一个内存基座实例。因此实现必须先保证独立正确，跨模块基座实例复用属于后续运行时优化。

```python
# modules/change_captioning/src/module.py

class ChangeCaptioningModule(BaseModule):
    module_name = "change_captioning"
    version = "0.1.0"
    # input_schema/output_schema 必须与对应 Schema 文档逐字段一致。
    supported_datasets = ["LEVIR-MCI"]
    weight_files = {"adapter": "weights/lora_adapter"}

    def _load_model(self):
        base_model = load_quantized_qwen2_vl(self.config["model_path"])
        return load_peft_adapter(base_model, self.config["adapter_path"])

    def preprocess(self, inputs):
        return build_dual_image_inputs(self.processor, inputs)

    def infer(self, processed_inputs):
        return self.model.generate(**processed_inputs)

    def postprocess(self, raw_outputs, inputs):
        caption = self.processor.decode(raw_outputs[0], skip_special_tokens=True)
        return {
            "caption": caption,
            "language": inputs.get("language", "zh"),
            "word_count": count_words(caption),
        }
```

上例中的加载和预处理函数为实现占位符。实际配置必须来自全局/模块 YAML 或 CLI，
不能硬编码本机路径。`postprocess()` 只能返回 Schema 已声明的业务字段；状态和计时由
`BaseModule.__call__` 注入。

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
> - [基础 MLLM 选型与教师模型报告](../基础MLLM选型与教师模型研究报告.html) — GeoPix 数据增强参考
- [训练指南](../training-guide.md) — 8-bit QLoRA 训练环境、代码、调试

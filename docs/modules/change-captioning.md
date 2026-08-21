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

### 当前部署状态

第二轮保持双图输入、Schema 和共享 MLLM 运行时不变。队长已批准 seed17 rank32
attention-only adapter，默认目录为 `modules/change_captioning/weights/lora_adapter`，本机固定
30 条和默认路径真实验收通过。训练策略与冻结执行包继续作为复现依据，当前结果见
`docs/second-round-evaluation/change_captioning/`。

输入/输出字段的唯一事实源是
[`docs/schemas/change-captioning.md`](../schemas/change-captioning.md)。本设计文档不复制
Schema，避免字段漂移。

变化描述是独立任务模块。它通过 `shared.mllm_runtime` 获取共享 Qwen2-VL 基座和本模块
LoRA adapter，不得自行再次加载基座，不得导入或回调调度中心，也不得覆写
`BaseModule.__call__`。

```python
# modules/change_captioning/src/module.py

class ChangeCaptioningModule(BaseModule):
    module_name = "change_captioning"
    version = "0.1.0"
    # input_schema/output_schema 必须与对应 Schema 文档逐字段一致。
    supported_datasets = ["LEVIR-MCI"]
    weight_files = {"adapter": "weights/lora_adapter"}

    def _load_model(self):
        from shared.mllm_runtime import get_shared_mllm_handle

        return get_shared_mllm_handle(
            self.config,
            adapter_name=self.config.get(
                "adapter_name",
                self.module_name,
            ),
            adapter_path=self.config["adapter_path"],
        )

    def preprocess(self, inputs):
        return build_dual_image_inputs(self.model.processor, inputs)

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

上例中的预处理函数为实现占位符。实际配置必须来自全局/模块 YAML 或 CLI，
不能硬编码本机路径。`postprocess()` 只能返回 Schema 已声明的业务字段；状态和计时由
`BaseModule.__call__` 注入。

当前 LoRA adapter 以 LEVIR-MCI 英文参考描述为主要训练分布。生产推理统一先生成英文事实
描述；当请求 `language=zh` 时，再复用同一共享基座做遥感语义约束翻译。翻译必须保持变化
方向、对象、数量与空间关系，并将 `woods/woodland/forest` 解释为“林地/树林”而非材料意义
的“木头”。这样中英文选择只改变表达语言，不应改变模型判断出的变化事实。

真实 Qwen2-VL 预处理必须使用 processor 的 chat template 表达两张图像，例如消息
content 中依次包含两个 `image` 项和一个 `text` 项。禁止只向 processor 传普通文本和
`images=[image_t1, image_t2]`，因为这可能生成 `pixel_values` 却没有在 `input_ids`
中生成对应 image token。单元测试应验证图像 token 数与输入图像数一致。生成后只解码
新增 token，避免把输入 prompt 混入变化描述。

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

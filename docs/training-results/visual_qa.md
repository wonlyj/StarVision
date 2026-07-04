# visual_qa 训练结果记录

> 记录日期: 2026-07-04
> 模块负责人: 队员C
> 训练产物来源: `C:\Users\Administrator\Desktop\模块训练结果\visual_qa_delivery`

## 产物放置

训练交付包包含 LoRA adapter:

```text
visual_qa_delivery/lora_adapter/
  adapter_config.json
  adapter_model.safetensors
  chat_template.jinja
  processor_config.json
  tokenizer_config.json
  tokenizer.json
  README.md
```

项目默认生产路径为:

```text
modules/visual_qa/weights/lora_adapter/
```

当前队长侧真实验收直接使用交付包路径覆盖 `modules.visual_qa.adapter_path`，未把 adapter 复制进 Git。后续若要按默认配置运行，需由队长把交付包复制到默认生产路径；权重、tokenizer sidecar 和训练产物仍不提交普通 Git。

## 训练摘要

| 项目 | 内容 |
| --- | --- |
| 数据集 | VRSBench VQA |
| 训练样本 | 85,813 条 |
| 评测样本 | 37,409 条 |
| MME-RealWorld | 本轮未使用 |
| 基座模型 | Qwen2-VL-2B-Instruct |
| 训练方法 | 8-bit QLoRA |
| LoRA rank | 64 |
| LoRA alpha | 128 |
| Epochs | 1 |
| Batch size | 4 |
| Learning rate | 2e-4 |
| 训练耗时 | 9.83 小时 |
| 峰值显存 | 20,400 MiB |
| GPU | NVIDIA RTX 4090 D 24GB |
| 训练 loss | 0.2516 |

训练命令摘要:

```bash
python3 -u -m modules.visual_qa.scripts.train \
  --train-jsonl outputs/visual_qa/vrsbench_train.jsonl \
  --base-model models/Qwen2-VL-2B-Instruct \
  --output outputs/visual_qa/lora_adapter \
  --language zh \
  --lora-r 64 \
  --lora-alpha 128 \
  --epochs 1 \
  --batch-size 4 \
  --learning-rate 2e-4 \
  --precision 8bit
```

## 评测摘要

| 指标 | 数值 |
| --- | ---: |
| Overall accuracy | 0.668181 |
| Refusal accuracy | 0.999973 |
| Presence | 0.912697 |
| Scene | 0.690976 |
| Reasoning | 0.646341 |
| Shape | 0.635980 |
| Color | 0.620282 |
| Object category | 0.583503 |
| Position | 0.575669 |
| Size | 0.542038 |
| Direction | 0.442348 |

结论：第一轮 VRSBench VQA 全量评测可作为有效训练结果；弱项集中在 direction、size、position、object_category。若进入第二轮优化，优先做题型重加权或补充对应题型样本。

## 推理路径验收

队长侧真实权重验收报告:

```text
docs/training-results/visual_qa_real_acceptance.json
```

队长侧 2026-07-04 验收命令:

```powershell
& 'D:\anaconda3\envs\starvision\python.exe' scripts\accept_module.py `
  --module visual_qa `
  --real `
  --input-file modules\visual_qa\tests\fixtures\smoke_input.json `
  --set orchestrator.mllm_model=models/Qwen2-VL-2B-Instruct `
  --set orchestrator.mllm_local_files_only=true `
  --set modules.visual_qa.adapter_path='C:\Users\Administrator\Desktop\模块训练结果\visual_qa_delivery\lora_adapter' `
  --json `
  --output docs\training-results\visual_qa_real_acceptance.json
```

验收结果:

| 项目 | 结果 |
| --- | --- |
| 验收状态 | PASS |
| 真实调用耗时 | 8,833.04 ms |
| CUDA peak allocated | 2,023.13 MiB |
| 输出 Schema | PASS |
| 产物是否进入普通 Git | 否 |

## 后续动作

1. 队长决定是否把交付包复制到 `modules/visual_qa/weights/lora_adapter/`，用于默认生产配置验收。
2. 不提交 adapter 权重和 tokenizer/processor sidecar 到普通 Git。
3. 若要二轮优化，优先处理 direction、size、position、object_category 题型。

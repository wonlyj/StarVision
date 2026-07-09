# change_captioning 训练结果记录

> 记录日期: 2026-07-09
> 模块负责人: 队员B
> 训练产物来源: `C:\Users\Administrator\Desktop\模块训练结果\change_captioning_delivery`

## 队长口径

当前交付 LoRA adapter 视为 `change_captioning` 第一轮训练结束标志。该结论不等于最终质量达标；后续需要补队长本机 `accept_module.py --real` 验收，并复查双图变化描述质量和样例输出，具体第二轮优化方向待定。

## 产物放置

队长本机项目内当前已有:

```text
modules/change_captioning/weights/lora_adapter/
  adapter_config.json
  adapter_model.safetensors
  chat_template.jinja
  processor_config.json
  tokenizer_config.json
  README.md
```

该目录只作为本机/最终发布候选产物使用，不提交普通 Git。最终是否进入 Git LFS、Release
附件或外部分发，由队长统一决定。

## 训练摘要

| 项目 | 内容 |
| --- | --- |
| 数据集 | LEVIR-MCI |
| 训练样本 | 34,075 条 Qwen2-VL chat 样本 |
| 图像对 | 6,815 对，每对 5 条描述 |
| 基座模型 | Qwen2-VL-2B-Instruct |
| 训练方法 | 8-bit QLoRA |
| LoRA rank | 64 |
| LoRA alpha | 128 |
| Epochs | 3 |
| Batch size | 4 |
| Learning rate | 2e-4 |
| 训练步数 | 25,557 |
| 训练耗时 | 5 小时 17 分钟 |
| 峰值显存 | 约 17.7GB |
| GPU | NVIDIA RTX 4090 D 24GB |
| 最终训练 loss | 0.4685 |

## 评测与验收摘要

交付说明记录:

```text
pytest: 22/22 PASS
accept_module.py: 17/17 PASS
```

当前交付包说明中的自动指标为训练过程/抽样链路记录，不应替代队长侧真实 adapter
`accept_module.py --real` 验收。队长本机已经有默认 adapter 路径，建议后续补一次真实验收报告:

```powershell
& 'D:\anaconda3\envs\starvision\python.exe' scripts\accept_module.py `
  --module change_captioning `
  --real `
  --input-file modules\change_captioning\tests\fixtures\smoke_input.json `
  --set orchestrator.mllm_model=models/Qwen2-VL-2B-Instruct `
  --set orchestrator.mllm_local_files_only=true `
  --json `
  --output docs\training-results\change_captioning_real_acceptance.json
```

## 注意事项

`change_captioning` 是双图 LoRA 模块，真实预处理必须通过 Qwen2-VL chat template 放入两个
image content/token，并只解码新增 token。mock smoke 只能证明接口闭环，不能证明真实双图
adapter 推理正确。

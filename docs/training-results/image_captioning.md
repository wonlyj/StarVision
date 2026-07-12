# image_captioning 训练结果记录

> 记录日期: 2026-07-04
> 模块负责人: 队员C
> 训练产物来源: `C:\Users\Administrator\Desktop\模块训练结果\image_captioning_delivery`

## 队长口径

当前交付 LoRA adapter 和真实验收报告视为 `image_captioning` 第一轮训练结束标志。该结论不等于最终效果达标；后续仍需复查 BLEU/CIDEr/CHAIR 等指标口径、整理展示样例，并优化真实推理耗时。

## 产物放置

生产推理所需 LoRA adapter 已放置在本地项目目录:

```text
modules/image_captioning/weights/lora_adapter/
  adapter_config.json
  adapter_model.safetensors
  chat_template.jinja
  processor_config.json
  tokenizer_config.json
  tokenizer.json
  README.md
```

该目录只作为本地/最终发布产物使用，日常开发不提交普通 Git。最终是否进入 Git LFS、Release 附件或外部分发，由队长统一决定。

## 训练摘要

| 项目 | 内容 |
| --- | --- |
| 数据集 | VRSBench Caption |
| 训练样本 | 20,264 条 |
| 评测样本 | 9,350 unique 图片，每图 1 条参考 caption |
| 基座模型 | Qwen2-VL-2B-Instruct |
| 训练方法 | 8-bit QLoRA |
| LoRA rank | 64 |
| LoRA alpha | 128 |
| Epochs | 3 |
| Batch size | 4 |
| Learning rate | 2e-4 |
| 训练耗时 | 7.48 小时 |
| 峰值显存 | 17,690 MiB |
| GPU | NVIDIA RTX 4090 D 24GB |
| 训练 loss | 1.127 |

训练命令摘要:

```powershell
python3 -u -m modules.image_captioning.scripts.train `
  --train-jsonl outputs/image_captioning/train.jsonl `
  --base-model models/Qwen2-VL-2B-Instruct `
  --output outputs/image_captioning/lora_adapter `
  --language en `
  --style detailed `
  --lora-r 64 `
  --lora-alpha 128 `
  --epochs 3 `
  --batch-size 4 `
  --learning-rate 2e-4 `
  --precision 8bit
```

## 评测摘要

评测集抽样: 1,000 条。

| 指标 | 数值 |
| --- | ---: |
| BLEU-4 | 0.132436 |
| METEOR proxy | 0.495793 |
| ROUGE-L | 0.381725 |
| CIDEr proxy | 0.217405 |
| CHAIR | 未计算 |

说明: 当前 `evaluate.py` 中 BLEU-4 和 CIDEr 为简化近似实现，且 VRSBench eval 每图只有 1 条参考 caption，因此指标不可直接与论文标准 CIDEr-D 或多参考 caption 设置横向比较。该结果用于队内版本追踪和训练产物验收。

## 推理路径验收

训练交付说明中提到的 `module.infer` 真实模型路径问题已在后续 `main` 修复。当前 MLLM-LoRA 模块验收标准要求:

- `generate()` 不允许收到 `prompt`、`language`、`style`、`question` 等辅助字段。
- processor 输出的 tensor 必须在真实推理路径中搬到模型设备。
- `accept_module.py --smoke --mock` 只覆盖 mock 闭环，不能替代真实推理路径 fake-real 回归测试。

已合入 `main` 的相关修复:

```text
ca53354 fix(image_captioning): clean generation kwargs (#14)
43d2b1e fix(change_captioning): align real generation inputs (#15)
095cfb1 merge: integrate visual qa generation input fix
```

队长侧真实权重验收报告:

```text
docs/training-results/image_captioning_real_acceptance.json
```

本次验收使用 `accept_module.py --module image_captioning --real` 加载本地 Qwen2-VL-2B-Instruct 与 `modules/image_captioning/weights/lora_adapter/`，确认真实 `module.__call__` 输出符合 Schema。

队长侧 2026-07-04 复验命令:

```powershell
& 'D:\anaconda3\envs\starvision\python.exe' scripts\accept_module.py `
  --module image_captioning `
  --real `
  --input-file modules\image_captioning\tests\fixtures\smoke_input.json `
  --set orchestrator.mllm_model=models/Qwen2-VL-2B-Instruct `
  --set orchestrator.mllm_local_files_only=true `
  --json `
  --output docs\training-results\image_captioning_real_acceptance.json
```

复验结果:

| 项目 | 结果 |
| --- | --- |
| 验收状态 | PASS |
| 真实调用耗时 | 20,224.61 ms |
| CUDA peak allocated | 2,023.13 MiB |
| 输出 Schema | PASS |
| 产物是否进入普通 Git | 否 |

## 后续动作

1. 在本地保留 `modules/image_captioning/weights/lora_adapter/` 用于真实推理和评测。
2. 不提交 adapter 权重和 tokenizer/processor sidecar 到普通 Git。
3. 当前第一轮训练已结束，但第二轮仍需围绕指标口径、样例质量和真实推理耗时继续改进。
4. 所有模块训练产物收齐后，统一决定 Git LFS、Release 附件或外部分发策略。

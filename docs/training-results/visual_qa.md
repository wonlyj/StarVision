# visual_qa 训练结果记录

> 首轮记录日期: 2026-07-04
> 最近复核日期: 2026-07-31
> 模块负责人: 队员C
> 第一轮产物标识: `<FIRST_ROUND_DELIVERY_ROOT>/visual_qa_delivery`
> 第二轮产物标识: `<ROUND2_DELIVERY_ROOT>/visual_qa`

## 当前口径

队长已批准第二轮 clean_weak_rebalance_v1 seed42 adapter。权重已替换到
`modules/visual_qa/weights/lora_adapter`，48 条固定题型样本和默认路径真实验收通过。
固定样本中 reasoning 仅 4 条，结果不得外推为官方完整 val。

## 第一轮历史产物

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

当前队长本机项目内已经存在默认生产路径:

```text
modules/visual_qa/weights/lora_adapter/
```

2026-07-04 的第一轮真实验收曾使用交付包绝对路径覆盖 adapter；第二轮替换后已完成不覆盖
adapter 的默认路径复验。权重、tokenizer sidecar 和训练产物仍不提交普通 Git。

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

结论（2026-07-13 复核后修订）：该表保留为第一轮历史记录和真实链路证据，但不能作为
干净监督 baseline。首轮 collator 在 left padding 下发生 prompt-label 泄漏，且
`object quantity` 被并入 `object_category`；旧的分题型表和拒答指标口径不可直接用于二轮选型。

## 推理路径验收

第一轮队长侧真实权重验收已由第二轮默认路径报告取代。当前报告：

```text
docs/second-round-evaluation/visual_qa/post-replacement-acceptance.json
```

第一轮验收结果（历史）:

| 项目 | 结果 |
| --- | --- |
| 验收状态 | PASS |
| 真实调用耗时 | 8,833.04 ms |
| CUDA peak allocated | 2,023.13 MiB |
| 输出 Schema | PASS |
| 产物是否进入普通 Git | 否 |

## 第一轮结束时的后续动作（历史）

1. 保留 `modules/visual_qa/weights/lora_adapter/` 作为队长本机默认生产路径。
2. 补一次不覆盖 `adapter_path` 的默认配置真实验收（第二轮替换后已完成）。
3. 不提交 adapter 权重和 tokenizer/processor sidecar 到普通 Git。
4. 二轮从基座重新初始化 LoRA，不续训受污染的第一轮 adapter。
5. 按 `docs/second-round-improvement/visual_qa.md` 与受控执行包完成两候选筛选；
   在人工 selection 前不运行其余 seed 或完整官方 eval。

## 第二轮工程历史阶段（截至 2026-07-13）

- 第二轮工程和 `docs/training-execution/visual_qa-round2/` 受控执行包已合并到 `main`；
  训练机只能从该执行包的 preflight 开始。
- 已修复 answer-only 标签遮罩，并用真实 Qwen2-VL processor 覆盖 left-padding 变长 batch。
- 已接入 VRSBench `Annotations_train` 人工题型；真实 prepare 为 85,813 条。
- 固定图像级划分 seed 20260713：train 77,286 / dev 8,527，图像 18,234 / 2,026，
  两侧图像无交集。
- 已将 split seed、type-rebalance seed 20260714 与 model seed 分开。
- 已增加从指定 adapter 经生产共享 MLLM 路径生成预测、strict/equivalent 分项指标和
  refusal 可计算状态。
- 已核验 MME Remote Sensing 子集 3,738 条，但其只覆盖 position/color/quantity，
  E/refusal 仅 14 条，因此不进入本轮主筛选矩阵。
- 当时本机 dry-run 与真实 8-bit init-only 成功；当时尚未执行正式训练 step、4090 搜索、
  三 seed、完整 val、正式资源测量或最终生产权重。

## 第二轮本机部署审计（2026-07-30）

队长本机使用 `clean_weak_rebalance_v1_seed42` adapter，按第一轮固定样本口径完成 VRSBench
`eval_vqa` 48 条真实推理，48/48 成功。固定样本 Accuracy 为 0.708333，P95 为
624.482 ms，CUDA 峰值分配为 2023.135 MiB。

本结果证明 adapter 与当前项目推理路径兼容，不替代官方全量 val；尤其 reasoning 仅抽到 4 条，
不能据此判断完整弱项质量。候选 `adapter_model.safetensors` SHA256 为
`4ccb07719df1d5b0647f30dcf7d240da25581c66b685f60da27142b2c268b93a`。
原始报告见 `docs/second-round-evaluation/visual_qa/evaluation-seed42.json`。

队长已于 2026-07-30 批准 clean_weak_rebalance_v1 seed42 adapter，现已替换到
`modules/visual_qa/weights/lora_adapter` 并通过默认路径真实验收。
审批记录见 `docs/second-round-evaluation/visual_qa/deployment-approval.json`。

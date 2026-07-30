# change_captioning 训练结果记录

> 首轮记录日期: 2026-07-09
> 最近复核日期: 2026-07-31
> 模块负责人: 队员B
> 第一轮产物标识: `<FIRST_ROUND_DELIVERY_ROOT>/change_captioning_delivery`
> 第二轮产物标识: `<ROUND2_DELIVERY_ROOT>/change_captioning-round2-delivery`

## 当前口径

队长已批准第二轮 seed17 rank32 attention-only adapter。权重已替换到
`modules/change_captioning/weights/lora_adapter`，30 条固定样本部署测评和默认路径真实验收
通过。该结果证明双图 adapter 可部署，不替代训练交付完整 val。

## 第一轮历史产物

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

第一轮自动指标只作为历史训练记录。当前默认路径真实验收已经完成，报告位于
`docs/second-round-evaluation/change_captioning/post-replacement-acceptance.json`。

## 注意事项

`change_captioning` 是双图 LoRA 模块，真实预处理必须通过 Qwen2-VL chat template 放入两个
image content/token，并只解码新增 token。mock smoke 只能证明接口闭环，不能证明真实双图
adapter 推理正确。

## 第二轮工程历史阶段（截至 2026-07-13）

- English-first 紧凑 LoRA、官方 MCI pair 解析、固定 pair 级 `changeflag` 分层 fit/dev、
  独立 split/augmentation/model seed、changed 样本加权、best checkpoint/early stopping，
  以及 changed/no-change 分层生成式评测能力均已合并到 `main`。
- `docs/training-execution/change_captioning-round2/` 是 Linux 4090 的唯一执行入口；训练机必须先通过
  preflight，再按阶段执行并在每个人工选型门禁处停止。
- 当时开发机单元测试、执行包完整性验证和真实 MCI 数据准备 smoke 已通过；当时尚未执行正式基线、
  容量/学习率筛选、3-seed、完整官方 val、正式资源测量或最终生产 adapter 选定。

## 第二轮本机部署审计（2026-07-30）

队长本机使用第二轮 `seed-17`、rank 32 attention-only adapter，按第一轮固定样本口径完成
Levir-CC test 30 条真实推理，30/30 成功。BLEU-4 为 0.578883、CIDEr-D 为 0.632316，
P95 为 1705.530 ms，CUDA 峰值分配为 1559.217 MiB。

本结果证明 adapter、双时相输入和当前模块推理路径兼容，不替代官方全量质量测评。候选
`adapter_model.safetensors` SHA256 为
`19210bcae586431aa7e1cefeb60160cd26843ab6d5450ba6f266b3e8e935289c`。
原始报告见 `docs/second-round-evaluation/change_captioning/evaluation-seed17.json`。

两个既存 round2 执行包测试已于 2026-07-30 处置完成。根因是校验实现迁移到
`control_utils.py` 后测试仍扫描旧脚本文本，并非生产门禁缺失。修复后变化描述模块
45 passed，全仓 382 passed；受控包 SHA256 校验 7/7 通过。处置记录见
`docs/second-round-evaluation/change_captioning/test-disposition.md`。

队长已于 2026-07-30 批准 seed17 rank32 attention-only adapter，现已替换到
`modules/change_captioning/weights/lora_adapter` 并通过默认路径真实验收。
审批记录见 `docs/second-round-evaluation/change_captioning/deployment-approval.json`。

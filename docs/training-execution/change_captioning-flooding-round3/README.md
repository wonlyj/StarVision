# change_captioning 洪涝混合 Round 3 执行包

这是一个新的、尚未开始的混合 LoRA 实验包。它不替代历史冻结的 `change_captioning-round2`，也不覆盖已部署的 `modules/change_captioning/weights/lora_adapter`。

## 固定训练合同

- 训练 JSONL：5,662 条，LEVIR-MCI 通用变化与 RSCC 洪涝条件样本各 2,831 条；
- 验证 JSONL：708 条，两类各 354 条；
- 英文监督；`--changed-pair-weight 1.0`；
- 新 adapter 固定写入 `modules/change_captioning/outputs/flooding-mixed-round3/<RUN_ID>/adapter`；
- 本包仅负责实验训练。评估、人工验收和部署替换必须独立进行。

完整参数在 `training_contract.json`。`preflight_mixed.py` 会检查两份 JSONL 的数量、场景 1:1 平衡、洪涝提示词、双时相图片存在性和全新的输出目录。

## 训练机数据准备

使用可迁移数据包 `change_captioning_mixed/portable/`。其中 JSONL 仅包含相对于数据包根目录的路径，例如 `images/levir/train/A/...` 与 `images/rscc/...`；将整个 `portable/` 目录复制到训练机后无需重写 JSONL。

`remap_jsonl_paths.py` 仅为遗留绝对路径 JSONL 保留，不用于可迁移数据包。

## 训练机命令

在训练机中，先设置环境变量并只执行 preflight：

```bash
export STARVISION_ROOT=/srv/starvision
export PYTHON_BIN=/opt/conda/envs/starvision/bin/python
export IMAGE_ROOT=/srv/data/change_captioning_mixed/portable
export MIXED_TRAIN_JSONL=$IMAGE_ROOT/annotations/mixed_train_1to1.jsonl
export MIXED_DEV_JSONL=$IMAGE_ROOT/annotations/mixed_dev_1to1.jsonl
export RUN_ID=run-YYYYMMDD-HHMMSS
cd "$STARVISION_ROOT"
bash docs/training-execution/change_captioning-flooding-round3/run_round3.sh preflight
```

只有预检成功、训练负责人确认数据映射和输出目录后，才可单独运行：

```bash
bash docs/training-execution/change_captioning-flooding-round3/run_round3.sh train
```

## 当前边界

本包已准备，但训练尚未开始。前端和模块的 `scenario` 提示词切换尚未实现，因此即便该实验得到新 LoRA，也不能先替换生产 adapter；应等推理端能够在“洪涝灾情分析”模式发送与训练一致的条件提示词后再做部署验收。

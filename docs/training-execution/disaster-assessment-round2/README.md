# disaster_assessment EBD-only Round 2

本执行包训练 EBD-only 灾害分类、建筑损伤证据和自然语言灾害描述；不产生 affected-area 监督、损失、输出或指标。所有运行产物必须位于仓库外。

## 输入

- `DATA_ROOT`：只读 RSCC 根目录，包含 EBD 图像与建筑损伤 mask。
- `RSCC_JSONL`：只读 `RSCC_qvq.jsonl`；仅使用 EBD 行的 `change_caption`。
- `BASE_MODEL`：本地只读 Qwen 模型目录；运行时禁止网络下载。
- `RUN_OUTPUT_DIR`：新的、可写且位于仓库外的运行目录。

数据的 `license_id` 和来源哈希保留在 manifest 中作为溯源字段；本流程不要求许可证审批文件、人工选择文件或签署 JSON。

## 训练前质量门禁

R0 对原始英文 `change_caption` 进行确定性审计。通过的描述原样保留，绝不改写为模板；灾害等级、伤亡、经济损失、救援优先级、震级/风级及无证据因果说法会被隔离。`r0/splits/train-caption-quality.json` 必须通过：至少 10,000 条、100% 英文、唯一率至少 0.95、单一文本占比不高于 1%，且每条训练 caption 均有来源 SHA256。未通过时 LoRA 在加载模型或 GPU 前失败。

报告 LoRA 的主生成语言为英文，与 RSCC 原始描述对齐。接口可请求 `zh` 或 `en`：英文直接返回；中文沿用共享 Qwen 的本地化机制。

## 自动搜索与选择

1. `preflight`、`r0-prepare`。
2. `capacity-screen`：128、192、256 三种 hidden dimension，seed 42。
3. 自动按 dev `validation_macro_score`、`damage_macro_f1`、较少参数和候选 id 选容量。
4. `learning-rate-screen`：`5e-5`、`1e-4`、`2e-4`；并自动按 dev 指标、较低学习率选取。
5. `three-seed-final-training`：seed 17、42、73 的最终 head；自动按 dev 指标、较低 seed 选最终 head。
6. `lora-final-training`：只为选中的最终 head seed 训练一份英文 LoRA，并写入匹配的 deployment 记录。
7. `official-test`：从冻结 test split 自动打包引用、批量推理、采集资源并评测。

自动选择证据写入 `RUN_OUTPUT_DIR/selection/`。`SHA256SUMS` 仍用于发现执行包意外修改，但不再绑定人工签署。

## 运行

```bash
export DATA_ROOT=/datasets/RSCC
export RSCC_JSONL=/datasets/RSCC/RSCC_qvq.jsonl
export BASE_MODEL=/models/Qwen2-VL-2B-Instruct
export RUN_OUTPUT_DIR=/runs/disaster-assessment-natural-captions

bash docs/training-execution/disaster-assessment-round2/run_round2.sh preflight
bash docs/training-execution/disaster-assessment-round2/run_round2.sh r0-prepare
# 先检查 $RUN_OUTPUT_DIR/r0/splits/train-caption-quality.json 的 passed 是否为 true。
bash docs/training-execution/disaster-assessment-round2/run_round2.sh capacity-screen
bash docs/training-execution/disaster-assessment-round2/run_round2.sh learning-rate-screen
bash docs/training-execution/disaster-assessment-round2/run_round2.sh three-seed-final-training
bash docs/training-execution/disaster-assessment-round2/run_round2.sh lora-final-training
bash docs/training-execution/disaster-assessment-round2/run_round2.sh official-test
```

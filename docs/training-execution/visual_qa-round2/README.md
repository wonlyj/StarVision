# visual_qa 第二轮受控训练执行包

本目录是 Linux RTX 4090 训练机的唯一执行入口。训练机 agent 只能执行，不能开发、
改参数、改数据或操作 Git。第二轮工程与本执行包已合并到 `main`；只有 locked blobs
以干净 main 内容出现且 preflight 全部通过后，才可进入 prepare 阶段。

## 固定随机种子

| 用途 | 固定值 | 使用阶段 |
| --- | --- | --- |
| 数据划分 seed | 20260713 | prepare：按图像固定 train/dev |
| 重平衡 seed | 20260714 | 所有 screen/replicate：固定弱题型复制及其顺序；当前不做图像增强 |
| 模型 seed | 42 | 两个 screen 候选，以及人工批准后复用的 seed-42 adapter |
| 模型 seed | 3407、20260710 | 人工批准后从基座重新训练的两个复现 run |

这三类 seed 不能互换或由训练机自行修改。每个阶段都必须在命令、配置快照和证据中分别记录它们。

## 固定阶段顺序

1. preflight：核对 main、祖先 commit、精确源码 blob、包 SHA、只读数据/模型、外部输出、
   RTX 4090 和 CLI 能力。
2. prepare：从 VRSBench 官方文件重建 85,813 条数据；按图像和 split seed 20260713
   固定 train/dev；提前准备但不评测官方 eval references。
3. init：用 8 条 train、4 条 dev 做真实 8-bit base/processor init-only，不跑训练 step。
4. screen clean_uniform_v1：model seed 42，固定 dev。
5. screen clean_weak_rebalance_v1：model seed 42，固定 dev。
6. **强制停止并回传。** 人工比较两个候选，在 OUTPUT_ROOT 写 final_selection.json。
7. 人工批准后，复用所选 seed-42 screen adapter；从基座重新训练 seed 3407、20260710。
8. 只有批准后，分别对 42、3407、20260710 执行完整官方 eval 与正式资源采样。

缺少 final_selection.json、manifest SHA 不匹配、审批人/时间缺失或未显式批准复用
seed-42 screen adapter 时，replicate 和 evaluate 必须失败。

## 数据完整性门禁

prepare 只接受能够同时满足下列条件的冻结 manifest：85,813 条源样本、20,260 张图像、
按图像划分的 train/dev 零重叠、每条样本 ID 唯一，并且 source/train/dev 都覆盖 canonical 十类
题型（含 reasoning）。`data/data_audit.json` 必须保存三份题型计数和 `unique_sample_ids=true`。

这不是普通告警：重复 ID 会让 JSONL 评测在 ID 字典化时静默覆盖样本；任何缺失题型通常意味着
VRSBench 的 `Annotations_train` 人工 sidecar 没有被正确读取。上述任一检查失败时，不得运行
screen，也不得沿用旧 screen 输出。

## 中断恢复边界

screen 和 replicate 每 500 个 optimizer steps 保存一次可恢复 checkpoint，最多保留 3 个。发生
机器中断时立即停止并回传已有 OUTPUT_ROOT；只有人工核对故障证据后，才可用同一候选、同一 seed、
同一冻结 manifest 和同一输出目录继续：

```bash
bash docs/training-execution/visual_qa-round2/run_round2.sh \
  screen clean_weak_rebalance_v1 \
  --resume-from-checkpoint \
  "$OUTPUT_ROOT/runs/screen/clean_weak_rebalance_v1/seed_42/training/checkpoints/checkpoint-<step>"
```

恢复路径必须位于该 run 的 `training/checkpoints/checkpoint-*` 下且含 `trainer_state.json`；入口会拒绝
外部 checkpoint、已完成 adapter 或任何参数/数据/代码变化。每次恢复写入新的
`evidence/resume_###/`，不会覆盖最初失败的日志。恢复不是重新搜索，也不能绕过人工审批。

代码、数据、划分、候选矩阵或 immutable manifest 任一项改变，原 OUTPUT_ROOT 与其中所有
screen 结果都不再可比，必须用新 manifest 从 preflight → prepare → init → 两个 screen 重新开始。
仅在上述同身份 checkpoint 恢复时，才允许沿用同一运行目录。

## 环境变量

```bash
export STARVISION_ROOT=/workspace/StarVision
export PYTHON_BIN=/opt/conda/envs/starvision/bin/python
export DATA_ROOT=/datasets/VRSBench
export BASE_MODEL=/models/Qwen2-VL-2B-Instruct
export OUTPUT_ROOT=/outputs/visual_qa-round2
```

仓库、DATA_ROOT 和 BASE_MODEL 必须只读。OUTPUT_ROOT 必须位于仓库之外，并且是唯一可写
训练输出根目录。

## 唯一允许的命令

```bash
bash docs/training-execution/visual_qa-round2/run_round2.sh preflight
bash docs/training-execution/visual_qa-round2/run_round2.sh prepare
bash docs/training-execution/visual_qa-round2/run_round2.sh init
bash docs/training-execution/visual_qa-round2/run_round2.sh screen clean_uniform_v1
bash docs/training-execution/visual_qa-round2/run_round2.sh screen clean_weak_rebalance_v1
```

此处停止。人工复制 final-selection.template.json 为
OUTPUT_ROOT/final_selection.json，填写选择、理由、审批人、时间和当前
immutable-manifest.json 的 SHA256。

批准后才允许：

```bash
bash docs/training-execution/visual_qa-round2/run_round2.sh replicate 3407
bash docs/training-execution/visual_qa-round2/run_round2.sh replicate 20260710
bash docs/training-execution/visual_qa-round2/run_round2.sh evaluate 42
bash docs/training-execution/visual_qa-round2/run_round2.sh evaluate 3407
bash docs/training-execution/visual_qa-round2/run_round2.sh evaluate 20260710
```

## 证据回传

每个阶段回传完整 OUTPUT_ROOT，不挑选文件。包会保存：

- Git revision、训练前后 clean status、manifest 与执行包 SHA；
- 数据/划分 SHA、数量、图像数与零重叠审计；
- 完整命令、配置、stdout/stderr、Python 版本；
- 每秒 GPU utilization、显存、功耗和 nvidia-smi 快照；
- adapter、checkpoint、预测、指标及所有产物 SHA；
- strict accuracy、conservative equivalent accuracy、canonical 十类分项与样本数；
- 任一失败的退出码、完整日志与当时产物清单。

任何失败都立即停止。不得改代码、配置、数据、seed、候选、依赖或 Git 后重试。

## 人工选择所需证据与 agent 建议边界

两个 screen 均完成且 `RUN_SHA256SUMS` 完整后，人工应从两个候选的同名文件做并列比较：

- `dev_metrics.json`：strict/equivalent overall、十类分项、每类样本数、coverage；
- `training/training_summary.json`：train loss、最终 eval loss、训练步数、配置和 checkpoint 策略；
- `dev_predictions.jsonl` 与 dev references：错误样例、答案格式、异常拒答；
- `evidence/train/complete.log`、`evidence/dev_evaluate/complete.log`：错误、告警与命令；
- `evidence/**/gpu.csv`：运行时长、GPU 利用率、显存和功耗；
- `adapter.SHA256SUMS`、`RUN_SHA256SUMS`：产物完整性。

选择顺序是：先确认 ID/题型/coverage/哈希完整，再比较 strict overall 与弱题型改善；随后检查常见
题型退化、equivalent 指标、eval loss、失败样例和资源。任何完整性失败或不可比数据都意味着
“不选择候选”。

训练机 agent 可以基于这些既有文件生成对比表、验证完整性、列出回归和给出建议；它不能自行选择
候选、填写审批人或时间、修改 `final_selection.json`，也不能在没有人工批准的情况下继续 replicate
或 evaluate。人工须在 `final_selection.json` 写入 candidate、adapter 路径、比较依据、审批人、时间和
当前 immutable manifest SHA256。

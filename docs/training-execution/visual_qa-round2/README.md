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

# visual_grounding 第二轮受控训练执行包

本目录用于在 Linux RTX 4090 上执行已经审核、合并到 `main` 的
visual_grounding 第二轮训练协议。训练机 agent 只是执行器，不得开发、改代码、改配置、
扩大搜索空间或操作 Git。

## 文件职责

| 文件 | 作用 |
| --- | --- |
| `immutable-manifest.json` | 固定训练源码 blob、数据协议、参数矩阵、审批和恢复规则 |
| `run_round2.sh` | 唯一受控入口，负责预检、训练、评测、资源采样和证据冻结 |
| `agent-prompt.md` | 可直接提供给训练机 agent 的提示词 |
| `machine-constraints.md` | 只读源码、只读审批、仅输出可写的机器约束 |
| `final-selection.template.json` | 人工学习率批准文件模板 |
| `SHA256SUMS` | 按 Git LF 字节生成的 Linux 执行包校验值 |

## 实际阶段协议

| 命令 | 前置条件 | 成功产物 | 后续门禁 |
| --- | --- | --- | --- |
| `prepare` | main、源码和包身份通过，使用全新 `OUTPUT_ROOT` | 固定 manifest、增强数据、feature cache、词表、`data_audit.json`、日志和资源证据 | 才允许 screen |
| `screen <lr>` | prepare 完成；lr 只能是 `5e-5/1e-4/2e-4` | seed=42 独立 artifacts、run identity、attempt 证据 | 三个候选完成后停止，等待人工选择 |
| `replicate <seed>` | 外置只读 `APPROVAL_ROOT/final_selection.json` 有效；seed 只能是 3407 或 20260710 | 获批 lr 的独立复现 artifacts 和 attempt 证据 | 三 seed 齐备后才做完整 val |
| `evaluate <phase> <lr> <seed>` | 只允许获批 lr；对应 checkpoint 存在 | 完整 val JSON、分层指标、覆盖率、失败样本、资源和哈希证据 | 人工比较和部署选择 |

评测直接按同一 DataLoader 批次计算 prediction/target，但仍会硬校验
`evaluated_samples == manifest_rows`，并报告唯一 sample ID、唯一图像和覆盖率。

## 阶段 A：prepare 和学习率筛选

```bash
cd <STARVISION_ROOT>
(cd docs/training-execution/visual-grounding-round2 && sha256sum -c SHA256SUMS)

export PYTHON_BIN=<approved-python>
export DATA_ROOT=<STARVISION_ROOT>/datasets/VRSBench
export OUTPUT_ROOT=<STARVISION_ROOT>/modules/visual_grounding/outputs/vrsbench_round2_v2
export HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1

docs/training-execution/visual-grounding-round2/run_round2.sh prepare
docs/training-execution/visual-grounding-round2/run_round2.sh screen 5e-5
docs/training-execution/visual-grounding-round2/run_round2.sh screen 1e-4
docs/training-execution/visual-grounding-round2/run_round2.sh screen 2e-4
```

完成三个 screen 后必须停止并回传证据。agent 不得自行选择学习率。

## 人工审批和阶段 B

负责人在训练容器之外填写 `final-selection.template.json`，保存为：

```text
<APPROVAL_ROOT>/final_selection.json
```

`APPROVAL_ROOT` 必须对训练容器只读，不能放在可写的 `OUTPUT_ROOT` 中。批准文件必须包含
批准人、UTC 时间、manifest SHA256 和三个筛选证据路径。

```bash
export APPROVAL_ROOT=<read-only-approval-directory>

docs/training-execution/visual-grounding-round2/run_round2.sh replicate 3407
docs/training-execution/visual-grounding-round2/run_round2.sh replicate 20260710
docs/training-execution/visual-grounding-round2/run_round2.sh evaluate screen <approved-lr> 42
docs/training-execution/visual-grounding-round2/run_round2.sh evaluate replicate <approved-lr> 3407
docs/training-execution/visual-grounding-round2/run_round2.sh evaluate replicate <approved-lr> 20260710
```

## 受控中断恢复

每个完成的 epoch 保存 `artifacts/grounding_head_last.pth`。若训练中断，保留原 attempt
证据，由负责人核验后仅允许执行：

```bash
run_round2.sh screen <lr> --resume \
  <OUTPUT_ROOT>/runs/screen/lr_<lr>/seed_42/artifacts/grounding_head_last.pth

run_round2.sh replicate <seed> --resume \
  <OUTPUT_ROOT>/runs/replicate/lr_<approved-lr>/seed_<seed>/artifacts/grounding_head_last.pth
```

wrapper 会检查 checkpoint 位于同一受控 run，且 Git、manifest、准备数据哈希、阶段、lr、
seed、切分种子和增强种子完全一致。恢复写入新的 `attempts/attempt_NNN`，不会覆盖失败证据。
当前 checkpoint 粒度为每个完整 epoch；中断的半个 epoch 会丢失。是否需要 step checkpoint
必须依据 4090 首个 epoch 的实测耗时另行评审，训练机 agent 不得自行改变。

## 旧产物失效

本次修复改变了数据发现、唯一性校验、评测覆盖率、源码身份和恢复协议。旧执行包产生的
结果不再与本协议可比；必须使用新的外置 `OUTPUT_ROOT`，从 `prepare` 重新开始。不得从
首轮权重、其他实验或旧 manifest 的 checkpoint 恢复。

## 禁止事项

- 不得修改代码、配置、文档、测试、数据、模型或 Git 历史。
- 不得安装依赖、联网下载、生成伪标签或扩大参数矩阵。
- 不得用官方 val 选择学习率，不得把 smoke 指标当正式结果。
- 遇到 shape、Schema、数据、缓存、OOM 或 checkpoint 错误必须立即停止并回传证据。

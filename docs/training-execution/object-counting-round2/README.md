# object_counting 第二轮：4090 受控训练执行包

本目录把 object_counting 的第二轮方案封装为 Linux RTX 4090 可复制执行包。训练机 agent 只能作为执行器：运行批准命令、保存证据、在异常时停止；不能开发、临时调参、改代码或操作 Git。

## 合并前置条件

本包要求 object_counting 第二轮工程提交 `474f2ad` 是 `main` 的祖先，并锁定删除旧入口后的 `d004a79` 中 `modules/object_counting` 树和关键配置 blob。训练机 wrapper 会同时检查这些身份。本包合并后将替代旧的 `modules/object_counting/ROUND2_EXECUTION.md`；旧文件只会在本包进入 `main` 后从 object_counting 功能 PR 移除，避免出现两个可执行入口。

因此，在 PR #21 未合并到 main 前，preflight 必然失败，这是预期的安全门禁。PR 合并后如采用 squash 导致该提交不再是祖先，必须由队员 D 重新生成 manifest；训练 agent 不得自行删除或放宽该检查。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| `immutable-manifest.json` | 固定代码身份、数据、搜索矩阵、教师门禁、seed、输出策略和失败处理。 |
| `run_round2.sh` | Linux 唯一执行入口；负责 preflight、训练、评测、审计、GPU 采样和证据归档。 |
| `agent-prompt.md` | 直接交给训练机 agent 的角色与停止规则。 |
| `machine-constraints.md` | 容器只读挂载和无容器最低约束。 |
| `final-selection.template.json` | 人工选择阶段的 JSON 模板。 |
| `SHA256SUMS` | 执行包完整性校验。 |

## 四层防控

1. 提示词：agent 只能执行、不能开发。
2. 不可变清单：固定提交、源码 blob、数据划分、增强种子、候选矩阵、阶段依赖。
3. 机器约束：仓库/数据/模型/教师输入只读，只有输出目录可写。
4. 证据回传：每阶段归档 Git 身份、manifest 哈希、命令、配置、日志、GPU CSV、checkpoint 哈希和指标。

## 启动前设置

```bash
cd <STARVISION_ROOT>
(cd docs/training-execution/object-counting-round2 && sha256sum -c SHA256SUMS)

export PYTHON_BIN=<approved-4090-python>
export DATA_ROOT=<STARVISION_ROOT>/datasets/VRSBench
export OUTPUT_ROOT=<STARVISION_ROOT>/modules/object_counting/outputs/round2/<new-run-id>
export APPROVAL_ROOT=<human-controlled-read-only-selection-directory>
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
```

`OUTPUT_ROOT` 必须是 `modules/object_counting/outputs/round2/` 下的一个新子目录，不能直接等于 `round2/` 根目录。每次新一轮执行必须使用新的空输出目录，避免混入旧证据。`APPROVAL_ROOT` 由人工控制，并必须对训练 agent 只读；wrapper 会拒绝可写的批准目录。

## 阶段 A：准备与监督筛选

```bash
run=docs/training-execution/object-counting-round2/run_round2.sh
$run prepare

$run screen supervised-lr 0.0003
$run screen supervised-lr 0.001
$run screen supervised-lr 0.003
```

人工比较固定 dev 结果后，在人工控制目录将模板复制为：

```bash
cp docs/training-execution/object-counting-round2/final-selection.template.json \
  "$APPROVAL_ROOT/selection_supervised_lr.json"
```

设置 `selection_type=supervised_lr` 与 `selected.learning_rate`，填入人工批准人、时间和当前 manifest SHA。随后才能继续：

```bash
$run screen supervised-width 24
$run screen supervised-width 32
```

依次用同一模板在 `APPROVAL_ROOT` 建立并人工批准：

- `selection_supervised_width.json`：`selection_type=supervised_width`，`selected.model_width`。
- `selection_supervised_count.json`：`selection_type=supervised_count`，`selected.count_loss_weight`。
- `selection_supervised_batch.json`：`selection_type=supervised_batch`，`selected.batch_size`。

每个 JSON 到位后，依次运行下一阶段的全部批准候选：

```bash
$run screen supervised-count 0.1
$run screen supervised-count 0.2
$run screen supervised-count 0.5

$run screen supervised-batch 16
$run screen supervised-batch 32
```

## 阶段 B：监督冻结、三 seed 与阈值扫描

最后一个监督选择 JSON 批准后：

```bash
$run finalize supervised
$run replicate supervised 17
$run replicate supervised 73
$run calibrate supervised
```

`finalize supervised` 固定运行 seed 42；两个 replicate 完成三 seed。校准只使用固定 train-dev manifest，wrapper 不允许用官方 val 校准。

## 阶段 C：教师门禁与蒸馏

人工预先提供已生成的、只读的教师输入：

```bash
export TEACHER_MANIFEST=<approved-teacher-manifest.jsonl>
export TEACHER_METADATA=<matching-manifest.metadata.json>
$run teacher-audit
```

wrapper 会在固定 hard manifest 上评测监督学生、审计教师，并要求 `teacher_audit.json` 的 `gate.passed=true`。未通过时不得蒸馏。

通过后筛 distill weight：

```bash
$run screen distill 0.1
$run screen distill 0.25
$run screen distill 0.5
```

人工复制模板为 `selection_distillation.json`，设置 `selection_type=distillation` 与 `selected.distill_weight`。随后：

```bash
$run finalize distill
$run replicate distill 17
$run replicate distill 73
```

## 阶段 D：完整 val、部署选择和 MME 压力测试

只有相关 recipe 的三 seed 完成后才允许：

```bash
$run evaluate supervised 42
$run evaluate supervised 17
$run evaluate supervised 73
$run evaluate distill 42
$run evaluate distill 17
$run evaluate distill 73
```

人工比较监督/蒸馏的完整 val 和资源证据，建立 `selection_deployment.json`：`selection_type=deployment`、`selected.recipe` 为 `supervised` 或 `distill`、`selected.seed` 为 `42`、`17` 或 `73`。之后才可运行：

```bash
export MME_ROOT=<STARVISION_ROOT>/datasets/MME-Real-RS
$run mme
```

MME-RealWorld 仅作为候选冻结后的外部压力测试，不能用于训练、校准或选择 checkpoint。

## 禁止事项

- 禁止改动源码、配置、测试、文档、数据、模型、教师输入或 Git 历史。
- 禁止安装依赖、联网下载、生成伪标签、替换教师、扩展搜索空间。
- 禁止把 smoke 当正式指标，禁止用官方 val 选择超参数。
- 遇到任何错误立即停止并回传完整证据；不得临时修复后继续训练。

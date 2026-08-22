# object_counting stride 故障独立诊断指南

本指南只用于定位第二轮 seed 73 训练中间歇出现的：

```text
mismatch in length of strides and shape
```

诊断结果不是训练指标、正式 checkpoint 或恢复授权。对应历史训练当时必须保持暂停，直到
负责人根据诊断证据完成代码修复、回归测试和新的受控身份审批；基于当前代码重新训练时应创建
新轮次执行包，不得刷新已完成第二轮的归档哈希。

## 安全边界

1. 只使用 StarVision 正式训练环境（Python 3.10+），不使用 LAE-DINO
   Python 3.8 环境；入口会在预检阶段拒绝 Python 3.8。
2. 原 `OUTPUT_ROOT`、manifest、teacher manifest 和 checkpoint 全部保持只读。
3. 模型探针必须使用复制到正式 `OUTPUT_ROOT` 之外的 checkpoint 副本。
4. `--output-dir` 必须是不存在的新外置目录，并且不得位于：
   - 正式 `OUTPUT_ROOT`；
   - VRSBench 数据目录；
   - 整个 StarVision 项目目录（包括 `.git/`、`docs/` 和其他模块）。
5. `image`、`loader`、`matrix` 和 `model` 探针不会保存模型、optimizer
   或 checkpoint，也不会追加正式 `training_history.jsonl`。`lifecycle`
   探针为了覆盖正式序列化路径，只在新外置诊断目录的
   `experiments/formal_training_lifecycle/lifecycle_output/` 下写入 disposable
   best/last checkpoint 和独立 history；这些文件仅是诊断证据，不得复制回正式
   `OUTPUT_ROOT`、不得作为恢复点或训练产物。
6. 诊断失败后停止，不得自行调整训练参数或直接恢复正式训练。
7. 模型探针会硬校验 run identity、manifest、配置快照、batch size、
   augmentation seed、precision 和 checkpoint 恢复状态；任一不一致都在创建
   输出目录前失败。
8. Git 工作区必须干净；训练机存在任何本地代码或文档修改时，入口会在创建输出
   目录前失败。

## 合并后准备

由仓库维护者更新训练机项目，确认工作区干净：

```bash
git checkout main
git fetch --prune origin
git pull --ff-only origin main
git status --short --branch
```

由人工操作员在项目目录外建立只读诊断输入，并核对复制前后哈希：

```bash
FORMAL_OUTPUT_ROOT=<现有第二轮正式输出根目录>
SOURCE_CHECKPOINT=<seed-73 run>/object_detector_last.pth
DIAGNOSTIC_INPUT_ROOT=<项目目录外的新诊断输入目录>
CHECKPOINT_COPY="$DIAGNOSTIC_INPUT_ROOT/seed73-epoch11-last-copy.pth"

mkdir -p "$DIAGNOSTIC_INPUT_ROOT"
cp --preserve=timestamps "$SOURCE_CHECKPOINT" "$CHECKPOINT_COPY"
chmod a-w "$CHECKPOINT_COPY"
sha256sum "$SOURCE_CHECKPOINT" "$CHECKPOINT_COPY"
```

两个 SHA256 必须完全相同。不得移动、重命名或修改原 checkpoint。

## 固定输入

以下路径必须来自失败 run 的实际证据，不得重新生成：

```bash
PYTHON_BIN=/usr/bin/python3
DATA_ROOT=<VRSBench 根目录>
TRAIN_MANIFEST=<失败 run>/manifests/round2_train_seed42.jsonl
TEACHER_MANIFEST=<已通过 teacher-audit 的 LAE-DINO teacher manifest>
CONFIG_SNAPSHOT=<失败 run>/config_snapshot.json
RUN_IDENTITY=<失败 run>/run_identity.json
FORMAL_OUTPUT_ROOT=<现有第二轮正式输出根目录>
CHECKPOINT_COPY=<正式目录外的 epoch-11 checkpoint 副本>

MANIFEST_SHA256=$(sha256sum "$TRAIN_MANIFEST" | awk '{print $1}')
CHECKPOINT_SHA256=$(sha256sum "$CHECKPOINT_COPY" | awk '{print $1}')
```

## 第一步：dry-run

dry-run 不创建输出目录：

```bash
DIAGNOSTIC_OUTPUT=<项目目录外、尚不存在的目录>

"$PYTHON_BIN" -m modules.object_counting.scripts.diagnose_stride_failure \
  --train-manifest "$TRAIN_MANIFEST" \
  --teacher-manifest "$TEACHER_MANIFEST" \
  --data-root "$DATA_ROOT" \
  --config "$CONFIG_SNAPSHOT" \
  --checkpoint "$CHECKPOINT_COPY" \
  --run-identity-file "$RUN_IDENTITY" \
  --formal-output-root "$FORMAL_OUTPUT_ROOT" \
  --output-dir "$DIAGNOSTIC_OUTPUT" \
  --expected-manifest-sha256 "$MANIFEST_SHA256" \
  --expected-checkpoint-sha256 "$CHECKPOINT_SHA256" \
  --expected-checkpoint-epoch 11 \
  --probe all \
  --device cuda:0 \
  --precision bf16 \
  --batch-size 16 \
  --num-workers 8 \
  --epochs 12 \
  --dry-run
```

`--epochs 12` 表示从 checkpoint 记录的 `epoch` 开始连续诊断 12 个 epoch，
不是从 epoch 0 重跑，也不是修改正式训练的总 epochs。模型探针会在内存中恢复
optimizer、scheduler、scaler 及 Python/Torch/CUDA RNG 状态，但不会保存新状态。
每个完成了 optimizer step 的诊断 epoch 都按正式训练顺序推进同一
warmup/cosine scheduler。

人工核对打印计划中依次存在：

1. `image_direct`
2. `single_process_no_pin`
3. `workers_no_pin`
4. `workers_with_pin`
5. `model_training_step`

## 第二步：完整独立诊断

确认 dry-run 后，在完全相同命令末尾把 `--dry-run` 替换为：

```text
--diagnostic-only
```

诊断入口执行以下单变量顺序：

| 实验 | workers | pin memory | 模型训练步 | 用途 |
| --- | ---: | --- | --- | --- |
| `image_direct` | 0 | 关闭 | 否 | Pillow→NumPy→Tensor 与增强 |
| `single_process_no_pin` | 0 | 关闭 | 否 | dataset、collate 基线 |
| `workers_no_pin` | 8 | 关闭 | 否 | DataLoader worker/IPC |
| `workers_with_pin` | 8 | 开启 | 否 | 在 worker 基础上增加 pin-memory |
| `model_training_step` | 8 | 按正式环境 | 是 | 模型、loss、backward、optimizer |

每个 epoch 都重新创建 DataLoader iterator，以复现正式训练
`persistent_workers=False` 的 worker 生命周期。
任一实验失败后立即停止，不再执行矩阵中的后续实验。

## 证据文件

输出目录至少包含：

```text
plan.json
environment.json
data_snapshot.json
faulthandler.log
summary.json
experiments/
  <experiment>/
    events.jsonl
    result.json
    traceback.txt        # 仅失败时
```

`environment.json` 记录 Python、torch、torchvision、NumPy、Pillow、CUDA、
GPU、Git HEAD/status 和诊断相关源码 SHA256。`events.jsonl` 每次追加后立即
flush；即使进程异常退出，也可保留最近完成的 epoch、batch、sample 和张量
shape/stride/contiguous/pinned/device 信息。模型路径还会记录
`failure_stage`（device transfer、forward、loss、backward 或 optimizer）
和当前 batch 的完整张量元数据。

## 判读规则

- `image_direct` 失败：优先调查 Pillow/NumPy array-interface、具体图像或动态增强。
- `single_process_no_pin` 失败：优先调查 dataset/collate；不是多进程专属问题。
- 前两项通过、`workers_no_pin` 失败：优先调查 DataLoader worker 生命周期或张量 IPC。
- `workers_no_pin` 通过、`workers_with_pin` 失败：优先调查 pin-memory。
- loader 全部通过、仅 `model_training_step` 失败：优先调查模型、loss、backward、
  optimizer 或 CUDA kernel。
- 全部通过：只能说明本次诊断未复现；不得据此直接恢复正式训练。应根据实际遍历
  epoch/batch 数决定是否扩大重复次数。

训练机 agent 只负责回传整个诊断输出目录及其 SHA256 清单，不得自行判断根因、
修改代码、修改依赖、批准 checkpoint 或恢复正式训练。

## 第三级：正式训练生命周期探针

只有在 `image_direct`、DataLoader matrix 和连续 `model_training_step`
均未复现故障后，负责人才能批准 `lifecycle`。`--probe all` 保持原有五项核心
探针语义，不包含 lifecycle；训练机 agent 不得自行追加该阶段。

### 额外固定输入

生命周期探针必须读取失败 run 所属 `OUTPUT_ROOT/prepared/` 中已经通过 prepare
审计的源 manifest：

```bash
SOURCE_TRAIN_MANIFEST="$FORMAL_OUTPUT_ROOT/prepared/manifests/vrsbench_train_detection.jsonl"
SOURCE_VAL_MANIFEST="$FORMAL_OUTPUT_ROOT/prepared/manifests/vrsbench_val_detection.jsonl"
```

入口会在创建输出目录前同时校验：

- prepared source train SHA256；
- prepared source val SHA256；
- 失败 run 的 fixed train SHA256；
- run identity 中的 fixed dev SHA256；
- teacher manifest SHA256（distill）；
- checkpoint、配置快照和 run identity。

真实 `train_detector` 会在诊断目录重新执行与正式训练相同的固定切分，并再次要求
生成的四项数据身份与 run identity 完全一致。不一致时硬失败。

### dry-run 与正式诊断

在成功的 model 探针命令基础上，只允许：

```text
--probe lifecycle
--source-train-manifest "$SOURCE_TRAIN_MANIFEST"
--source-val-manifest "$SOURCE_VAL_MANIFEST"
--output-dir <新的外置目录>
--epochs <负责人批准的连续生命周期 epoch 数>
```

先使用 `--dry-run`，确认计划中只能包含：

```text
formal_training_lifecycle
```

核对后把 `--dry-run` 替换为 `--diagnostic-only`，并通过 detached `tmux`
执行。不得改变 checkpoint、manifest、teacher manifest、配置、run identity、
batch size、workers、precision、device 或 expected SHA256。

生命周期探针调用真实 `train_detector`，保持 run identity 中的正式总 epoch
数量，从 checkpoint 恢复 optimizer、scheduler、scaler 和 RNG；它只在负责人批准的
诊断 epoch 数完成后通过受控哨兵停止，因此不会改变 warmup/cosine scheduler 语义。

### 生命周期证据

`events.jsonl` 会记录以下阶段的 started/completed/failed 边界：

```text
training
scheduler
validation
history_write
checkpoint_save
checkpoint_load_back
```

train/validation 每 50 个 batch 记录一次张量 shape、stride、contiguous、pinned、
device 和 sample ID；失败时 `result.json` 记录 `failure_stage` 和最近 batch，
`traceback.txt` 保留完整调用栈。

成功时还必须满足：

- 输入 checkpoint 前后 SHA256 完全相同；
- 独立 history 行数等于批准的 lifecycle epoch 数；
- disposable last checkpoint 到达预期 epoch；
- 每个 disposable checkpoint 均完成 SHA256 和 CPU load-back；
- checkpoint 内 run identity 与失败 run 完全相同。

即使 lifecycle 全部通过，也只能说明本次未复现，不得据此自行恢复正式训练。

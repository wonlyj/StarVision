# object_counting LAE-DINO teacher 导出与后续训练交接

本文只描述第二轮已有监督阶段完成后，如何独立生成 LAE-DINO 教师输入，并将其交给
`docs/training-execution/object-counting-round2/run_round2.sh` 完成 teacher-audit
及后续阶段。本文不改变受控训练包身份，也不授权训练机 agent 修改代码、数据或参数。

## 1. 权限边界

必须把以下两个角色分开：

1. **教师导出操作者**：在独立 LAE-DINO Python 3.8/MMDetection 环境执行推理；
   可写独立的 teacher export 目录，不得改 VRSBench、StarVision 源码或已有
   `OUTPUT_ROOT`。
2. **受控训练 agent**：只读取已完成且经人工核验的 `TEACHER_MANIFEST` 和
   `TEACHER_METADATA`，只执行 `run_round2.sh` 支持的阶段。不得生成、修改或替换教师
   输入。

第一轮 YOLOv8x-obb 教师及其伪标签不得作为本轮输入或恢复来源。

## 2. 官方 LAE-DINO 环境

使用官方仓库与官方 LAE-1M 预训练权重。建议固定并记录仓库 commit；本次开发核对的
官方 commit 为：

```text
6b1519626e39d1f39f8ed1f38761c20f7e0e8c35
```

官方参考环境为 Python 3.8、PyTorch 1.10.0+cu113、torchvision 0.11.1+cu113、
MMEngine、MMCV 2.x，以及 editable 安装的 `mmdetection_lae`。还需将
`google-bert/bert-base-uncased` 放在 LAE-DINO 仓库的
`weights/bert-base-uncased`。依赖、仓库、BERT 和 checkpoint 应在正式导出前由人工
准备；受控训练 agent 不得联网下载或临时安装。

正式使用的文件：

```text
<LAE_DINO_ROOT>/mmdetection_lae/configs/lae_dino/lae_dino_swin-t_pretrain_LAE-1M.py
<LAE_DINO_CHECKPOINT>
```

模型权重必须来自官方链接。下载后先计算并保存 checkpoint SHA256；不得提交权重到 Git。

## 3. PR 合并后的同步门禁

在 4090 机器的 StarVision 项目目录中，仅由仓库维护者执行：

```bash
git checkout main
git fetch --prune origin
git pull --ff-only origin main
git status --short --branch
```

只有工作区干净且 `main` 与 `origin/main` 同步时才继续。教师导出操作者随后记录：

```bash
git rev-parse HEAD
git -C <LAE_DINO_ROOT> rev-parse HEAD
sha256sum <LAE_DINO_CHECKPOINT>
sha256sum <LAE_DINO_CONFIG>
sha256sum <SUPERVISED_TRAIN_MANIFEST>
```

`<SUPERVISED_TRAIN_MANIFEST>` 应使用当前受控 `OUTPUT_ROOT` 的监督 seed=42 最终训练
manifest：

```text
<OUTPUT_ROOT>/runs/supervised_final/seed_42/manifests/round2_train_seed42.jsonl
```

不得扫描数据目录自行重建样本清单。

## 4. 先做独立真实 smoke

在 LAE-DINO 环境中先对 manifest 的前两张图执行真实推理。smoke 必须使用独立输出目录，
且 `--max-images` 产物会被标记为不完整，`finalize` 会拒绝将其变成正式教师 manifest。

```bash
<LAE_PYTHON> -m modules.object_counting.scripts.export_lae_dino_teacher infer \
  --source-manifest <SUPERVISED_TRAIN_MANIFEST> \
  --data-root <VRSBENCH_ROOT> \
  --lae-dino-root <LAE_DINO_ROOT> \
  --config <LAE_DINO_CONFIG> \
  --checkpoint <LAE_DINO_CHECKPOINT> \
  --output-dir <TEACHER_EXPORT_ROOT>/smoke \
  --teacher-version official-lae1m-6b151962 \
  --lae-repository-commit 6b1519626e39d1f39f8ed1f38761c20f7e0e8c35 \
  --device cuda:0 \
  --score-threshold 0.05 \
  --max-images 2
```

smoke 后人工检查：

- `export_state.json` 的状态为 `partial_smoke`；
- `lae_dino_raw.jsonl` 恰有 2 行，图像路径与源 manifest 前两行一致；
- box 为 `[0,1]` 内的 `xyxy`，labels 在 `[0,26]`，三数组长度一致；
- `teacher_resources.json` 记录 checkpoint、config、源 manifest、代码 commit、耗时和峰值显存；
- 不存在第一轮 YOLO 路径、名称或 checkpoint SHA。

任何 import、CUDA、BERT、shape、标签越界或路径错误都必须停止，不得修改 StarVision
源码后继续。

当前 exporter 会在内存中递归读取 `ConcatDataset` 子数据集的测试 pipeline，并移除仅
评测标注所需的 `LoadAnnotations`，再交给 `DetInferencer`。不得为解决
`dataset.pipeline` 错误而修改 LAE-DINO 仓库或原始配置。若该适配代码通过新 PR
合并，旧失败 smoke 的代码身份已经失效：保留旧目录作为失败证据，拉取最新 `main`
后使用新的空 smoke 输出目录重试，不得对旧目录执行 `--resume`。

## 5. 完整教师导出

使用新的空目录，不带 `--max-images`：

```bash
<LAE_PYTHON> -m modules.object_counting.scripts.export_lae_dino_teacher infer \
  --source-manifest <SUPERVISED_TRAIN_MANIFEST> \
  --data-root <VRSBENCH_ROOT> \
  --lae-dino-root <LAE_DINO_ROOT> \
  --config <LAE_DINO_CONFIG> \
  --checkpoint <LAE_DINO_CHECKPOINT> \
  --output-dir <TEACHER_EXPORT_ROOT>/full \
  --teacher-version official-lae1m-6b151962 \
  --lae-repository-commit 6b1519626e39d1f39f8ed1f38761c20f7e0e8c35 \
  --device cuda:0 \
  --score-threshold 0.05
```

如果进程中断，只允许对同一代码、源 manifest、checkpoint、config、commit、prompt、
阈值和输出目录显式恢复：

```bash
<LAE_PYTHON> -m modules.object_counting.scripts.export_lae_dino_teacher infer \
  <与原命令完全相同的参数> \
  --resume
```

脚本会校验恢复身份和 partial manifest 前缀；不一致即失败。不得手工编辑
`lae_dino_raw.partial.jsonl` 或 `export_state.json`。

完整结束后必须满足：

- `export_state.json`: `status=complete`、`complete=true`；
- `teacher_resources.json`: `images` 等于源 manifest 行数；
- `raw_manifest_sha256` 与 `lae_dino_raw.jsonl` 实算一致；
- `class_map_sha256` 与 `lae_dino_class_map.json` 实算一致；
- checkpoint、config、源 manifest SHA256 与导出前记录一致。

## 6. 生成 teacher-audit 的只读输入

切换到 StarVision 固定 Python 环境。`finalize` 不执行模型推理，只复用项目已有
`external_manifest` 导入器进行类别映射并注入 provenance：

```bash
<STARVISION_PYTHON> -m modules.object_counting.scripts.export_lae_dino_teacher finalize \
  --raw-manifest <TEACHER_EXPORT_ROOT>/full/lae_dino_raw.jsonl \
  --resource-metadata <TEACHER_EXPORT_ROOT>/full/teacher_resources.json \
  --class-map <TEACHER_EXPORT_ROOT>/full/lae_dino_class_map.json \
  --checkpoint <LAE_DINO_CHECKPOINT> \
  --output-manifest <TEACHER_INPUT_ROOT>/lae_dino_teacher.jsonl
```

正式交给训练 agent 的两个只读文件是：

```text
TEACHER_MANIFEST=<TEACHER_INPUT_ROOT>/lae_dino_teacher.jsonl
TEACHER_METADATA=<TEACHER_INPUT_ROOT>/lae_dino_teacher.jsonl.metadata.json
```

人工再执行：

```bash
sha256sum "$TEACHER_MANIFEST" "$TEACHER_METADATA"
```

并核验二者的 `teacher_name=LAE-DINO`、`teacher_license=MIT`、
`teacher_version` 和 `checkpoint_sha256` 完全一致。

## 7. 给受控训练 agent 的剩余阶段提示词

将以下内容连同实际只读路径交给训练机 agent：

```text
你是 StarVision object_counting 第二轮受控训练执行器，不是开发者。

当前监督阶段 prepare、四组 supervised screen、finalize supervised、
replicate supervised 17/73、calibrate supervised 已完成。本次只允许在 PR 合并后的
最新 main 上，继续现有 OUTPUT_ROOT；不得重新 prepare，不得删除或覆盖已有证据。

严格遵守：
1. 只执行 docs/training-execution/object-counting-round2/run_round2.sh 支持的命令。
2. 不修改代码、配置、数据、manifest、teacher 输入、selection 或 Git；不安装依赖、
   不联网、不使用第一轮 YOLO 教师。
3. TEACHER_MANIFEST、TEACHER_METADATA、APPROVAL_ROOT 必须只读。
4. 每阶段前核验 main、干净工作区、SHA256SUMS、immutable manifest、prepared manifest
   哈希、teacher 两文件 SHA 和环境变量；失败立即停止。
5. 不得自行选择候选或创建 selection JSON；到人工门禁必须停下并回传证据。
6. 不得自行重试。只有负责人提供完全相同 run 的显式 --resume 命令时才允许恢复。

第一步只执行：
  $run teacher-audit

完成后回传 teacher_audit/teacher_audit.json、student_metrics.json、
teacher_input_sha256.txt、audit.log、student_evaluate.log、资源 CSV、Git revision、
immutable manifest SHA 和退出码。只有 gate.passed=true 才能继续；否则立即停止。

负责人明确批准继续后，依次执行：
  $run screen distill 0.1
  $run screen distill 0.25
  $run screen distill 0.5

三项都完成后停止，回传三组完整 metrics/config/log/GPU/checkpoint SHA 证据，等待人工
生成只读 selection_distillation.json。

收到人工 selection_distillation.json 后，依次执行并逐项回传：
  $run finalize distill
  $run replicate distill 17
  $run replicate distill 73

全部三 seed 蒸馏训练完成后停止。最终证据目录暂不汇总，等待负责人统一批准后再执行：
  $run evaluate supervised 42
  $run evaluate supervised 17
  $run evaluate supervised 73
  $run evaluate distill 42
  $run evaluate distill 17
  $run evaluate distill 73

evaluate×6 全部结束后停止，由人工比较完整 val 和资源证据并创建只读
selection_deployment.json。收到该文件和 MME_ROOT 后才执行：
  $run mme

任何 teacher gate=false、coverage<1、Schema/shape/CUDA/checkpoint/SHA/manifest 错误或
命令退出非零，都必须立即停止并保留原始证据，不得绕过门禁。
```

## 8. 人工决策点

1. `teacher-audit`：必须 `gate.passed=true`；否则 LAE-DINO 教师不进入蒸馏，不能降低门禁。
2. 三个 distill screen：人工按固定 train-dev 指标和资源证据填写
   `selection_distillation.json`。
3. evaluate×6：人工比较监督/蒸馏三 seed 的完整 val、稳定性和资源，填写
   `selection_deployment.json`。
4. MME：只做已冻结部署方案的压力测试，不用于反向选择或重新调参。

完整证据目录在 evaluate×6 与 MME 完成后统一冻结；此前不得宣称第二轮最终指标或生产
教师链路已完成。

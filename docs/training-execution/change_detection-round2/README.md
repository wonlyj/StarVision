# change_detection 第二轮受控训练包

## 目标

本包用于在单卡 RTX 4090/4090D 上执行 `change_detection` 第二轮训练。学生模型始终是二分类 TinyCD-Lite，只输出 `background/change`。Change-Agent/MCI 教师保留 `background/road/building` 三类，并通过温度内 `logsumexp` 将道路、建筑概率合并为变化软目标。

彩色 PNG、类别 mask 和固定 `+5/-5` 只能算伪标签，禁止作为本包的蒸馏输入。正式蒸馏只接受 `export_change_agent_logits.py` 在 `argmax` 前导出的 float32 `[3,H,W]` 原始 logits。

## 不可违反的规则

- 训练机器使用已合并本 PR 的最新 `main`，工作区必须干净。
- 教师 checkpoint SHA256 必须为 `34c692...b3eb9`。
- 数据、教师仓库、教师权重只读；所有运行输出只写 `$OUTPUT_ROOT`。
- `.pth`、`.npy`、预测 mask、日志和训练结果不得提交 Git。
- 不得使用 test split 选择模型；本包的 `evaluate` 阶段固定评测 val。
- 原始 LEVIR-MCI 文件和官方 val/test 清单不得修改。`prepare` 只从生成的 train 清单排除不可变 manifest 已批准且内容哈希吻合的 4 个重复样本。
- 中断后只允许负责人明确指定同一 run 的 `--resume-from-checkpoint`。
- `teacher-audit` 未完成、未收到 `teacher-approved.json` 时禁止蒸馏。
- `distill-screen` 后必须由负责人选择 `supervised` 或 `distill`，脚本不会自动替人决定。
- `preflight` 会把当前 Git HEAD 写入 `$OUTPUT_ROOT/run-git-head.txt`；同一 `OUTPUT_ROOT` 的后续阶段拒绝不同 HEAD。

## 支持的平台

`run_round2.sh` 启动时通过 `uname -s` 自动识别并打印平台：

- Linux：使用 Linux Python。
- WSL2：使用 WSL2 内的 Linux Python；`nvidia-smi` 不在 PATH 时回退到 `/usr/lib/wsl/lib/nvidia-smi`。
- Windows Git Bash：`MINGW/MSYS/CYGWIN` 统一识别为 Windows Git Bash，可通过 `PYTHON_BIN` 指定 Windows `python.exe`。

Windows PowerShell 和 CMD **不是**本次 `.sh` 的直接执行环境。Windows 用户应使用 WSL2 Bash（推荐）或 Git for Windows 自带的 Git Bash。不要混用 WSL2 Python 与 Windows Python。

每次启动都会打印：

```text
round2 platform=<Linux|WSL2|Windows Git Bash>
round2 python=<实际 Python 可执行文件>
round2 cuda=<PyTorch CUDA 状态和设备>
round2 output_root=<Python 解析后的实际输出目录>
```

## 环境变量

```bash
export STARVISION_ROOT=/root/autodl-tmp/StarVision
export PYTHON_BIN=/root/miniconda3/envs/starvision/bin/python
export DATA_ROOT=/root/autodl-tmp/StarVision/datasets/LEVIR-MCI-dataset
export TEACHER_REPO=/root/autodl-tmp/teachers/ChangeAgent_repo/Multi_change
export TEACHER_CHECKPOINT=/root/autodl-tmp/teachers/MCI_model.pth
export OUTPUT_ROOT=/root/autodl-tmp/StarVision/modules/change_detection/outputs/round2/run-001
export APPROVAL_ROOT=/root/autodl-tmp/approvals/change_detection-round2
```

Linux/WSL2 应将 `PYTHON_BIN` 指向 Linux Python。Windows Git Bash 示例：

```bash
export STARVISION_ROOT='/c/StarVision'
export PYTHON_BIN='/c/Users/<user>/miniconda3/envs/starvision/python.exe'
export DATA_ROOT='/d/StarVisionData/LEVIR-MCI-dataset'
export TEACHER_REPO='/d/StarVisionData/teachers/ChangeAgent_repo/Multi_change'
export TEACHER_CHECKPOINT='/d/StarVisionData/teachers/MCI_model.pth'
export OUTPUT_ROOT='/d/StarVisionOutputs/change_detection/round2/run-001'
export APPROVAL_ROOT='/d/StarVisionApprovals/change_detection-round2'
```

`OUTPUT_ROOT` 需要全新目录或同一次受控 run 的目录。审批文件由负责人创建，训练 agent 不得自行生成或修改。若旧版 `prepare` 已经失败，不得复用该目录；拉取含修复的新 `main` 后改用新的 run 目录（例如 `run-002`），从 `preflight` 重新开始。

正式 `prepare` 先生成原始清单 `train=6815, val=1333, test=1929`，然后按不可变 manifest 核验并从 train 排除 4 个与 test 完全重复的样本，最终训练清单为 `train=6811, val=1333, test=1929`。排除逻辑不会删除或移动 `DATA_ROOT` 中的任何文件；遇到未批准的重复项、指定 ID 缺失、内容哈希不一致或样本数不符时仍会硬失败。

## 执行顺序

```bash
bash docs/training-execution/change_detection-round2/run_round2.sh preflight
bash docs/training-execution/change_detection-round2/run_round2.sh prepare
bash docs/training-execution/change_detection-round2/run_round2.sh baseline
bash docs/training-execution/change_detection-round2/run_round2.sh teacher-export
bash docs/training-execution/change_detection-round2/run_round2.sh teacher-audit
```

此处停止。负责人查看：

- `evidence/prepare/split-exclusions.json`
- `evidence/prepare/data-audit.json`
- `evidence/teacher-audit/teacher-audit.json`
- 教师固定样例可视化（如后续人工另行生成）

确认教师覆盖率、三类分布和二分类指标合理后，在只读 `$APPROVAL_ROOT` 放置 `teacher-approved.json`：

先计算需要绑定的 SHA256：

```bash
CONTROL=docs/training-execution/change_detection-round2/control_utils.py
"$PYTHON_BIN" "$CONTROL" sha256 docs/training-execution/change_detection-round2/immutable-manifest.json
"$PYTHON_BIN" "$CONTROL" sha256 "$OUTPUT_ROOT/teacher/train.jsonl"
"$PYTHON_BIN" "$CONTROL" sha256 "$OUTPUT_ROOT/teacher/val.jsonl"
"$PYTHON_BIN" "$CONTROL" sha256 "$OUTPUT_ROOT/evidence/teacher-audit/teacher-audit.json"
```

```json
{
  "decision": "approved",
  "manifest_sha256": "immutable-manifest.json 的 SHA256",
  "teacher_manifest_sha256": {
    "train": "teacher/train.jsonl 的 SHA256",
    "val": "teacher/val.jsonl 的 SHA256"
  },
  "teacher_audit_sha256": "teacher-audit.json 的 SHA256",
  "reviewer": "负责人",
  "reviewed_at": "ISO-8601 时间"
}
```

任一教师 manifest 或 audit 报告在审批后变化，`distill-screen` 都会拒绝启动。`recipe-selection.json` 继续只绑定不可变训练 manifest 和人工 recipe 选择，不新增多层审批。

再执行：

```bash
bash docs/training-execution/change_detection-round2/run_round2.sh distill-screen
```

负责人比较监督基线和蒸馏短跑，创建 `recipe-selection.json`：

```json
{
  "decision": "approved",
  "manifest_sha256": "immutable-manifest.json 的 SHA256",
  "recipe": "distill",
  "reviewer": "负责人",
  "reviewed_at": "ISO-8601 时间"
}
```

`recipe` 只能是 `supervised` 或 `distill`。随后执行正式三种子训练和验证集评测：

```bash
bash docs/training-execution/change_detection-round2/run_round2.sh finalize
bash docs/training-execution/change_detection-round2/run_round2.sh replicate --seed 17
bash docs/training-execution/change_detection-round2/run_round2.sh replicate --seed 73
bash docs/training-execution/change_detection-round2/run_round2.sh evaluate
bash docs/training-execution/change_detection-round2/run_round2.sh freeze
```

## 恢复训练

训练中断后先保留原目录和失败证据。负责人核对 checkpoint 与 run 身份后，显式指定：

```bash
bash docs/training-execution/change_detection-round2/run_round2.sh finalize \
  --resume-from-checkpoint "$OUTPUT_ROOT/final/distill/seed-42/checkpoints/step-00005000.pth"
```

checkpoint 会校验训练 manifest SHA256，并恢复模型、optimizer、GradScaler、epoch/batch/global step 和随机数状态。不能拿其他数据或其他 run 的 checkpoint 续训。

## 本地静态验收

```bash
git check-attr eol -- docs/training-execution/change_detection-round2/run_round2.sh
bash -n docs/training-execution/change_detection-round2/run_round2.sh
(cd docs/training-execution/change_detection-round2 && sha256sum -c SHA256SUMS)
python -m json.tool docs/training-execution/change_detection-round2/immutable-manifest.json >/dev/null
python -m pytest modules/change_detection/tests -q -p no:cacheprovider
python scripts/accept_module.py --module change_detection --json
python -m pip check
git diff --check
```

Windows checkout 后，上述 `bash -n` 和 `sha256sum -c` 也必须通过；`.gitattributes` 已将整个受控包锁定为 LF。

开发环境可运行：

```bash
bash docs/training-execution/change_detection-round2/run_round2.sh preflight --fixture
```

也可将 `DATA_ROOT` 指向仅包含 train/val/test 小样本的测试数据，再运行 `prepare --fixture` 验证跨平台路径与数据准备。`--fixture` 会跳过正式 Git HEAD 绑定，但不代表 GPU、正式数据或教师权重已经通过验收。

`prepare --fixture` 不应用正式数据集的 4 项排除策略；该策略只在非 fixture 的受控运行中启用。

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
- 中断后只允许负责人明确指定同一 run 的 `--resume-from-checkpoint`。
- `teacher-audit` 未完成、未收到 `teacher-approved.json` 时禁止蒸馏。
- `distill-screen` 后必须由负责人选择 `supervised` 或 `distill`，脚本不会自动替人决定。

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

`OUTPUT_ROOT` 需要全新目录或同一次受控 run 的目录。审批文件由负责人创建，训练 agent 不得自行生成或修改。

## 执行顺序

```bash
bash docs/training-execution/change_detection-round2/run_round2.sh preflight
bash docs/training-execution/change_detection-round2/run_round2.sh prepare
bash docs/training-execution/change_detection-round2/run_round2.sh baseline
bash docs/training-execution/change_detection-round2/run_round2.sh teacher-export
bash docs/training-execution/change_detection-round2/run_round2.sh teacher-audit
```

此处停止。负责人查看：

- `evidence/prepare/data-audit.json`
- `evidence/teacher-audit/teacher-audit.json`
- 教师固定样例可视化（如后续人工另行生成）

确认教师覆盖率、三类分布和二分类指标合理后，在只读 `$APPROVAL_ROOT` 放置 `teacher-approved.json`：

```json
{
  "decision": "approved",
  "manifest_sha256": "immutable-manifest.json 的 SHA256",
  "reviewer": "负责人",
  "reviewed_at": "ISO-8601 时间"
}
```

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
python -m pytest modules/change_detection/tests -q -p no:cacheprovider
python scripts/accept_module.py --module change_detection --json
```

`preflight --fixture` 仅用于开发环境验证包和模块测试，不代表 GPU、正式数据或教师权重已经通过验收。

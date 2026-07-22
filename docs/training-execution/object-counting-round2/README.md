# object_counting 第二轮受控训练执行包

本目录是 Linux RTX 4090 上唯一允许使用的 object_counting 第二轮入口。训练机 agent
只能执行获批阶段、保存证据并在异常时停止；不得开发、改参、改数据或操作 Git。

## 四层防控

1. `agent-prompt.md` 固定 agent 角色和停止规则。
2. `immutable-manifest.json` 固定训练相关源码 blob、数据、候选矩阵、seed、审批和恢复协议。
3. `machine-constraints.md` 要求仓库、数据、教师输入和审批目录只读，仅 output 可写。
4. `run_round2.sh` 保存 Git、命令、配置、数据审计、日志、GPU、checkpoint 和指标证据。

模块 README 不属于训练身份；只有 manifest 中逐项列出的训练/评测 blob 会被锁定。

## 环境

```bash
cd <STARVISION_ROOT>
(cd docs/training-execution/object-counting-round2 && sha256sum -c SHA256SUMS)

export PYTHON_BIN=<approved-python>
export DATA_ROOT=<STARVISION_ROOT>/datasets/VRSBench
export OUTPUT_ROOT=<STARVISION_ROOT>/modules/object_counting/outputs/round2/<new-run-id>
export APPROVAL_ROOT=<human-controlled-read-only-selection-directory>
export HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1

run=docs/training-execution/object-counting-round2/run_round2.sh
```

`prepare` 生成的 train/val manifest 是后续所有 screen、final 和 replicate
训练的唯一源 manifest。prepare 阶段将其 SHA256 写入证据目录；每次训练前
wrapper 必须硬校验该哈希，然后通过显式 `--train-manifest` / `--val-manifest`
传给训练入口。丢失、篡改或重新生成不一致时必须立即失败。

VRSBench train 中两组已审批源标注指向同一图像且检测目标完全一致。转换器只折叠这类
目标一致的重复源标注；manifest 保留源 JSON 路径和 SHA256，
`evidence/prepare/manifest_audit.json` 另存重复组及目标签名。目标不一致、源数量变化、
出现额外重复组或 prepared 数量偏离契约时，`prepare` 必须立即失败；不得编辑原始 JSON、
改写 image 字段或放宽训练入口的重复图像门禁。

每轮必须使用全新、空的 `OUTPUT_ROOT`。`APPROVAL_ROOT` 由容器外人工维护，并对训练
agent 只读。wrapper 实际使用六个独立 selection JSON，不使用 `final_selection.json`。

## 实际阶段协议

| 命令 | 作用和门禁 |
| --- | --- |
| `prepare` | 递归发现标注，折叠已审批的一致重复源，并真实加载校验 manifest、数据审计及 dry-run 证据 |
| `screen supervised-lr <value>` | 固定其他值，筛选 0.0003/0.001/0.003 |
| `screen supervised-width <value>` | 获批 lr 后筛选 width 24/32 |
| `screen supervised-count <value>` | 获批 lr+width 后筛选 count loss 0.1/0.2/0.5 |
| `screen supervised-batch <value>` | 获批前三项后筛选 batch 16/32 |
| `finalize supervised` | 使用四项人工审批执行监督 seed=42 最终训练 |
| `replicate supervised <17|73>` | 监督最终配方复现；完成两个 seed 后才允许校准 |
| `calibrate supervised` | 仅用固定 train-dev manifest 做阈值校准，不使用官方 val |
| `teacher-audit` | 用固定 GT 审计只读教师 manifest、来源和资源；教师必须优于监督学生 |
| `screen distill <value>` | 教师门禁通过后筛选 distill weight 0.1/0.25/0.5 |
| `finalize distill` | 使用人工批准蒸馏权重执行 seed=42 |
| `replicate distill <17|73>` | 蒸馏最终配方复现 |
| `evaluate <recipe> <seed>` | 三 checkpoint 齐备后做完整官方 val，报告图像覆盖率与 query 数 |
| `mme` | 部署方案人工冻结后执行 MME-RealWorld 压力测试，不用于选择或训练 |

每一步筛选后，人工从 `final-selection.template.json` 复制并填写相应文件：

- `selection_supervised_lr.json`
- `selection_supervised_width.json`
- `selection_supervised_count.json`
- `selection_supervised_batch.json`
- `selection_distillation.json`
- `selection_deployment.json`

每个文件必须包含 selection type、selected、批准人、UTC 时间、当前 manifest SHA256 和
人工审核的证据路径。agent 不得创建或覆盖这些文件。

## 受控恢复

`screen`、`finalize` 和 `replicate` 支持可选恢复：

```bash
$run screen <kind> <value> --resume <same-run>/object_detector_last.pth
$run finalize <supervised|distill> --resume <same-run>/object_detector_last.pth
$run replicate <supervised|distill> <17|73> --resume <same-run>/object_detector_last.pth
```

恢复必须由负责人审批。wrapper 只接受同一受控 run 内的 last checkpoint，并校验 Git、
manifest、recipe、phase、候选、seed、学习率、宽度、loss 权重、batch、切分/增强种子、
数据 manifest 哈希、优化器、调度器、scaler、早停计数和 RNG 状态。每次尝试写入新的
`attempts/attempt_NNN`，失败日志和哈希不会被覆盖。

checkpoint 在每个完整 epoch 后保存；中断的半个 epoch 会丢失。是否增加 step checkpoint
必须根据 4090 首 epoch 实测耗时另行评审，训练机 agent 无权自行修改。

## 完整顺序

```text
prepare
→ supervised-lr → 人工批准
→ supervised-width → 人工批准
→ supervised-count → 人工批准
→ supervised-batch → 人工批准
→ finalize supervised → replicate 17/73 → calibrate
→ teacher-audit
→ distill screen → 人工批准
→ finalize distill → replicate 17/73
→ supervised/distill 各三 seed 完整 val
→ 人工部署选择 → MME 压力测试
```

## 旧产物失效

本次修复改变了标注发现、重复键规则、评测覆盖率、checkpoint 和 immutable identity。
旧执行包结果不再与本协议可比；必须使用新的 `OUTPUT_ROOT` 从 `prepare` 开始。禁止从
首轮权重、其他候选、其他 seed、旧 manifest 或旧协议 checkpoint 恢复。

遇到 shape、Schema、数据、CUDA、checkpoint、教师审计或评测错误时立即停止并回传
完整证据；不得在训练机改代码、改参数或重试变体。

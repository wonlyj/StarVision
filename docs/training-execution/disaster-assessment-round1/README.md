# disaster_assessment 第一轮受控训练执行包

本目录冻结灾害评估模块第一轮的 R0 数据门禁、R1 证据头训练、R2 灾害 QLoRA 与最终评测顺序。
它是执行合同，不是已完成训练证明，也不代表已经进行真实训练。截至 2026-08-26，真实数据 license 审核、事件级数据闭环、
真实 head checkpoint 与 LoRA 均未交付，因此 `execution_readiness.ready=false`，不得启动正式训练。

## 固定阶段与停止条件

### R0：数据、license 与 event 切分门禁

1. 对原始 manifest 校验 `sample_id/event_id/location_id/source_dataset/license_id/source_sha256`；
2. 按 event 固定切分，禁止同一事件跨 train/dev/test；
3. 审计受影响区与建筑损伤像素监督覆盖；
4. 核对独立的许可批准文件，禁止把 fixture-only-license 当成真实批准；
5. 任一 `release_decision=false`、许可未批准、required split 为空或像素监督缺失，立即停止。

### R1：冻结共享 Qwen，训练灾害适配器与证据头

只通过 `SharedVisionEncoder` 缓存同一 Qwen 视觉 token，只训练
`TemporalDisasterAdapter + DisasterEvidenceHeads`。增量可训练参数目标不超过 20M、硬上限 30M。
缺失像素标签的样本仅参与分类/报告，不制造伪掩膜。验证集选择指标固定为
`validation_macro_score`，官方 test 不参与 checkpoint 或阈值选择。

### R2：灾害 QLoRA

使用两期影像、冻结结构化证据 JSON 和目标报告训练 4-bit QLoRA；初始 target 仅为语言侧
`q_proj/k_proj/v_proj/o_proj`。保存 PEFT adapter，不复制基础 Qwen。R1 验证失败时不得用 R2
语言生成结果替代分类或像素证据。

### Evaluation：冻结后的单次评测

R1/R2、阈值与 checkpoint 冻结后，生成身份绑定的 references/predictions/resource-report，再运行
严格评测。评测必须同时报告 tile/full-image 与 event-level 指标、事实一致性、禁止结论率、单 Qwen
实例及显存证据。缺少 required masks、resource report 或任一阈值失败时，`release_decision=false`。

## 必需环境变量

```bash
export DATA_MANIFEST=/readonly/disaster/manifest.jsonl
export DATA_ROOT=/readonly/disaster
export BASE_MODEL=/readonly/Qwen2-VL-2B-Instruct
export RUN_OUTPUT_DIR=/outputs/disaster-assessment-round1
export LICENSE_APPROVAL_FILE=/readonly/approvals/disaster-data-license.json
export EVAL_REFERENCES=/readonly/evaluation/references.json
export EVAL_PREDICTIONS=/outputs/disaster-assessment-round1/evaluation/predictions.json
export RESOURCE_REPORT=/outputs/disaster-assessment-round1/evaluation/resources.json
```

`RUN_OUTPUT_DIR` 必须位于仓库外。数据、基础模型、许可审批和 references 均只读。执行前应先运行：

```bash
bash docs/training-execution/disaster-assessment-round1/run_round1.sh
```

脚本从 R0 顺序执行到评测；不可跳过 gate。失败后回传完整外部输出目录，不得在训练机修改源码、
数据、阈值或本冻结包后原地重试。

## 冻结和后续轮次

`immutable-manifest.json` 与 `SHA256SUMS` 只覆盖 README、agent prompt、机器约束、YAML 和 runner，
并排除两个身份文件自身。任何训练配方、阈值、seed、数据合同或命令变化必须新建
`disaster-assessment-round2/`；不得刷新本目录哈希来覆盖第一轮历史。

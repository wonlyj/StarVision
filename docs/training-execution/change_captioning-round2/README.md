# change_captioning Round 2 — 4090 受控训练执行包

本目录是 Linux RTX 4090/4090D 训练机的唯一控制面，回答“具体如何训练”。策略依据见 `docs/second-round-improvement/change_captioning.md`。

## 当前状态

**代码与执行包已就绪，真实训练尚未启动。** `immutable-manifest.json` 的 `execution_readiness.ready` 为 `true`，并锁定已实现的 pair 级分层、独立三类 seed、训练期 dev、候选预测生成和 changed/no-change 完整评估能力。

本次恢复、数据完整性和基础模型运行时身份加固会更新 immutable manifest。凡是在旧 manifest SHA256 下生成的外部 baseline、screen、checkpoint、selection 或指标均不得并入新证据链，必须换用新的 `OUTPUT_ROOT` 从 `preflight` 开始。仓库内当前 `modules/change_captioning/outputs/round2/` 没有正式训练产物，因此没有可继承结果。

代码合并到 `main`、资源只读挂载且输出目录准备完成后，首个且唯一允许执行的命令是：

```bash
bash docs/training-execution/change_captioning-round2/run_round2.sh preflight
```

它必须完整通过后才可单独执行下一阶段。任何 Git 对象、资源哈希、CLI 能力、GPU、挂载权限或输出目录检查失败，都必须以非零状态停止。禁止绕过检查、直接调用训练脚本或修改 manifest。

## 执行前环境

训练机管理员负责以只读方式提供代码、数据、基础模型、第一轮 adapter 和审批目录，只把一个全新输出目录赋予 agent 写权限：

```bash
export STARVISION_ROOT=/srv/starvision
export PYTHON_BIN=/opt/conda/envs/starvision/bin/python
export OUTPUT_ROOT=/srv/starvision/modules/change_captioning/outputs/round2/run-YYYYMMDD-HHMMSS
export APPROVAL_ROOT=/srv/round2-approvals/change_captioning

cd "$STARVISION_ROOT"
bash docs/training-execution/change_captioning-round2/run_round2.sh preflight
```

环境必须满足 `machine-constraints.md`。agent 不得创建软链接替代数据路径，不得把 `datasets/LEVIR-MCI-dataset` 改名为其他目录，也不得安装依赖或联网下载。

## 固定阶段顺序

当且仅当 manifest 标记 `ready=true` 且 G0 通过后，按以下顺序逐条执行。每条命令只运行一个阶段，完成后自动退出；agent 不得连续越过人工门禁。

### G0：preflight

```bash
bash docs/training-execution/change_captioning-round2/run_round2.sh preflight
```

验证执行包 checksum、Git/代码身份、干净工作区、受控 CLI 能力、MCI train/val 图像树、基础模型运行时关键文件、adapter 哈希、4090、离线环境、只读输入、只读审批目录、空且可写输出目录和磁盘空间。权重、config/index、tokenizer、processor、chat template 或 generation config 任一 bytes/SHA256 不一致都立即停止；`README.md`、`LICENSE`、`.gitattributes`、`configuration.json` 等分发元数据只写入 `base_model_inventory.tsv`，不参与阻塞。test 图像不打开、不哈希。

### G1：prepare-and-baseline

```bash
bash docs/training-execution/change_captioning-round2/run_round2.sh prepare-and-baseline
```

该阶段必须：

1. 从 `datasets/LEVIR-MCI-dataset/LevirCCcaptions.json` 读取不可分割的官方元数据文件，但只解析 train/val 工作集，绝不打开 test 图像；
2. 按图像对和 `changeflag` 固定切分 train 内部 fit/dev；
3. 保存 split manifest、数量、SHA256 和泄漏检查；
4. 用第一轮 adapter 对完整 val 1,333 对执行一次 English 真实推理；
5. 保存 overall/changed/no-change 指标、全部预测、失败列表、P50/P95、吞吐、显存和 adapter SHA256；
6. 确认 test 图像读取次数为 0。

基线失败或覆盖不足时停止，不得进入搜索。

### G2：capacity-screen

```bash
bash docs/training-execution/change_captioning-round2/run_round2.sh capacity-screen
```

脚本必须完整运行 manifest 中四个容量候选，固定 LR `1e-4`、model seed `42`、1 epoch。不得只挑其中几个候选。每个候选仅在 train/fit 训练、train/dev 评估。

阶段完成后停止。

### H1：人工容量选择

人工审阅所有容量候选的 dev 分层指标、adapter bytes、训练稳定性和资源证据，从模板生成：

```text
$APPROVAL_ROOT/capacity-selection.json
```

必须由管理员以只读方式重新挂载。agent 无权创建或修改该文件。

### G3：learning-rate-screen

```bash
bash docs/training-execution/change_captioning-round2/run_round2.sh learning-rate-screen
```

脚本验证 H1 后，只对被批准容量运行 `5e-5 / 1e-4 / 2e-4`，其余参数固定。完成后停止。

### H2：人工最终超参数选择

人工生成并只读挂载：

```text
$APPROVAL_ROOT/hyperparameter-selection.json
```

H2 冻结容量、学习率、target modules、数据权重、训练参数和三模型 seed。未取得 H2，不得运行正式训练。

### G4：three-seed-final-training

```bash
bash docs/training-execution/change_captioning-round2/run_round2.sh three-seed-final-training
```

严格运行 model seeds `42 / 17 / 73`。split seed 始终为 `20260710`，augmentation seed 始终为 `3407`。每个 seed 保存 dev best checkpoint、完整日志、配置、GPU 采样和 SHA256。只允许 dev 指标，不读取完整 val/test。

完成后停止。

### H3：人工正式 checkpoint 选择

人工可选择一个正式 seed/checkpoint，也可明确选择“无部署候选”。审批文件：

```text
$APPROVAL_ROOT/checkpoint-selection.json
```

H3 必须引用三 seed dev 汇总、checkpoint SHA256 和资源证据。若选择无候选，后续 full-val 必须拒绝执行。

### G5：selected-checkpoint-full-val

```bash
bash docs/training-execution/change_captioning-round2/run_round2.sh selected-checkpoint-full-val
```

仅对 H3 指定 checkpoint 运行完整 val 1,333 对真实推理、分层指标和生产资源验收。禁止读取 test，禁止根据 val 结果换 checkpoint 或回到搜索。

### G6：evidence-freeze

```bash
bash docs/training-execution/change_captioning-round2/run_round2.sh evidence-freeze
```

验证阶段证据、计算全目录 SHA256 清单、写入只读交付摘要。该阶段不训练、不推理、不复制 checkpoint 到 Git 路径。

## 人工审查后的受控恢复

训练默认失败即停止，不自动重试。只有 `capacity-screen`、`learning-rate-screen` 或 `three-seed-final-training` 在训练过程中因可恢复的机器/GPU/进程中断而失败，并且负责人审查完整失败证据后，才可给 agent 一条带显式 checkpoint 的完整命令：

```bash
bash docs/training-execution/change_captioning-round2/run_round2.sh \
  <capacity-screen|learning-rate-screen|three-seed-final-training> \
  --resume-from-checkpoint \
  "$OUTPUT_ROOT/runs/<phase>/<candidate>/seed-<seed>/adapter/checkpoint-<step>"
```

恢复命令必须满足全部条件：

1. checkpoint 位于当前 `OUTPUT_ROOT`、当前阶段、同一 candidate/seed 的 `adapter/checkpoint-*` 下；
2. 同时包含 `trainer_state.json`、`optimizer.pt`、`scheduler.pt`、`rng_state.pth` 和 adapter/model weights；
3. 原始 `config_snapshot.json` 与当前 manifest 生成的候选配置逐字节一致；
4. 已完成的前序候选只有在 `RUN_SHA256SUMS` 校验通过后才会跳过；
5. 恢复日志写入原阶段 evidence 下新的 `resume_###/`，不覆盖首次失败的命令、日志或 `stage_result.json`；
6. 恢复不改变 candidate、rank、LR、三个 seed、数据 manifest、代码身份、epoch 或审批门禁。

代码逻辑、shape、Schema、参数或数据身份错误不可恢复；没有完整 checkpoint、checkpoint 在受控目录外、配置不一致、正式 adapter 已写完或阶段已完成时，wrapper 必须拒绝恢复。评估中断也不得借恢复参数重新训练，需回传证据由负责人重新决定执行包或新 `OUTPUT_ROOT`。

## 人工审批规则

- selection JSON 必须由人类在 agent 不可写的目录生成。
- 文件必须包含 `decision=approved`、selection type、manifest SHA256、审批人、UTC 时间、证据路径和选中值。
- selection 的审批时间与文件 mtime 必须晚于对应前序阶段完成时间；预先放置的审批文件一律拒绝。
- 每个 evidence path 必须真实存在，并位于刚完成阶段的 evidence 或对应 runs 目录；使用时复制原件并记录 SHA256。
- 脚本只接受 manifest 矩阵内的精确值。
- 旧 selection、其他 manifest 的 selection、缺证据路径或 `template_only=true` 均拒绝。
- 审批文件一旦被使用不得覆盖；变更决定必须使用新 `OUTPUT_ROOT` 和新审批链重跑。

## 每阶段证据回传

最少回传以下内容：

```text
git_revision.txt
git_status.txt
immutable-manifest.json
immutable-manifest.sha256
package_sha256_check.txt
resource_sha256_check.txt
command.txt
environment.txt
config_snapshot.json
stdout_stderr.log
nvidia_smi_start.txt
gpu_samples.csv
nvidia_smi_end.txt
metrics.json
coverage.json
failures.json
checkpoint_sha256.txt
selection_snapshot.json
stage_result.json
```

不适用于某阶段的文件必须在 `stage_result.json` 中标记原因，禁止用空文件冒充证据。

## 失败处理

`run_round2.sh` 使用 `set -Eeuo pipefail` 和错误 trap。出现代码逻辑、shape、Schema、参数、资源身份或指标覆盖错误时：

1. 立即停止当前阶段及后续阶段；
2. 保存退出码、失败命令、Git 状态、日志尾部和 GPU 状态；
3. 不删除或覆盖已有输出；
4. 不在训练机修改代码、配置、文档、数据或模型；
5. 将完整证据回传负责人审查；代码/数据/配置错误必须修复 manifest 后使用新输出目录，只有上节定义的同 run 完整 checkpoint 才允许显式恢复。

## 明确禁止

- 直接运行 `python -m modules.change_captioning.scripts.train` 绕过入口；
- 临时调参、少跑候选、扩大矩阵、追加 epoch；
- 使用官方 val 做 H1/H2 选择；
- 使用 test 做任何第二轮活动；
- 写入 input mount、approval root 或 Git 跟踪路径；
- 联网、pip/conda 安装、替换基础模型或教师模型；
- 将权重、数据、预测、日志或 checkpoint 提交 Git。

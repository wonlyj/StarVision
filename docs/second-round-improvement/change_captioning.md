# change_captioning 第二轮改进策略

> 日期：2026-07-13
> 状态：**已执行的历史策略**。第二轮 seed17 rank32 attention-only 已获批准并部署；当前
> 结果见 `docs/second-round-evaluation/change_captioning/`。
> 适用范围：`modules/change_captioning/**` 及 `docs/training-execution/change_captioning-round2/**`

## 1. 结论摘要

第二轮采用 **English-first、变化感知、紧凑 LoRA、受控搜索** 路线：保留 Qwen2-VL-2B-Instruct、双图输入、现有 Schema 和共享 MLLM 运行时；先在完整官方 val 上重测第一轮 adapter 并按 changed/no-change 分层，再仅使用官方 train 内部的固定 fit/dev 做顺序超参数筛选，人工审批后执行三模型 seed 正式训练，最后经第二次人工审批选择正式 checkpoint 并运行一次完整官方 val。

本轮不做中文训练、教师数据、蒸馏、基础模型升级、外部数据或无约束几何增强。测试集保持封存，不用于调参、checkpoint 选择或第二轮验收。

方案冻结时已交付策略文档、模块内受控数据/训练/评估能力与训练执行控制面。开发机当时已完成
单元测试、真实 MCI 数据准备 smoke 和静态检查，尚未执行模型训练或完整 val；后续训练按冻结
执行包完成。当前部署结论见本文顶部链接。

## 2. 事实基线

### 2.1 第一轮真实权重评估

队长在 2026-07-10 使用真实权重完成 30 个 LEVIR-MCI/LEVIR-CC 兼容 test 图像对评估，30/30 成功：

| 指标 | 数值 |
| --- | ---: |
| BLEU-4 proxy | 0.573331 |
| METEOR-style proxy | 0.744602 |
| ROUGE-L | 0.730522 |
| CIDEr-D-like proxy | 0.634767 |
| 平均延迟 | 1376.933 ms |
| P95 延迟 | 2313.406 ms |
| 吞吐 | 0.726252 样本/秒 |
| CUDA 峰值 allocated | 2023.576 MiB |

该结果证明真实生产链路可运行，但样本只占官方 test 的 30/1929，且当时未按 `changeflag` 分层，因此不能替代完整 val 基线或用于最终选型。

本地 `change_captioning_delivery` 的指标是模块作者独立完成的另一次测评；它与项目文档中的队长测评属于同一模块的不同测评，不作为问题项，也不参与指标来源争议。第二轮只要求所有候选在同一固定数据、同一评估实现、同一资源采样协议下重新比较。

### 2.2 当前真实资源身份

| 资源 | 固定路径 | 身份 |
| --- | --- | --- |
| 第一轮 adapter | `modules/change_captioning/weights/lora_adapter/adapter_model.safetensors` | 295,494,816 bytes；SHA256 `94edbb3700fe024dae8da8a8863ccf63421abd46d971815e285bf0fb46228315` |
| adapter 配置 | `modules/change_captioning/weights/lora_adapter/adapter_config.json` | SHA256 `921734558057d5bf25114dd0adcca89863a141acd614ffc6627312cfb8eb0509` |
| 基础模型 | `models/Qwen2-VL-2B-Instruct` | 两个 safetensors shard、index/config、tokenizer、processor、chat template 与 generation config 逐文件锁定；完整哈希见 immutable manifest |
| 数据集 | `datasets/LEVIR-MCI-dataset` | 正式使用该 MCI 目录；其 change-captioning 内容与 LEVIR-CC 口径兼容；标注 SHA256 `8c8c3f494867b796306b98713e16ff72cbae1cf4a0a0c36931da16af9602daed` |
| 可执行双时相图像树 | `images/{train,val}/{A,B}` | 16,296 文件；2,313,176,193 bytes；树摘要 `6b07e428085621cad03270c7224510e76a9de2549933f95c9aa835014f2abe8b`；test 图像不打开、不哈希 |

资源均为本地、Git 忽略且训练时只读。权重、数据、派生 JSONL、日志、GPU 采样、中间 checkpoint 和训练输出不得提交 Git。

基础模型身份以 Transformers 实际影响训练或评估的运行时文件为边界。权重、模型配置、tokenizer、`vocab.json`、`merges.txt`、`tokenizer_config.json`、`preprocessor_config.json`、`chat_template.json` 和 `generation_config.json` 的 bytes/SHA256 任一不一致都必须失败。不同分发源可能只替换 `README.md`、`LICENSE`、`.gitattributes` 或 ModelScope 的 `configuration.json`；这些文件不进入模型、分词、图像预处理、对话模板或生成配置，因此仅保存目录清单作为证据，不得用其差异绕过任何运行时文件不匹配。

### 2.3 官方数据分布

| split | 图像对 | changed | no-change | captions |
| --- | ---: | ---: | ---: | ---: |
| train | 6,815 | 3,407 | 3,408 | 34,075 |
| val | 1,333 | 667 | 666 | 6,665 |
| test | 1,929 | 964 | 965 | 9,645 |

官方 train 以图像对为单位做固定 90% fit / 10% dev 分层切分。每个图像对的五条 caption 必须整体进入同一子集，禁止 caption 级拆分造成泄漏。官方 val 只用于第一轮完整基线和人工选定 checkpoint 后的最终验收；官方 test 全程封存。

## 3. 第一轮问题与样例证据

30 样本中的主要失败模式为：

1. **变化遗漏**：漏报树木移除、道路重建、房屋数量或住宅替换。
2. **空间关系错误**：环绕、道路转角、左右位置和边缘关系被错误简化。
3. **场景幻觉**：生成 forest、desert、road end 等图像中缺乏支持的上下文。
4. **描述过于笼统**：变化样本只输出泛化描述，未覆盖主要对象、动作和位置。
5. **难度不均衡**：容易的 no-change 样本可精确输出，而 changed 样本事实完整性明显更差。

这说明第二轮的主目标不是单纯延长 epoch，而是提高 changed 样本的事实覆盖率，同时守住 no-change 判断能力。

## 4. 根因分析

### P0：完整、分层基线缺失

第一轮 30 样本随机子集没有 `changeflag` 分层，无法判断总体提升是否由 no-change 样本主导，也无法可靠估计 changed 失败率。第二轮必须先对第一轮 adapter 完成 1,333 对官方 val 全量推理，并同时报告 overall、changed、no-change。

### P0：训练控制和证据不足

第一轮交付能证明真实训练完成，但缺少固定 split seed、augmentation seed、model seed、训练期 dev、最佳 checkpoint 选择和完整命令快照。仅保存最终 adapter 会掩盖过拟合、seed 方差和 checkpoint 选择偏差。

第二轮执行包初版还存在训练中断后的恢复缺口：只按 epoch 保存、没有显式 resume CLI，且阶段 evidence/run 目录一旦存在就只能整体换目录重跑。参照队员 C 在 visual_qa 实际训练中反馈的中断风险，本模块采用每 500 optimizer steps 保存完整 Trainer 状态，同时保留 epoch 级 dev、best checkpoint 和 early stopping。恢复只面向人工确认的机器/GPU/进程中断，并严格绑定同一 manifest、candidate、seed、数据与配置；代码、shape、Schema 或参数错误仍必须停止并回开发机修复。

### P0：受控执行能力缺口（已实现）

第一轮代码存在以下门禁缺口，本次模块能力实现已逐项关闭：

- 数据准备器不能直接解析官方 `LevirCCcaptions.json` 的 `filepath/filename/sentences/changeflag` 结构；
- 训练入口固定准备中文 prompt，不能显式选择 English-first；
- 没有 pair 级分层 fit/dev、独立三类 seed、changed 权重、训练期 dev 或 early stopping；
- 评估入口只能给已有 predictions/reference 计算总体 proxy 指标，不能生成候选预测、校验完整覆盖或输出 changed/no-change 分层指标；
- 第一轮统一评估脚本固定读取另一数据目录名并使用 test split，不适合作为第二轮 val 选型入口。

对应实现已由模块测试覆盖，并在 6,815 个官方 train pair 上完成仅数据准备的确定性 smoke：fit 6,133 对（changed/no-change 为 3,066/3,067），dev 682 对（341/341），pair 无交叉且未触碰 val/test。真实训练、完整 val 推理和 4090 资源验收仍只能由执行包分阶段完成。

### P1：LoRA 容量偏大

第一轮 adapter 约 281.8 MiB，目标模块覆盖 attention 与 MLP 的七类线性层。对变化描述任务而言，优先搜索仅 attention 的 `q_proj/k_proj/v_proj/o_proj` 和较低 rank，可能在保持双图对齐能力的同时显著降低存储、加载和部署成本。

### P1：语言目标不一致

当前 LEVIR-MCI 目录中的 change-captioning 参考文本为英文，与 LEVIR-CC 评估口径兼容，第一轮真实评估也使用英文；生产模块默认语言仍为中文。第二轮先用现有英文监督解决可复现质量问题。中文训练需要经批准的翻译/教师数据及独立中文验收，不能由训练机临时生成。

### P1：指标尺度容易误读

当前仓库指标是轻量级句级最佳匹配 proxy，尤其 CIDEr-D-like 位于 0–1 范围，不能直接与标准 corpus CIDEr 的百点尺度比较。第二轮保留 proxy 作为同实现连续性指标，并在依赖已预装且实现已评审时增加标准 corpus 指标；两类指标必须分栏报告。

## 5. 候选方案与取舍

### 方案 A：只做完整评估，不重训

成本最低，可建立可信基线，但无法直接改善 changed 样本的遗漏和幻觉，也不能降低 281.8 MiB adapter。作为阶段 0 必须执行，但不作为第二轮终点。

### 方案 B：English-first 紧凑 LoRA 受控重训（采用）

保留基础模型、Schema、共享加载器与统一入口，只在模块内增加可审计的数据准备、训练和评估能力。先容量后学习率做顺序搜索，不做笛卡尔积；人工审批后再做三 seed 正式训练。该方案直接对应当前证据，资源可控，且不会引入新教师或外部数据。

### 方案 C：双语教师数据或蒸馏

可能提高中文输出和细节完整性，但需要翻译质量、教师模型身份、数据许可、伪标签审计和额外资源。当前没有批准的不可变教师产物，因此暂缓。

## 6. 第二轮最佳方案

### 6.1 固定数据协议

- 官方 train：按 `changeflag` 分层、按图像对切分 90% fit / 10% dev。
- split seed：`20260710`。
- augmentation seed：`3407`，与 split/model seed 分开记录；本轮固定增强策略为 `none`，禁止临时添加翻转、旋转或颜色增强。
- screening model seed：`42`。
- 正式 model seeds：`42 / 17 / 73`。
- changed/no-change 基础采样权重：`1.5 / 1.0`，固定而不进入搜索矩阵。
- 官方 val：第一轮 adapter 全量基线一次；正式 checkpoint 经人工批准后再全量验收一次。
- 官方 test：封存。

### 6.2 有界顺序搜索

第一阶段只搜索 LoRA 容量，固定 `learning_rate=1e-4`、screen seed 42、最多 1 epoch：

| candidate | rank / alpha | target modules | 角色 |
| --- | --- | --- | --- |
| `attn-r16` | 16 / 32 | q/k/v/o | 最紧凑候选 |
| `attn-r32` | 32 / 64 | q/k/v/o | 推荐中心候选 |
| `attn-r64` | 64 / 128 | q/k/v/o | attention 容量上界 |
| `legacy-r64-all` | 64 / 128 | q/k/v/o + gate/up/down | 第一轮结构控制组 |

容量筛选完成后必须停止，由人工审批 H1 选择唯一容量。之后仅对该容量搜索 `5e-5 / 1e-4 / 2e-4` 三个学习率，仍固定 seed 42 和其余参数。学习率筛选完成后必须停止，由人工审批 H2 冻结正式配置。

H2 后用 model seeds `42 / 17 / 73` 完成正式训练；每个 seed 最多 3 epochs，按固定 dev 主指标保存 best checkpoint，并使用 patience=1 的 epoch 级 early stopping。三 seed 完成后再次停止，由人工审批 H3 指定正式 seed/checkpoint。只有 H3 后才能运行完整官方 val 和生产资源验收。

### 6.3 固定训练参数

- 训练方式：4-bit QLoRA；NF4 + double quant；计算精度显式固定为 BF16。
- micro batch size：1。
- gradient accumulation：4；有效 batch 4。
- max caption target tokens：150；只截断监督目标，不截断双图 prompt。
- LoRA dropout：0.05。
- optimizer、scheduler、warmup ratio、weight decay 必须在 manifest 固定，训练机不得覆盖。
- 每 500 optimizer steps 保存完整 Trainer checkpoint，最多保留 3 个；周期保存不触发额外全量 dev，epoch 级 dev、best checkpoint 与 early stopping 语义保持不变。
- 恢复必须通过唯一 wrapper 的显式 `--resume-from-checkpoint`，并验证同候选目录、完整 optimizer/scheduler/RNG/Trainer 状态和原配置快照；恢复 evidence 追加到 `resume_###`，不得覆盖首次失败证据。
- 不安装依赖、不联网、不替换基础模型、不修改搜索矩阵。

## 7. 验收口径

### 7.1 质量门槛

完整 val 基线生成后，所有候选只与同一 adapter、同一哈希数据和同一实现比较：

- changed 四项 proxy 指标均值至少比第一轮完整 val 基线提高 `0.02`；
- overall 四项 proxy 指标均值不得低于基线；
- no-change 规范化准确率下降不得超过 `1` 个百分点；
- overall BLEU-4 proxy 目标为 `>= 0.60`，但不得用 30 样本结果代替完整 val 判断；
- 任一分层出现缺失预测、推理失败或样本覆盖不足，候选直接不合格。

### 7.2 资源门槛

- adapter 目标 `<= 150 MiB`，硬上限 `<= 200 MiB`；控制组超过上限只能作为对照，不得默认部署；
- 正式候选推理 P95 不超过第一轮完整 val 基线的 `1.15x`；
- 推理峰值显存不超过基线的 `1.10x`；
- 4090 训练显存上限 22 GiB，剩余空间用于驱动和运行时波动；
- 必须同时报告文件 bytes、SHA256、参数量、P50/P95、吞吐和 GPU 采样。

若没有候选同时满足质量与硬资源门槛，H3 必须选择“无部署候选”，不得为了完成流程降低门槛或扩大搜索空间。

## 8. 证据要求

每个阶段必须保存：

- Git revision、分支、工作区状态和锁定 blob 校验；
- immutable manifest 原件及 SHA256；
- 数据、模型、第一轮 adapter 的 SHA256；
- 数据切分摘要、pair/caption 数量和 changed/no-change 数量；
- 完整命令、环境变量白名单、配置快照、stdout/stderr；
- Python/CUDA/torch/transformers/peft/bitsandbytes 版本；
- `nvidia-smi` 启动快照、1 秒采样和结束快照；
- 每个 checkpoint 的文件 bytes 与 SHA256；
- overall/changed/no-change 指标、失败样本 ID 和覆盖率；
- prediction/reference JSONL 的 `raw_rows`、`valid_rows`、`unique_ids`、`duplicate_ids`、`invalid_rows`，以及 inference timing 的有效/缺失行数；空 ID、空 caption/reference、非对象 JSONL 或重复 ID 必须硬失败；
- 人工 selection JSON 的原件、SHA256、审批人、UTC 时间和被审阅证据路径；审批时间与文件 mtime 必须晚于前序阶段完成时间。

## 9. 暂缓路线

- 中文或中英双语 SFT；
- 翻译数据、教师输出、伪标签和蒸馏；
- 外部数据集、数据下载或联网补充；
- 基础模型升级或第二套部署模型；
- 几何增强、caption 方位词自动改写；
- beam、temperature 等解码搜索；
- 官方 test、外部压力测试和系统级配置修改。

以上路线若重新启用，必须新建或修订 immutable manifest，并重新经过人工审批；训练机 agent 无权自行启用。

## 10. 风险与停止条件

出现以下任一情况立即停止，不得在训练机修代码后继续：

- 代码 blob、manifest、资源 SHA256 或数据计数不匹配；
- `changeflag` 缺失、pair 跨 fit/dev、官方 val/test 泄漏；
- 训练/评估 CLI 缺少 manifest 要求的受控参数；
- Schema、shape、双图 token 数、LoRA target module 或参数不匹配；
- GPU 不是单卡 RTX 4090/4090D、显存超限、磁盘空间不足；
- 输出目录非空、审批目录可写、网络或依赖安装被启用；
- 阶段发生失败、NaN、全部预测失败或指标文件不完整。

停止时保留现有输出，写入 failure evidence；不得删除、覆盖、重跑或换参数。

## 11. 交付阶段验收

本轮代码与文档可通过评审的条件：

1. 本文明确说明为什么选择 English-first 紧凑 LoRA。
2. 执行包包含七个规定文件并通过 JSON、Bash 和 SHA256SUMS 静态检查。
3. immutable manifest 标记代码能力就绪，并锁定实现 commit 与关键 Git 对象。
4. `run_round2.sh` 是唯一 Linux 入口，任何 preflight 失败均立即停止。
5. 阶段顺序、H1/H2/H3 审批和证据回传要求无歧义。
6. 模块代码只增加受控数据、训练和评估能力；Schema、全局配置、共享运行时、统一入口及训练资源均未修改。

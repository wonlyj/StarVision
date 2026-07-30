# visual_qa 第二轮改进策略

> 日期：2026-07-13
> 状态：**已执行的历史策略**。clean_weak_rebalance_v1 seed42 已获批准并部署；当前结果见
> `docs/second-round-evaluation/visual_qa/`。
> 范围：modules/visual_qa/** 与 docs/training-execution/visual_qa-round2/**。

## 第一轮指标与问题

第一轮记录为 VRSBench train 85,813 条、eval 37,409 条，严格字符串准确率
0.668181，低于设计目标 0.80。弱项记录为 direction 0.442348、
size 0.542038、position 0.575669、所谓 object_category 0.583503。
2026-07-10 的 48 条真实权重链路测评为 0.666667，只能证明生产推理链路可运行，
不能代表完整验证集或第二轮收益。

第一轮分题型表还存在口径污染：官方 eval 的 object quantity 没有被映射到 canonical
quantity，而是并入 object_category。因此旧表中的 object_category 11,808 条实际是
object category 5,434 条加 object quantity 6,374 条；旧的分项不能用于第二轮选型。

## 根因分析

### 已证实的首要根因

1. **训练标签遮罩错误。** Qwen2-VL tokenizer 使用 left padding 时，首轮 collator 按
   labels[row, :prompt_length] = -100 遮罩。对 100 条真实、变长、batch=4 的样本探针，
   75/100 条仍把 prompt 后缀或 assistant header 留在 loss 中；right padding 对照为
   0/100。模型因此没有接受干净的 answer-only 监督，首轮 adapter 不适合作为二轮续训起点。
2. **题型标签映射错误。** object quantity 被误归到 object_category；VRSBench train
   原来还只用问题文本启发式猜类型，导致 reasoning 被记为 0。读取官方
   Annotations_train/*.json 人工 QA type 后，85,813 条真实分布中 reasoning 为 420、
   direction 为 1,047、quantity 为 14,955。
3. **训练与评测提示语言不一致。** 首轮训练入口默认中文，真实评测使用英文；这会引入不必要
   的提示分布偏移。

### 次要但需要控制的因素

1. direction、reasoning、shape、size 在训练集仍明显少于 scene、presence、position，
   因而需要与干净均匀重训做受控重平衡对照。
2. 第一轮 exact-match 把 plane/airplane、storagetank/storage-tank 等可接受表达判错。
   第二轮同时报告严格准确率与保守等价准确率；保守指标只处理批准别名、数字词和空格/
   连字符，不用宽松语义规则替代官方口径。
3. 无显式 refusal 标签时，旧评测把缺失值强制当成 false，产生近似 1.0 的“拒答准确率”。
   第二轮只有 references 明确提供 bool refusal 时才计算该指标，否则返回不可计算。
4. Qwen2-VL 的视觉能力与遥感小目标/空间方向难度仍可能是模型上限，但应先修复监督和口径，
   再判断是否需要视觉层 LoRA、模型升级或额外数据。

## 候选改进方案

| 候选 | 数据与训练 | 目的 |
| --- | --- | --- |
| clean_uniform_v1 | 从同一 Qwen2-VL-2B 基座重新初始化 LoRA；固定图像级 train/dev；不做题型复制 | 隔离“干净 answer-only 监督”本身的收益 |
| clean_weak_rebalance_v1 | 与 uniform 完全相同，但固定权重 direction=4、reasoning=2、size=2、position=1.5、object_category=1.5 | 验证弱题型重平衡是否在不明显伤害常见题型时进一步改善 |

两个候选固定 8-bit QLoRA、rank 64、alpha 128、英文 prompt、1 epoch、学习率
1e-4、batch 4、gradient accumulation 2。筛选只用 model seed 42 和固定 dev。
训练数据划分 seed、重平衡 seed、筛选阶段模型 seed 分别为 20260713、20260714、42；
人工批准后的三 seed 复现使用模型 seed 42、3407、20260710。

## 取舍依据与第二轮最佳方案

最佳方案是 **干净重训 + 固定开发集的两候选受控对照**，而不是首轮 adapter 续训。
这是因为标签泄漏发生在首轮每个 batch 的监督构造处；续训不能证明模型已经消除错误学习。
两候选只改变题型采样，其他参数一致，因果解释和资源成本最清楚。

筛选完成后必须停止。人工根据 dev strict/equivalent overall、十类分项、每类样本数、
eval loss、失败样例和资源日志写入 final_selection.json。没有该文件时不得运行剩余
model seeds、完整官方 eval 或正式资源测量。人工可明确批准复用所选候选的 seed-42
screen checkpoint；其余 seed 3407、20260710 必须从同一基座重新训练。

## 暂缓路线

- **MME-RealWorld RS 混训暂缓。** 本机核验 3,738 条遥感样本只覆盖 position 1,257、
  color 1,255、quantity 1,226，且 E/refusal 只有 14 条；它不直接覆盖当前最弱的
  direction、reasoning、size、object_category，并带来多选格式分布偏移。
- 暂缓视觉编码器 LoRA、更大 rank、更多 epoch、4-bit 对照和基座升级；先用干净监督判断容量瓶颈。
- 暂缓教师生成、伪标签、联网数据和未审批增强；当前 augmentation policy 为 none。
- 不用官方 eval 反复选参数；screen 只使用固定 dev。

## 数据与资源边界

- VRSBench 原始数据、官方 eval 和基座模型只读；输出写到训练机独立 OUTPUT_ROOT。
- 真实准备结果：85,813 条；图像级固定划分为 train 77,286 / dev 8,527，
  train/dev 图像 18,234 / 2,026，互不重叠。
- 本机 manifest SHA256：train
  849a405b62083d4cf6a73c268a221a9afdd718066cf241811ad28d39b86e8f37，
  dev 0601dd57ecdb5f22a7fe03266431b5a7b8dc782181bdd35f9c2d9d22cb630d1e。
  训练机路径变化会改变含绝对图像路径的 JSONL SHA，因此正式机必须重新生成并锁定自己的
  manifest SHA；不得直接套用 Windows SHA。
- 基座保持 Qwen2-VL-2B-Instruct，共享 shared.mllm_runtime 仍是生产推理唯一加载路径；
  adapter、checkpoint、日志、缓存和数据均不得进入 Git。

## 预期风险

| 风险 | 控制 |
| --- | --- |
| 重平衡让常见题型退化 | 与 uniform 同配置对照，并报告十类指标与样本数 |
| 固定 dev 偶然性 | 只用于候选筛选；人工批准后执行三 model seeds 和完整 eval |
| exact-match 与语义口径分歧 | strict 为主，保守 equivalent 为诊断，保留逐样本预测 |
| seed 或数据漂移 | 三 seed 分开记录，保存 manifest/config/command/SHA |
| 4090 OOM、依赖或数据错误 | 立即停止，不在训练机改代码；回传 traceback、GPU 与文件证据 |
| 首轮权重被误复用 | 候选输出使用新目录，执行包不接受首轮 adapter 作为 resume 起点 |

## 验收口径

工程验收要求：模块测试全通过；真实 Qwen processor 的 answer-only label 测试通过；
dry-run 与真实 8-bit init-only 成功；canonical Schema、BaseModule、chat template、
共享 MLLM runtime 与生产缺权重失败策略不退化。

训练验收要求：两个 screen 候选证据齐全；人工 selection 存在且 manifest SHA 匹配；
三个 model seeds 使用同一批准配置；每个 seed 保存 Git revision、manifest SHA、配置快照、
完整命令/日志、GPU CSV、strict/equivalent overall 与十类指标、checkpoint/adapter SHA。

目标仍为完整 VRSBench strict accuracy >0.80，同时 direction、size、position、
object_category 必须较纠正口径后的干净 baseline 改善，presence/scene/color 不得出现
无解释的大幅退化。若未达标，结论必须是“二轮未达标并进入下一轮分析”，不能因训练完成而停止。

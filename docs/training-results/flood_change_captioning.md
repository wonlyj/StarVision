# flood_change_captioning 训练结果记录

> 训练阶段完成日期：2026-08-31（R5）/ 2026-08-31（R6）
> 交付包组装日期：2026-09-01
> 交付包根目录：`modules/flood_change_captioning/outputs/flood-change-captioning-delivery/`
> 组装代码版本：`7a87ea9b3161fac5cd4afead9a54e37b2dfa26c7`

## 当前结论

洪灾双时相变化描述模块已完成冻结的 R0–R6 流水线，并交付一份最终证据头与一份最终 LoRA。R6 对冻结测试集的覆盖检查通过：480/480 个样本均有非空英文预测，包含 EBD 388 条与 xBD 92 条。

该结果是一次固定数据、固定 Prompt、固定阈值和固定生成参数下的离线训练交付。测试集未参与容量、学习率、seed、阈值或 Prompt 的选择；它不等同于生产部署验收，也不应据此推断真实受淹面积、灾害等级或经济损失。

## 训练数据与冻结划分

| 项目 | EBD | xBD | 合计 |
| --- | ---: | ---: | ---: |
| 训练集 | 2,778 | 864 | 3,642 |
| 开发集 | 328 | 129 | 457 |
| 测试集 | 388 | 92 | 480 |
| 已接受样本 | — | — | 4,579 |

- 数据来源仅为 RSCC 洪灾样本：EBD `PAKISTAN-FLOODING` 与 xBD `midwest-flooding`。
- 划分 seed 为 17；xBD 同一原始 scene 的 part 被绑定到同一 split。
- R0 预检通过。另有 741 条记录隔离，包括 639 条图像路径无法可靠解析的记录，以及建设变化、云影、季节/光照差异或伤亡等风险 caption；隔离记录未进入本次训练或测试。
- 精确与近重复审计得到 4,356 个重复簇。冻结清单 SHA-256 为 `ac16a2dffd0a8a35af961d31e77bb903aa35377a539ca88c5a994438948359b0`。

## 最终训练配置

| 项目 | 内容 |
| --- | --- |
| 共享视觉基座 | Qwen2-VL-2B-Instruct，INT4 |
| R0.5 特征缓存 | float16 视觉 token，维度 1,280，4,579 条记录 |
| 证据模型 | `FloodTemporalAdapter` + `FloodEvidenceHead`，hidden_dim 128 |
| 证据头选择 | seed 17，学习率 `5e-05`，3 epochs |
| 最终 LoRA | rank 32，alpha 64，attention-only（q/k/v/o） |
| LoRA 学习率 / epochs | `1e-04` / 3 |
| LoRA 训练样本 / 开发样本 | 3,642 / 457 |
| 水体特异性门控阈值 | `0.5` |

R1、R2、R3 的所有候选均完成。记录的 `source_balanced_evidence_macro_f1` 都为 `0.641567`，`spatial_macro_f1` 都为 `0.0`，因此开发集指标未能区分候选；R4 按预先实现的确定性 tie-break 选出 hidden_dim 128、学习率 `5e-05`、seed 17。该事实应保留在后续复训和比较中，不能将其表述为开发集指标显著优于其他候选。

最终权重包括：

```text
models/evidence-head-seed-17/evidence_head.safetensors
models/final-lora/adapter_model.safetensors
models/gating-thresholds.json
```

最终 LoRA 的 SHA-256 为 `e3136fa3a965c235f9fc3ed106acab6ee5c47ff89b20253d6f64f148a6a7cb08`。

## R6 冻结测试结果

R6 的官方交付契约只校验样本集严格一致与 caption 非空；该部分的结果为 480 个样本，EBD 388、xBD 92。下表为对同一冻结预测运行的附加文本相似度报告，整体与按来源统计均来自 `evaluation/r6-caption-metrics.json`。

| 指标 | 总体 | EBD | xBD |
| --- | ---: | ---: | ---: |
| BLEU-1 | 0.182152 | 0.169212 | 0.236725 |
| BLEU-2 | 0.069519 | 0.061558 | 0.103095 |
| METEOR（项目内） | 0.234598 | 0.219633 | 0.297713 |
| ROUGE-L | 0.135710 | 0.125101 | 0.180448 |
| CIDEr-D（项目内） | 0.056863 | 0.051880 | 0.077878 |

指标口径：BLEU-1、BLEU-2 与 ROUGE-L 为项目内确定性 token 级计算；`meteor` 是 1-gram token 重叠 F1，`cider_d` 是 1–4 阶修正 n-gram 精度均值。后二者不是外部 METEOR 工具或官方 COCO CIDEr-D；所有指标均基于每样本单条参考 caption，不能直接与多参考或论文官方实现横向比较。

## 结果解读与限制

- xBD 在本次文本指标上高于 EBD，但样本量仅 92 条，不能据此得出跨数据源泛化优劣结论。
- R6 中有 23/480 条输出为回退文案 `No clear flood-related change is visible.`，全部来自 EBD。R6 身份文件固定了水体特异性门控路径与阈值 `0.5`，但导出的逐样本预测未保存门控分数或回退原因；这些输出与单条参考 caption 的具体关系及回退原因均需人工复核，冻结后未用测试结果调整。
- 单参考、保守洪灾描述约束和生成措辞差异会显著压低 n-gram 重叠指标。因此这些数值用于版本追踪和受控比较，不可单独作为视觉事实准确性的充分证据。
- 本交付不训练洪水分割，也不把 EBD/xBD 建筑损伤 mask 解释为洪水范围；输出不提供精确受淹比例。

## 交付完整性与复核入口

| 证据 | 位置 |
| --- | --- |
| R0 数据身份与预检 | `evidence/R0-freeze/dataset-identity.json`、`preflight.json`、`split-summary.json` |
| R1–R3 候选结果 | `screening/` 与 `evidence/R1-capacity-screen/`、`R2-learning-rate-screen/`、`R3-three-seed-final/` |
| R4 选择与阈值批准 | `evidence/R4-selection/selected_head.json`、`approvals/r4-seed-selection.json`、`approvals/gating-threshold.json` |
| R5 最终 LoRA | `evidence/R5-final-lora/` 与 `models/final-lora/` |
| R6 预测、参考和指标 | `evaluation/predictions.jsonl`、`evaluation/references.jsonl`、`evaluation/r6-metrics.json`、`evaluation/r6-caption-metrics.json` |
| 文件校验和 | `SHA256SUMS` |

本说明是交付包的结果索引，不替代各阶段的 `stage_identity.json`、`stage_result.json`、`COMPLETE.json` 和 `SHA256SUMS` 中的原始可追溯证据。

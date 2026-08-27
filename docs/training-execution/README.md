# 已完成训练轮次的冻结执行包索引

> 状态：七个受控训练模块的训练交付、候选审批和队长本机部署验收均已完成。以下六套目录
> 现作为**历史冻结归档**保留，不是当前 `main` 的源码兼容性门禁。包内 README、manifest、
> wrapper 与 SHA256 共同记录训练当时的控制面；即使其中保留“待执行”措辞，也不得跟随当前
> 源码改写或刷新锁定哈希。当前部署结果统一以
> [`../second-round-evaluation/README.md`](../second-round-evaluation/README.md) 为准。

| 模块 | 冻结执行包 | 当前结果 |
| --- | --- | --- |
| change_detection | [`change_detection-round2/`](change_detection-round2/) | supervised seed42 已部署 |
| change_captioning | [`change_captioning-round2/`](change_captioning-round2/) | seed17 rank32 attention-only 已部署 |
| visual_qa | [`visual_qa-round2/`](visual_qa-round2/) | clean_weak_rebalance_v1 seed42 已部署 |
| visual_grounding | [`visual-grounding-round2/`](visual-grounding-round2/) | seed3407 best-mean-IoU 已部署 |
| object_counting | [`object-counting-round2/`](object-counting-round2/) | distill seed17 已部署，seed73 fallback |
| scene_classification + semantic_segmentation | [`scene-segmentation-round1/`](scene-segmentation-round1/) | B1 已完成训练、选择、部署和本机验收 |

## 尚未启动的受控执行包

| 模块 | 执行包 | 当前门禁 |
| --- | --- | --- |
| disaster_assessment | [`disaster-assessment-round2/`](disaster-assessment-round2/README.md) | EBD-only R0 未关闭；禁止真实训练，不存在候选指标或生产权重 |

灾害包属于基于当前代码建立的新轮次控制面，不是“已完成训练”的历史归档。只有许可审批、事件级
划分、标注审计和不可变数据身份全部满足后，才可按包内顺序启动 R1/R2。

## 使用边界

- **审计已完成轮次**：保留并校验原始 manifest、wrapper、`SHA256SUMS`、源码 Blob、数据
  身份、seed、阶段门禁和人工审批关系。
- **复现已完成轮次**：使用独立、干净的 Git worktree，恢复包内记录的历史源码身份后，再从
  对应包的规定起始阶段执行。不得直接要求已经演进的当前工作树匹配旧 Blob。
- **基于当前代码重新训练**：新建带轮次的新包，例如 `<module>-round3/`，重新冻结源码、数据、
  参数、恢复协议和 SHA256；不得覆盖或“升级”旧包。
- **日常 CI**：可以验证包内校验和、wrapper 与 manifest 的一致性，以及完整仓库中历史 Git
  Blob 的可追溯性；不得把历史 Blob 与当前工作树逐文件相等作为通过条件。

这些包体积很小，但保存了普通训练结果摘要无法替代的执行顺序、失败停止条件和身份边界。
除非已经建立独立、校验完整且可长期访问的外部归档，否则不得删除。

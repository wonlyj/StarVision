# 第二轮受控执行包索引

> 状态：七个受控训练模块的训练交付、候选审批和队长本机部署验收均已完成。包内 README、
> manifest、wrapper 与 SHA256 是训练时的冻结控制面；即使其中保留“待执行”措辞，也不应
> 改写为当前项目状态。当前结果统一以
> [`../second-round-evaluation/README.md`](../second-round-evaluation/README.md) 为准。

| 模块 | 冻结执行包 | 当前结果 |
| --- | --- | --- |
| change_detection | [`change_detection-round2/`](change_detection-round2/) | supervised seed42 已部署 |
| change_captioning | [`change_captioning-round2/`](change_captioning-round2/) | seed17 rank32 attention-only 已部署 |
| visual_qa | [`visual_qa-round2/`](visual_qa-round2/) | clean_weak_rebalance_v1 seed42 已部署 |
| visual_grounding | [`visual-grounding-round2/`](visual-grounding-round2/) | seed3407 best-mean-IoU 已部署 |
| object_counting | [`object-counting-round2/`](object-counting-round2/) | distill seed17 已部署，seed73 fallback |
| scene_classification + semantic_segmentation | [`scene-segmentation-round1/`](scene-segmentation-round1/) | B1 已完成训练、选择、部署和本机验收 |

复现训练时仍必须从各包的规定起始阶段运行，遵守代码身份、manifest、数据、teacher 和
checkpoint 门禁；不得把本次已完成状态理解为允许绕过受控执行包。

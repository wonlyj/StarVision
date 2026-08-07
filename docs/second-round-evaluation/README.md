# 第二轮训练结果与本机部署评测

> 审计日期：2026-07-30 至 2026-08-07。五个原第二轮候选以及新增的场景分类、语义分割
> B1 候选已经队长审批、复制到仓库相对默认路径，并通过真实验收。图像描述未参加本轮，
> 继续保留第一轮状态。

## 口径

- 变化检测在队长本机使用当前数据目录完成 1,333 条 LEVIR-MCI val、两次重复复测。
- 变化描述、VQA、视觉定位和目标计数沿用第一轮固定样本口径，回答“权重是否能在当前
  项目真实加载和推理”，不替代训练机完整 val。
- 原始 JSON 中的本机绝对路径是报告生成环境的 provenance；生产配置、模块默认路径和
  共享复现命令均使用仓库相对路径。
- 第一轮权重、未选候选和 fallback 证据均保留，但不再作为生产默认。

## 最终选择

| 模块 | 最终选择 | 默认路径 | 结果入口 |
| --- | --- | --- | --- |
| change_detection | supervised seed42 | `modules/change_detection/weights/change_detector.pth` | [`change_detection/`](change_detection/) |
| change_captioning | seed17 rank32 attention-only | `modules/change_captioning/weights/lora_adapter` | [`change_captioning/`](change_captioning/) |
| visual_qa | clean_weak_rebalance_v1 seed42 | `modules/visual_qa/weights/lora_adapter` | [`visual_qa/`](visual_qa/) |
| visual_grounding | seed3407 best-mean-IoU | `modules/visual_grounding/weights/grounding_head.pth` | [`visual_grounding/`](visual_grounding/) |
| object_counting | distill seed17；seed73 fallback | `modules/object_counting/weights/object_detector.pth` | [`object_counting/`](object_counting/) |
| scene_classification | B1 seed17 | `modules/scene_classification/weights/{eo_encoder,scene_classifier}.pth` | [`scene_classification/`](scene_classification/) |
| semantic_segmentation | B1 seed42 | `modules/semantic_segmentation/weights/{eo_encoder,segmenter_head}.pth` | [`semantic_segmentation/`](semantic_segmentation/) |

汇总结论见 [`summary.md`](summary.md)，文件名映射、备份和替换验收见
[`deployment-replacement.md`](deployment-replacement.md)。

## 每个模块目录的文件

- `evaluation-*.json`：候选的本机原始评测报告；
- `samples-*.md`：固定样本输出；selected 与 fallback 使用明确文件名区分；
- `deployment-approval.json`：队长最终审批和权重身份；
- `post-replacement-acceptance.json`：替换到默认路径后的真实验收；
- 变化检测的 `comparison.md`：监督与蒸馏候选对比。

顶层 [`environment.json`](environment.json) 记录队长本机环境。原始训练交付目录和临时
预测 mask 不进入普通 Git。

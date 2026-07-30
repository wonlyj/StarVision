# 变化检测第二轮本机候选复测

本报告使用同一台本机 GPU、同一份 LEVIR-MCI 完整 val manifest、同一二分类评测口径比较候选权重。

- 样本数：1333
- manifest SHA256：`3b7dad8db9fd5ece0579bd46c50f65207f533841e27e1532492021a47a45fa9e`

| Candidate | MIoU | IoU change | F1 change | Mean ms | P95 ms | Peak allocated MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| supervised_seed42 | 0.633120 | 0.353671 | 0.522536 | 4.863 | 6.777 | 52.093 |
| distill_seed17 | 0.631925 | 0.350373 | 0.518928 | 4.828 | 6.635 | 52.093 |

该结果是队长本机 RTX 5060 的复测证据，不替代训练机原始日志。队长随后批准
supervised seed42，审批与替换状态见 `deployment-approval.json`。

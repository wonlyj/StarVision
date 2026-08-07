# semantic_segmentation B1 部署评测

最终选择：Route B1、seed42、best epoch 33。训练机按完整 Potsdam 源 tile 重建结果评测，
mIoU 0.682298，Pixel Accuracy 0.820926。

默认部署由任务专属 MiT-B0 encoder 与六类多尺度分割头组成：

- `modules/semantic_segmentation/weights/eo_encoder.pth`
- `modules/semantic_segmentation/weights/segmenter_head.pth`

两者均被普通 Git 忽略，head 严格绑定 encoder SHA256。2026-08-07 在 RTX 5060 上使用
1024×1024 Potsdam 样本通过默认路径严格加载、注册、Schema 和真实推理验收。详见
[`deployment-approval.json`](deployment-approval.json) 与
[`post-replacement-acceptance.json`](post-replacement-acceptance.json)。

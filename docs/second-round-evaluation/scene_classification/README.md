# scene_classification B1 部署评测

最终选择：Route B1、seed17、best epoch 29。训练机 NWPU-RESISC45 固定 test 共 6,300 张，
Top-1 Accuracy 0.948254，Top-5 Accuracy 0.995714，Macro-F1 0.948159。

默认部署由任务专属 MiT-B0 encoder 与分类头组成：

- `modules/scene_classification/weights/eo_encoder.pth`
- `modules/scene_classification/weights/scene_classifier.pth`

两者均被普通 Git 忽略，SHA256 与审批记录一致。2026-08-07 在 RTX 5060 上通过默认路径
严格加载、注册、Schema 和真实推理验收。详见
[`deployment-approval.json`](deployment-approval.json) 与
[`post-replacement-acceptance.json`](post-replacement-acceptance.json)。

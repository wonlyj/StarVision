# 第二轮权重本机部署审计

审计日期：2026-07-30 至 2026-08-07
执行环境：StarVision `starvision` Conda 环境，NVIDIA GeForce RTX 5060 8GB
共享复现要求：从项目根目录运行，数据和权重使用仓库相对配置路径。

## 审计范围

本轮主要回答“第二轮训练权重能否被当前项目真实加载并在本机完成推理”，不把本机固定
样本结果冒充训练机官方完整 val。变化检测额外完成 1,333 条 LEVIR-MCI val、两次重复复测；
其余模块沿用 `docs/first-round-evaluation/` 的固定样本口径：

- 变化描述：30 条；
- VQA：48 条；
- 视觉定位：100 条；
- 目标计数：200 条。

固定样本指标用于部署冒烟、回归观察和资源估计。训练交付中的完整 val、筛选和多 seed
结果是独立证据，应在各模块审批记录中单独引用。

## 结论

| 模块 | 最终候选 | 质量证据来源与范围 | 核心质量指标 | RTX 5060 部署验收范围 | 本机时延口径 | CUDA 峰值分配 | 部署结论 |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| `change_detection` | supervised seed42 | 本机 1,333 完整 val，重复 2 次 | MIoU 0.633120，F1-change 0.522536 | 同一完整 val | P95 6.777 ms | 52.093 MiB | 已替换，默认路径验收通过 |
| `change_captioning` | seed17 rank32 attention-only | 本机固定 30 条 | BLEU-4 0.578883，CIDEr-D 0.632316 | 同一固定 30 条 | P95 1705.530 ms | 1559.217 MiB | 已替换，默认路径验收通过 |
| `visual_qa` | clean weak rebalance v1 seed42 | 本机固定 48 条 | Accuracy 0.708333 | 同一固定 48 条 | P95 624.482 ms | 2023.135 MiB | 已替换，默认路径验收通过 |
| `visual_grounding` | best mean-IoU seed3407 | 本机固定 100 条 | Acc@0.5 0.580000，mIoU 0.544276 | 同一固定 100 条 | P95 140.406 ms | 1574.463 MiB | 已替换，默认路径验收通过 |
| `object_counting` | distill seed17 | 本机固定 200 条 | Accuracy 0.265000，MAE 1.855000 | 同一固定 200 条 | P95 30.724 ms | 25.757 MiB | 已替换，默认路径验收通过 |
| `scene_classification` | B1 seed17 | Linux 4090，NWPU test 6,300 张 | Accuracy 0.948254，Macro-F1 0.948159 | 单张 NWPU 默认路径冷启动 | 单样本 3700.08 ms | 19.64 MiB | 已部署，默认路径验收通过 |
| `semantic_segmentation` | B1 seed42 | Linux 4090，完整 Potsdam 源 tile 重建 | mIoU 0.682298，Pixel Acc 0.820926 | 单张 1024×1024 默认路径冷启动 | 单样本 3296.12 ms | 47.93 MiB | 已部署，默认路径验收通过 |

五个候选均能在当前模块代码、当前数据目录和 RTX 5060 上真实加载并完成计划样本推理，
没有格式或运行时接入阻塞。默认路径均使用仓库相对路径，名称映射、备份和替换验收见
[`deployment-replacement.md`](deployment-replacement.md)。

新增两个 B1 模块同样通过 RTX 5060 默认路径真实验收。它们共享 MiT-B0 架构和代码实现，
但 encoder SHA256 不同，当前按两个独立参数实例计入系统资源。

## 权重身份

| 模块 | 训练交付相对标识 | SHA256 |
| --- | --- | --- |
| `change_detection` | `change_detection-round2-delivery/models/baseline/seed-42/best.pth` | `445641841d0dfa504e05bcc6ab96ee2d5f17cea1e6083b190f49434785ed6ede` |
| `change_captioning` | `change_captioning-round2-delivery/models/seed-17/adapter_model.safetensors` | `19210bcae586431aa7e1cefeb60160cd26843ab6d5450ba6f266b3e8e935289c` |
| `visual_qa` | `visual_qa/weights/selected/adapter/adapter_model.safetensors` | `4ccb07719df1d5b0647f30dcf7d240da25581c66b685f60da27142b2c268b93a` |
| `visual_grounding` | `visual_grounding/weights/replicate/grounding_head_best_mean_iou_seed3407.pth` | `ffe3a6d662a775e0bedeaa6360a24381d6276e6a1f2968e2bf4de22808e8df17` |
| `object_counting` | `object_counting/weights/object_detector.pth` | `da05d710e5e0b523bf51257aa140f4a1ab6578259e41acc013cb503f63840776` |
| `scene_classification` encoder | `modules/scene_classification/weights/eo_encoder.pth` | `db0d11168302e3796f2f8af6653aa35f6b528649bd4b52b8bb9d300c629c78f3` |
| `scene_classification` head | `modules/scene_classification/weights/scene_classifier.pth` | `194192f17e4ac2f6345650a15c4645b2d7e6aaf1e3df290c5fb3dafb826d0a15` |
| `semantic_segmentation` encoder | `modules/semantic_segmentation/weights/eo_encoder.pth` | `0f12d3f8cc26fdaad13d8229f7bd3d28d1e346c7ccb6bb0efeba642833df65f3` |
| `semantic_segmentation` head | `modules/semantic_segmentation/weights/segmenter_head.pth` | `4ef1090fcdc82dfefc0d72238ef47a29f3cc91c273cba8be3fda5ec1856b3ef2` |

## 分模块处置

### 变化检测

队长批准 supervised seed42，distill seed17 保留为未选对比候选。主权重已写入
`modules/change_detection/weights/change_detector.pth`，SHA256 与审批一致，默认路径真实
验收通过。两候选 1,333 条复测见
[`change_detection/comparison.md`](change_detection/comparison.md)，固定样例见
[`change_detection/samples-supervised-seed42.md`](change_detection/samples-supervised-seed42.md)。

### 变化描述

第二轮 adapter 在 30 条固定样本上 30/30 成功。执行包原有两个测试曾因实现迁移到
`control_utils.py`、测试仍扫描旧 shell 文本而失败；生产门禁并未缺失。测试已经改为验证
当前入口和 helper，并同步受控包身份文件。队长批准 seed17 rank32 attention-only adapter，
替换和真实验收均完成。处置见
[`change_captioning/test-disposition.md`](change_captioning/test-disposition.md)。

### VQA

第二轮 adapter 在 48 条固定题型样本上 48/48 成功，Accuracy 0.708333。reasoning 仅 4 条且
正确率 0.25，因此不得外推为官方完整 val 表现。队长批准
clean_weak_rebalance_v1 seed42，默认 adapter 路径真实验收通过。

### 视觉定位

seed3407 best-mean-IoU checkpoint 在 100 条固定样本上 100/100 成功。训练交付的 16,152 条
完整 val 中，该 seed 的 Acc@0.5 为 0.599554、Mean IoU 为 0.529547。队长批准其作为综合
指标默认候选，权重已映射为 `modules/visual_grounding/weights/grounding_head.pth` 并完成验收。

### 目标计数

distill seed17 和 seed73 均在相同 200 条样本上成功：

| 候选 | 固定 dev Accuracy | 本机 Accuracy | 本机 MAE | 训练交付完整 val Accuracy | 处置 |
| --- | ---: | ---: | ---: | ---: | --- |
| distill seed17 | **0.2963** | **0.265** | 1.855 | 0.283093 | 默认 |
| distill seed73 | 0.2798 | 0.235 | **1.755** | **0.287012** | fallback |

项目协议和 `_is_better()` 均规定按 Accuracy 优先，MAE、RMSE 依次打破平局；冻结选择使用
固定 dev，官方 val 和 MME 只做选择后的复核。因此 seed17 是符合协议的默认候选，seed73
保留为 fallback。`configs/default.yaml` 与模块默认均已统一为
`modules/object_counting/weights/object_detector.pth`，默认路径验收通过。

## 文件入口

- 变化检测：[`change_detection/`](change_detection/)
- 变化描述：[`change_captioning/`](change_captioning/)
- VQA：[`visual_qa/`](visual_qa/)
- 视觉定位：[`visual_grounding/`](visual_grounding/)
- 目标计数：[`object_counting/`](object_counting/)
- 场景分类：[`scene_classification/`](scene_classification/)
- 语义分割：[`semantic_segmentation/`](semantic_segmentation/)
- 替换记录：[`deployment-replacement.md`](deployment-replacement.md)

各模块目录包含 evaluation、samples、deployment approval 和 post-replacement acceptance；
未选候选和 fallback 文件均保留。

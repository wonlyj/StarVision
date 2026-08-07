# 第二轮权重默认路径替换记录

替换时间：2026-07-30；新增模块集成：2026-08-07
状态：七个本轮模块均已复制并通过默认路径真实验收

## 路径原则

模块配置和代码只使用仓库相对路径。下表中的项目路径均相对于 StarVision 仓库根目录，
不依赖队长本机盘符或用户名。训练交付目录的绝对路径只保留在各模块审批 JSON 中作为本机证据，
不进入运行配置。

## 权重名称与路径映射

| 模块 | 第二轮交付名称 | 项目默认名称/目录 | 命名处置 | 配置中的相对路径 |
| --- | --- | --- | --- | --- |
| 变化检测 | `models/baseline/seed-42/best.pth` | `modules/change_detection/weights/change_detector.pth` | `best.pth` 复制并重命名为 `change_detector.pth` | `modules/change_detection/weights/change_detector.pth` |
| 变化描述 | `models/seed-17/` | `modules/change_captioning/weights/lora_adapter/` | adapter 目录复制到默认目录；`adapter_model.safetensors` 文件名不变 | `modules/change_captioning/weights/lora_adapter` |
| VQA | `weights/selected/adapter/` | `modules/visual_qa/weights/lora_adapter/` | `adapter` 目录复制并重命名为 `lora_adapter`；权重文件名不变 | `modules/visual_qa/weights/lora_adapter` |
| 视觉定位 | `grounding_head_best_mean_iou_seed3407.pth` | `modules/visual_grounding/weights/grounding_head.pth` | 复制并重命名为 `grounding_head.pth` | `modules/visual_grounding/weights/grounding_head.pth` |
| 目标计数 | `object_detector.pth`（distill seed17） | `modules/object_counting/weights/object_detector.pth` | 文件名不变 | `modules/object_counting/weights/object_detector.pth` |
| 场景分类 | `scene_classification/{eo_encoder,scene_classifier}.pth` | `modules/scene_classification/weights/` | 两个文件按原名复制并严格配对 | `modules/scene_classification/weights/{eo_encoder,scene_classifier}.pth` |
| 语义分割 | `semantic_segmentation/{eo_encoder,segmenter_head}.pth` | `modules/semantic_segmentation/weights/` | 两个文件按原名复制并严格配对 | `modules/semantic_segmentation/weights/{eo_encoder,segmenter_head}.pth` |

目标计数 fallback `object_detector_distill_seed73.pth` 未复制到默认路径，只保留在第二轮训练交付中。
变化检测原有 `change_detector_best.pth`、`change_detector_ca_best_distill.pth` 和目标计数原有
`object_detector_best.pth` 未删除，用作第一轮/旧候选证据，但顶层生产配置不再引用它们。

## 顶层配置修改

`configs/default.yaml` 只进行了两项默认权重路径对齐：

- `change_detection.checkpoint`：
  `modules/change_detection/weights/change_detector_ca_best_distill.pth`
  → `modules/change_detection/weights/change_detector.pth`
- `object_counting.checkpoint`：
  `modules/object_counting/weights/object_detector_best.pth`
  → `modules/object_counting/weights/object_detector.pth`

变化描述、VQA 和视觉定位原本已经使用上述仓库相对默认路径，无需修改配置。
各模块自身 `modules/*/configs/default.yaml` 同样保持相对模块目录的路径表达。

## 替换后哈希

| 模块 | 项目默认权重 SHA256 |
| --- | --- |
| 变化检测 | `445641841d0dfa504e05bcc6ab96ee2d5f17cea1e6083b190f49434785ed6ede` |
| 变化描述 | `19210bcae586431aa7e1cefeb60160cd26843ab6d5450ba6f266b3e8e935289c` |
| VQA | `4ccb07719df1d5b0647f30dcf7d240da25581c66b685f60da27142b2c268b93a` |
| 视觉定位 | `ffe3a6d662a775e0bedeaa6360a24381d6276e6a1f2968e2bf4de22808e8df17` |
| 目标计数 | `da05d710e5e0b523bf51257aa140f4a1ab6578259e41acc013cb503f63840776` |
| 场景分类 encoder | `db0d11168302e3796f2f8af6653aa35f6b528649bd4b52b8bb9d300c629c78f3` |
| 场景分类 head | `194192f17e4ac2f6345650a15c4645b2d7e6aaf1e3df290c5fb3dafb826d0a15` |
| 语义分割 encoder | `0f12d3f8cc26fdaad13d8229f7bd3d28d1e346c7ccb6bb0efeba642833df65f3` |
| 语义分割 head | `4ef1090fcdc82dfefc0d72238ef47a29f3cc91c273cba8be3fda5ec1856b3ef2` |

## 默认路径真实验收

验收统一使用队长本机 `starvision` Conda 环境和
`scripts/accept_module.py --real --smoke`，没有通过命令行覆盖权重路径。

| 模块 | 状态 | 单样本推理时间 | CUDA 峰值分配 | 原始报告 |
| --- | --- | ---: | ---: | --- |
| 变化检测 | PASS | 4.71 ms | 49.59 MiB | `change_detection/post-replacement-acceptance.json` |
| 变化描述 | PASS | 1123.73 ms | 1549.32 MiB | `change_captioning/post-replacement-acceptance.json` |
| VQA | PASS | 480.39 ms | 1800.09 MiB | `visual_qa/post-replacement-acceptance.json` |
| 视觉定位 | PASS | 77.75 ms | 1558.24 MiB | `visual_grounding/post-replacement-acceptance.json` |
| 目标计数 | PASS | 20.00 ms | 25.76 MiB | `object_counting/post-replacement-acceptance.json` |
| 场景分类 | PASS | 3700.08 ms（冷启动） | 19.64 MiB | `scene_classification/post-replacement-acceptance.json` |
| 语义分割 | PASS | 3296.12 ms（1024×1024 冷启动） | 47.93 MiB | `semantic_segmentation/post-replacement-acceptance.json` |

## 可恢复备份

替换前的顶层配置、变化描述 adapter、VQA adapter 和视觉定位 checkpoint 已备份到仓库忽略目录：

```text
.evaluation-artifacts/second-round/pre-replacement-backup-20260730-2152/
```

变化检测和目标计数的最终默认目标文件此前不存在，因此没有同名旧文件可备份；它们的旧候选文件
仍原样保留在各自 `weights/` 目录。备份未提交 Git，可用于本机回滚。

## 配置回归与受控包锁

顶层默认路径切换后，首次全仓回归准确捕获了 4 个一致性失败：

- 根配置测试仍断言第一轮变化检测和目标计数文件名；
- 视觉定位、目标计数受控执行包仍锁定修改前的 `configs/default.yaml` Git blob。

处置时没有删除或弱化身份门禁，而是：

1. 将根配置测试更新为第二轮规范文件名；
2. 将变化描述、视觉定位、目标计数执行包对 `configs/default.yaml` 的锁更新为新 Git blob；
3. 同步对应 `immutable-manifest.json`、wrapper 和 `SHA256SUMS`；
4. 保留各执行包既有的行尾哈希约定：变化描述用包内原始字节校验，视觉定位和目标计数按
   Git/LF 内容校验。

最终验证：

- 变化描述受控包：7/7 checksum `OK`
- 视觉定位受控包：6/6 Git/LF checksum `OK`
- 目标计数受控包：6/6 Git/LF checksum `OK`
- 全仓：`382 passed, 22 warnings`

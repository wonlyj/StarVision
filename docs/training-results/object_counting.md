# object_counting 训练结果记录

> 记录日期: 2026-07-09
> 模块负责人: 队员D
> 训练产物来源: `C:\Users\Administrator\Desktop\模块训练结果\object_counting_delivery`

## 队长口径

当前监督基线和 yolov8x-obb 蒸馏对比产物视为 `object_counting` 第一轮训练结束标志。默认生产权重尚未放入项目 `weights/` 是集成落位问题，不改变第一轮训练已结束的判断；但第一轮 Accuracy 仍偏低，且蒸馏未超过监督基线，必须进入第二轮改进，具体方向待定。

## 产物状态

本模块交付包中有两套训练产物:

```text
object_counting_delivery/
  supervised_baseline/weights/object_detector_best.pth
  distillation/weights/object_detector_best.pth
  comparison.md
```

当前项目内 `modules/object_counting/weights/` 仍只有 `.gitkeep`，尚未放入任何
`object_detector.pth` 或 `object_detector_best.pth`。生产模式会在缺少权重时明确失败，不会
回退 mock。

如果要按默认配置运行，应由队长选择交付权重并复制/重命名为:

```text
modules/object_counting/weights/object_detector.pth
```

## 训练对比

| 指标 | 监督基线 best | 蒸馏 best | 当前结论 |
| --- | ---: | ---: | --- |
| Accuracy | 22.8% | 21.3% | 监督基线更优 |
| MAE | 1.09 | 2.21 | 监督基线更优 |
| RMSE | 1.42 | 4.12 | 监督基线更优 |
| 训练耗时 | 3.5 小时 | 11 小时 | 监督基线更稳定 |
| 教师模型 | 无 | yolov8x-obb | 蒸馏伪标签噪声较大 |

结论：当前交付结果中，监督基线全面优于蒸馏方案。若近期需要集成展示，推荐使用
`supervised_baseline/weights/object_detector_best.pth` 作为默认候选；蒸馏结果保留为对比证据，
不应作为当前默认结论。

## 监督基线摘要

| 项目 | 内容 |
| --- | --- |
| 模型 | TinyObjectDetector |
| 数据 | VRSBench 人工标注框 |
| 训练样本 | 20,264 |
| 验证样本 | 11,226 |
| 类别数 | 26 |
| Epochs | 100 |
| Batch size | 32 |
| Learning rate | 1e-3 |
| Precision | fp16 |
| GPU | NVIDIA RTX 4090 D 24GB |

## 蒸馏摘要

| 项目 | 内容 |
| --- | --- |
| 教师模型 | yolov8x-obb.pt |
| 伪标签框数 | 41,051 |
| Epochs | 300 |
| distill_weight | 0.5 |
| count_loss_weight | 0.2 |
| hard_label_weight | 1.0 |

教师权重、伪标签、训练日志和中间 checkpoint 不进入普通 Git。

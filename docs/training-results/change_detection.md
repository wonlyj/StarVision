# change_detection 训练结果记录

> 记录日期: 2026-07-09
> 模块负责人: 队员B
> 训练产物来源: `C:\Users\Administrator\Desktop\模块训练结果\change_detection_delivery`

## 队长口径

当前交付产物视为 `change_detection` 第一轮训练结束标志。第一轮蒸馏结果明显优于监督基线，但 Macro MIoU 0.707 与训练方案目标仍有距离；该模块后续需要继续冲刺指标，具体改进方向由队长和模块负责人后续确定。

## 产物放置

队长本机项目内当前已有:

```text
modules/change_detection/weights/change_detector_best.pth
modules/change_detection/weights/change_detector_ca_best_distill.pth
```

当前训练交付推荐使用 `change_detector_ca_best_distill.pth`，监督基线保留为
`change_detector_best.pth`。代码与默认配置历史上使用
`modules/change_detection/weights/change_detector.pth` 作为默认 checkpoint 名称；如果要按默认
配置直接运行，需要由队长复制/重命名推荐权重，或在命令行/配置中显式设置
`modules.change_detection.checkpoint`。

权重文件仍不提交普通 Git。

## 训练摘要

| 项目 | 内容 |
| --- | --- |
| 数据集 | LEVIR-MCI |
| 模型 | TinyCDLite |
| 输入尺寸 | 256x256 |
| 训练样本 | 6,815 对 |
| 验证样本 | 1,333 对 |
| 教师模型 | Change-Agent MCI_model.pth |
| 教师 logits 导出 | 6,815 样本 |
| 蒸馏训练 | 100 epochs, alpha=0.3, temperature=4.0 |
| Precision | fp16 |
| GPU | NVIDIA RTX 4090 D 24GB |

## 评测摘要

| 指标 | 监督基线 best | Change-Agent 蒸馏 best | 变化 |
| --- | ---: | ---: | ---: |
| Macro MIoU | 0.577 | 0.707 | +22.5% |
| 背景 IoU | 0.921 | 0.920 | 基本持平 |
| 变化类 IoU | 0.190 | 0.494 | +160% |

结论：蒸馏权重明显优于监督基线，应作为当前 change_detection 的优先验收候选。

## 验收记录

交付说明记录:

```text
pytest: 18/19 PASS
accept_module.py: 17/17 PASS
```

其中一个 pytest 失败来自训练机 `python`/`python3` 命令名差异，不代表模块代码逻辑失败。
队长本机若要宣布生产可用，还应使用当前默认解释器和推荐 checkpoint 重新跑
`accept_module.py --real` 或等价真实权重验收。

## 教师与中间产物

教师权重、teacher logits、teacher masks、训练日志和中间 checkpoint 只保留在本地或训练机，
不进入普通 Git。教师来源:

```text
Change-Agent / MCI_model.pth
```

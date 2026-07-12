# visual_grounding 训练结果记录

> 记录日期: 2026-07-04
> 模块负责人: 队员D
> 训练执行: 队员C 代为在 4090 训练
> 训练产物来源: `C:\Users\Administrator\Desktop\模块训练结果\visual_grounding_delivery`

## 队长口径

当前交付 `grounding_head.pth` 视为 `visual_grounding` 第一轮训练结束标志。该结论只说明训练链路已跑通；Acc@0.5、Acc@0.7 和 Mean IoU 均未达训练方案目标，必须进入第二轮改进，具体方向由队长和模块负责人后续确定。

## 产物放置

交付包包含:

```text
visual_grounding_delivery/
  grounding_head.pth
  metrics.json
  training_summary.json
  visual_grounding.md
  模块说明.md
```

项目默认生产路径为:

```text
modules/visual_grounding/weights/grounding_head.pth
```

当前队长本机项目内已经存在:

```text
modules/visual_grounding/weights/grounding_head.pth
```

该文件只表示本机默认配置可读取第一轮训练权重，不表示普通 Git 已发布权重。`.pth`
仍由 `.gitignore` 排除，最终是否进入 Git LFS、Release 附件或外部分发由队长统一决定。

## 训练摘要

| 项目 | 内容 |
| --- | --- |
| 数据集 | VRSBench Referring |
| 训练样本 | 20,228 |
| 验证样本 | 16,152 |
| 模型 | Qwen2-VL 视觉特征缓存 + GroundingHead |
| Teacher | 未使用 |
| Epochs | 50 |
| Batch size | 16 |
| Learning rate | 1e-4 |
| Precision | fp32 |
| 训练耗时 | 0.83 小时 |
| 峰值显存 | 3,840 MiB |
| GPU | NVIDIA RTX 4090 D 24GB |
| 最终 train loss | 1.6799 |

训练命令摘要:

```bash
python3 -u -m modules.visual_grounding.scripts.train \
  --data-root datasets/VRSBench_flat \
  --output-dir outputs/visual_grounding/vrsbench_baseline \
  --epochs 50 \
  --batch-size 16 \
  --num-workers 4 \
  --learning-rate 1e-4 \
  --precision fp32
```

## 评测摘要

| 指标 | 数值 | 目标 | 状态 |
| --- | ---: | ---: | --- |
| Acc@0.5 | 0.3411 | > 0.40 | 未达标 |
| Acc@0.7 | 0.1417 | > 0.25 | 未达标 |
| Mean IoU | 0.3415 | > 0.45 | 未达标 |
| Uniqueness accuracy | 0.9012 | 观察指标 | 可接受 |

结论：第一轮训练可以证明链路可跑通，但三项核心定位指标均低于训练方案目标，不能作为最终效果结论。

## 闭环要求

`visual_grounding` 必须进入“重训/调参/代码修复”闭环：

1. 队员D 先确认是否需要修改训练代码以支持 best checkpoint、数据增强或更完整的验证集监控。
2. 第二轮优先尝试 100 epochs、batch size 16、fp32，并做 `learning_rate=5e-5` 与 `1e-4` 对照。
3. 若第二轮仍未达标，再评估 GeoPix 等教师软标签方案；教师权重和软标签不进入普通 Git。
4. 每轮训练都必须回传 `metrics.json`、`training_summary.json`、样例输出和训练命令。

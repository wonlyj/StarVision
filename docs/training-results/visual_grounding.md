# visual_grounding 训练结果记录

> 记录日期: 2026-07-04
> 模块负责人: 队员D
> 训练执行: 队员C 代为在 4090 训练
> 训练产物来源: `C:\Users\Administrator\Desktop\模块训练结果\visual_grounding_delivery`

## 队长口径

当前交付 `grounding_head.pth` 视为 `visual_grounding` 第一轮训练结束标志。该结论只说明训练链路已跑通；Acc@0.5、Acc@0.7 和 Mean IoU 均未达训练方案目标，必须进入第二轮改进。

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

## 第二轮前置状态（2026-07-13）

第二轮 VG-Head v2 工程改进和受控 4090 执行包已合并到 `main`。执行包位于
`docs/training-execution/visual-grounding-round2/`，固定 `split_seed=42` 和
`augmentation_seed=42`，并在阶段 A 筛选与阶段 B 复现之间设置人工 `final_selection.json` 门禁。

当前尚未启动 4090 正式筛选、3-seed 复现或完整 val；默认 `grounding_head.pth` 仍是第一轮
可运行基线，不能代表第二轮结果。第二轮完成后在本文件追加每个 seed 的完整 val、分层指标、
资源 CSV、checkpoint SHA256 和人工最终选型记录，不改写下方第一轮历史证据。

## 第一轮训练摘要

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

## 第二轮闭环要求

第二轮工程已完成，训练阶段必须严格使用
`docs/training-execution/visual-grounding-round2/README.md`：

1. 先执行阶段 A 的固定筛选矩阵，不得以官方 val 选择学习率。
2. 阶段 A 完成后停止，回传 Git revision、manifest SHA、训练历史、checkpoint SHA、固定 dev 指标和
   GPU 资源样本；不得由训练机 agent 自行选型。
3. 人工批准 `final_selection.json` 后，才可复现剩余两个 seed 并对三个 seed 执行完整 val。
4. 若发生 shape、Schema、参数、缓存、数据、CUDA OOM、checkpoint 或评测异常，立即停止并回传
   命令、traceback、Git 状态、`nvidia-smi` 和输出目录；不得在训练机修改代码或参数。

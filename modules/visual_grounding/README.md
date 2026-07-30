# visual_grounding

> 负责人：队员D  
> 版本：0.2.0
> 数据集：VRSBench Referring

## 功能

根据自然语言指代描述定位遥感图像中的目标，输出归一化边界框。输入和输出严格遵守
`docs/schemas/visual-grounding.md`。

模块由两部分组成：

1. `shared.vision_encoder.SharedVisionEncoder` 提供共享视觉特征。
2. 本模块的 `VG-Head v2` 完成固定词表文本编码、双向跨模态注意力、区域热图监督、
   两阶段边界框回归、IoU 置信度和唯一性预测。

模块不会自行加载第二份 MLLM，也不会导入调度中心。

## Mock 联调

```python
from modules.visual_grounding import VisualGroundingModule

module = VisualGroundingModule({
    "device": "cpu",
    "precision": "fp32",
    "mock_mode": True,
})
result = module({
    "image": "path/to/image.png",
    "referring_expression": "左侧的桥梁",
})
```

Mock 输出确定且 CPU 可运行，仅用于验证接口和 Schema，不代表定位精度。

## 生产模式

默认 Grounding Head 权重位置：

```text
modules/visual_grounding/weights/grounding_head.pth
```

当前默认文件是队长批准的第二轮 `seed=3407 best-mean-IoU` 权重，部署时统一重命名为
`grounding_head.pth`。该权重已完成 100 条固定样本测评并通过默认路径真实验收。第一轮权重
及第二轮未选候选继续保留为审计证据，不作为默认部署文件。选型、样例、文件名映射和验收
证据统一见
[`docs/second-round-evaluation/visual_grounding/README.md`](../../docs/second-round-evaluation/visual_grounding/README.md)。

生产模式要求：

- Grounding Head 检查点存在；
- `shared/vision_encoder.py` 提供可运行的 `encode()`；
- 共享编码器返回包含 `features` 的字典；
- 特征末维与 `visual_feature_dim` 一致。

任一条件不满足都会明确失败，不会退回随机模型或 mock。

## 数据注意事项

VRSBench 的部分 OBB 坐标超过 `[0, 1]`。工具函数
`oriented_corners_to_horizontal()` 会先转换为 HBB，再裁剪并拒绝退化框。

## 验证

```powershell
& 'D:\anaconda3\envs\starvision\python.exe' -m pytest `
  modules/visual_grounding/tests -v --import-mode=importlib

& 'D:\anaconda3\envs\starvision\python.exe' scripts/accept_module.py `
  --module visual_grounding
```

## VRSBench 第二轮训练

第二轮唯一正式训练入口是
`docs/training-execution/visual-grounding-round2/README.md`。该执行包锁定源码身份、
`split_seed=42`、`augmentation_seed=42`、输出目录和人工最终选型门禁。完成阶段 A 后必须先
回传筛选证据；未提供人工批准的 `final_selection.json` 前，不得启动剩余 seed 或完整 val。

训练流程分为三层：

1. 将 `Annotations_train/val` 转成每个指代目标一行的 JSONL manifest。
2. 按 image ID 将官方 train 固定拆成 fit/dev；`split_seed=42` 与
   `augmentation_seed=42` 在所有 3-seed 复现实验中保持不变，官方 val 不参与逐 epoch 调参。
3. 在隔离的 output_dir 生成只读离线增强视图；不修改原始图片或标注。
4. 使用冻结的共享 Qwen2-VL 视觉编码器，为原图和增强图分别提取特征并缓存。
5. 使用 warmup、cosine、早停和多指标 top-k checkpoint 训练 VG-Head v2。

```powershell
# 只生成 manifest、只读增强视图并缓存真实视觉特征
& 'D:\anaconda3\envs\starvision\python.exe' -m `
  modules.visual_grounding.scripts.train --prepare-only

# 开发期或小样本链路训练
& 'D:\anaconda3\envs\starvision\python.exe' scripts/train_module.py `
  --module visual_grounding

# 小样本真实链路检查（缺少完整 Qwen2-VL/processor 时应明确失败）
& 'D:\anaconda3\envs\starvision\python.exe' -m `
  modules.visual_grounding.scripts.train `
  --max-train-samples 32 --max-val-samples 16 --epochs 1

# 开发期评测训练产物
& 'D:\anaconda3\envs\starvision\python.exe' scripts/evaluate.py `
  --module visual_grounding `
  --dataset VRSBench `
  --checkpoint modules/visual_grounding/outputs/vrsbench_round2/grounding_head.pth
```

训练产物默认位于：

```text
modules/visual_grounding/outputs/vrsbench_round2/
├── manifests/
├── feature_cache/
├── augmented_images/
├── checkpoints/
├── text_vocabulary.json
├── grounding_head.pth
├── grounding_head_best_mean_iou.pth
├── grounding_head_best_acc05.pth
├── grounding_head_best_acc07.pth
├── grounding_head_last.pth
└── training_history.jsonl
```

`grounding_head.pth` 是不含优化器状态的紧凑部署权重；
`grounding_head_last.pth` 保留优化器、调度器和 AMP 状态，用于 `--resume`。

报告指标为 `Acc@0.5`、`Acc@0.7`、`Mean IoU`、唯一性准确率及目标大小、唯一性、
空间关系和类别分层结果。当前阶段仅使用 VRSBench 人工标注；共享视觉特征升级与外部
RSVG/GeoPix 数据路线已记录，但暂缓实施。

# object_counting 训练结果记录

> 首轮记录日期: 2026-07-09
> 最近复核日期: 2026-07-31
> 模块负责人: 队员D
> 第一轮产物标识: `<FIRST_ROUND_DELIVERY_ROOT>/object_counting_delivery`
> 第二轮产物标识: `<ROUND2_DELIVERY_ROOT>/object_counting`

## 当前口径

队长已批准第二轮 distill seed17，distill seed73 保留为 fallback。主权重已替换到
`modules/object_counting/weights/object_detector.pth`，200 条固定样本部署测评和默认路径真实
验收通过。选择按固定 dev Accuracy 优先，不使用 post-selection MME 反向选型。

## 第一轮历史产物

本模块交付包中有两套训练产物:

```text
object_counting_delivery/
  supervised_baseline/weights/object_detector_best.pth
  distillation/weights/object_detector_best.pth
  comparison.md
```

第一轮项目内已有 `modules/object_counting/weights/object_detector_best.pth` 监督候选；当时
默认 `object_detector.pth` 尚未对齐。该第一轮文件继续作为历史证据保留。

第二轮审批后已将生产默认统一为：

```text
modules/object_counting/weights/object_detector.pth
```

## 第二轮工程历史阶段（截至 2026-07-13）

第二轮工程改进和受控 4090 执行包已合并到 `main`：

- 工程范围包括多尺度学生、真实计数损失、动态增强、类别均衡、固定 train/dev、负查询、
  分层指标、逐类阈值校准及监督/蒸馏统一训练与教师审计。
- 正式入口为 `docs/training-execution/object-counting-round2/README.md`；阶段 A 筛选后必须经人工
  `final_selection.json` 门禁，才可执行剩余 seed、完整 val 和资源测量。
- 当时尚未启动 4090 正式搜索、3-seed 复现或完整 val，不能用本节第一轮数值代表第二轮结果。

第二轮完成后在本文件追加每个 seed 的配置快照、完整 val、分层指标、资源 CSV、checkpoint SHA256
和人工最终选型记录；不要改写下面的第一轮历史证据。

## 第一轮训练对比

| 指标 | 监督基线 best | 蒸馏 best | 当前结论 |
| --- | ---: | ---: | --- |
| Accuracy | 22.8% | 21.3% | 监督基线更优 |
| MAE | 1.09 | 2.21 | 监督基线更优 |
| RMSE | 1.42 | 4.12 | 监督基线更优 |
| 训练耗时 | 3.5 小时 | 11 小时 | 监督基线更稳定 |
| 教师模型 | 无 | yolov8x-obb | 蒸馏伪标签噪声较大 |

第一轮结论：当时交付结果中，监督基线全面优于蒸馏方案。若当时需要集成展示，推荐使用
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

## 第二轮本机部署审计（2026-07-30）

队长本机使用交付默认的 distill seed17 checkpoint，按第一轮固定样本口径完成 VRSBench val
200 条真实推理，200/200 成功。Accuracy 为 0.265000、MAE 为 1.855000、P95 为
30.724 ms，CUDA 峰值分配为 25.757 MiB。候选 SHA256 为
`da05d710e5e0b523bf51257aa140f4a1ab6578259e41acc013cb503f63840776`。
该结果证明权重可以部署，原始报告见
`docs/second-round-evaluation/object_counting/evaluation-selected-seed17.json`。

为复核选型，队长本机又在同一批 200 条上测评 distill seed73：200/200 成功，Accuracy
0.235000、MAE 1.755000。seed17 在同一批样本上的 Accuracy 为 0.265000，且训练期固定 dev
Accuracy 0.2963 也高于 seed73 的 0.2798。项目协议和训练代码均规定 Accuracy 优先、MAE/RMSE
依次打破平局，因此 seed17 仍是符合协议的默认候选，seed73 保留为 fallback。

交付报告中的审批理由已在队长审批记录中纠正：MME 被执行协议标为
`post_selection_stress_only`，不能作为
主选型依据；“seed17 在 MME 三项均最优”也与交付数字不符，因为 seed73 的 MME MAE/RMSE 更低。
最终审批使用固定 dev Accuracy 和本机固定样本复测结果固化 seed17。

队长已于 2026-07-30 按修正后的依据批准 distill seed17，并将 distill seed73 保留为
fallback。主权重已替换到 `modules/object_counting/weights/object_detector.pth`，
顶层配置使用同一仓库相对路径，默认路径真实验收通过。审批记录见
`docs/second-round-evaluation/object_counting/deployment-approval.json`。

当前 `configs/default.yaml`、模块默认文件名和部署文件已统一为仓库相对路径
`modules/object_counting/weights/object_detector.pth`。

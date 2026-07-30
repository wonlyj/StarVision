# change_detection 训练结果记录

> 首轮记录日期: 2026-07-09
> 最近复核日期: 2026-07-31
> 模块负责人: 队员B
> 第一轮产物标识: `<FIRST_ROUND_DELIVERY_ROOT>/change_detection_delivery`
> 第二轮产物标识: `<ROUND2_DELIVERY_ROOT>/change_detection-round2-delivery`

## 当前口径（第二轮）

第二轮交付包含监督 `seed=42` 和蒸馏 `seed=17/42/73` 候选。2026-07-30
在队长本机 RTX 5060 上，使用当前仓库数据集目录重新生成固定 LEVIR-MCI
完整 val manifest，并对监督 `seed=42`、蒸馏 `seed=17` 进行了两轮交叉顺序复测。

- 数据集根目录：仓库相对路径 `datasets/`
- 完整 val：1,333 对，覆盖率 1.0
- manifest SHA256：
  `3b7dad8db9fd5ece0579bd46c50f65207f533841e27e1532492021a47a45fa9e`
- Python：本机 `starvision` Conda 环境
- 详细证据：
  [`../second-round-evaluation/change_detection/comparison.md`](../second-round-evaluation/change_detection/comparison.md)

| 候选 | MIoU | IoU change | F1 change | 平均时延 | P95 时延 | CUDA peak allocated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| supervised seed42 | **0.633120** | **0.353671** | **0.522536** | 4.863 ms | 6.777 ms | 52.093 MiB |
| distill seed17 | 0.631925 | 0.350373 | 0.518928 | **4.828 ms** | **6.635 ms** | 52.093 MiB |

两者结构、参数量和 CUDA 峰值相同，交叉顺序后的性能差异没有实际意义。监督
`seed=42` 在 MIoU、IoU change、recall change 和 F1 change 上更优；蒸馏
`seed=17` 仅在 precision change 和 background IoU 上略高。依据 `CLAUDE.md`
的蒸馏治理规则，队长已于 2026-07-30 批准监督 `seed=42` 作为最终部署权重，
蒸馏 `seed=17` 作为备用。批准记录见
[`../second-round-evaluation/change_detection/deployment-approval.json`](../second-round-evaluation/change_detection/deployment-approval.json)。
当前状态为“已替换并通过默认路径真实验收”。项目配置使用仓库相对路径
`modules/change_detection/weights/change_detector.pth`。

第一轮曾推荐的 `change_detector_ca_best_distill.pth` 是 3 类输出，与当前二分类
TinyCD-Lite 加载器不兼容；第二轮选型批准后，它只作为历史审计证据保留，不再是
当前生产候选。

## 第一轮历史记录（2026-07-09）

以下内容原样保留第一轮交付口径，用于追溯；不得与第二轮二分类复测数值混为同一轮结论。

### 第一轮队长口径

当前交付产物视为 `change_detection` 第一轮训练结束标志。第一轮蒸馏结果明显优于监督基线，但 Macro MIoU 0.707 与训练方案目标仍有距离；该模块后续需要继续冲刺指标，具体改进方向由队长和模块负责人后续确定。

### 第一轮产物放置

队长本机项目内当前已有:

```text
modules/change_detection/weights/change_detector_best.pth
modules/change_detection/weights/change_detector_ca_best_distill.pth
```

第一轮训练交付当时推荐使用 `change_detector_ca_best_distill.pth`，监督基线保留为
`change_detector_best.pth`。代码与默认配置历史上使用
`modules/change_detection/weights/change_detector.pth` 作为默认 checkpoint 名称；如果要按默认
配置直接运行，需要由队长复制/重命名推荐权重，或在命令行/配置中显式设置
`modules.change_detection.checkpoint`。

权重文件仍不提交普通 Git。

### 第一轮训练摘要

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

### 第一轮评测摘要

| 指标 | 监督基线 best | Change-Agent 蒸馏 best | 变化 |
| --- | ---: | ---: | ---: |
| Macro MIoU | 0.577 | 0.707 | +22.5% |
| 背景 IoU | 0.921 | 0.920 | 基本持平 |
| 变化类 IoU | 0.190 | 0.494 | +160% |

结论：蒸馏权重明显优于监督基线，应作为当前 change_detection 的优先验收候选。

### 第一轮验收记录

交付说明记录:

```text
pytest: 18/19 PASS
accept_module.py: 17/17 PASS
```

其中一个 pytest 失败来自训练机 `python`/`python3` 命令名差异，不代表模块代码逻辑失败。
队长本机若要宣布生产可用，还应使用当前默认解释器和推荐 checkpoint 重新跑
`accept_module.py --real` 或等价真实权重验收。

### 第一轮教师与中间产物

教师权重、teacher logits、teacher masks、训练日志和中间 checkpoint 只保留在本地或训练机，
不进入普通 Git。教师来源:

```text
Change-Agent / MCI_model.pth
```

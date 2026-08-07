# scene_classification 训练结果记录

> 记录日期：2026-08-07  
> 训练环境：Linux RTX 4090 D 24GB  
> 数据集：NWPU-RESISC45  
> 最终路线：B1（MiT-B0 stage3 解冻）

## 最终选择

正式候选为 seed17、best epoch 29。固定划分为 train 22,050、val 3,150、test 6,300，
每类 700 张。候选只按固定 val 选择，test 在选择后一次性评测。

| 指标 | 结果 |
| --- | ---: |
| val Accuracy | 0.952698 |
| val Macro-F1 | 0.952612 |
| test Accuracy | 0.948254 |
| test Top-5 Accuracy | 0.995714 |
| test Macro-F1 | 0.948159 |

## 部署产物

| 文件 | 参数量 | 大小（bytes） | SHA256 |
| --- | ---: | ---: | --- |
| `eo_encoder.pth` | 3,319,392 | 13,424,913 | `db0d11168302e3796f2f8af6653aa35f6b528649bd4b52b8bb9d300c629c78f3` |
| `scene_classifier.pth` | 11,565 | 53,741 | `194192f17e4ac2f6345650a15c4645b2d7e6aaf1e3df290c5fb3dafb826d0a15` |

当前默认路径已落地并通过 RTX 5060 真实验收。审批与部署证据见
[`../second-round-evaluation/scene_classification/`](../second-round-evaluation/scene_classification/)。
权重文件不提交普通 Git。

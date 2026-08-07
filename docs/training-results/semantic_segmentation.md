# semantic_segmentation 训练结果记录

> 记录日期：2026-08-07  
> 训练环境：Linux RTX 4090 D 24GB  
> 数据集：ISPRS Potsdam（LOGCAN++ 已处理副本，修复 4_12 与 6_7 掩膜）  
> 最终路线：B1（MiT-B0 stage3 解冻）

## 最终选择

正式候选为 seed42、best epoch 33。主指标在完整源 tile 重建预测上计算，不使用 patch 指标
冒充整图结果。

| 指标 | 结果 |
| --- | ---: |
| mIoU | 0.682298 |
| Pixel Accuracy | 0.820926 |
| 不透水面 IoU | 0.800226 |
| 建筑 IoU | 0.807620 |
| 低矮植被 IoU | 0.634303 |
| 树木 IoU | 0.699575 |
| 汽车 IoU | 0.792242 |
| 杂项/背景 IoU | 0.359824 |

## 部署产物

| 文件 | 参数量 | 大小（bytes） | SHA256 |
| --- | ---: | ---: | --- |
| `eo_encoder.pth` | 3,319,392 | 13,424,913 | `0f12d3f8cc26fdaad13d8229f7bd3d28d1e346c7ccb6bb0efeba642833df65f3` |
| `segmenter_head.pth` | 180,998 | 731,213 | `4ef1090fcdc82dfefc0d72238ef47a29f3cc91c273cba8be3fda5ec1856b3ef2` |

当前默认路径已落地并通过 RTX 5060 真实验收。审批与部署证据见
[`../second-round-evaluation/semantic_segmentation/`](../second-round-evaluation/semantic_segmentation/)。
权重文件不提交普通 Git。

## 参数共享口径

场景分类与语义分割都采用 MiT-B0，但最终训练后的 encoder SHA256 不同。因此当前系统共享
网络架构与实现，不共享同一物理权重实例；两份 encoder 均计入系统参数与文件开销。

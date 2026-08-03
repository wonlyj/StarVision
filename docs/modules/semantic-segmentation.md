# 语义分割模块 — 详细设计

## 设计结论

模块对外独立、对内与场景分类共享轻量 EO 编码器。分割头融合四级空间特征，推理时对大图
执行重叠滑窗和 Hann 权重拼接，最终输出原图尺寸的类别索引 PNG，避免把 Qwen 低分辨率
视觉 token 直接当作精细边界主线。

## LOGCAN++ Potsdam 数据协议

原目录 `D:\挑战杯数据集\potsdam` 只读保留。准备脚本：

1. 复刻原 LOGCAN++ 的 1024/512 切片编号，包括边缘重复窗口；
2. 从官方 participant 标签重建 `4_12`、`6_7` 的 mask overlay；
3. 验证所有标签像素严格属于 ISPRS 六色表；
4. 以源 tile 为单位划分 train/val，禁止把同一源 tile 的重叠 patch 分散到两侧；
5. 输出 `dataset_identity.json`，明确修复 tile、验证 tile 和“源数据未修改”。

派生目录仅包含修复 mask 与 manifest；其余合法 mask 继续引用只读处理集，避免无意义复制数 GB。

## 训练与评测

- 损失：Cross Entropy + Dice，缓解类别不均衡并提高小目标/边界学习。
- 主指标：mIoU；同时报告 pixel accuracy 与六类 IoU。
- 训练头 checkpoint 绑定共享编码器 SHA256。
- 当前代码与测试完成后仍需正式 4090 训练、固定 val 评测、默认路径落权重和真实验收，才能称为生产可用。
- `--init-encoder-checkpoint <path> --freeze-encoder` 可在固定共享骨干上只训练分割头；两个 GPU
  可以并行探索独立候选，但最终部署只能选择一个共享 encoder，并对另一个头执行冻结骨干恢复训练。

系统联调使用 `configs/scene-segmentation.yaml` overlay；历史冻结执行包绑定的
`configs/default.yaml` 在真实权重审批前保持不变。

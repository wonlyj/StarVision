# 语义分割模块 — 详细设计

## 设计结论

模块对外独立，内部支持两条路线：

- 路线 A（`qwen_tokens`）：复用冻结的 Qwen2-VL 视觉 token，只训练极小解码头。它用于量化
  “零新增骨干”的资源收益和精度上限；由于 token 网格较粗，不能默认宣称具备精细边界能力。
- 路线 B（`shared_eo`）：默认使用 SegFormer-B0/MiT-B0 四级空间特征。分割头进行多尺度
  融合，大图推理使用重叠滑窗与 Hann 权重拼接，输出与
  原图同尺寸的无损类别索引 PNG。这是最终分割主线。

仓库内的 `lightweight_eo_v1` 是快速单测/消融骨干，不是未经评测即可提交的最终候选。

## LOGCAN++ Potsdam 数据协议

原始数据目录 `<POTSDAM_SOURCE_ROOT>` 只读保留。正式训练复制到
`<STARVISION_ROOT>/datasets/POTSDAM`，并在副本中用官方 participant 标签重切得到的 288 张掩码替换
`4_12`、`6_7`。训练机使用 `--pre-repaired` 只读审计该自包含 `train/test` 副本；从原始标签
重新制备时，准备脚本仍可使用非破坏 overlay 模式：

1. 复刻原 LOGCAN++ 的 1024/512 切片编号，包括边缘重复窗口；
2. 从官方 participant 标签重建 `4_12`、`6_7` 的 mask overlay；
3. 验证所有标签像素严格属于 ISPRS 六色表；
4. 以源 tile 为单位划分 train/val，禁止把同一源 tile 的重叠 patch 分散到两侧；
5. 每条记录保存图像/掩膜/源标签 SHA256、源坐标、尺寸、步长、重叠、预处理版本和重复边缘
   窗口序号；输出 `dataset_identity.json`，明确修复 tile、验证 tile 和“源数据未修改”。

派生目录仅包含修复 mask 与 manifest；其余合法 mask 继续引用只读处理集，避免无意义复制数 GB。

## 训练与评测

- 损失：Cross Entropy + Dice，缓解类别不均衡并提高小目标/边界学习。
- 主指标：在完整源 tile 重建结果上计算 mIoU；同时报告 pixel accuracy 与六类 IoU。
  patch/crop 指标只能作为诊断，不与完整 tile 官方口径横向混报。
- 分割头 checkpoint 绑定配对编码器 SHA256。
- 当前默认候选为 Route B1 seed42：按完整源 tile 重建评测 mIoU 0.682298、Pixel Accuracy
  0.820926；默认路径真实验收已经通过。
- `--init-encoder-checkpoint <path> --freeze-encoder` 可在固定共享骨干上只训练分割头；两个 GPU
  可以并行探索独立候选。当前选择保留两份任务专属 encoder 权重；若后续切换为一个物理共享
  encoder，必须对另一个任务头执行冻结骨干恢复训练并重新比较指标。

系统默认配置与 `configs/scene-segmentation.yaml` overlay 均已指向两个模块各自的已批准权重。

路线 A 训练使用 `--backend qwen_tokens --qwen-model-path <LOCAL_QWEN_PATH>`；路线 B 正式训练
应提供 `--pretrained-encoder-path <LOCAL_SEGFORMER_B0>`。两张 4090 可并行跑 A/B 候选，但最终
部署要按 Accuracy、整 tile mIoU、峰值显存、文件体积和延迟共同选型，不能仅凭参数量决定。

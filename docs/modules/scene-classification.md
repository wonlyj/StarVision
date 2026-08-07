# 场景分类模块 — 详细设计

## 设计结论

模块采用“逻辑分治、参数共享”：对外是独立 `scene_classification` 工具，内部支持两条可比较路线：

- 路线 A（`qwen_tokens`）：冻结系统已有 Qwen2-VL 视觉塔，只训练约几十万参数的分类头，
  不增加第二套完整骨干，作为“零新增骨干”基线。
- 路线 B（`shared_eo`）：SegFormer-B0/MiT-B0 多尺度 EO 编码器加分类头。这是当前默认主线；
  `lightweight_eo_v1` 只用于快速消融和测试。

路线 B 生产部署必须同时提供：

- `modules/scene_classification/weights/eo_encoder.pth`
- `modules/scene_classification/weights/scene_classifier.pth`

分类头 checkpoint 记录其配对编码器 SHA256；两者不匹配时拒绝加载，防止拿错骨干。
当前 B1 最终候选与语义分割共享 MiT-B0 架构，但分别经过任务训练，因此是两份不同权重，
不计作同一物理参数实例。若后续要进一步压缩，需固定一个 encoder 后恢复训练两个任务头并复测。

## 数据协议

NWPU-RESISC45 按类别目录发现数据。`prepare_data.py` 默认执行严格审计：必须为官方 45 类、
每类 700 张、每张可解码且为 256×256，并拒绝重复文件内容。之后按固定 seed 逐类分层切分为
70%/10%/20% train/val/test；清单记录相对路径、尺寸、模式和 SHA256，另写
`dataset_identity.json`。`--relaxed-contract` 仅供合成测试或非官方派生集，不能用于正式报告。

## 训练与评测

- 训练损失：带轻度 label smoothing 的交叉熵。
- 报告：Top-1 Accuracy 为主，Top-5 Accuracy 为辅。
- 模型选型只看固定 val；test 在冻结候选后使用。
- 当前默认候选为 Route B1 seed17：NWPU-RESISC45 固定 test Top-1 Accuracy 0.948254、
  Top-5 Accuracy 0.995714、Macro-F1 0.948159；默认路径真实验收已经通过。

统一入口：

```powershell
& '<STARVISION_PYTHON>' scripts/train_module.py --module scene_classification `
  --config configs/scene-segmentation.yaml --dry-run
& '<STARVISION_PYTHON>' scripts/evaluate.py --module scene_classification `
  --config configs/scene-segmentation.yaml --dry-run
```

正式 4090 训练应从模块脚本传入真实数据路径和独立输出目录，产物审计通过后再复制到默认路径。
路线 A 使用 `--backend qwen_tokens --qwen-model-path <LOCAL_QWEN_PATH>`；它只保存
`qwen_scene_head.pth`。路线 B 使用本地预训练 SegFormer-B0 目录
`--pretrained-encoder-path <LOCAL_SEGFORMER_B0>`；没有预训练权重的随机初始化只能算消融基线。
若后续选定物理共享编码器，使用
`--init-encoder-checkpoint <path> --freeze-encoder` 只训练分类头；这样两个任务头绑定同一个文件
SHA256。两个任务各自全量更新得到的 encoder 只能作为候选，不能同时冒充最终“参数共享”部署。

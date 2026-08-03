# 场景分类模块 — 详细设计

## 设计结论

模块采用“逻辑分治、参数共享”：对外是独立 `scene_classification` 工具，对内复用
`shared/eo_encoder.py` 的轻量多尺度 EO 编码器，只保存独立分类头。生产部署必须同时提供：

- `shared/weights/eo_encoder.pth`
- `modules/scene_classification/weights/scene_classifier.pth`

分类头 checkpoint 记录共享编码器 SHA256；两者不匹配时拒绝加载，防止拿错骨干。

## 数据协议

NWPU-RESISC45 按类别目录发现数据。`prepare_data.py` 执行固定 seed 的逐类分层切分，默认
70%/10%/20% train/val/test，清单只保存相对路径。45 类应各有相同样本数；发现类别不平衡
时停止，而不是悄悄训练。

## 训练与评测

- 训练损失：带轻度 label smoothing 的交叉熵。
- 报告：Top-1 Accuracy 为主，Top-5 Accuracy 为辅。
- 模型选型只看固定 val；test 在冻结候选后使用。
- 当前仓库只提供可复现训练实现与 mock/随机形状测试，不声称已有真实 NWPU 精度或生产权重。

统一入口：

```powershell
& '<STARVISION_PYTHON>' scripts/train_module.py --module scene_classification `
  --config configs/scene-segmentation.yaml --dry-run
& '<STARVISION_PYTHON>' scripts/evaluate.py --module scene_classification `
  --config configs/scene-segmentation.yaml --dry-run
```

正式 4090 训练应从模块脚本传入真实数据路径和独立输出目录，产物审计通过后再复制到默认路径。
若共享编码器已由另一任务冻结选定，使用
`--init-encoder-checkpoint <path> --freeze-encoder` 只训练分类头；这样两个任务头绑定同一个文件
SHA256。两个任务各自全量更新得到的 encoder 只能作为候选，不能同时冒充最终“参数共享”部署。

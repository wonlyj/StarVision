# scene_classification

NWPU-RESISC45 场景分类模块。它继承 `BaseModule`，支持冻结 Qwen 视觉 token 的路线 A，及
共享 SegFormer-B0 EO 编码器的路线 B，返回 Top-K 场景类别和置信度。生产模式缺少所选路线
权重时明确失败；`mock_mode=true` 仅用于接口联调。

```powershell
& '<STARVISION_PYTHON>' modules/scene_classification/scripts/prepare_data.py `
  --data-root '<NWPU_ROOT>' --output-dir '<MANIFEST_DIR>'

& '<STARVISION_PYTHON>' modules/scene_classification/scripts/train.py `
  --data-root '<NWPU_ROOT>' --manifest-dir '<MANIFEST_DIR>' --output-dir '<OUTPUT_DIR>'

# 路线 A（只训练 Qwen token 分类头）
& '<STARVISION_PYTHON>' modules/scene_classification/scripts/train.py `
  --backend qwen_tokens --qwen-feature-cache '<OUTPUT_ROOT>/cache/scene' `
  --data-root '<NWPU_ROOT>' --manifest-dir '<MANIFEST_DIR>' --output-dir '<OUTPUT_DIR>'
```

训练随机种子与固定 `split_seed` 分离。已完成轮次的 4090 冻结归档位于
`docs/training-execution/scene-segmentation-round1/`，路线 A 先离线缓存冻结 Qwen 特征；路线 B
支持冻结 MiT-B0 或只解冻最后一级，并为中断恢复保存优化器、GradScaler 和 RNG 状态。
复现时恢复归档记录的历史身份；基于当前代码的新训练应创建新轮次包。

正式选中的 B1 seed17 `eo_encoder.pth` 与 `scene_classifier.pth` 已完成指标、SHA256 和真实验收，
均落位到本模块 `weights/`；权重不提交普通 Git。它与语义分割采用相同 MiT-B0 架构，但不是
同一份训练后权重。

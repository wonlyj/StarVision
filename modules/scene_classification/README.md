# scene_classification

NWPU-RESISC45 场景分类模块。它继承 `BaseModule`，复用共享轻量 EO 编码器，返回 Top-K 场景
类别和置信度。生产模式缺少共享编码器或分类头时明确失败；`mock_mode=true` 仅用于接口联调。

```powershell
& '<STARVISION_PYTHON>' modules/scene_classification/scripts/prepare_data.py `
  --data-root '<NWPU_ROOT>' --output-dir '<MANIFEST_DIR>'

& '<STARVISION_PYTHON>' modules/scene_classification/scripts/train.py `
  --data-root '<NWPU_ROOT>' --manifest-dir '<MANIFEST_DIR>' --output-dir '<OUTPUT_DIR>'
```

正式选中的 `eo_encoder.pth` 与 `scene_classifier.pth` 经指标、SHA256 和真实验收后，分别落位到
`shared/weights/` 与本模块 `weights/`；权重不提交普通 Git。

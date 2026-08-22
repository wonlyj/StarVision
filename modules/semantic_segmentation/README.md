# semantic_segmentation

ISPRS Potsdam 六类语义分割模块。支持冻结 Qwen token 的路线 A 基线，以及共享
SegFormer-B0 多尺度 EO 编码器的路线 B 主线；后者使用多尺度解码头和重叠滑窗推理，输出与
原图同尺寸的无损类别索引 PNG。

```powershell
& '<STARVISION_PYTHON>' modules/semantic_segmentation/scripts/prepare_data.py `
  --processed-root '<STARVISION_ROOT>/datasets/POTSDAM' `
  --output-root '<OUTPUT_ROOT>/data/potsdam' --pre-repaired `
  --val-tiles '3_12,6_7,7_10,7_9'

& '<STARVISION_PYTHON>' modules/semantic_segmentation/scripts/train.py `
  --processed-root '<LOGCAN_PROCESSED_POTSDAM>' `
  --prepared-root '<PREPARED_OUTPUT>' --output-dir '<OUTPUT_DIR>'

# 路线 A（粗粒度零新增骨干基线）
& '<STARVISION_PYTHON>' modules/semantic_segmentation/scripts/train.py `
  --backend qwen_tokens --qwen-model-path '<LOCAL_QWEN_PATH>' `
  --processed-root '<LOGCAN_PROCESSED_POTSDAM>' `
  --prepared-root '<PREPARED_OUTPUT>' --output-dir '<OUTPUT_DIR>'
```

P0 `POTSDAM` 副本已经物理包含 `4_12`、`6_7` 的修复标签；`--pre-repaired` 只读审计
`train/test` 结构并在独立输出目录生成按源 tile 隔离的清单。若从原 participant 标签重新
生成修复 overlay，仍可使用 `--participant-labels-root` 的非破坏模式。

已完成轮次的 4090 冻结归档位于 `docs/training-execution/scene-segmentation-round1/`，支持
A0/B0/B1、Qwen 离线特征缓存、身份绑定断点恢复以及 Route A/B 整 tile 评测。复现时恢复
归档记录的历史身份；基于当前代码的新训练应创建新轮次包。

正式选中的 B1 seed42 `eo_encoder.pth` 与 `segmenter_head.pth` 已落位到本模块 `weights/`，
head 会校验配对 encoder 的 SHA256。该 encoder 与场景分类仅共享架构，不共享训练后参数实例。

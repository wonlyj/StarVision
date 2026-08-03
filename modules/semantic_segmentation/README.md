# semantic_segmentation

ISPRS Potsdam 六类语义分割模块。共享轻量 EO 编码器，使用多尺度解码头和重叠滑窗推理，输出
与原图同尺寸的无损类别索引 PNG。

```powershell
& '<STARVISION_PYTHON>' modules/semantic_segmentation/scripts/prepare_data.py `
  --processed-root '<LOGCAN_PROCESSED_POTSDAM>' `
  --participant-labels-root '<POTSDAM_PARTICIPANT_LABELS>' `
  --output-root '<PREPARED_OUTPUT>'

& '<STARVISION_PYTHON>' modules/semantic_segmentation/scripts/train.py `
  --processed-root '<LOGCAN_PROCESSED_POTSDAM>' `
  --prepared-root '<PREPARED_OUTPUT>' --output-dir '<OUTPUT_DIR>'
```

准备脚本不覆盖原 LOGCAN++ 数据，只创建 `4_12`、`6_7` 修复 overlay 与按源 tile 隔离的清单。

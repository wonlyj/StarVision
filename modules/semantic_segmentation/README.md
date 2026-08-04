# semantic_segmentation

ISPRS Potsdam 六类语义分割模块。支持冻结 Qwen token 的路线 A 基线，以及共享
SegFormer-B0 多尺度 EO 编码器的路线 B 主线；后者使用多尺度解码头和重叠滑窗推理，输出与
原图同尺寸的无损类别索引 PNG。

```powershell
& '<STARVISION_PYTHON>' modules/semantic_segmentation/scripts/prepare_data.py `
  --processed-root '<LOGCAN_PROCESSED_POTSDAM>' `
  --participant-labels-root '<POTSDAM_PARTICIPANT_LABELS>' `
  --output-root '<PREPARED_OUTPUT>'

& '<STARVISION_PYTHON>' modules/semantic_segmentation/scripts/train.py `
  --processed-root '<LOGCAN_PROCESSED_POTSDAM>' `
  --prepared-root '<PREPARED_OUTPUT>' --output-dir '<OUTPUT_DIR>'

# 路线 A（粗粒度零新增骨干基线）
& '<STARVISION_PYTHON>' modules/semantic_segmentation/scripts/train.py `
  --backend qwen_tokens --qwen-model-path '<LOCAL_QWEN_PATH>' `
  --processed-root '<LOGCAN_PROCESSED_POTSDAM>' `
  --prepared-root '<PREPARED_OUTPUT>' --output-dir '<OUTPUT_DIR>'
```

准备脚本不覆盖原 LOGCAN++ 数据，只创建 `4_12`、`6_7` 修复 overlay 与按源 tile 隔离的清单。

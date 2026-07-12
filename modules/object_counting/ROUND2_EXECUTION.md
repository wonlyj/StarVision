# Object Counting 第二轮执行指南

本指南用于 4090 Linux 训练机。代码与数据准备错误必须立即停止并回传完整日志；训练机不得临时修改代码后继续把产物视为正式结果。权重、manifest、日志、预测缓存和输出目录均不得提交普通 Git。

## 1. 固定约束

- 主数据：VRSBench hard boxes；MME-RealWorld 仅在候选冻结后做外部压力测试。
- 固定 `split_seed=42`、`augmentation_seed=42`。
- 模型复现 seeds：`17, 42, 73`。
- 精度：4090 使用 BF16。
- 搜索必须按阶段进行，禁止将 `round2_search_space.yaml` 做笛卡尔积穷举。
- 监督与蒸馏使用相同学生结构、划分、增强和最终 seeds。
- 默认交付路径是 `modules/object_counting/weights/object_detector.pth`，但训练输出先留在本地 outputs；由队长决定最终权重落位。

## 2. 阶段 A：工程 smoke

```bash
PYTHON_BIN=/path/to/starvision/python
$PYTHON_BIN -m pytest modules/object_counting/tests -q --import-mode=importlib
$PYTHON_BIN -m modules.object_counting.scripts.train \
  --config modules/object_counting/configs/round2_supervised.yaml \
  --mode supervised --dry-run
$PYTHON_BIN -m modules.object_counting.scripts.train \
  --config modules/object_counting/configs/round2_supervised.yaml \
  --mode supervised --epochs 1 --batch-size 4 --num-workers 0 \
  --max-train-samples 16 --max-val-samples 8 \
  --output-dir /local/output/object_counting/smoke
```

必须确认：输入 shape、P3/P4/P5 输出、loss、反向传播、best/last checkpoint、配置快照和真实小样本评测均成功。smoke 只证明链路，不作为正式指标。

## 3. 阶段 B：第一轮权重阈值基线

先在固定 dev 上量化“只调阈值”的收益上限：

```bash
$PYTHON_BIN -m modules.object_counting.scripts.evaluate \
  --checkpoint /local/checkpoints/first_round_supervised_best.pth \
  --data-root /local/datasets/VRSBench \
  --manifest /local/output/object_counting/smoke/manifests/round2_dev_seed42.jsonl \
  --negative-classes-per-image 3 \
  --calibrate-thresholds \
  --threshold-candidates 0.1,0.2,0.3,0.4,0.5,0.6,0.7 \
  --output-json /local/output/object_counting/baseline_threshold_scan.json
```

不得用官方 val 反复调参。`--manifest` 必须指向固定 train-dev 划分，不得省略；校准结果必须保留完整 scan 表，稀有类别按 `min_calibration_samples` 回退共享阈值。官方 val 仅在配方冻结后运行。

## 4. 阶段 C：监督配方受控搜索

搜索顺序读取 `configs/round2_search_space.yaml`：

1. 固定 width=24、batch=32、count loss=0.2，筛 learning rate。
2. 固定胜出 learning rate，比较 width 24/32。
3. 固定结构与 learning rate，筛 count loss weight。
4. 最后比较 batch 16/32；不得改变 split/augmentation seeds。

单候选命令模板：

```bash
$PYTHON_BIN -m modules.object_counting.scripts.train \
  --config modules/object_counting/configs/round2_supervised.yaml \
  --mode supervised --seed 42 --split-seed 42 --augmentation-seed 42 \
  --learning-rate <LR> --model-width <WIDTH> \
  --count-loss-weight <COUNT_WEIGHT> --batch-size <BATCH> \
  --precision bf16 --data-root /local/datasets/VRSBench \
  --output-dir /local/output/object_counting/search/<CANDIDATE_ID>
```

按 Accuracy 优先、MAE、RMSE 依次打破平局，同时保存 Pareto top-k。监督 top-2 进入 seeds 17/42/73 完整复现。

## 5. 阶段 D：教师门禁

正式 teacher manifest 每条记录必须含一致的 `teacher` provenance：名称、版本、许可证和 checkpoint SHA256。先审计再蒸馏：

LAE-DINO、OrientedFormer 等外部开源教师先导出项目标准 `image/boxes/labels/scores` JSONL，再统一导入：

```bash
$PYTHON_BIN -m modules.object_counting.scripts.prepare_data \
  --teacher-backend external_manifest \
  --teacher-source-manifest /local/teacher/raw_standard_manifest.jsonl \
  --teacher-output /local/teacher/teacher_manifest.jsonl \
  --teacher-checkpoint /local/teacher/model.pth \
  --teacher-resource-metadata /local/teacher/resource_measurement.json \
  --teacher-class-map /local/teacher/class_map.json \
  --teacher-name <NAME> --teacher-version <VERSION> --teacher-license <LICENSE>
```

```bash
$PYTHON_BIN -m modules.object_counting.scripts.evaluate \
  --checkpoint /local/output/object_counting/supervised_best.pth \
  --data-root /local/datasets/VRSBench \
  --manifest /local/output/object_counting/manifests/teacher_audit_hard.jsonl \
  --output-json /local/output/object_counting/supervised_teacher_audit_metrics.json

$PYTHON_BIN -m modules.object_counting.scripts.audit_teacher \
  --hard-manifest /local/output/object_counting/manifests/teacher_audit_hard.jsonl \
  --teacher-manifest /local/teacher/teacher_manifest.jsonl \
  --student-metrics-json /local/output/object_counting/supervised_teacher_audit_metrics.json \
  --teacher-metadata-json /local/teacher/teacher_manifest.jsonl.metadata.json \
  --confidence-threshold 0.25 --iou-threshold 0.5 \
  --output-json /local/output/object_counting/teacher_audit.json
```

教师必须在固定 GT 清单上优于学生或提供可靠软分布。类别映射、许可、SHA256、逐类 P/R、Accuracy、MAE、RMSE、覆盖率和资源数据缺一不可；只有输出 `gate.passed=true` 才进入正式蒸馏，未通过则停止并保留负结果。

## 6. 阶段 E：对齐蒸馏

教师框只在与同类 GT 达到 `min_match_iou` 后成为辅助目标；未匹配教师框不会新增 hard target。同图不会作为 pseudo record 重复追加。

```bash
$PYTHON_BIN -m modules.object_counting.scripts.train \
  --config modules/object_counting/configs/round2_distillation.yaml \
  --mode distillation \
  --teacher-pseudo-manifest /local/teacher/teacher_manifest.jsonl \
  --teacher-audit-json /local/output/object_counting/teacher_audit.json \
  --distill-weight <0.1_OR_0.25_OR_0.5> \
  --count-loss-weight <0.1_OR_0.2_OR_0.5> \
  --seed 42 --split-seed 42 --augmentation-seed 42 \
  --precision bf16 --data-root /local/datasets/VRSBench \
  --output-dir /local/output/object_counting/distill_search/<CANDIDATE_ID>
```

只对蒸馏 top-1 做 seeds 17/42/73。最终部署在监督 top-1 与蒸馏 top-1 中按同一完整验证协议选择，不因创新性选择更差权重。

## 7. 阶段 F：MME-RealWorld 外部压力测试

仅在监督/蒸馏候选和阈值全部冻结后运行，不得用于选模：

```bash
$PYTHON_BIN -m modules.object_counting.scripts.evaluate_mme \
  --dataset-root /local/datasets/MME-Real-RS \
  --checkpoint /local/output/object_counting/final/object_detector_best.pth \
  --max-samples 1226 --precision bf16 \
  --output-json /local/output/object_counting/mme_stress.json
```

MME 遥感 count 是多选 QA，包含颜色和复杂地标相对位置。本入口报告可解析覆盖、Exact Count、多选 Accuracy 和忽略属性数量；它不是 VRSBench 检测 Accuracy 的替代品。

## 8. 正式回传证据

每个 seed 必须回传：

- 实际命令、Git commit、配置快照、split/augmentation/model seeds。
- train/dev 样本数，教师覆盖与过滤审计（如适用）。
- Accuracy、MAE、RMSE、mean signed error、P/R、逐类、计数桶和 small/medium/large recall。
- 参数量、checkpoint 字节数、峰值 CUDA 显存、训练耗时和推理耗时。
- best/last checkpoint SHA256、完整训练日志、阈值扫描表。
- 监督 vs 蒸馏的三 seed 均值、标准差、最差 seed，以及最终部署选择理由。

任一 shape、Schema、参数、数据路径或 checkpoint 不匹配错误发生时，立即停止；不得在训练机编辑源码后继续跑正式结果。

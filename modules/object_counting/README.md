# object_counting

> 负责人：队员D  
> 版本：0.3.0
> 数据集：VRSBench、MME-RealWorld RS

## 功能

统计遥感图像中指定类别目标的数量，支持：

- `overall`：整图计数
- `regional`：按常见上下左右或中心区域过滤
- `with_reasoning`：保留推理计数接口；真实语义推理能力需要训练和评测验证

输入和输出严格遵守 `docs/schemas/object-counting.md`。模块继承
`BaseModule`，未覆写 `BaseModule.__call__`。

0.3.0 运行时增强包括：超大影像自动重叠分块、全图坐标回映射与全局去重；可选
`region_bbox` 归一化区域；颜色候选的软评分与融合置信度；以及始终返回的带框 PNG。默认任一边
超过 2048 像素时使用 1280 像素分块、0.2 重叠率和 120 分块上限。输出会回显
`inference_strategy`、`processed_tiles`、`applied_region_bbox` 和颜色过滤摘要，便于前后端诊断。

MME 颜色条件的独立评测入口是
`python -m modules.object_counting.scripts.evaluate_mme_color`。它只评估目标短语直接包含颜色、
且没有复杂空间关系的计数题，并以固定随机种子进行“对象类别 + 颜色”分层抽样；该结果不得覆盖
第二轮冻结候选的历史受控证据。

## 第二轮训练状态

队长已批准第二轮 `distill seed=17` 作为默认部署权重，部署文件统一命名为
`modules/object_counting/weights/object_detector.pth`；`distill seed=73` 保留为 fallback，
但不会被默认配置自动加载。`seed=17` 已完成 200 条固定样本测评并通过默认路径真实验收。
选型、fallback 逻辑、样例、文件名映射和验收证据统一见
[`docs/second-round-evaluation/object_counting/README.md`](../../docs/second-round-evaluation/object_counting/README.md)。

第二轮采用轻量多尺度学生检测器，并已实现：

1. VRSBench 人工框监督与教师蒸馏的统一训练入口，以及严格教师审计门禁。
2. 真实图像级计数损失、动态增强、类别均衡、固定 train/dev 划分和负查询。
3. 分层指标、逐类置信度阈值校准，以及监督/蒸馏的同协议对照。
4. 固定 `split_seed=42`、`augmentation_seed=42`；正式训练必须执行受控清单，而非自行扩展搜索空间。

已完成第二轮的 4090 冻结归档是
`docs/training-execution/object-counting-round2/README.md`。复现时先恢复其历史源码身份并完成阶段 A，
人工依次提供执行包规定的六个只读 selection JSON 后，才允许后续复现、完整 val 和部署选择。
基于当前代码的新训练必须新建轮次包，不得刷新第二轮 manifest、wrapper 或 SHA256。

训练中出现间歇性 shape/stride 故障时，正式训练必须保持暂停。只读 checkpoint 副本、
外置诊断目录和单变量探针的使用方法见
[`STRIDE_DIAGNOSTIC.md`](STRIDE_DIAGNOSTIC.md)；该入口不属于正式训练协议，诊断产物
不得作为训练指标或恢复授权。

第二轮独立 LAE-DINO 教师导出、finalize 和后续训练机 agent 提示词见
[`LAE_DINO_EXPORTER.md`](LAE_DINO_EXPORTER.md)。教师生成与受控训练 agent 必须权限隔离。

教师模型只在训练阶段使用。教师权重、伪标签、训练输出和最终 `.pth` 权重都不提交
Git，放在本地或 AutoDL 服务器的 `modules/object_counting/outputs/` 或
`modules/object_counting/weights/`。

## 第一轮历史记录

队长本机 2026-07-09 扫描到的交付包包含两套权重:

- `object_counting_delivery/supervised_baseline/weights/object_detector_best.pth`
- `object_counting_delivery/distillation/weights/object_detector_best.pth`

队长已将这两套训练结果产物统一确认为本模块第一轮训练结束标志。该结论不代表最终指标达标。

以下对比仅是第一轮结果，当时监督基线优于蒸馏方案：

| 指标 | 监督基线 best | 蒸馏 best |
| --- | ---: | ---: |
| Accuracy | 22.8% | 21.3% |
| MAE | 1.09 | 2.21 |
| RMSE | 1.42 | 4.12 |

第一轮阶段曾建议近期展示优先使用监督基线；该建议已被第二轮批准结果取代。第一轮
`object_detector_best.pth` 与蒸馏交付继续作为历史证据保留，不改变当前默认路径及
`seed=73` fallback 逻辑。

## 数据准备

生成 VRSBench detection manifest：

```powershell
& '<STARVISION_PYTHON>' `
  modules/object_counting/scripts/prepare_data.py `
  --data-root datasets/VRSBench
```

转换输出遵守“一张图一条 hard-label 记录”。若多个源标注指向同一图像且归一化后的
bbox、类别和分数完全一致，转换器会稳定折叠重复记录并保留源 JSON 路径及 SHA256；
若检测目标不一致则立即失败。原始 VRSBench 文件不会被修改。

以下 Ultralytics OBB 命令仅保留作第一轮历史链路复现，不得作为第二轮教师输入。该依赖
只在显式复现旧链路时需要安装：

```powershell
& '<STARVISION_PYTHON>' `
  modules/object_counting/scripts/prepare_data.py `
  --data-root datasets/VRSBench `
  --teacher-backend ultralytics_obb `
  --teacher-checkpoint path/to/teacher.pt
```

伪标签默认输出到：

```text
modules/object_counting/outputs/teacher_pseudo_labels/train_ultralytics_obb.jsonl
```

## 开发与 smoke 训练

以下命令只用于本机开发、小样本链路验证或问题复现，不替代 4090 正式训练执行包。

小样本 smoke 训练：

```powershell
& '<STARVISION_PYTHON>' `
  modules/object_counting/scripts/train.py `
  --max-train-samples 16 `
  --max-val-samples 8 `
  --epochs 1 `
  --batch-size 4 `
  --num-workers 0
```

监督基线训练：

```powershell
& '<STARVISION_PYTHON>' `
  modules/object_counting/scripts/train.py `
  --data-root datasets/VRSBench
```

蒸馏训练：

```powershell
& '<STARVISION_PYTHON>' `
  modules/object_counting/scripts/train.py `
  --data-root datasets/VRSBench `
  --teacher-pseudo-manifest `
  modules/object_counting/outputs/teacher_pseudo_labels/train_ultralytics_obb.jsonl `
  --distill-weight 0.5 `
  --count-loss-weight 0.2
```

## 评估

```powershell
& '<STARVISION_PYTHON>' `
  modules/object_counting/scripts/evaluate.py `
  --checkpoint modules/object_counting/outputs/object_detector_best.pth `
  --data-root datasets/VRSBench
```

## Mock 联调

Mock 必须显式启用，不读取或生成权重：

```python
from modules.object_counting import ObjectCountingModule

module = ObjectCountingModule({
    "device": "cpu",
    "precision": "fp32",
    "mock_mode": True,
})
result = module({
    "image": "modules/object_counting/tests/fixtures/scene.png",
    "object_type": "building",
})
```

Mock 检测框固定、结果可复现，只用于验证注册、预处理、推理、后处理和 Schema 闭环，
不代表模型精度。

## 生产模式

默认权重路径：

```text
modules/object_counting/weights/object_detector.pth
```

生产模式缺少权重时会在实例化阶段明确失败，不会回退到随机模型。当前实现支持加载安全的
PyTorch state-dict 检查点；检查点可包含：

- `state_dict` 或 `model_state_dict`
- `class_names`
- `model_config.width`

checkpoint 路径解析规则：

- `weights/object_detector.pth`：解析到 `modules/object_counting/weights/`
- `modules/object_counting/...`：解析到项目根目录下的对应路径
- 其他普通相对路径，如 `.test-tmp/object_detector.pth`：解析到项目根目录
- 绝对路径保持不变

## 验证

```powershell
& '<STARVISION_PYTHON>' -m pytest `
  modules/object_counting/tests -v --import-mode=importlib

& '<STARVISION_PYTHON>' scripts/accept_module.py `
  --module object_counting

& '<STARVISION_PYTHON>' scripts/accept_module.py `
  --module object_counting --smoke --mock `
  --input '{"image":"modules/object_counting/tests/fixtures/scene.png","object_type":"building"}'
```

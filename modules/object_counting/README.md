# object_counting

> 负责人：队员D  
> 版本：0.2.0
> 数据集：VRSBench、MME-RealWorld RS

## 功能

统计遥感图像中指定类别目标的数量，支持：

- `overall`：整图计数
- `regional`：按常见上下左右或中心区域过滤
- `with_reasoning`：保留推理计数接口；真实语义推理能力需要训练和评测验证

输入和输出严格遵守 `docs/schemas/object-counting.md`。模块继承
`BaseModule`，未覆写 `BaseModule.__call__`。

## 第二轮训练状态

第二轮工程改进和 Linux RTX 4090 受控训练执行包已经合并到 `main`。当前受控输出已完成
监督候选搜索、监督 3-seed 和 train-dev 阈值校准；teacher-audit 正等待独立
LAE-DINO 教师输入。蒸馏 3-seed、完整 val×6、部署选择、MME 与最终生产权重尚未完成，
本模块当前不能宣称第二轮指标达标。

第二轮采用轻量多尺度学生检测器，并已实现：

1. VRSBench 人工框监督与教师蒸馏的统一训练入口，以及严格教师审计门禁。
2. 真实图像级计数损失、动态增强、类别均衡、固定 train/dev 划分和负查询。
3. 分层指标、逐类置信度阈值校准，以及监督/蒸馏的同协议对照。
4. 固定 `split_seed=42`、`augmentation_seed=42`；正式训练必须执行受控清单，而非自行扩展搜索空间。

4090 正式训练的唯一入口是
`docs/training-execution/object-counting-round2/README.md`。先完成阶段 A 的受控筛选，
人工依次提供执行包规定的六个只读 selection JSON 后，才允许后续复现、完整 val 和部署选择。

训练中出现间歇性 shape/stride 故障时，正式训练必须保持暂停。只读 checkpoint 副本、
外置诊断目录和单变量探针的使用方法见
[`STRIDE_DIAGNOSTIC.md`](STRIDE_DIAGNOSTIC.md)；该入口不属于正式训练协议，诊断产物
不得作为训练指标或恢复授权。

第二轮独立 LAE-DINO 教师导出、finalize 和后续训练机 agent 提示词见
[`LAE_DINO_EXPORTER.md`](LAE_DINO_EXPORTER.md)。教师生成与受控训练 agent 必须权限隔离。

教师模型只在训练阶段使用。教师权重、伪标签、训练输出和最终 `.pth` 权重都不提交
Git，放在本地或 AutoDL 服务器的 `modules/object_counting/outputs/` 或
`modules/object_counting/weights/`。

## 当前交付结论

队长本机 2026-07-09 扫描到的交付包包含两套权重:

- `object_counting_delivery/supervised_baseline/weights/object_detector_best.pth`
- `object_counting_delivery/distillation/weights/object_detector_best.pth`

队长已将这两套训练结果产物统一确认为本模块第一轮训练结束标志。该结论不代表最终指标达标。

当前对比结果为监督基线优于蒸馏方案:

| 指标 | 监督基线 best | 蒸馏 best |
| --- | ---: | ---: |
| Accuracy | 22.8% | 21.3% |
| MAE | 1.09 | 2.21 |
| RMSE | 1.42 | 4.12 |

因此近期集成展示应优先使用监督基线权重。当前项目内已有第一轮监督候选
`modules/object_counting/weights/object_detector_best.pth`，但默认配置仍解析
`modules/object_counting/weights/object_detector.pth`。两者尚未对齐，因此默认生产路径仍未落位；
直接按默认配置运行仍会明确失败。若要启用默认生产路径，应由队长完成候选权重的选择和复制/重命名。
第一轮 Accuracy 偏低；第二轮策略已实现，正式训练结果待回填。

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

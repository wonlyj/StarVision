# object_counting

> 负责人：队员D  
> 版本：0.1.0  
> 数据集：VRSBench、MME-RealWorld RS

## 功能

统计遥感图像中指定类别目标的数量，支持：

- `overall`：整图计数
- `regional`：按常见上下左右或中心区域过滤
- `with_reasoning`：保留推理计数接口；真实语义推理能力需要训练和评测验证

输入和输出严格遵守 `docs/schemas/object-counting.md`。模块继承
`BaseModule`，未覆写 `BaseModule.__call__`。

## 当前训练方案

模块采用轻量 YOLO-style 学生检测器 `TinyObjectDetector`，默认参数量低于
5M。第一阶段训练闭环已经支持：

1. VRSBench 人工框监督训练。
2. teacher pseudo manifest 蒸馏训练。
3. count consistency loss，用于让学生模型在目标数量上贴近人工/教师计数。
4. 训练后保存 `object_detector_best.pth` 与 `object_detector_last.pth`。
5. VRSBench validation 上计算 Accuracy、MAE、RMSE、Precision、Recall。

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

因此近期集成展示应优先使用监督基线权重。当前项目内
`modules/object_counting/weights/` 尚未放入生产权重，按默认配置运行生产模式会明确失败。
若要启用默认生产路径，应由队长复制/重命名候选权重为
`modules/object_counting/weights/object_detector.pth`。第一轮 Accuracy 偏低，后续必须进入第二轮
改进，具体方向由队长和模块负责人后续确定。

## 数据准备

生成 VRSBench detection manifest：

```powershell
& 'D:\anaconda3\envs\starvision\python.exe' `
  modules/object_counting/scripts/prepare_data.py `
  --data-root datasets/VRSBench
```

可选：使用 Ultralytics OBB 教师生成伪标签。该依赖只在显式启用时需要安装：

```powershell
& 'D:\anaconda3\envs\starvision\python.exe' `
  modules/object_counting/scripts/prepare_data.py `
  --data-root datasets/VRSBench `
  --teacher-backend ultralytics_obb `
  --teacher-checkpoint path/to/teacher.pt
```

伪标签默认输出到：

```text
modules/object_counting/outputs/teacher_pseudo_labels/train_ultralytics_obb.jsonl
```

## 训练

小样本 smoke 训练：

```powershell
& 'D:\anaconda3\envs\starvision\python.exe' `
  modules/object_counting/scripts/train.py `
  --max-train-samples 16 `
  --max-val-samples 8 `
  --epochs 1 `
  --batch-size 4 `
  --num-workers 0
```

监督基线训练：

```powershell
& 'D:\anaconda3\envs\starvision\python.exe' `
  modules/object_counting/scripts/train.py `
  --data-root datasets/VRSBench
```

蒸馏训练：

```powershell
& 'D:\anaconda3\envs\starvision\python.exe' `
  modules/object_counting/scripts/train.py `
  --data-root datasets/VRSBench `
  --teacher-pseudo-manifest `
  modules/object_counting/outputs/teacher_pseudo_labels/train_ultralytics_obb.jsonl `
  --distill-weight 0.5 `
  --count-loss-weight 0.2
```

## 评估

```powershell
& 'D:\anaconda3\envs\starvision\python.exe' `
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
& 'D:\anaconda3\envs\starvision\python.exe' -m pytest `
  modules/object_counting/tests -v --import-mode=importlib

& 'D:\anaconda3\envs\starvision\python.exe' scripts/accept_module.py `
  --module object_counting

& 'D:\anaconda3\envs\starvision\python.exe' scripts/accept_module.py `
  --module object_counting --smoke --mock `
  --input '{"image":"modules/object_counting/tests/fixtures/scene.png","object_type":"building"}'
```

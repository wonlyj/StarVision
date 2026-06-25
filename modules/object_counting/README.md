# object_counting

> 负责人：队员D  
> 版本：0.1.0  
> 数据集：VRSBench、MME-RealWorld RS

## 功能

统计遥感图像中指定类别目标的数量，支持：

- `overall`：整图计数
- `regional`：按常见上下左右或中心区域过滤
- `with_reasoning`：保留推理计数接口；真实语义推理能力需要后续训练验证

输入和输出严格遵守
`docs/schemas/object-counting.md`。模块继承 `BaseModule`，未覆写
`BaseModule.__call__`。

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
    "image": "path/to/image.png",
    "object_type": "ship",
})
```

Mock 检测框固定、结果可复现，只用于验证注册、预处理、推理、后处理和
Schema 闭环，不代表模型精度。

## 生产模式

默认权重路径：

```text
modules/object_counting/weights/object_detector.pth
```

生产模式缺少权重时会在实例化阶段明确失败，不会回退到随机模型。当前骨架支持加载
安全的 PyTorch state-dict 检查点；检查点可包含：

- `state_dict` 或 `model_state_dict`
- `class_names`
- `model_config.width`

## 验证

```powershell
& 'D:\anaconda3\envs\starvision\python.exe' -m pytest `
  modules/object_counting/tests -v --import-mode=importlib

& 'D:\anaconda3\envs\starvision\python.exe' scripts/accept_module.py `
  --module object_counting

& 'D:\anaconda3\envs\starvision\python.exe' scripts/accept_module.py `
  --module object_counting --smoke --mock `
  --input '{"image":"path/to/image.png","object_type":"ship"}'
```

训练和评测脚本当前提供统一入口要求的 `main(argv=None) -> int` 与
`--dry-run`。真实训练和指标计算将在检测器及数据转换方案确定后接入。

# visual_grounding

> 负责人：队员D  
> 版本：0.1.0  
> 数据集：VRSBench Referring

## 功能

根据自然语言指代描述定位遥感图像中的目标，输出归一化边界框。输入和输出严格遵守
`docs/schemas/visual-grounding.md`。

模块由两部分组成：

1. `shared.vision_encoder.SharedVisionEncoder` 提供共享视觉特征。
2. 本模块的轻量 `GroundingHead` 完成文本融合、边界框回归、IoU 置信度和唯一性预测。

模块不会自行加载第二份 MLLM，也不会导入调度中心。

## Mock 联调

```python
from modules.visual_grounding import VisualGroundingModule

module = VisualGroundingModule({
    "device": "cpu",
    "precision": "fp32",
    "mock_mode": True,
})
result = module({
    "image": "path/to/image.png",
    "referring_expression": "左侧的桥梁",
})
```

Mock 输出确定且 CPU 可运行，仅用于验证接口和 Schema，不代表定位精度。

## 生产模式

默认 Grounding Head 权重位置：

```text
modules/visual_grounding/weights/grounding_head.pth
```

生产模式要求：

- Grounding Head 检查点存在；
- `shared/vision_encoder.py` 提供可运行的 `encode()`；
- 共享编码器返回包含 `features` 的字典；
- 特征末维与 `visual_feature_dim` 一致。

任一条件不满足都会明确失败，不会退回随机模型或 mock。

## 数据注意事项

VRSBench 的部分 OBB 坐标超过 `[0, 1]`。工具函数
`oriented_corners_to_horizontal()` 会先转换为 HBB，再裁剪并拒绝退化框。

## 验证

```powershell
& 'D:\anaconda3\envs\starvision\python.exe' -m pytest `
  modules/visual_grounding/tests -v --import-mode=importlib

& 'D:\anaconda3\envs\starvision\python.exe' scripts/accept_module.py `
  --module visual_grounding
```

训练和评测脚本已提供 `main(argv=None) -> int` 与 `--dry-run`。真实训练需等待共享视觉
编码器的训练期接口稳定后接入。

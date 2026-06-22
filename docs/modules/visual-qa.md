# 视觉问答模块 — 详细设计

> **模块名**: `visual_qa`  
> **负责人**: 队员C  
> **核心数据集**: VRSBench VQA + MME-RealWorld RS  
> **主要指标**: Accuracy (10类分项 + 整体)

---

## 1. 模块概览

| 属性 | 值 |
|------|-----|
| **功能** | 回答关于遥感图像的自然语言问题 |
| **输入** | 图像 + 自然语言问题 |
| **输出** | 答案文本（单词或短语） |
| **问题类型** | 10类：类别、存在性、数量、颜色、形状、大小、位置、方向、场景、推理 |
| **训练数据** | VRSBench VQA (123,221 QA) + MME-RealWorld RS (3,738 QA) |
| **目标 Accuracy** | > 80% (整体) |

---

## 2. 接口定义

```python
class VisualQAModule(BaseModule):
    module_name = "visual_qa"
    description = (
        "Answer natural language questions about remote sensing images. "
        "Supports 10 question types including object category, presence, "
        "quantity, color, shape, size, position, direction, scene, and reasoning."
    )
    version = "0.1.0"

    input_schema = {
        "type": "object",
        "required": ["image", "question"],
        "properties": {
            "image": {"type": "string", "description": "Path to the remote sensing image"},
            "question": {"type": "string", "description": "Natural language question"},
            "question_type": {
                "type": "string",
                "enum": [
                    "object_category", "presence", "quantity",
                    "color", "shape", "size", "position",
                    "direction", "scene", "reasoning"
                ],
                "description": "Optional: helps model select reasoning strategy"
            },
            "language": {
                "type": "string",
                "enum": ["en", "zh"],
                "default": "zh"
            }
        }
    }

    output_schema = {
        "type": "object",
        "required": ["status", "answer", "question_type"],
        "properties": {
            "status": {"type": "string"},
            "answer": {"type": "string", "description": "Answer text"},
            "question_type": {
                "type": "string",
                "enum": [
                    "object_category", "presence", "quantity",
                    "color", "shape", "size", "position",
                    "direction", "scene", "reasoning"
                ]
            },
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "refusal": {
                "type": "boolean",
                "description": "True if the model cannot answer (E option equivalent)"
            },
            "inference_time_ms": {"type": "number"}
        }
    }

    supported_datasets = ["VRSBench", "MME-RealWorld"]
    weight_files = {}  # 使用 MLLM
```

---

## 3. 问题类型详解

| 类型 | 说明 | MME-RealWorld 示例 | VRSBench 示例 |
|------|------|-------------------|---------------|
| `object_category` | 识别物体类别 | "What is the object in the red circle?" | "图像中的交通工具是什么类型？" |
| `presence` | 判断物体是否存在 | "Is there a ship in this image?" | "图像中是否有飞机？" |
| `quantity` | 统计物体数量 | "How many vehicles are visible?" | "图中有几艘船？" |
| `color` | 识别物体颜色 | "What color is the building?" | "那辆汽车是什么颜色？" |
| `shape` | 识别物体形状 | "What shape is the playground?" | "该建筑物屋顶是什么形状？" |
| `size` | 判断物体大小 | "Is the aircraft large or small?" | "那个运动场大约多大？" |
| `position` | 判断物体位置 | "Where is the tennis court located?" | "停车场在图像的哪个方位？" |
| `direction` | 判断方向 | "Which direction is the ship heading?" | "河流流向哪个方向？" |
| `scene` | 识别场景类型 | "What type of scene is this?" | "这张图像属于什么场景？" |
| `reasoning` | 推理分析 | "Why is this area suitable for a port?" | "为什么这里适合建造机场？" |

---

## 4. VQA 特有机制

### Refusal 机制（拒答）

`refusal` 字段对应 MME-RealWorld 的 **E 选项**机制。当模型无法在图像中找到相关信息时应诚实拒答，而非猜测。

```python
# 使用示例
result = vqa_module({
    "image": "port_scene.png",
    "question": "图中有几架飞机？"
})

if result["refusal"]:
    # 模型拒答：图像中没有飞机
    return "无法回答：图像中未检测到飞机。"
else:
    return result["answer"]  # "0"
```

---

## 5. 评测指标

| 指标 | 说明 | 目标值 |
|------|------|--------|
| Overall Accuracy | 整体正确率 | > 80% |
| Category Accuracy | 存在性/计数类 | > 85% |
| Color Accuracy | 颜色类 | > 75% |
| Position Accuracy | 位置/方向类 | > 70% |
| Reasoning Accuracy | 推理类 | > 65% |
| Refusal Rate | 合理拒答率 | > 90% |

---

> **相关文档**:
> - [视觉问答 JSON Schema](../schemas/visual-qa.md)
> - [接口规范](../interface-spec.md)
> - [基础 MLLM 选型与教师模型报告](../../基础MLLM选型与教师模型研究报告.html) — GeoPix 数据增强参考
- [训练指南](../training-guide.md) — 8-bit QLoRA 训练环境、代码、调试

# 图像描述模块 — JSON Schema

> **模块名**: `image_captioning`  
> **负责人**: 队员C  
> **训练数据集**: VRSBench  
> **评测指标**: BLEU-4, METEOR, ROUGE_L, CIDEr, CHAIR  

---

## 功能描述

输入单张遥感图像，输出3-7句详细描述文本。覆盖物体类型、数量、颜色、大小、位置和场景特征。复用 MLLM 调度中心的视觉理解和文本生成能力。

---

## 输入 Schema

```json
{
  "type": "object",
  "required": ["image"],
  "properties": {
    "image": {"type": "string", "description": "遥感图像路径"},
    "language": {
      "type": "string",
      "enum": ["zh", "en"],
      "default": "zh"
    },
    "style": {
      "type": "string",
      "enum": ["detailed", "concise", "bullet_points"],
      "default": "detailed"
    }
  }
}
```

---

## 输出 Schema

```json
{
  "type": "object",
  "required": ["status", "caption"],
  "properties": {
    "status": {"type": "string", "enum": ["success", "error"]},
    "module": {"type": "string"},
    "module_version": {"type": "string"},
    "inference_time_ms": {"type": "number"},
    "caption": {"type": "string", "minLength": 1},
    "language": {"type": "string", "enum": ["zh", "en"]},
    "word_count": {"type": "integer"},
    "style": {"type": "string"},
    "error": {"type": "string"},
    "error_type": {"type": "string"}
  }
}
```

---

## Schema 使用说明

### 必填输入字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `image` | string | 遥感图像路径 |

### 输出风格选项

| style | 说明 |
|-------|------|
| `detailed` | 详细描述（3-7句，目标50词以上） |
| `concise` | 简洁描述（1-2句） |
| `bullet_points` | 要点列表格式 |

### 核心输出字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `caption` | string | 图像描述文本 |
| `language` | string | 输出语言 |
| `word_count` | integer | 描述词数 |

---

> **相关文档**:
> - [接口规范](../interface-spec.md)
> - [图像描述模块详细设计](../modules/image-captioning.md)

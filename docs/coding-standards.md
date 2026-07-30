# 编码规范 — 命名、代码风格、测试与 Git

> **版本**: v1.1
> **适用范围**: 所有队员及编程Agent  

---

## 1. 命名规范

### 1.1 模块命名

```
规则: 全部小写字母，单词间用下划线分隔
格式: <任务类型>_<可选子类型>

✅ 正确:
  change_detection      change_captioning      image_captioning
  visual_qa             visual_grounding       object_counting

❌ 错误:
  ChangeDetection       (大写)
  change-detection      (短横线)
  cd                    (缩写不明确)
  detection             (不含任务类型)
```

### 1.2 类命名

```python
规则: PascalCase，与 module_name 对应

module_name → 类名
change_detection  → ChangeDetectionModule
image_captioning  → ImageCaptioningModule
visual_qa         → VisualQAModule
```

### 1.3 文件命名

```
规则: 全部小写字母，单词间用下划线分隔

✅ src/module.py       (模块主类)
✅ src/model.py        (模型定义)
✅ src/utils.py        (工具函数)
✅ tests/test_module.py
✅ scripts/train.py

❌ src/Module.py
❌ src/myModule.py
```

### 1.4 变量命名

```python
规则: snake_case

✅ change_mask        ✅ image_path        ✅ detection_result
✅ model_config       ✅ inference_time    ✅ confidence_threshold

❌ changeMask         ❌ ImagePath         ❌ DetectionResult
```

---

## 2. 代码规范

### 2.1 Python 版本

```
最低版本: Python 3.10
推荐版本: Python 3.11
```

### 2.2 类型注解

所有公开方法必须包含类型注解：

```python
# ✅ 正确
def preprocess(self, inputs: Dict[str, Any]) -> torch.Tensor:
    ...

# ❌ 错误
def preprocess(self, inputs):
    ...
```

### 2.3 导入顺序

```python
# 1. 标准库
import os
import json
from typing import Dict, Any, Optional, List

# 2. 第三方库
import torch
import numpy as np
from PIL import Image

# 3. 项目内部
from modules.base_module import BaseModule
from shared.vision_encoder import SharedVisionEncoder
```

### 2.4 日志

使用模块级 logger，不要用 print：

```python
import logging
logger = logging.getLogger(__name__)

# ✅
logger.info(f"Processing image: {path}")
logger.error(f"Model loading failed: {e}")

# ❌
print(f"Processing image: {path}")
```

### 2.5 路径处理

使用 pathlib，不用字符串拼接：

```python
# ✅
from pathlib import Path
weights_dir = Path(__file__).parent.parent / "weights"
model_path = weights_dir / "detector.pth"

# ❌
model_path = "../weights/detector.pth"
```

### 2.6 文档字符串

每个公开方法和类必须有 docstring：

```python
def preprocess(self, inputs: Dict[str, Any]) -> torch.Tensor:
    """
    Preprocess raw inputs into model-ready tensors.

    Steps:
      1. Load images from paths
      2. Resize to target size
      3. Normalize pixel values to [0, 1]
      4. Convert to tensor (C, H, W)

    Args:
        inputs: Dict with keys:
            - image_t1 (str): Path to first temporal image
            - image_t2 (str): Path to second temporal image

    Returns:
        torch.Tensor of shape (2, 3, H, W)

    Raises:
        FileNotFoundError: If image paths are invalid
        ValueError: If images have different dimensions
    """
    ...
```

---

## 3. 测试规范

### 3.1 每个模块必须包含的测试

| 测试类型 | 文件名 | 必须包含 |
|---------|--------|---------|
| 单元测试 | `tests/test_module.py` | ✅ 必须 |
| 输入验证测试 | `tests/test_input_validation.py` | ✅ 必须 |
| Schema 合规测试 | `tests/test_schema_compliance.py` | ✅ 必须 |
| 集成测试 | `tests/test_integration.py` | 推荐 |

### 3.2 最小测试覆盖

```python
# modules/<your_module>/tests/test_module.py

import pytest
import sys
from pathlib import Path

# 确保能导入项目模块
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from modules.your_module.src.module import YourModule

class TestYourModule:

    def test_module_instantiation(self):
        """模块能否正常实例化"""
        module = YourModule({"device": "cpu", "precision": "fp32"})
        assert module.module_name == "your_module"
        assert module.version == "0.1.0"

    def test_input_validation_missing_required(self):
        """缺少必填字段时是否正确报错"""
        module = YourModule({"device": "cpu"})
        result = module({})  # 空输入
        assert result["status"] == "error"

    def test_output_format(self):
        """输出格式是否符合规范"""
        module = YourModule({"device": "cpu"})
        # 使用最小有效输入
        valid_inputs = {
            k: "test" for k in module.input_schema.get("required", [])
        }
        result = module(valid_inputs)
        # 无论成功还是失败，必须包含这些字段
        assert "status" in result
        assert "module" in result
        assert "module_version" in result
        assert "inference_time_ms" in result

    def test_error_output_format(self):
        """错误输出格式是否规范"""
        module = YourModule({"device": "cpu"})
        result = module({"invalid": "input"})
        if result["status"] == "error":
            assert "error" in result
            assert "error_type" in result
```

### 3.3 Schema 合规测试

```python
# modules/<your_module>/tests/test_schema_compliance.py

import jsonschema
import pytest

from modules.your_module.src.module import YourModule

class TestSchemaCompliance:

    def setup_method(self):
        self.module = YourModule({"device": "cpu"})

    def test_input_schema_is_valid_json_schema(self):
        """input_schema 是否为合法的 JSON Schema"""
        # 自引用验证
        jsonschema.Draft7Validator.check_schema(self.module.input_schema)

    def test_output_schema_is_valid_json_schema(self):
        """output_schema 是否为合法的 JSON Schema"""
        jsonschema.Draft7Validator.check_schema(self.module.output_schema)
```

---

## 4. Git 提交规范

### 4.1 分支命名

```
feat/<模块名>     # 新功能
fix/<模块名>      # Bug修复
docs/<主题>       # 文档
refactor/<模块名> # 重构
```

### 4.2 提交信息格式

```
<type>(<scope>): <简短描述>

<详细说明（可选）>

类型 (type):
  feat     新功能
  fix      Bug修复
  docs     文档
  style    代码格式
  refactor 重构
  test     测试
  chore    构建/工具

范围 (scope):
  orchestrator
  change_detection
  change_captioning
  image_captioning
  visual_qa
  visual_grounding
  object_counting
  shared
  configs
  docs

示例:
  ✅ feat(change_detection): implement TinyCD backbone with FPN neck
  ✅ fix(base_module): correct inference_time_ms calculation
  ✅ docs(readme): add installation guide for Windows
  ✅ test(visual_qa): add refusal mechanism test cases

  ❌ update code
  ❌ fix bug
  ❌ WIP
```

### 4.3 不得提交的内容

```
□ 模型权重文件（*.pth, *.bin, *.safetensors） — 普通 Git 不提交；最终发布介质由队长审批
□ 数据集文件（图片、标注）
□ 训练输出（outputs/, runs/）
□ __pycache__/、*.pyc
□ .env 文件（含密钥）
□ IDE 配置文件（.vscode/, .idea/）
□ 大于 10MB 的非权重文件（图片等）
```

---

> **相关文档**:
> - [接口规范 (BaseModule)](interface-spec.md)
> - [合规检查清单](compliance-checklist.md)
> - [各模块 JSON Schema](schemas/)

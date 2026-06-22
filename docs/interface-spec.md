# 接口规范 — BaseModule 基类与验证

> **版本**: v1.0  
> **维护人**: 队员A（架构负责人）  
> **适用范围**: 所有队员及编程Agent  
> **源文件**: `modules/base_module.py`

---

## 概述

本文档定义了"星瀚智算"系统中所有遥感任务模块必须遵守的**接口契约**。

每个模块必须继承 `BaseModule` 抽象基类并实现所有抽象方法。这是模块能接入调度中心的**唯一前提**。

---

## 约束效力等级

```
┌──────────────────────────────────────┐
│ 等级 1: 接口契约 (Interface Contract) │  ← 不可违反，违反则模块无法集成
│   - 输入/输出 JSON Schema             │
│   - BaseModule 抽象方法签名           │
│   - module_name 命名                 │
├──────────────────────────────────────┤
│ 等级 2: 编码规范 (Coding Standard)    │  ← 强烈建议，违反需有合理理由
│   - 代码风格                          │
│   - 文件组织                          │
│   - 注释规范                          │
├──────────────────────────────────────┤
│ 等级 3: 最佳实践 (Best Practices)     │  ← 推荐但不强制
│   - 性能优化                          │
│   - 日志输出                          │
│   - 文档编写                          │
└──────────────────────────────────────┘
```

---

## 术语定义

| 术语 | 定义 |
|------|------|
| **模块** | 继承 `BaseModule` 的 Python 类，完成单一遥感解译任务 |
| **调度中心** | 基于 MLLM 的任务调度与编排系统，负责调用模块并整合结果 |
| **Tool Registry** | 模块注册中心，管理所有可用模块的发现与调用 |
| **队员A** | 架构负责人，负责调度中心 + 系统集成 |
| **队员B/C/D** | 模块开发者，各自负责2个特定遥感任务模块 |

---

## BaseModule 完整源代码

> ⚠️ **此代码是项目最重要的单个文件。修改它需要全体队员讨论并同意。**

文件位置: `modules/base_module.py`

```python
"""
星瀚智算 - 模块基类

此文件定义了所有遥感任务模块的统一接口契约。
任何模块都必须继承 BaseModule 并实现所有抽象方法。

⚠️ 修改此文件需要全体队员讨论并同意。
   版本变更必须遵循语义化版本规范 (SemVer)。
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
import time
import json
import logging

logger = logging.getLogger(__name__)

__version__ = "1.0.0"


class BaseModule(ABC):
    """
    所有遥感任务模块的抽象基类。

    子类必须定义的类属性:
      - module_name: str       模块唯一标识符
      - description: str       模块功能描述
      - version: str           语义化版本号
      - input_schema: Dict     输入 JSON Schema
      - output_schema: Dict    输出 JSON Schema
      - supported_datasets: List[str]  训练数据集
      - weight_files: Dict[str, str]   权重文件映射

    子类必须实现的方法:
      - _load_model()          加载模型权重
      - preprocess(inputs)      输入预处理
      - infer(processed)        核心推理
      - postprocess(raw, inputs) 输出后处理
    """

    # ═══════════════════════════════════════════════
    # 子类必须覆写的类属性
    # ═══════════════════════════════════════════════

    module_name: str = "base_module"
    """模块唯一标识符，全小写，下划线分隔，如 'change_detection'"""

    description: str = ""
    """模块功能的一句话描述。会被 MLLM 调度中心读取以理解模块用途。"""

    version: str = "0.1.0"
    """语义化版本号 (SemVer): MAJOR.MINOR.PATCH"""

    input_schema: Dict[str, Any] = {}
    """
    输入 JSON Schema (JSON Schema Draft-07 格式)。

    必须定义:
      - type: "object"
      - required: [...]   列出所有必填字段
      - properties: {...}  每个字段的类型和描述
    """

    output_schema: Dict[str, Any] = {}
    """
    输出 JSON Schema (JSON Schema Draft-07 格式)。

    除模块特有字段外，所有模块的输出必须包含:
      - status: "success" | "error"
      - module: self.module_name
      - module_version: self.version
      - inference_time_ms: float
    """

    supported_datasets: List[str] = []
    """本模块训练所使用的数据集列表，如 ['LEVIR-MCI']"""

    weight_files: Dict[str, str] = {}
    """模块所需的权重文件映射，如 {'detector': 'weights/detector.pth'}"""

    # ═══════════════════════════════════════════════
    # 初始化
    # ═══════════════════════════════════════════════

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.device = self.config.get("device", "cuda:0")
        self.precision = self.config.get("precision", "fp16")
        logger.info(f"[{self.module_name}] Initializing v{self.version}...")
        self.model = self._load_model()
        logger.info(f"[{self.module_name}] Ready.")

    # ═══════════════════════════════════════════════
    # 子类必须实现的抽象方法
    # ═══════════════════════════════════════════════

    @abstractmethod
    def _load_model(self):
        """加载模型权重到 self.device。返回模型对象。"""
        ...

    @abstractmethod
    def preprocess(self, inputs: Dict[str, Any]) -> Any:
        """
        预处理：将原始输入转换为模型可接受的张量格式。

        Args:
            inputs: 原始输入字典（符合 input_schema）

        Returns:
            模型输入张量或张量字典
        """
        ...

    @abstractmethod
    def infer(self, processed_inputs: Any) -> Any:
        """
        核心推理：模型前向传播。不含预处理/后处理。

        Args:
            processed_inputs: preprocess() 的输出

        Returns:
            模型原始输出（logits, boxes, embeddings等）
        """
        ...

    @abstractmethod
    def postprocess(self, raw_outputs: Any, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        后处理：将模型原始输出转换为符合 output_schema 的字典。

        Args:
            raw_outputs: infer() 的输出
            inputs: 原始输入（可能需要用于坐标还原等）

        Returns:
            符合 output_schema 的标准化输出字典
        """
        ...

    # ═══════════════════════════════════════════════
    # 统一调用入口（子类不应覆写）
    # ═══════════════════════════════════════════════

    def __call__(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        统一调用入口。

        此方法提供:
          - 输入验证
          - 耗时统计
          - 异常捕获和标准化错误输出

        子类不应覆写此方法。
        """
        start_time = time.time()

        # 1. 输入验证
        self._validate_inputs(inputs)

        try:
            # 2. 预处理 → 推理 → 后处理
            processed = self.preprocess(inputs)
            raw_outputs = self.infer(processed)
            result = self.postprocess(raw_outputs, inputs)

            # 3. 注入元信息
            result["status"] = "success"
            result["module"] = self.module_name
            result["module_version"] = self.version
            result["inference_time_ms"] = round(
                (time.time() - start_time) * 1000, 2
            )

            logger.info(
                f"[{self.module_name}] Done in {result['inference_time_ms']}ms"
            )
            return result

        except Exception as e:
            logger.error(f"[{self.module_name}] {type(e).__name__}: {e}")
            return {
                "status": "error",
                "module": self.module_name,
                "module_version": self.version,
                "error": str(e),
                "error_type": type(e).__name__,
                "inference_time_ms": round(
                    (time.time() - start_time) * 1000, 2
                ),
            }

    # ═══════════════════════════════════════════════
    # 辅助方法
    # ═══════════════════════════════════════════════

    def _validate_inputs(self, inputs: Dict[str, Any]) -> None:
        """验证输入是否符合 input_schema 的 required 字段"""
        required = self.input_schema.get("required", [])
        for field in required:
            if field not in inputs:
                raise ValueError(
                    f"[{self.module_name}] Missing required input: '{field}'. "
                    f"Required: {required}"
                )

    def get_capability_description(self) -> str:
        """返回供 MLLM 调度中心阅读的模块能力描述"""
        return json.dumps({
            "tool_name": self.module_name,
            "version": self.version,
            "description": self.description,
            "input_schema": self.input_schema,
            "output_schema": self.output_schema,
            "supported_datasets": self.supported_datasets,
        }, indent=2, ensure_ascii=False)
```

---

## 模块统一输出格式

所有模块的 `__call__` 返回的 Dict 必须包含以下字段：

### 成功时

```python
{
    "status": "success",          # 必填
    "module": str,                # 必填，模块名
    "module_version": str,        # 必填
    "inference_time_ms": float,   # 必填
    # ... 模块特有字段 ...
}
```

### 异常时

```python
{
    "status": "error",
    "module": str,
    "module_version": str,
    "error": str,                 # 错误描述
    "error_type": str,            # 异常类名
    "inference_time_ms": float,
}
```

---

## 模块合规验证脚本

每个队员在提交模块代码前，运行以下验证：

```python
# 验证脚本：validate_module.py
# 用法：python validate_module.py --module change_detection

import sys
import importlib
import inspect
from modules.base_module import BaseModule

def validate_module(module_path: str) -> bool:
    """验证模块是否符合接口契约"""
    errors = []

    # 1. 导入模块
    try:
        module = importlib.import_module(module_path)
        # 找到继承 BaseModule 的类
        cls = None
        for name, obj in inspect.getmembers(module, inspect.isclass):
            if issubclass(obj, BaseModule) and obj is not BaseModule:
                cls = obj
                break
        if cls is None:
            errors.append("No class inheriting from BaseModule found")
            return False
    except Exception as e:
        errors.append(f"Import failed: {e}")
        return False

    # 2. 检查类属性
    for attr in ["module_name", "description", "version",
                  "input_schema", "output_schema",
                  "supported_datasets", "weight_files"]:
        if not hasattr(cls, attr):
            errors.append(f"Missing class attribute: {attr}")

    # 3. 检查 module_name 命名规范
    if cls.module_name:
        if not cls.module_name.islower() or "-" in cls.module_name:
            errors.append(
                f"module_name '{cls.module_name}' must be "
                f"lowercase with underscores"
            )

    # 4. 检查抽象方法是否实现
    for method in ["_load_model", "preprocess", "infer", "postprocess"]:
        m = getattr(cls, method, None)
        if m is None:
            errors.append(f"Missing method: {method}")
        elif getattr(m, "__isabstractmethod__", False):
            errors.append(f"Method {method} is still abstract")

    # 5. 检查 input_schema 是否包含 required 字段
    if cls.input_schema:
        if "type" not in cls.input_schema:
            errors.append("input_schema missing 'type'")
        if "required" not in cls.input_schema:
            errors.append("input_schema missing 'required'")

    # 6. 尝试实例化（空配置）
    try:
        instance = cls({})
        # 测试 __call__
        test_input = {k: "test" for k in cls.input_schema.get("required", [])}
        result = instance(test_input)
        if "status" not in result:
            errors.append("Output missing 'status' field")
        if "module" not in result:
            errors.append("Output missing 'module' field")
        if "inference_time_ms" not in result:
            errors.append("Output missing 'inference_time_ms' field")
    except Exception as e:
        errors.append(f"Instantiation/__call__ failed: {e}")

    # 报告
    if errors:
        print(f"❌ {cls.module_name} validation FAILED:")
        for err in errors:
            print(f"   - {err}")
        return False
    else:
        print(f"✅ {cls.module_name} (v{cls.version}) validation PASSED")
        return True

if __name__ == "__main__":
    module_path = sys.argv[2]  # python validate_module.py --module <path>
    validate_module(module_path)
```

---

## 修改本文件

修改本接口规范需满足：
1. 至少 2 名队员同意
2. 在修改 PR 中 @ 所有队员
3. 版本号按 SemVer 递增

---

> **相关文档**:
> - [编码规范](coding-standards.md)
> - [各模块 JSON Schema](schemas/)
> - [合规检查清单](compliance-checklist.md)

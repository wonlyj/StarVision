"""
工具注册中心 — Tool Registry

负责:
- 注册所有遥感任务模块
- 按名称查找模块
- 提供可用工具列表（供 MLLM 调度使用）
- 统一调用模块

队员A 负责维护。
"""

from typing import Dict, Type, Optional
from modules.base_module import BaseModule
import logging

logger = logging.getLogger(__name__)


class ToolRegistry:
    """
    工具注册中心。

    管理所有遥感任务模块的注册、发现与调用。
    """

    def __init__(self):
        self._tools: Dict[str, BaseModule] = {}

    def register(self, module: BaseModule) -> None:
        """
        注册一个模块。

        Args:
            module: 继承 BaseModule 的模块实例

        Raises:
            ValueError: 如果模块名称重复
        """
        name = module.module_name
        if name in self._tools:
            raise ValueError(f"Module '{name}' already registered!")
        self._tools[name] = module
        logger.info(f"[Registry] Registered: {name} (v{module.version})")

    def unregister(self, name: str) -> None:
        """注销一个模块"""
        if name in self._tools:
            del self._tools[name]
            logger.info(f"[Registry] Unregistered: {name}")

    def get(self, name: str) -> Optional[BaseModule]:
        """获取指定模块"""
        return self._tools.get(name)

    def list_tools(self) -> Dict[str, str]:
        """列出所有可用工具及其描述"""
        return {name: tool.description for name, tool in self._tools.items()}

    def get_tool_prompts(self) -> str:
        """
        生成所有工具的文本描述，嵌入 MLLM 的 System Prompt。
        MLLM 通过阅读此描述来了解可以调用哪些工具。
        """
        prompts = ["Available Tools:\n"]
        for name, tool in self._tools.items():
            prompts.append(f"--- {name} ---")
            prompts.append(tool.get_capability_description())
            prompts.append("")
        return "\n".join(prompts)

    def call(self, name: str, inputs: Dict) -> Dict:
        """
        调用指定模块。

        Args:
            name: 模块名称
            inputs: 输入字典

        Returns:
            模块输出字典

        Raises:
            KeyError: 模块不存在
        """
        if name not in self._tools:
            return {
                "status": "error",
                "error": f"Tool '{name}' not found. "
                         f"Available: {list(self._tools.keys())}",
            }
        return self._tools[name](inputs)


# ──── 全局单例 ────
_registry: Optional[ToolRegistry] = None


def get_registry() -> ToolRegistry:
    """获取全局工具注册中心单例"""
    global _registry
    if _registry is None:
        _registry = ToolRegistry()
    return _registry

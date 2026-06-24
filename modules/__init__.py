"""
modules/ — 任务模块注册

所有模块通过 Tool Registry 注册到调度中心。
各队员负责实现各自模块，队员A负责集成。
"""

from modules.base_module import BaseModule

# 队员B 的模块（待实现后取消注释）
# from modules.change_detection.src.module import ChangeDetectionModule
# from modules.change_captioning.src.module import ChangeCaptioningModule

# 队员C 的模块（待实现后取消注释）
# from modules.image_captioning.src.module import ImageCaptioningModule
# from modules.visual_qa.src.module import VisualQAModule

# 队员D 的模块（待实现后取消注释）
# from modules.visual_grounding.src.module import VisualGroundingModule
# from modules.object_counting.src.module import ObjectCountingModule

def register_all_modules(configs: dict = None):
    """
    注册所有任务模块到全局工具注册中心。

    在系统启动时调用一次。
    """
    from orchestrator.src.tool_registry import get_registry
    registry = get_registry()

    # ──── 队员B 的模块 ────
    # registry.register(ChangeDetectionModule(
    #     configs.get("change_detection", {})
    # ))
    # registry.register(ChangeCaptioningModule(
    #     configs.get("change_captioning", {})
    # ))

    # ──── 队员C 的模块 ────
    # registry.register(ImageCaptioningModule(
    #     configs.get("image_captioning", {})
    # ))
    # registry.register(VisualQAModule(
    #     configs.get("visual_qa", {})
    # ))

    # ──── 队员D 的模块 ────
    # registry.register(VisualGroundingModule(
    #     configs.get("visual_grounding", {})
    # ))
    # registry.register(ObjectCountingModule(
    #     configs.get("object_counting", {})
    # ))

    print(f"[System] Registered {len(registry._tools)} modules: "
          f"{list(registry._tools.keys())}")
    print("[System] (Module implementations pending — "
          "uncomment register_all_modules when ready)")


__all__ = ["BaseModule", "register_all_modules"]

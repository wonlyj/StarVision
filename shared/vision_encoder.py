"""
共享视觉编码器

多模块（变化检测、图像描述、VQA等）都需要从原始图像中提取视觉特征。
此模块提供统一接口，避免每个模块重复加载视觉 backbone。

推荐方案: 使用基础 MLLM（Qwen2-VL-2B）自带的 ViT-B/16 编码器，
不额外引入独立 encoder。此文件作为备用抽象层。

队员A 负责维护。
"""

from pathlib import Path
from typing import Dict, Optional, Union
import logging

logger = logging.getLogger(__name__)


class SharedVisionEncoder:
    """
    共享视觉编码器。
    加载一次，可被多个模块复用。

    当前设计: 使用 MLLM 自带的视觉编码器，此模块作为必要的抽象层存在。
    如后续需要独立 encoder（如 ConvNeXt-Tiny），在此实现。
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.model = None
        logger.info("[SharedVisionEncoder] Initialized (delegating to MLLM encoder)")

    def encode(self, image_path: str) -> Dict:
        """
        编码单张图像。

        Args:
            image_path: 图像路径

        Returns:
            {
                "features": ...,
                "grid_size": (h, w),
                "original_size": (H, W),
            }
        """
        # TODO: 队员A 实现 — 调用 MLLM 视觉编码器
        raise NotImplementedError("Delegate to MLLM vision encoder")

    def encode_pair(self, image_t1: str, image_t2: str) -> Dict:
        """
        编码双时相图像对（用于变化检测/描述）。

        Returns:
            {
                "features_t1": ...,
                "features_t2": ...,
                "diff_features": ...,
            }
        """
        raise NotImplementedError("Delegate to MLLM vision encoder")

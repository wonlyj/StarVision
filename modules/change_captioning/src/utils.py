"""Utility functions for change captioning."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List
import re

from PIL import Image


def reject_unknown_inputs(inputs: Dict[str, Any], schema: Dict[str, Any]) -> None:
    """Reject undeclared input fields according to the module schema."""
    allowed = set(schema.get("properties", {}))
    unexpected = sorted(set(inputs) - allowed)
    if unexpected:
        raise ValueError(
            "Unexpected input field(s): " + ", ".join(unexpected)
        )


def resolve_language(inputs: Dict[str, Any], default: str = "zh") -> str:
    """Return a validated output language."""
    language = inputs.get("language", default)
    if language not in {"zh", "en"}:
        raise ValueError("language must be one of: zh, en")
    return str(language)


def resolve_detailed(inputs: Dict[str, Any], default: bool = True) -> bool:
    """Return a validated detail flag."""
    value = inputs.get("detailed", default)
    if not isinstance(value, bool):
        raise ValueError("detailed must be a boolean")
    return value


def load_rgb_images(inputs: Dict[str, Any]) -> List[Image.Image]:
    """Load the two temporal images as RGB PIL images."""
    return [
        load_rgb_image(inputs["image_t1"], "image_t1"),
        load_rgb_image(inputs["image_t2"], "image_t2"),
    ]


def load_rgb_image(path_value: Any, field_name: str) -> Image.Image:
    """Load one image from a schema-declared path."""
    if not isinstance(path_value, str) or not path_value:
        raise ValueError(f"{field_name} must be a non-empty string path")
    path = Path(path_value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{field_name} image not found: {path}")
    with Image.open(path) as image:
        return image.convert("RGB").copy()


def build_prompt(language: str, detailed: bool) -> str:
    """Build the dual-image change-captioning instruction."""
    if language == "en":
        if detailed:
            return (
                "Describe the land-cover changes between these two remote "
                "sensing images in one to three sentences."
            )
        return "Briefly describe what changed between these two images."
    if detailed:
        return "请用一到三句话详细描述这两张遥感图像之间的地表变化。"
    return "请简要描述这两张遥感图像之间发生了什么变化。"


def count_words(caption: str, language: str) -> int:
    """Count words for English and non-space characters for Chinese."""
    if language == "en":
        return len(re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)?", caption))
    return len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]+", caption))


def extract_caption(raw_outputs: Any, processor: Any = None) -> str:
    """Decode model outputs into a non-empty caption string."""
    if isinstance(raw_outputs, str):
        caption = raw_outputs
    elif (
        isinstance(raw_outputs, list)
        and raw_outputs
        and isinstance(raw_outputs[0], str)
    ):
        caption = raw_outputs[0]
    elif processor is not None and hasattr(processor, "decode"):
        first = raw_outputs[0] if isinstance(raw_outputs, list) else raw_outputs
        caption = processor.decode(first, skip_special_tokens=True)
    else:
        caption = str(raw_outputs)

    caption = " ".join(str(caption).split())
    if not caption:
        raise ValueError("Generated caption is empty")
    return caption

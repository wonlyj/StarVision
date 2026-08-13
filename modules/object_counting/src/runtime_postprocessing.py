"""Deployment-only filters layered after the frozen detector decoder."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence

import numpy as np
from PIL import Image, ImageOps


SUPPORTED_COLOR_FILTERS = (
    "red", "white", "blue", "black", "yellow", "green", "gray", "silver"
)


def suppress_nested_detections(
    detections: Iterable[Dict[str, Any]],
    *,
    containment_threshold: float = 0.8,
) -> list[Dict[str, Any]]:
    """Remove lower-confidence boxes mostly contained by a kept box."""
    ordered = sorted(
        detections,
        key=lambda item: float(item["confidence"]),
        reverse=True,
    )
    kept: list[Dict[str, Any]] = []
    for candidate in ordered:
        if all(
            _bbox_containment(candidate["bbox"], item["bbox"])
            < containment_threshold
            for item in kept
        ):
            kept.append(candidate)
    return kept


def filter_detections_by_color(
    detections: Iterable[Dict[str, Any]],
    image_path: str,
    color: str,
    *,
    min_fraction: float = 0.2,
) -> list[Dict[str, Any]]:
    """Keep detections whose central crop contains the requested color."""
    normalized = str(color).strip().lower()
    if normalized not in SUPPORTED_COLOR_FILTERS:
        raise ValueError(f"Unsupported color filter '{color}'")
    if not 0.0 <= min_fraction <= 1.0:
        raise ValueError("min_fraction must be in [0, 1]")
    with Image.open(Path(image_path).expanduser()) as source:
        image = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
    height, width = image.shape[:2]
    kept: list[Dict[str, Any]] = []
    for detection in detections:
        left, top, right, bottom = [float(v) for v in detection["bbox"]]
        inset_x = (right - left) * 0.15
        inset_y = (bottom - top) * 0.15
        x1 = max(0, min(width - 1, int((left + inset_x) * width)))
        y1 = max(0, min(height - 1, int((top + inset_y) * height)))
        x2 = max(x1 + 1, min(width, int(math.ceil((right - inset_x) * width))))
        y2 = max(y1 + 1, min(height, int(math.ceil((bottom - inset_y) * height))))
        crop = image[y1:y2, x1:x2]
        if crop.size and _color_fraction(crop, normalized) >= min_fraction:
            kept.append(detection)
    return kept


def _bbox_containment(first: Sequence[float], second: Sequence[float]) -> float:
    left = max(float(first[0]), float(second[0]))
    top = max(float(first[1]), float(second[1]))
    right = min(float(first[2]), float(second[2]))
    bottom = min(float(first[3]), float(second[3]))
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, float(first[2]) - float(first[0])) * max(
        0.0, float(first[3]) - float(first[1])
    )
    second_area = max(0.0, float(second[2]) - float(second[0])) * max(
        0.0, float(second[3]) - float(second[1])
    )
    smaller = min(first_area, second_area)
    return intersection / smaller if smaller > 0 else 0.0


def _color_fraction(rgb: np.ndarray, color: str) -> float:
    values = rgb.astype(np.float32)
    red, green, blue = values[..., 0], values[..., 1], values[..., 2]
    maximum = values.max(axis=2)
    minimum = values.min(axis=2)
    chroma = maximum - minimum
    if color == "red":
        selected = (red >= 90) & (red >= green * 1.25) & (red >= blue * 1.25)
    elif color == "blue":
        selected = (blue >= 80) & (blue >= red * 1.2) & (blue >= green * 1.15)
    elif color == "green":
        selected = (green >= 70) & (green >= red * 1.15) & (green >= blue * 1.15)
    elif color == "yellow":
        selected = (red >= 120) & (green >= 100) & (blue <= minimum + 35)
    elif color == "white":
        selected = (minimum >= 165) & (chroma <= 45)
    elif color == "black":
        selected = maximum <= 70
    elif color == "gray":
        selected = (maximum >= 65) & (maximum <= 185) & (chroma <= 30)
    else:  # silver
        selected = (maximum >= 130) & (minimum <= 235) & (chroma <= 40)
    return float(selected.mean())

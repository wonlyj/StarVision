"""Browser-safe PNG visualization helpers for normalized detections."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image, ImageDraw, ImageOps


def render_bounding_boxes_png_base64(
    image_path: str,
    boxes: Iterable[Sequence[float]],
    *,
    labels: Iterable[str] | None = None,
    color: tuple[int, int, int] = (0, 255, 255),
) -> str:
    """Draw normalized horizontal boxes on a copy of the source image."""
    with Image.open(Path(image_path).expanduser()) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    width, height = image.size
    draw = ImageDraw.Draw(image)
    line_width = max(2, min(width, height) // 200)
    label_items = list(labels) if labels is not None else []
    for index, box in enumerate(boxes):
        if len(box) != 4:
            raise ValueError("Each visualization box must contain four values")
        left, top, right, bottom = [float(value) for value in box]
        xy = (
            round(max(0.0, min(1.0, left)) * (width - 1)),
            round(max(0.0, min(1.0, top)) * (height - 1)),
            round(max(0.0, min(1.0, right)) * (width - 1)),
            round(max(0.0, min(1.0, bottom)) * (height - 1)),
        )
        draw.rectangle(xy, outline=color, width=line_width)
        if index < len(label_items) and label_items[index]:
            label = str(label_items[index])
            text_box = draw.textbbox((xy[0], xy[1]), label)
            draw.rectangle(text_box, fill=color)
            draw.text((xy[0], xy[1]), label, fill=(0, 0, 0))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")

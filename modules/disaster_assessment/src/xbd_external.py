"""Evaluation-only xBD geometry and RSCC-compatible crop helpers."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


DAMAGE_SUBTYPE_TO_ID = {
    "no-damage": 1,
    "minor-damage": 2,
    "major-damage": 3,
    "destroyed": 4,
}
PART_BOXES = {
    "part1": (0, 0, 512, 512),
    "part2": (512, 0, 1024, 512),
    "part3": (0, 512, 512, 1024),
    "part4": (512, 512, 1024, 1024),
}

_COORDINATE_GROUP = re.compile(r"\(([^()]+)\)")


def parse_xbd_wkt(wkt: str) -> tuple[tuple[tuple[float, float], ...], ...]:
    """Parse the polygon rings used by xBD without adding a GIS dependency."""
    if not isinstance(wkt, str) or not wkt.strip():
        raise ValueError("xBD WKT must be non-empty text")
    text = wkt.strip()
    geometry_type = text.split("(", 1)[0].strip().upper()
    if geometry_type not in {"POLYGON", "MULTIPOLYGON"}:
        raise ValueError(f"unsupported xBD geometry type '{geometry_type}'")

    rings: list[tuple[tuple[float, float], ...]] = []
    for group in _COORDINATE_GROUP.findall(text):
        points: list[tuple[float, float]] = []
        for raw_point in group.split(","):
            values = raw_point.strip().split()
            if len(values) < 2:
                raise ValueError("xBD WKT coordinate requires x and y")
            try:
                point = (float(values[0]), float(values[1]))
            except ValueError as error:
                raise ValueError("xBD WKT coordinate is not numeric") from error
            if not all(math.isfinite(value) for value in point):
                raise ValueError("xBD WKT coordinates must be finite")
            points.append(point)
        if len(points) < 4 or len(set(points)) < 3:
            raise ValueError("xBD polygon ring requires at least three vertices")
        rings.append(tuple(points))
    if not rings:
        raise ValueError("xBD WKT contains no polygon ring")
    return tuple(rings)


def _feature_subtype(feature: Mapping[str, Any]) -> str:
    properties = feature.get("properties")
    if not isinstance(properties, Mapping):
        return "un-classified"
    return str(properties.get("subtype", "un-classified")).strip().lower()


def _feature_rings(
    feature: Mapping[str, Any], *, size: tuple[int, int]
) -> tuple[tuple[tuple[float, float], ...], ...]:
    wkt = feature.get("wkt")
    rings = parse_xbd_wkt(str(wkt) if wkt is not None else "")
    width, height = size
    normalized: list[tuple[tuple[float, float], ...]] = []
    tolerance = 1e-3
    for ring in rings:
        points: list[tuple[float, float]] = []
        for x, y in ring:
            if x < -tolerance or y < -tolerance or x > width + tolerance or y > height + tolerance:
                raise ValueError("xBD polygon coordinate is outside image bounds")
            points.append((min(max(x, 0.0), float(width)), min(max(y, 0.0), float(height))))
        normalized.append(tuple(points))
    return tuple(normalized)


def _draw_features(
    target: Image.Image,
    features: Sequence[Mapping[str, Any]],
    *,
    subtypes: set[str],
    value: int,
    size: tuple[int, int],
) -> None:
    draw = ImageDraw.Draw(target)
    for feature in features:
        if _feature_subtype(feature) not in subtypes:
            continue
        for ring in _feature_rings(feature, size=size):
            draw.polygon(ring, fill=int(value))


def rasterize_damage_mask(
    features: Sequence[Mapping[str, Any]],
    *,
    size: tuple[int, int],
    unknown_value: int = 255,
) -> np.ndarray:
    """Rasterize xBD building polygons into the frozen five-class label map."""
    width, height = size
    if width <= 0 or height <= 0:
        raise ValueError("xBD mask size must be positive")
    if isinstance(features, (str, bytes)) or not isinstance(features, Sequence):
        raise TypeError("xBD features must be a sequence")
    if isinstance(unknown_value, bool) or not 0 <= int(unknown_value) <= 255:
        raise ValueError("xBD unknown damage value must be an 8-bit index")
    target = Image.new("L", (width, height), 0)
    known = set(DAMAGE_SUBTYPE_TO_ID)
    unknown = {
        _feature_subtype(feature)
        for feature in features
        if _feature_subtype(feature) not in known
    }
    if unknown:
        _draw_features(
            target,
            features,
            subtypes=unknown,
            value=int(unknown_value),
            size=size,
        )
    for subtype, class_id in DAMAGE_SUBTYPE_TO_ID.items():
        _draw_features(
            target,
            features,
            subtypes={subtype},
            value=class_id,
            size=size,
        )
    return np.asarray(target, dtype=np.uint8)


def crop_rscc_parts(image: Image.Image) -> dict[str, Image.Image]:
    """Return the four fixed 512-pixel quadrants used by RSCC."""
    if image.size != (1024, 1024):
        raise ValueError("xBD source image must be exactly 1024x1024")
    return {part_id: image.crop(box) for part_id, box in PART_BOXES.items()}


__all__ = [
    "DAMAGE_SUBTYPE_TO_ID",
    "PART_BOXES",
    "crop_rscc_parts",
    "parse_xbd_wkt",
    "rasterize_damage_mask",
]

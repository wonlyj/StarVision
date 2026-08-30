"""Tests for evaluation-only xBD preparation primitives."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image


def _feature(subtype: str, wkt: str) -> dict[str, Any]:
    return {
        "properties": {"feature_type": "building", "subtype": subtype},
        "wkt": wkt,
    }


def test_rasterize_xbd_damage_uses_priority_and_ignore() -> None:
    from modules.disaster_assessment.src.xbd_external import rasterize_damage_mask

    features = [
        _feature("no-damage", "POLYGON ((0 0, 8 0, 8 8, 0 8, 0 0))"),
        _feature("destroyed", "POLYGON ((4 4, 12 4, 12 12, 4 12, 4 4))"),
        _feature(
            "un-classified",
            "POLYGON ((12 12, 15 12, 15 15, 12 15, 12 12))",
        ),
    ]

    mask = rasterize_damage_mask(features, size=(16, 16))

    assert mask.dtype == np.uint8
    assert mask[2, 2] == 1
    assert mask[6, 6] == 4
    assert mask[13, 13] == 255


def test_parse_xbd_wkt_supports_multipolygon() -> None:
    from modules.disaster_assessment.src.xbd_external import parse_xbd_wkt

    rings = parse_xbd_wkt(
        "MULTIPOLYGON (((0 0, 2 0, 2 2, 0 0)), "
        "((4 4, 6 4, 6 6, 4 4)))"
    )

    assert len(rings) == 2
    assert rings[0][0] == (0.0, 0.0)
    assert rings[1][1] == (6.0, 4.0)


def test_parse_xbd_wkt_rejects_non_finite_coordinates() -> None:
    import pytest

    from modules.disaster_assessment.src.xbd_external import parse_xbd_wkt

    with pytest.raises(ValueError, match="finite"):
        parse_xbd_wkt("POLYGON ((0 0, inf 0, 2 2, 0 0))")


def test_crop_rscc_parts_uses_author_quadrant_order() -> None:
    from modules.disaster_assessment.src.xbd_external import crop_rscc_parts

    image = Image.new("L", (1024, 1024), 0)
    pixels = image.load()
    pixels[10, 10] = 1
    pixels[700, 10] = 2
    pixels[10, 700] = 3
    pixels[700, 700] = 4

    parts = crop_rscc_parts(image)

    assert list(parts) == ["part1", "part2", "part3", "part4"]
    assert [parts[name].getpixel((10 if index % 2 == 0 else 188, 10 if index < 2 else 188)) for index, name in enumerate(parts)] == [1, 2, 3, 4]

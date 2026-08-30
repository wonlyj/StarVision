"""Tests for evaluation-only xBD preparation primitives."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _feature(subtype: str, wkt: str) -> dict[str, Any]:
    return {
        "properties": {"feature_type": "building", "subtype": subtype},
        "wkt": wkt,
    }


def _png_bytes(color: str) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (1024, 1024), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _add_bytes(archive: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    archive.addfile(info, io.BytesIO(payload))


def _build_archive_fixture(root: Path) -> Path:
    data = root / "data"
    data.mkdir(parents=True)
    pair = "mexico-earthquake_00000017"
    label = {
        "features": {
            "xy": [
                _feature(
                    "major-damage",
                    "POLYGON ((0 0, 32 0, 32 32, 0 32, 0 0))",
                ),
                _feature(
                    "un-classified",
                    "POLYGON ((40 40, 48 40, 48 48, 40 48, 40 40))",
                ),
            ]
        },
        "metadata": {
            "disaster": "mexico-earthquake",
            "disaster_type": "earthquake",
            "width": 1024,
            "height": 1024,
        },
    }
    with tarfile.open(
        data / "test_images_labels_targets.tar.gz", "w:gz"
    ) as archive:
        _add_bytes(
            archive,
            f"test/labels/{pair}_post_disaster.json",
            json.dumps(label).encode("utf-8"),
        )
        _add_bytes(
            archive,
            f"test/images/{pair}_pre_disaster.png",
            _png_bytes("navy"),
        )
        _add_bytes(
            archive,
            f"test/images/{pair}_post_disaster.png",
            _png_bytes("gray"),
        )
    with tarfile.open(
        data / "hold_images_labels_targets.tar.gz", "w:gz"
    ):
        pass
    return root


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


def test_prepare_xbd_external_emits_four_evaluation_only_parts(
    tmp_path: Path,
) -> None:
    from modules.disaster_assessment.scripts.prepare_xbd_external import (
        main as prepare_main,
    )

    archive_root = _build_archive_fixture(tmp_path / "archives")
    output = tmp_path / "prepared"

    assert prepare_main(
        ["--archive-root", str(archive_root), "--output-dir", str(output)]
    ) == 0

    audit = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    assert audit["allowed_events"] == {
        "mexico-earthquake": "earthquake",
        "midwest-flooding": "flood",
    }

    rows = [
        json.loads(line)
        for line in (output / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["part_id"] for row in rows] == [
        "part1",
        "part2",
        "part3",
        "part4",
    ]
    assert all(row["evaluation_only"] is True for row in rows)
    assert all(row["upstream_split"] == "test" for row in rows)
    assert all(not Path(row["image_t1"]).is_absolute() for row in rows)
    damage = np.asarray(Image.open(output / rows[0]["damage_mask"]))
    assert damage[4, 4] == 3
    assert set(np.unique(damage)) <= {0, 1, 2, 3, 4}

    from modules.disaster_assessment.scripts.official_test import (
        build_reference_document,
    )
    from modules.disaster_assessment.src.data import load_disaster_manifest

    records = load_disaster_manifest(output / "manifest.jsonl", root=output)
    references = build_reference_document(
        records,
        manifest_path=output / "manifest.jsonl",
    )
    assert len(references["samples"]) == 4
    assert references["samples"][0]["primary_hazard"] == "earthquake"

"""EBD-only source conversion tests."""

from pathlib import Path
import json

from PIL import Image

from modules.disaster_assessment.scripts.prepare_ebd_data import (
    build_ebd_records,
    build_safe_report_target,
    convert_ebd_dataset,
)


def _write_rgb(path: Path) -> None:
    Image.new("RGB", (2, 2), color=(1, 2, 3)).save(path)


def _write_mask(path: Path, values: list[int]) -> None:
    image = Image.new("L", (2, 2))
    image.putdata(values)
    image.save(path)


def test_build_ebd_records_supports_double_ebd_root(tmp_path: Path) -> None:
    event = tmp_path / "EBD" / "EBD" / "HURRICANE-IAN"
    images = event / "images"
    masks = event / "masks"
    images.mkdir(parents=True)
    masks.mkdir()
    _write_rgb(images / "sample_pre_disaster.png")
    _write_rgb(images / "sample_post_disaster.png")
    _write_mask(masks / "sample_pre_disaster.png", [0, 255, 0, 255])
    _write_mask(masks / "sample_post_disaster.png", [0, 1, 2, 4])

    records, audit = build_ebd_records(tmp_path, captions={})

    assert len(records) == 1
    assert records[0]["hazard_labels"] == ["storm"]
    assert records[0]["affected_mask"] is None
    assert records[0]["damage_mask"].endswith("sample_post_disaster.png")
    assert audit["invalid_post_masks"] == 0


def test_safe_target_quarantines_disaster_level_claim() -> None:
    target = build_safe_report_target("storm", {0: 4, 4: 2}, "Disaster level 4.")

    assert target.accepted is False
    assert target.reason == "forbidden_disaster_level_claim"
    assert "灾害等级" not in target.text


def test_safe_target_preserves_natural_english_caption() -> None:
    source = "Visible roof collapse and debris are present near the central building."

    target = build_safe_report_target("storm", {0: 4, 4: 2}, source)

    assert target.accepted is True
    assert target.text == source
    assert target.language == "en"
    assert len(target.source_sha256) == 64


def test_build_records_quarantines_unsafe_caption_and_uses_safe_target(
    tmp_path: Path,
) -> None:
    event = tmp_path / "HURRICANE-IAN"
    (event / "images").mkdir(parents=True)
    (event / "masks").mkdir()
    _write_rgb(event / "images" / "a_pre_disaster.png")
    _write_rgb(event / "images" / "a_post_disaster.png")
    _write_mask(event / "masks" / "a_post_disaster.png", [0, 1, 2, 4])

    records, audit = build_ebd_records(
        tmp_path,
        captions={"a": "Disaster level 4 confirmed."},
    )

    assert records[0]["captions"] == []
    assert audit["quarantined_captions"] == 1


def test_converter_writes_relative_manifest(tmp_path: Path) -> None:
    event = tmp_path / "source" / "HURRICANE-IAN"
    (event / "images").mkdir(parents=True)
    (event / "masks").mkdir()
    _write_rgb(event / "images" / "a_pre_disaster.png")
    _write_rgb(event / "images" / "a_post_disaster.png")
    _write_mask(event / "masks" / "a_post_disaster.png", [0, 1, 2, 4])
    result = convert_ebd_dataset(tmp_path / "source", tmp_path / "out")
    assert (result / "manifest.jsonl").is_file()
    row = json.loads((result / "manifest.jsonl").read_text(encoding="utf-8"))
    assert row["affected_mask"] is None
    assert row["split"] == "unassigned"
    assert not Path(row["image_t1"]).is_absolute()
    assert len(row["source_sha256"]) == 64

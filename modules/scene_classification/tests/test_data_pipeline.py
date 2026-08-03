from pathlib import Path

from PIL import Image

from modules.scene_classification.src.data import (
    build_nwpu_manifests,
    compute_split_counts,
    load_manifest,
)


def _build_tiny_nwpu(root: Path) -> None:
    for class_name, color in (("airport", (10, 20, 30)), ("forest", (30, 80, 20))):
        class_dir = root / class_name
        class_dir.mkdir(parents=True)
        for index in range(10):
            Image.new("RGB", (16, 16), color=color).save(
                class_dir / f"{class_name}_{index:03d}.jpg"
            )


def test_nwpu_manifest_is_stratified_deterministic_and_relative(tmp_path: Path) -> None:
    data_root = tmp_path / "NWPU-RESISC45"
    _build_tiny_nwpu(data_root)

    first = build_nwpu_manifests(
        data_root,
        tmp_path / "first",
        train_ratio=0.6,
        val_ratio=0.2,
        seed=17,
    )
    second = build_nwpu_manifests(
        data_root,
        tmp_path / "second",
        train_ratio=0.6,
        val_ratio=0.2,
        seed=17,
    )

    first_rows = {
        split: load_manifest(path) for split, path in first.items()
        if split in {"train", "val", "test"}
    }
    second_rows = {
        split: load_manifest(path) for split, path in second.items()
        if split in {"train", "val", "test"}
    }
    assert first_rows == second_rows
    assert {split: len(rows) for split, rows in first_rows.items()} == {
        "train": 12,
        "val": 4,
        "test": 4,
    }
    for split, rows in first_rows.items():
        assert {row["label"] for row in rows} == {"airport", "forest"}
        assert all(row["split"] == split for row in rows)
        assert all(not Path(row["image"]).is_absolute() for row in rows)


def test_nwpu_manifest_refuses_unbalanced_classes(tmp_path: Path) -> None:
    data_root = tmp_path / "NWPU-RESISC45"
    _build_tiny_nwpu(data_root)
    (data_root / "forest" / "forest_009.jpg").unlink()

    try:
        build_nwpu_manifests(data_root, tmp_path / "out")
    except ValueError as error:
        assert "balanced" in str(error).lower()
    else:
        raise AssertionError("unbalanced NWPU directory must be rejected")


def test_official_700_images_split_without_float_truncation() -> None:
    assert compute_split_counts(700, train_ratio=0.7, val_ratio=0.1) == (
        490,
        70,
        140,
    )

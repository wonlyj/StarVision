"""Data conversion and dataset tests for object counting."""

from __future__ import annotations

from pathlib import Path
import json

from PIL import Image

from modules.object_counting.src.data import (
    DetectionManifestDataset,
    convert_vrsbench_split,
    detection_collate_fn,
    load_manifest,
    merge_manifests,
)


def _make_fake_vrsbench(root: Path) -> None:
    for split in ("train", "val"):
        image_dir = root / f"Images_{split}"
        annotation_dir = root / f"Annotations_{split}"
        image_dir.mkdir(parents=True)
        annotation_dir.mkdir(parents=True)
        image_name = f"{split}_0001.png"
        Image.new("RGB", (64, 64), color=(20, 80, 120)).save(image_dir / image_name)
        annotation = {
            "image": image_name,
            "caption": "fake remote sensing image",
            "objects": [
                {
                    "obj_cls": "vehicle",
                    "obj_corner": [0.1, 0.1, 0.3, 0.1, 0.3, 0.3, 0.1, 0.3],
                    "flag": False,
                },
                {
                    "obj_cls": "ship",
                    "obj_coord": [0.55, 0.55, 1.2, 0.8],
                    "flag": False,
                },
                {
                    "obj_cls": "vehicle",
                    "obj_coord": [0.1, 0.1, 0.1, 0.1],
                    "flag": False,
                },
            ],
            "qa_pairs": [],
        }
        (annotation_dir / f"{split}_0001.json").write_text(
            json.dumps(annotation),
            encoding="utf-8",
        )


def test_convert_vrsbench_split_and_dataset(tmp_path: Path) -> None:
    dataset_root = tmp_path / "VRSBench"
    _make_fake_vrsbench(dataset_root)
    manifest = tmp_path / "manifest.jsonl"

    result = convert_vrsbench_split(
        dataset_root,
        "train",
        manifest,
        class_names=["vehicle", "ship"],
    )
    records = load_manifest(manifest)

    assert result["records"] == 1
    assert len(records) == 1
    assert records[0]["labels"] == [0, 1]
    assert records[0]["boxes"][1] == [0.55, 0.55, 1.0, 0.8]

    dataset = DetectionManifestDataset(
        records,
        dataset_root=dataset_root,
        input_size=[32, 32],
        class_names=["vehicle", "ship"],
    )
    sample = dataset[0]
    assert sample["image"].shape == (3, 32, 32)
    assert sample["target"]["boxes"].shape == (2, 4)

    batch = detection_collate_fn([sample])
    assert batch["images"].shape == (1, 3, 32, 32)
    assert len(batch["targets"]) == 1


def test_merge_teacher_manifest_marks_soft_labels(tmp_path: Path) -> None:
    hard_manifest = tmp_path / "hard.jsonl"
    teacher_manifest = tmp_path / "teacher.jsonl"
    hard_record = {
        "image": "Images_train/a.png",
        "boxes": [[0.1, 0.1, 0.2, 0.2]],
        "labels": [0],
        "scores": [1.0],
        "is_soft": False,
    }
    teacher_record = {
        "image": "Images_train/a.png",
        "boxes": [[0.3, 0.3, 0.4, 0.4]],
        "labels": [0],
        "scores": [0.8],
    }
    hard_manifest.write_text(json.dumps(hard_record) + "\n", encoding="utf-8")
    teacher_manifest.write_text(json.dumps(teacher_record) + "\n", encoding="utf-8")

    merged = merge_manifests(hard_manifest, teacher_manifest)

    assert len(merged) == 2
    assert merged[0]["is_soft"] is False
    assert merged[1]["is_soft"] is True

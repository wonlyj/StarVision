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


def _make_nested_empty_vrsbench(root: Path) -> None:
    image_dir = root / "Images_train" / "Images_train"
    annotation_dir = root / "Annotations_train" / "Annotations_train"
    image_dir.mkdir(parents=True)
    annotation_dir.mkdir(parents=True)
    Image.new("RGB", (32, 32), color=(80, 80, 80)).save(image_dir / "empty.png")
    annotation = {
        "image": "empty.png",
        "caption": "empty image for robust collate",
        "objects": [
            {
                "obj_cls": "vehicle",
                "obj_coord": [0.1, 0.1, 0.2, 0.2],
                "flag": True,
            }
        ],
        "qa_pairs": [],
    }
    (annotation_dir / "empty.json").write_text(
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
    assert sample["image"].is_contiguous()
    assert sample["target"]["boxes"].shape == (2, 4)
    assert sample["target"]["boxes"].is_contiguous()

    batch = detection_collate_fn([sample])
    assert batch["images"].shape == (1, 3, 32, 32)
    assert batch["images"].is_contiguous()
    assert len(batch["targets"]) == 1


def test_nested_empty_vrsbench_sample_has_stable_tensor_shapes(tmp_path: Path) -> None:
    dataset_root = tmp_path / "VRSBench"
    _make_nested_empty_vrsbench(dataset_root)
    manifest = tmp_path / "empty_manifest.jsonl"

    result = convert_vrsbench_split(
        dataset_root,
        "train",
        manifest,
        class_names=["vehicle"],
    )
    records = load_manifest(manifest)
    dataset = DetectionManifestDataset(
        records,
        dataset_root=dataset_root,
        input_size=[32, 32],
        class_names=["vehicle"],
    )
    sample = dataset[0]
    batch = detection_collate_fn([sample])

    assert result["records"] == 1
    assert sample["target"]["boxes"].shape == (0, 4)
    assert sample["target"]["labels"].shape == (0,)
    assert sample["target"]["scores"].shape == (0,)
    assert sample["target"]["boxes"].is_contiguous()
    assert batch["images"].shape == (1, 3, 32, 32)
    assert batch["targets"][0]["boxes"].shape == (0, 4)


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

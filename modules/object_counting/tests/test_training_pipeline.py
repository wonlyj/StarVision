"""Training pipeline smoke tests for object counting."""

from __future__ import annotations

from pathlib import Path
import json

from PIL import Image

from modules.object_counting.src.module import ObjectCountingModule
from modules.object_counting.src.training import train_detector


def _make_training_vrsbench(root: Path) -> None:
    for split in ("train", "val"):
        image_dir = root / f"Images_{split}"
        annotation_dir = root / f"Annotations_{split}"
        image_dir.mkdir(parents=True)
        annotation_dir.mkdir(parents=True)
        for index in range(2):
            image_name = f"{split}_{index:04d}.png"
            Image.new("RGB", (48, 48), color=(40 + index * 20, 90, 130)).save(
                image_dir / image_name
            )
            annotation = {
                "image": image_name,
                "objects": [
                    {
                        "obj_cls": "vehicle",
                        "obj_coord": [0.15, 0.2, 0.35, 0.45],
                        "flag": False,
                    },
                    {
                        "obj_cls": "ship",
                        "obj_coord": [0.55, 0.55, 0.8, 0.8],
                        "flag": False,
                    },
                ],
                "qa_pairs": [],
            }
            (annotation_dir / f"{split}_{index:04d}.json").write_text(
                json.dumps(annotation),
                encoding="utf-8",
            )


def test_train_detector_saves_loadable_checkpoint(tmp_path: Path) -> None:
    dataset_root = tmp_path / "VRSBench"
    output_dir = tmp_path / "outputs"
    _make_training_vrsbench(dataset_root)
    config = {
        "device": "cpu",
        "precision": "fp32",
        "input_size": [32, 32],
        "model_width": 4,
        "class_names": ["vehicle", "ship"],
        "min_confidence": 0.0,
        "nms_iou_threshold": 0.5,
        "max_detections": 4,
        "training": {
            "seed": 7,
            "weight_decay": 0.0,
            "gradient_clip_norm": 1.0,
            "loss": {
                "box_weight": 1.0,
                "objectness_weight": 1.0,
                "class_weight": 1.0,
                "no_object_weight": 0.2,
                "hard_label_weight": 1.0,
                "distill_weight": 0.5,
                "count_loss_weight": 0.1,
            },
        },
    }

    result = train_detector(
        config=config,
        data_root=dataset_root,
        output_dir=output_dir,
        epochs=1,
        batch_size=2,
        num_workers=0,
        learning_rate=1e-3,
        precision="fp32",
        device="cpu",
        max_train_samples=2,
        max_val_samples=2,
        rebuild_manifests=True,
    )

    checkpoint = Path(result["best_checkpoint"])
    assert checkpoint.is_file()
    assert Path(result["last_checkpoint"]).is_file()
    assert result["best_metrics"]["samples"] > 0

    module = ObjectCountingModule({
        "device": "cpu",
        "precision": "fp32",
        "mock_mode": False,
        "checkpoint": str(checkpoint),
        "input_size": [32, 32],
        "model_width": 4,
        "min_confidence": 0.0,
        "max_detections": 4,
    })
    inference = module({
        "image": str(dataset_root / "Images_val" / "val_0000.png"),
        "object_type": "vehicle",
    })

    assert inference["status"] == "success"
    assert inference["object_type"] == "vehicle"
    assert isinstance(inference["count"], int)

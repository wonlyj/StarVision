"""Training pipeline smoke tests for object counting."""

from __future__ import annotations

from pathlib import Path
import json

import pytest
import torch
from PIL import Image

from modules.object_counting.src.module import ObjectCountingModule
from modules.object_counting.src.model import TinyObjectDetector
from modules.object_counting.src.training import DetectionLoss, train_detector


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
            objects = [] if index == 1 else [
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
            ]
            annotation = {
                "image": image_name,
                "objects": objects,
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


def test_detection_loss_accepts_half_positive_weights() -> None:
    """Regression test for fp16 positive weights assigned into fp32 BCE weights."""
    criterion = DetectionLoss(num_classes=2)
    raw_output = torch.zeros((1, 7, 2, 2), dtype=torch.float16)
    target = {
        "boxes": torch.tensor([[0.1, 0.1, 0.4, 0.4]], dtype=torch.float16),
        "labels": torch.tensor([0], dtype=torch.long),
        "scores": torch.tensor([0.9], dtype=torch.float16),
        "is_soft": True,
    }

    losses = criterion(raw_output, [target])

    assert torch.isfinite(losses["loss"])


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA fp16 training smoke requires a CUDA device",
)
def test_cuda_fp16_train_detector_smoke(tmp_path: Path) -> None:
    """Run a minimal CUDA/fp16 training slice when GPU is available."""
    dataset_root = tmp_path / "VRSBench"
    output_dir = tmp_path / "outputs_fp16"
    _make_training_vrsbench(dataset_root)
    config = {
        "device": "cuda:0",
        "precision": "fp16",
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
        batch_size=1,
        num_workers=0,
        learning_rate=1e-3,
        precision="fp16",
        device="cuda:0",
        max_train_samples=1,
        max_val_samples=1,
        rebuild_manifests=True,
    )

    assert Path(result["best_checkpoint"]).is_file()
    history = (output_dir / "training_history.jsonl").read_text(encoding="utf-8")
    epoch_record = json.loads(history.strip().splitlines()[-1])
    assert epoch_record["train"]["optimizer_steps"] > 0


def test_plain_relative_checkpoint_resolves_from_project_root() -> None:
    checkpoint = Path(".tmp") / "object_counting_relative_checkpoint.pth"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    model = TinyObjectDetector(["ship"], width=4)
    torch.save({
        "state_dict": model.state_dict(),
        "class_names": ["ship"],
        "model_config": {"width": 4},
    }, checkpoint)

    try:
        module = ObjectCountingModule({
            "device": "cpu",
            "precision": "fp32",
            "mock_mode": False,
            "checkpoint": str(checkpoint),
            "input_size": [32, 32],
        })

        assert module.checkpoint_metadata["model_config"]["width"] == 4
    finally:
        checkpoint.unlink(missing_ok=True)

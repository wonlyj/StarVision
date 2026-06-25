"""Data conversion, loss, metric, and tiny training-loop tests."""

from pathlib import Path
import json

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from modules.visual_grounding.src.data import (
    GroundingFeatureDataset,
    cache_visual_features,
    convert_vrsbench_split,
    grounding_collate_fn,
    load_manifest,
)
from modules.visual_grounding.src.metrics import (
    GroundingMetricAccumulator,
    aligned_box_iou,
)
from modules.visual_grounding.src.model import (
    GroundingHead,
    bbox_from_raw,
    load_grounding_checkpoint,
)
from modules.visual_grounding.src.training import (
    GroundingLoss,
    evaluate_grounding_head,
    train_grounding_head,
)


class FakeEncoder:
    def encode(self, image_path: str) -> dict:
        value = float(len(Path(image_path).stem) % 7 + 1)
        return {
            "features": torch.full((4, 8), value),
            "grid_size": (2, 2),
            "source_feature_dim": 8,
        }


def _build_tiny_vrsbench(root: Path) -> Path:
    for split in ("train", "val"):
        image_dir = root / f"Images_{split}"
        annotation_dir = root / f"Annotations_{split}"
        image_dir.mkdir(parents=True)
        annotation_dir.mkdir(parents=True)
        image_name = f"{split}_scene.png"
        Image.new("RGB", (32, 32), color="white").save(
            image_dir / image_name
        )
        annotation = {
            "image": image_name,
            "objects": [
                {
                    "obj_id": 1,
                    "referring_sentence": "the object on the left",
                    "obj_cls": "ship",
                    "obj_corner": [
                        -0.1, 0.2,
                        0.4, 0.2,
                        0.4, 0.7,
                        -0.1, 0.7,
                    ],
                    "is_unique": True,
                    "flag": False,
                },
                {
                    "obj_id": 2,
                    "referring_sentence": "invalid generated object",
                    "obj_coord": [0.5, 0.5, 0.7, 0.7],
                    "is_unique": False,
                    "flag": True,
                },
            ],
        }
        (annotation_dir / f"{split}_scene.json").write_text(
            json.dumps(annotation),
            encoding="utf-8",
        )
    return root


def test_conversion_cache_dataset_and_collate(tmp_path: Path) -> None:
    dataset_root = _build_tiny_vrsbench(tmp_path / "VRSBench")
    manifest = tmp_path / "train.jsonl"
    stats = convert_vrsbench_split(
        dataset_root,
        "train",
        manifest,
    )

    assert stats["images"] == 1
    assert stats["samples"] == 1
    assert stats["skipped_flag"] == 1
    records = load_manifest(manifest)
    assert records[0]["bbox"] == [0.0, 0.2, 0.4, 0.7]

    cache_dir = tmp_path / "cache"
    cache_stats = cache_visual_features(
        records,
        dataset_root=dataset_root,
        cache_root=cache_dir,
        encoder=FakeEncoder(),
    )
    assert cache_stats["encoded"] == 1

    dataset = GroundingFeatureDataset(
        manifest,
        cache_root=cache_dir,
        text_vocabulary_size=128,
        max_text_tokens=8,
    )
    batch = grounding_collate_fn([dataset[0], dataset[0]])
    assert batch["visual_features"].shape == (2, 4, 8)
    assert batch["visual_mask"].all()
    assert batch["grid_sizes"] == [(2, 2), (2, 2)]
    assert batch["bbox"].shape == (2, 4)


def test_spatial_head_loss_and_metrics_are_finite() -> None:
    model = GroundingHead(
        visual_feature_dim=8,
        hidden_dim=16,
        text_vocabulary_size=128,
        max_text_tokens=8,
    )
    outputs = model(
        torch.ones(2, 4, 8),
        torch.tensor([
            [1, 2, 0, 0, 0, 0, 0, 0],
            [3, 4, 0, 0, 0, 0, 0, 0],
        ]),
        visual_mask=torch.ones(2, 4, dtype=torch.bool),
        grid_sizes=[(2, 2), (2, 2)],
    )
    target_bbox = torch.tensor([
        [0.1, 0.1, 0.5, 0.5],
        [0.4, 0.4, 0.9, 0.9],
    ])
    target_unique = torch.tensor([1.0, 0.0])
    losses = GroundingLoss()(outputs, target_bbox, target_unique)

    assert all(torch.isfinite(value) for value in losses.values())
    predicted = bbox_from_raw(outputs["bbox_raw"])
    ious = aligned_box_iou(predicted, target_bbox)
    assert torch.all((0.0 <= ious) & (ious <= 1.0))

    accumulator = GroundingMetricAccumulator()
    accumulator.update(
        target_bbox,
        target_bbox,
        target_unique,
        target_unique,
    )
    metrics = accumulator.compute()
    assert metrics["acc_at_0.5"] == 1.0
    assert metrics["acc_at_0.7"] == 1.0
    assert metrics["mean_iou"] == pytest.approx(1.0)


def test_tiny_training_and_checkpoint_round_trip(tmp_path: Path) -> None:
    dataset_root = _build_tiny_vrsbench(tmp_path / "VRSBench")
    cache_dir = tmp_path / "cache"
    datasets = {}
    for split in ("train", "val"):
        manifest = tmp_path / f"{split}.jsonl"
        convert_vrsbench_split(dataset_root, split, manifest)
        records = load_manifest(manifest)
        cache_visual_features(
            records,
            dataset_root=dataset_root,
            cache_root=cache_dir,
            encoder=FakeEncoder(),
        )
        datasets[split] = GroundingFeatureDataset(
            manifest,
            cache_root=cache_dir,
            text_vocabulary_size=128,
            max_text_tokens=8,
        )

    loaders = {
        split: DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            collate_fn=grounding_collate_fn,
        )
        for split, dataset in datasets.items()
    }
    model = GroundingHead(
        visual_feature_dim=8,
        hidden_dim=16,
        text_vocabulary_size=128,
        max_text_tokens=8,
    )
    result = train_grounding_head(
        model,
        loaders["train"],
        loaders["val"],
        device="cpu",
        precision="fp32",
        epochs=1,
        learning_rate=1e-3,
        weight_decay=0.0,
        output_dir=tmp_path / "output",
    )

    assert Path(result["best_checkpoint"]).is_file()
    assert Path(result["last_checkpoint"]).is_file()
    restored, metadata = load_grounding_checkpoint(
        result["best_checkpoint"],
        default_config={
            "visual_feature_dim": 8,
            "hidden_dim": 16,
            "text_vocabulary_size": 128,
            "max_text_tokens": 8,
        },
    )
    assert isinstance(restored, GroundingHead)
    assert metadata["epoch"] == 0
    metrics = evaluate_grounding_head(
        model,
        loaders["val"],
        device="cpu",
        precision="fp32",
    )
    assert metrics["samples"] == 1
    assert 0.0 <= metrics["mean_iou"] <= 1.0

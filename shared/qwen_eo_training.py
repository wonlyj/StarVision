"""Head-only training loops for the frozen Qwen visual-token baseline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence
import random

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from modules.semantic_segmentation.src.data import rgb_mask_to_index
from shared.qwen_eo_heads import QwenSceneTokenHead, QwenSegmentationTokenHead
from shared.vision_encoder import SharedVisionEncoder


def build_qwen_vision_encoder(
    model_path: str | Path,
    *,
    device: str,
    precision: str,
    output_dim: int | None = 1024,
) -> SharedVisionEncoder:
    """Build a frozen, offline Qwen visual encoder using the shared runtime."""
    return SharedVisionEncoder({
        "type": "shared_mllm",
        "output_dim": output_dim,
        "projection": "adaptive_avg_pool",
        "shared_mllm": {
            "model_path": str(Path(model_path).expanduser().resolve()),
            "device": device,
            "precision": precision,
            "fallback_precisions": ["fp16"],
            "local_files_only": True,
            "max_loaded_adapters": 1,
        },
    })


def infer_qwen_feature_dim(
    encoder: SharedVisionEncoder,
    image_path: str | Path,
) -> int:
    """Encode one audited sample and return the effective token width."""
    encoded = encoder.encode(str(image_path))
    features = encoded.get("features")
    if not isinstance(features, torch.Tensor) or features.ndim != 2:
        raise ValueError("Qwen visual encoder returned invalid sample features")
    return int(features.shape[-1])


def run_qwen_scene_epoch(
    head: QwenSceneTokenHead,
    encoder: SharedVisionEncoder,
    records: Sequence[Mapping[str, Any]],
    data_root: str | Path,
    *,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Train or evaluate a scene head while keeping Qwen fully frozen."""
    ordered = list(records)
    training = optimizer is not None
    head.train(training)
    if training:
        random.Random(seed).shuffle(ordered)
    total_loss = 0.0
    correct = 0
    root = Path(data_root).expanduser().resolve()
    for row in ordered:
        encoded = encoder.encode(str(root / str(row["image"])))
        logits = head(encoded["features"])
        target = torch.tensor([int(row["class_index"])], device=device)
        loss = F.cross_entropy(logits.float(), target)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        total_loss += float(loss.detach().cpu())
        correct += int(logits.argmax(dim=1).item() == target.item())
    count = max(len(ordered), 1)
    return {"loss": total_loss / count, "accuracy": correct / count}


def run_qwen_segmentation_epoch(
    head: QwenSegmentationTokenHead,
    encoder: SharedVisionEncoder,
    records: Sequence[Mapping[str, Any]],
    processed_root: str | Path,
    prepared_root: str | Path,
    *,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Train or evaluate the coarse Qwen-token decoder on full LOGCAN patches."""
    ordered = list(records)
    training = optimizer is not None
    head.train(training)
    if training:
        random.Random(seed).shuffle(ordered)
    processed = Path(processed_root).expanduser().resolve()
    prepared = Path(prepared_root).expanduser().resolve()
    confusion = torch.zeros((head.num_classes, head.num_classes), dtype=torch.int64)
    total_loss = 0.0
    for row in ordered:
        image_path = processed / str(row["image"])
        mask_root = prepared if row["mask_source"] == "repaired_overlay" else processed
        with Image.open(mask_root / str(row["mask"])) as source:
            target_array = rgb_mask_to_index(np.asarray(source.convert("RGB")))
        target = torch.from_numpy(target_array.astype(np.int64)).to(device)
        encoded = encoder.encode(str(image_path))
        logits = head(
            encoded["features"],
            tuple(encoded["grid_size"]),
            tuple(target.shape),
        )
        loss = F.cross_entropy(logits.float(), target.unsqueeze(0))
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        total_loss += float(loss.detach().cpu())
        prediction = logits.detach().argmax(dim=1)[0].cpu()
        truth = target.detach().cpu()
        encoded_pairs = truth * head.num_classes + prediction
        confusion += torch.bincount(
            encoded_pairs.reshape(-1),
            minlength=head.num_classes ** 2,
        ).reshape(head.num_classes, head.num_classes)
    intersection = confusion.diag().float()
    union = confusion.sum(dim=0) + confusion.sum(dim=1) - intersection
    valid = union > 0
    per_class = torch.where(valid, intersection / union.clamp_min(1), torch.nan)
    count = max(len(ordered), 1)
    return {
        "loss": total_loss / count,
        "miou": float(torch.nanmean(per_class)) if bool(valid.any()) else 0.0,
        "pixel_accuracy": float(intersection.sum() / confusion.sum().clamp_min(1)),
        "per_class_iou": [None if torch.isnan(value) else float(value) for value in per_class],
    }


__all__ = (
    "build_qwen_vision_encoder",
    "infer_qwen_feature_dim",
    "run_qwen_scene_epoch",
    "run_qwen_segmentation_epoch",
)

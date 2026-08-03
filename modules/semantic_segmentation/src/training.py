"""Training helpers for Potsdam semantic segmentation."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any, Sequence
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from modules.semantic_segmentation.src.data import PotsdamSegmentationDataset
from modules.semantic_segmentation.src.metrics import SegmentationConfusionMatrix
from modules.semantic_segmentation.src.model import SemanticSegmentationModel
from shared.eo_encoder import LightweightEOEncoder, load_encoder_checkpoint


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_segmentation_model(
    *,
    width: int,
    decoder_channels: int,
    init_encoder_checkpoint: str | Path | None = None,
) -> SemanticSegmentationModel:
    if init_encoder_checkpoint:
        encoder, _ = load_encoder_checkpoint(init_encoder_checkpoint)
    else:
        encoder = LightweightEOEncoder(width=width)
    return SemanticSegmentationModel(encoder, num_classes=6, decoder_channels=decoder_channels)


def build_loader(
    records: Sequence[dict[str, Any]],
    processed_root: str | Path,
    prepared_root: str | Path,
    *,
    crop_size: int,
    batch_size: int,
    num_workers: int,
    augment: bool,
    shuffle: bool,
) -> DataLoader:
    dataset = PotsdamSegmentationDataset(
        records,
        processed_root,
        prepared_root,
        crop_size=crop_size,
        augment=augment,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def dice_loss(logits: torch.Tensor, target: torch.Tensor, num_classes: int = 6) -> torch.Tensor:
    probabilities = logits.softmax(dim=1)
    one_hot = F.one_hot(target.clamp(0, num_classes - 1), num_classes).permute(0, 3, 1, 2).float()
    intersection = (probabilities * one_hot).sum(dim=(0, 2, 3))
    denominator = probabilities.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
    return 1.0 - ((2 * intersection + 1.0) / (denominator + 1.0)).mean()


def run_segmentation_epoch(
    model: SemanticSegmentationModel,
    loader: DataLoader,
    *,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    precision: str = "fp32",
    dice_weight: float = 0.5,
) -> dict[str, Any]:
    training = optimizer is not None
    model.train(training)
    confusion = SegmentationConfusionMatrix(num_classes=6)
    total_loss = 0.0
    total_images = 0
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=training and device.type == "cuda" and precision == "fp16",
    )
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        context = (
            torch.autocast(device_type="cuda", dtype=torch.float16 if precision == "fp16" else torch.bfloat16)
            if device.type == "cuda" and precision in {"fp16", "bf16"}
            else nullcontext()
        )
        with context:
            logits = model(images)
            ce = F.cross_entropy(logits, masks, ignore_index=255)
            loss = ce + float(dice_weight) * dice_loss(logits, masks)
        if training:
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
        prediction = logits.detach().argmax(dim=1)
        confusion.update(prediction, masks)
        total_loss += float(loss.detach()) * images.shape[0]
        total_images += images.shape[0]
    if total_images == 0:
        raise ValueError("semantic-segmentation loader is empty")
    return {"loss": total_loss / total_images, "images": total_images, **confusion.compute()}

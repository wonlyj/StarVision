"""Training and evaluation utilities for the Grounding Head."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional
import json
import logging
import random

import torch
from torch import nn
from torch.nn import functional as F

from modules.visual_grounding.src.metrics import (
    GroundingMetricAccumulator,
    aligned_box_iou,
    generalized_box_iou_loss,
)
from modules.visual_grounding.src.model import (
    GroundingHead,
    bbox_from_raw,
)


logger = logging.getLogger(__name__)


class GroundingLoss(nn.Module):
    """Multi-task localization loss for HBB baseline training."""

    def __init__(
        self,
        *,
        bbox_weight: float = 5.0,
        giou_weight: float = 2.0,
        iou_weight: float = 1.0,
        uniqueness_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.bbox_weight = float(bbox_weight)
        self.giou_weight = float(giou_weight)
        self.iou_weight = float(iou_weight)
        self.uniqueness_weight = float(uniqueness_weight)

    def forward(
        self,
        outputs: Mapping[str, torch.Tensor],
        target_bbox: torch.Tensor,
        target_unique: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        predicted_bbox = bbox_from_raw(outputs["bbox_raw"])
        bbox_loss = F.smooth_l1_loss(predicted_bbox, target_bbox)
        giou_loss = generalized_box_iou_loss(
            predicted_bbox,
            target_bbox,
        )
        target_iou = aligned_box_iou(
            predicted_bbox.detach(),
            target_bbox,
        )
        iou_loss = F.binary_cross_entropy_with_logits(
            outputs["iou_logit"],
            target_iou,
        )
        uniqueness_loss = F.binary_cross_entropy_with_logits(
            outputs["uniqueness_logit"],
            target_unique,
        )
        total = (
            self.bbox_weight * bbox_loss
            + self.giou_weight * giou_loss
            + self.iou_weight * iou_loss
            + self.uniqueness_weight * uniqueness_loss
        )
        return {
            "total": total,
            "bbox": bbox_loss,
            "giou": giou_loss,
            "iou_confidence": iou_loss,
            "uniqueness": uniqueness_loss,
        }


def seed_everything(seed: int) -> None:
    """Seed Python and PyTorch for reproducible head training."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_grounding_head(
    model: GroundingHead,
    train_loader: Iterable[Mapping[str, Any]],
    val_loader: Iterable[Mapping[str, Any]],
    *,
    device: str,
    precision: str,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    output_dir: str | Path,
    loss_config: Optional[Mapping[str, float]] = None,
    resume_path: Optional[str | Path] = None,
    seed: int = 42,
    gradient_clip_norm: float = 1.0,
) -> Dict[str, Any]:
    """Train, validate, and save best/last Grounding Head checkpoints."""
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    seed_everything(seed)
    runtime_device = torch.device(device)
    if runtime_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA training requested but CUDA is unavailable")

    model = model.to(runtime_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, epochs),
    )
    criterion = GroundingLoss(**dict(loss_config or {}))
    use_grad_scaler = (
        runtime_device.type == "cuda"
        and precision.lower() == "fp16"
    )
    try:
        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=use_grad_scaler,
        )
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_grad_scaler)
    start_epoch = 0
    best_mean_iou = -1.0

    if resume_path:
        payload = torch.load(
            Path(resume_path).expanduser(),
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(payload["state_dict"])
        if "optimizer_state_dict" in payload:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        if "scheduler_state_dict" in payload:
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        if "scaler_state_dict" in payload and use_grad_scaler:
            scaler.load_state_dict(payload["scaler_state_dict"])
        start_epoch = int(payload.get("epoch", -1)) + 1
        best_mean_iou = float(payload.get("best_mean_iou", -1.0))

    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    history_path = output / "training_history.jsonl"
    best_path = output / "grounding_head.pth"
    last_path = output / "grounding_head_last.pth"
    if start_epoch == 0 and history_path.exists():
        history_path.unlink()
    autocast = _autocast_context(runtime_device, precision)

    for epoch in range(start_epoch, epochs):
        model.train()
        train_totals: Dict[str, float] = {}
        batches = 0
        for batch in train_loader:
            prepared = _move_batch(batch, runtime_device)
            optimizer.zero_grad(set_to_none=True)
            with autocast():
                outputs = model(
                    prepared["visual_features"],
                    prepared["text_token_ids"],
                    visual_mask=prepared["visual_mask"],
                    grid_sizes=batch["grid_sizes"],
                )
                losses = criterion(
                    outputs,
                    prepared["bbox"],
                    prepared["is_unique_target"],
                )
            scaler.scale(losses["total"]).backward()
            if gradient_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    gradient_clip_norm,
                )
            scaler.step(optimizer)
            scaler.update()
            batches += 1
            for name, value in losses.items():
                train_totals[name] = train_totals.get(name, 0.0) + float(
                    value.detach().item()
                )
        if batches == 0:
            raise ValueError("Training DataLoader yielded no batches")
        scheduler.step()

        validation = evaluate_grounding_head(
            model,
            val_loader,
            device=device,
            precision=precision,
            criterion=criterion,
        )
        record = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_loss": {
                key: value / batches
                for key, value in train_totals.items()
            },
            "validation": validation,
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

        checkpoint = _checkpoint_payload(
            model,
            optimizer,
            scheduler,
            scaler,
            epoch,
            max(best_mean_iou, float(validation["mean_iou"])),
            validation,
        )
        torch.save(checkpoint, last_path)
        if float(validation["mean_iou"]) > best_mean_iou:
            best_mean_iou = float(validation["mean_iou"])
            checkpoint["best_mean_iou"] = best_mean_iou
            torch.save(
                _deployment_checkpoint_payload(
                    model,
                    epoch,
                    best_mean_iou,
                    validation,
                ),
                best_path,
            )
        logger.info(
            "Epoch %d/%d: loss=%.4f mean_iou=%.4f acc@0.5=%.4f",
            epoch + 1,
            epochs,
            train_totals["total"] / batches,
            validation["mean_iou"],
            validation["acc_at_0.5"],
        )

    return {
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "best_mean_iou": best_mean_iou,
        "epochs_completed": max(0, epochs - start_epoch),
    }


@torch.inference_mode()
def evaluate_grounding_head(
    model: GroundingHead,
    data_loader: Iterable[Mapping[str, Any]],
    *,
    device: str,
    precision: str,
    criterion: Optional[GroundingLoss] = None,
) -> Dict[str, Any]:
    """Evaluate one head using canonical VRSBench grounding metrics."""
    runtime_device = torch.device(device)
    model = model.to(runtime_device)
    model.eval()
    metric = GroundingMetricAccumulator()
    loss_sum = 0.0
    batches = 0
    autocast = _autocast_context(runtime_device, precision)

    for batch in data_loader:
        prepared = _move_batch(batch, runtime_device)
        with autocast():
            outputs = model(
                prepared["visual_features"],
                prepared["text_token_ids"],
                visual_mask=prepared["visual_mask"],
                grid_sizes=batch["grid_sizes"],
            )
            predicted_bbox = bbox_from_raw(outputs["bbox_raw"])
            if criterion is not None:
                loss_sum += float(criterion(
                    outputs,
                    prepared["bbox"],
                    prepared["is_unique_target"],
                )["total"].item())
        metric.update(
            predicted_bbox,
            prepared["bbox"],
            outputs["uniqueness_logit"].sigmoid(),
            prepared["is_unique_target"],
        )
        batches += 1
    results = metric.compute()
    if criterion is not None:
        results["loss"] = loss_sum / max(1, batches)
    return results


def _move_batch(
    batch: Mapping[str, Any],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    return {
        "visual_features": batch["visual_features"].to(device),
        "visual_mask": batch["visual_mask"].to(device),
        "text_token_ids": batch["text_token_ids"].to(device),
        "bbox": batch["bbox"].to(device),
        "is_unique_target": batch["is_unique_target"].to(device),
    }


def _autocast_context(
    device: torch.device,
    precision: str,
):
    normalized = precision.lower()
    if device.type != "cuda" or normalized == "fp32":
        return nullcontext
    if normalized == "fp16":
        return lambda: torch.autocast("cuda", dtype=torch.float16)
    if normalized == "bf16":
        return lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    raise ValueError("precision must be fp32, fp16, or bf16")


def _checkpoint_payload(
    model: GroundingHead,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    epoch: int,
    best_mean_iou: float,
    validation: Mapping[str, Any],
) -> Dict[str, Any]:
    return {
        "state_dict": {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },
        "model_config": {
            "visual_feature_dim": model.visual_feature_dim,
            "hidden_dim": model.hidden_dim,
            "text_vocabulary_size": model.text_vocabulary_size,
            "max_text_tokens": model.max_text_tokens,
        },
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": epoch,
        "best_mean_iou": best_mean_iou,
        "validation_metrics": dict(validation),
    }


def _deployment_checkpoint_payload(
    model: GroundingHead,
    epoch: int,
    best_mean_iou: float,
    validation: Mapping[str, Any],
) -> Dict[str, Any]:
    """Return a compact inference checkpoint without optimizer state."""
    return {
        "state_dict": {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },
        "model_config": {
            "visual_feature_dim": model.visual_feature_dim,
            "hidden_dim": model.hidden_dim,
            "text_vocabulary_size": model.text_vocabulary_size,
            "max_text_tokens": model.max_text_tokens,
        },
        "epoch": epoch,
        "best_mean_iou": best_mean_iou,
        "validation_metrics": dict(validation),
    }

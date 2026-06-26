"""Training and evaluation loops for the object-counting detector."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Optional, Sequence
import json
import logging
import random

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from modules.object_counting.src.data import (
    DetectionManifestDataset,
    convert_vrsbench_split,
    default_manifest_path,
    detection_collate_fn,
    load_manifest,
    merge_manifests,
)
from modules.object_counting.src.metrics import (
    CountingMetricAccumulator,
    detection_precision_recall,
    targets_by_class,
)
from modules.object_counting.src.model import DEFAULT_CLASS_NAMES, TinyObjectDetector
from modules.object_counting.src.utils import (
    decode_detector_output,
    normalize_object_type,
    parse_input_size,
    resolve_class_index,
)


logger = logging.getLogger(__name__)


MODULE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def seed_everything(seed: int) -> None:
    """Seed Python and PyTorch for repeatable small-sample smoke runs."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DetectionLoss(nn.Module):
    """YOLO-style single-scale detection loss with optional soft-label weights."""

    def __init__(
        self,
        *,
        num_classes: int,
        box_weight: float = 5.0,
        objectness_weight: float = 1.0,
        class_weight: float = 1.0,
        no_object_weight: float = 0.2,
        hard_label_weight: float = 1.0,
        distill_weight: float = 0.5,
        count_loss_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.box_weight = float(box_weight)
        self.objectness_weight = float(objectness_weight)
        self.class_weight = float(class_weight)
        self.no_object_weight = float(no_object_weight)
        self.hard_label_weight = float(hard_label_weight)
        self.distill_weight = float(distill_weight)
        self.count_loss_weight = float(count_loss_weight)

    def forward(
        self,
        raw_output: torch.Tensor,
        targets: Sequence[Dict[str, Any]],
    ) -> Dict[str, torch.Tensor]:
        """Compute detection losses for a raw detector output batch."""
        if raw_output.ndim != 4:
            raise ValueError("raw_output must have shape [B, C, H, W]")
        batch_size, channels, grid_height, grid_width = raw_output.shape
        if channels != 5 + self.num_classes:
            raise ValueError(
                f"raw_output has {channels} channels, expected {5 + self.num_classes}"
            )
        device = raw_output.device
        dtype = raw_output.dtype

        target_box = torch.zeros(
            (batch_size, 4, grid_height, grid_width),
            device=device,
            dtype=dtype,
        )
        target_objectness = torch.zeros(
            (batch_size, grid_height, grid_width),
            device=device,
            dtype=dtype,
        )
        target_class = torch.zeros(
            (batch_size, self.num_classes, grid_height, grid_width),
            device=device,
            dtype=dtype,
        )
        positive_weight = torch.zeros(
            (batch_size, grid_height, grid_width),
            device=device,
            dtype=dtype,
        )
        positive_mask = torch.zeros(
            (batch_size, grid_height, grid_width),
            device=device,
            dtype=torch.bool,
        )

        for batch_index, target in enumerate(targets):
            boxes = target["boxes"].to(device=device, dtype=dtype)
            labels = target["labels"].to(device=device, dtype=torch.long)
            scores = target["scores"].to(device=device, dtype=dtype)
            is_soft = bool(target.get("is_soft", False))
            label_weight = self.distill_weight if is_soft else self.hard_label_weight

            for box, label, score in zip(boxes, labels, scores):
                label_index = int(label.item())
                if label_index < 0 or label_index >= self.num_classes:
                    continue
                score_value = torch.clamp(score, min=0.0, max=1.0)
                if float(score_value.item()) <= 0.0:
                    continue
                x1, y1, x2, y2 = box.tolist()
                center_x = (float(x1) + float(x2)) / 2.0
                center_y = (float(y1) + float(y2)) / 2.0
                width = max(1e-5, float(x2) - float(x1))
                height = max(1e-5, float(y2) - float(y1))
                column = min(grid_width - 1, max(0, int(center_x * grid_width)))
                row = min(grid_height - 1, max(0, int(center_y * grid_height)))

                existing_score = float(target_objectness[batch_index, row, column])
                if positive_mask[batch_index, row, column] and existing_score > float(score_value):
                    continue

                encoded_x = min(1.0 - 1e-4, max(1e-4, center_x * grid_width - column))
                encoded_y = min(1.0 - 1e-4, max(1e-4, center_y * grid_height - row))
                encoded_w = min(1.0 - 1e-4, max(1e-4, width))
                encoded_h = min(1.0 - 1e-4, max(1e-4, height))

                positive_mask[batch_index, row, column] = True
                target_box[batch_index, :, row, column] = torch.tensor(
                    [encoded_x, encoded_y, encoded_w, encoded_h],
                    device=device,
                    dtype=dtype,
                )
                target_objectness[batch_index, row, column] = score_value
                target_class[batch_index, :, row, column] = 0
                target_class[batch_index, label_index, row, column] = 1.0
                positive_weight[batch_index, row, column] = (
                    float(label_weight) * torch.clamp(score_value, min=0.05)
                )

        pred_box = raw_output[:, :4].sigmoid()
        pred_objectness_logits = raw_output[:, 4]
        pred_class_logits = raw_output[:, 5:]

        if positive_mask.any():
            box_error = F.smooth_l1_loss(
                pred_box.permute(0, 2, 3, 1)[positive_mask],
                target_box.permute(0, 2, 3, 1)[positive_mask],
                reduction="none",
            ).mean(dim=1)
            weights = positive_weight[positive_mask]
            box_loss = (box_error * weights).sum() / weights.sum().clamp_min(1e-6)

            cls_error = F.binary_cross_entropy_with_logits(
                pred_class_logits.permute(0, 2, 3, 1)[positive_mask],
                target_class.permute(0, 2, 3, 1)[positive_mask],
                reduction="none",
            ).mean(dim=1)
            class_loss = (cls_error * weights).sum() / weights.sum().clamp_min(1e-6)

            count_loss = F.l1_loss(
                pred_objectness_logits.sigmoid()[positive_mask],
                target_objectness[positive_mask],
                reduction="none",
            )
            count_loss = (count_loss * weights).sum() / weights.sum().clamp_min(1e-6)
        else:
            box_loss = raw_output.sum() * 0.0
            class_loss = raw_output.sum() * 0.0
            count_loss = raw_output.sum() * 0.0

        objectness_error = F.binary_cross_entropy_with_logits(
            pred_objectness_logits,
            target_objectness,
            reduction="none",
        )
        objectness_weight = torch.full_like(
            objectness_error,
            fill_value=max(0.0, self.no_object_weight),
        )
        objectness_weight[positive_mask] = (
            positive_weight[positive_mask]
            .clamp_min(1e-3)
            .to(dtype=objectness_weight.dtype)
        )
        objectness_loss = (
            objectness_error * objectness_weight
        ).sum() / objectness_weight.sum().clamp_min(1e-6)

        total = (
            self.box_weight * box_loss
            + self.objectness_weight * objectness_loss
            + self.class_weight * class_loss
            + self.count_loss_weight * count_loss
        )
        return {
            "loss": total,
            "box_loss": box_loss.detach(),
            "objectness_loss": objectness_loss.detach(),
            "class_loss": class_loss.detach(),
            "count_loss": count_loss.detach(),
            "positive_cells": positive_mask.sum().detach(),
        }


def ensure_vrsbench_manifests(
    *,
    dataset_root: str | Path,
    output_dir: str | Path,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    rebuild: bool = False,
    max_train_images: Optional[int] = None,
    max_val_images: Optional[int] = None,
) -> Dict[str, Path]:
    """Create train/val VRSBench manifests if missing."""
    output_root = resolve_path(output_dir)
    manifests = {
        "train": default_manifest_path(output_root, "train"),
        "val": default_manifest_path(output_root, "val"),
    }
    for split, path in manifests.items():
        if path.is_file() and not rebuild:
            continue
        convert_vrsbench_split(
            dataset_root,
            split,
            path,
            class_names=class_names,
            max_images=max_train_images if split == "train" else max_val_images,
        )
    return manifests


def build_dataloader(
    records: Sequence[Dict[str, Any]],
    *,
    dataset_root: str | Path,
    input_size: int | Sequence[int],
    class_names: Sequence[str],
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    max_samples: Optional[int] = None,
) -> DataLoader:
    """Build a detection DataLoader."""
    dataset = DetectionManifestDataset(
        records,
        dataset_root=dataset_root,
        input_size=input_size,
        class_names=class_names,
        max_samples=max_samples,
    )
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        collate_fn=detection_collate_fn,
        pin_memory=torch.cuda.is_available(),
    )


def train_detector(
    *,
    config: Dict[str, Any],
    data_root: str | Path,
    output_dir: str | Path,
    epochs: int,
    batch_size: int,
    num_workers: int,
    learning_rate: float,
    precision: str,
    device: str,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    teacher_pseudo_manifest: Optional[str | Path] = None,
    resume: Optional[str | Path] = None,
    rebuild_manifests: bool = False,
) -> Dict[str, Any]:
    """Train the object-counting detector and save best/last checkpoints."""
    seed_everything(int(config.get("training", {}).get("seed", 42)))
    class_names = tuple(config.get("class_names", DEFAULT_CLASS_NAMES))
    input_size = parse_input_size(config.get("input_size", [640, 640]))
    output_root = resolve_path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    manifests = ensure_vrsbench_manifests(
        dataset_root=data_root,
        output_dir=output_root,
        class_names=class_names,
        rebuild=rebuild_manifests,
        max_train_images=max_train_samples,
        max_val_images=max_val_samples,
    )

    teacher_manifest = (
        resolve_path(teacher_pseudo_manifest)
        if teacher_pseudo_manifest
        else None
    )
    train_records = merge_manifests(manifests["train"], teacher_manifest)
    val_records = load_manifest(manifests["val"])
    train_loader = build_dataloader(
        train_records,
        dataset_root=data_root,
        input_size=input_size,
        class_names=class_names,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        max_samples=max_train_samples,
    )
    val_loader = build_dataloader(
        val_records,
        dataset_root=data_root,
        input_size=input_size,
        class_names=class_names,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        max_samples=max_val_samples,
    )
    if len(train_loader.dataset) == 0:
        raise ValueError("Training manifest contains no records")
    if len(val_loader.dataset) == 0:
        raise ValueError("Validation manifest contains no records")

    runtime_device = torch.device(device if _device_available(device) else "cpu")
    if str(runtime_device) != device:
        logger.warning("Requested device %s unavailable; using CPU", device)

    width = int(config.get("model_width", 24))
    model = TinyObjectDetector(class_names=class_names, width=width).to(runtime_device)
    # Keep trainable parameters in FP32. ``precision=fp16`` controls CUDA
    # autocast compute, while FP32 master weights keep GradScaler compatible
    # and avoid FP16 gradient unscale failures.

    loss_config = config.get("training", {}).get("loss", {})
    criterion = DetectionLoss(
        num_classes=len(class_names),
        box_weight=float(loss_config.get("box_weight", 5.0)),
        objectness_weight=float(loss_config.get("objectness_weight", 1.0)),
        class_weight=float(loss_config.get("class_weight", 1.0)),
        no_object_weight=float(loss_config.get("no_object_weight", 0.2)),
        hard_label_weight=float(loss_config.get("hard_label_weight", 1.0)),
        distill_weight=float(loss_config.get("distill_weight", 0.5)),
        count_loss_weight=float(loss_config.get("count_loss_weight", 0.2)),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(learning_rate),
        weight_decay=float(config.get("training", {}).get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, int(epochs)),
    )
    start_epoch = 0
    best_metrics: Optional[Dict[str, Any]] = None
    if resume:
        start_epoch, best_metrics = _load_resume_checkpoint(
            resume,
            model,
            optimizer,
            scheduler,
            runtime_device,
        )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=runtime_device.type == "cuda" and precision.lower() == "fp16",
        init_scale=float(config.get("training", {}).get("amp_init_scale", 128.0)),
    )
    history_path = output_root / "training_history.jsonl"
    if start_epoch == 0 and history_path.exists():
        history_path.unlink()

    last_checkpoint = output_root / "object_detector_last.pth"
    best_checkpoint = output_root / "object_detector_best.pth"

    for epoch in range(start_epoch, int(epochs)):
        train_metrics = _train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            runtime_device,
            precision,
            max_grad_norm=float(
                config.get("training", {}).get("gradient_clip_norm", 5.0)
            ),
        )
        if train_metrics.get("optimizer_steps", 0.0) > 0:
            scheduler.step()
        val_metrics = evaluate_detector(
            model=model,
            data_loader=val_loader,
            class_names=class_names,
            min_confidence=float(config.get("min_confidence", 0.3)),
            nms_iou_threshold=float(config.get("nms_iou_threshold", 0.5)),
            max_detections=int(config.get("max_detections", 300)),
            device=runtime_device,
            precision=precision,
        )
        epoch_record = {
            "epoch": epoch + 1,
            "train": train_metrics,
            "val": val_metrics,
            "learning_rate": scheduler.get_last_lr()[0],
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(epoch_record, ensure_ascii=False) + "\n")

        _save_checkpoint(
            last_checkpoint,
            model,
            optimizer,
            scheduler,
            epoch=epoch + 1,
            class_names=class_names,
            width=width,
            config=config,
            metrics=val_metrics,
            best_metrics=best_metrics,
        )
        if best_metrics is None or _is_better(val_metrics, best_metrics):
            best_metrics = val_metrics
            _save_checkpoint(
                best_checkpoint,
                model,
                optimizer,
                scheduler,
                epoch=epoch + 1,
                class_names=class_names,
                width=width,
                config=config,
                metrics=val_metrics,
                best_metrics=best_metrics,
            )
        logger.info("Epoch %s/%s: %s", epoch + 1, epochs, epoch_record)

    return {
        "module": "object_counting",
        "action": "train",
        "output_dir": str(output_root),
        "last_checkpoint": str(last_checkpoint),
        "best_checkpoint": str(best_checkpoint),
        "history": str(history_path),
        "best_metrics": best_metrics or {},
    }


def _train_one_epoch(
    model: TinyObjectDetector,
    data_loader: DataLoader,
    criterion: DetectionLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    precision: str,
    *,
    max_grad_norm: float,
) -> Dict[str, float]:
    """Run one training epoch."""
    model.train()
    totals = {
        "loss": 0.0,
        "box_loss": 0.0,
        "objectness_loss": 0.0,
        "class_loss": 0.0,
        "count_loss": 0.0,
        "positive_cells": 0.0,
    }
    batches = 0
    optimizer_steps = 0
    for batch in data_loader:
        images = batch["images"].to(device)
        input_dtype = _input_dtype_for_model(model)
        if input_dtype != torch.float32:
            images = images.to(dtype=input_dtype)
        targets = [
            _move_target_to_device(target, device)
            for target in batch["targets"]
        ]
        optimizer.zero_grad(set_to_none=True)
        with _autocast_context(device, precision):
            raw_output = model(images)
            losses = criterion(raw_output, targets)
        scaler.scale(losses["loss"]).backward()
        if max_grad_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scale_before = scaler.get_scale() if scaler.is_enabled() else None
        scaler.step(optimizer)
        scaler.update()
        if not scaler.is_enabled():
            optimizer_steps += 1
        elif scaler.get_scale() >= float(scale_before):
            optimizer_steps += 1

        for key in totals:
            value = losses[key]
            totals[key] += float(value.item() if isinstance(value, torch.Tensor) else value)
        batches += 1
    metrics = {
        key: value / max(1, batches)
        for key, value in totals.items()
    }
    metrics["optimizer_steps"] = float(optimizer_steps)
    return metrics


@torch.inference_mode()
def evaluate_detector(
    *,
    model: TinyObjectDetector,
    data_loader: DataLoader,
    class_names: Sequence[str],
    min_confidence: float,
    nms_iou_threshold: float,
    max_detections: int,
    device: torch.device,
    precision: str,
    object_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate count metrics from detector predictions."""
    model.eval()
    accumulator = CountingMetricAccumulator()
    requested_class_index: Optional[int] = None
    if object_type:
        requested_class_index = resolve_class_index(object_type, class_names)

    for batch in data_loader:
        images = batch["images"].to(device)
        input_dtype = _input_dtype_for_model(model)
        if input_dtype != torch.float32:
            images = images.to(dtype=input_dtype)
        with _autocast_context(device, precision):
            raw_output = model(images).float().cpu()
        for batch_index, target in enumerate(batch["targets"]):
            grouped = targets_by_class(target)
            if requested_class_index is not None:
                class_indices = [requested_class_index]
            else:
                class_indices = sorted(grouped.keys())
            for class_index in class_indices:
                predictions = decode_detector_output(
                    raw_output[batch_index : batch_index + 1],
                    class_index=class_index,
                    min_confidence=min_confidence,
                    nms_iou_threshold=nms_iou_threshold,
                    max_detections=max_detections,
                )
                target_boxes = grouped.get(class_index, [])
                true_positive, false_positive, false_negative = (
                    detection_precision_recall(predictions, target_boxes)
                )
                accumulator.update(
                    class_name=str(class_names[class_index]),
                    predicted_count=len(predictions),
                    target_count=len(target_boxes),
                    true_positive=true_positive,
                    false_positive=false_positive,
                    false_negative=false_negative,
                )
    return accumulator.compute()


def load_model_for_evaluation(
    *,
    checkpoint: str | Path,
    class_names: Sequence[str],
    width: int,
    device: str,
    precision: str,
) -> TinyObjectDetector:
    """Load a detector checkpoint for evaluation."""
    payload = _torch_load(checkpoint, map_location="cpu")
    metadata = payload if isinstance(payload, dict) else {}
    checkpoint_names = tuple(metadata.get("class_names", class_names))
    checkpoint_config = metadata.get("model_config", {})
    checkpoint_width = int(checkpoint_config.get("width", width))
    state_dict = metadata.get("state_dict", metadata.get("model_state_dict", payload))
    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint does not contain a state dict")

    runtime_device = torch.device(device if _device_available(device) else "cpu")
    model = TinyObjectDetector(checkpoint_names, width=checkpoint_width)
    normalized_state = {
        str(key).removeprefix("module."): value
        for key, value in state_dict.items()
    }
    model.load_state_dict(normalized_state, strict=True)
    model.to(runtime_device)
    dtype = _runtime_dtype(precision, runtime_device)
    if dtype != torch.float32:
        model.to(dtype=dtype)
    model.eval()
    return model


def resolve_path(path_value: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def _runtime_dtype(precision: str, device: torch.device) -> torch.dtype:
    precision_value = str(precision).lower()
    if precision_value == "fp32":
        return torch.float32
    if precision_value == "fp16":
        return torch.float16 if device.type == "cuda" else torch.float32
    if precision_value == "bf16":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    raise ValueError("precision must be fp32, fp16, or bf16")


def _autocast_context(device: torch.device, precision: str):
    """Return an autocast context for CUDA half-precision training."""
    if device.type != "cuda":
        return nullcontext()
    dtype = _runtime_dtype(precision, device)
    if dtype == torch.float32:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)


def _input_dtype_for_model(model: nn.Module) -> torch.dtype:
    """Return the explicit input dtype required by the model parameters."""
    try:
        parameter = next(model.parameters())
    except StopIteration:
        return torch.float32
    return parameter.dtype


def _device_available(device: str) -> bool:
    """Return whether the requested device is available."""
    return not str(device).startswith("cuda") or torch.cuda.is_available()


def _move_target_to_device(target: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Move tensor target fields to the runtime device."""
    moved = dict(target)
    moved["boxes"] = target["boxes"].to(device)
    moved["labels"] = target["labels"].to(device)
    moved["scores"] = target["scores"].to(device)
    return moved


def _save_checkpoint(
    path: Path,
    model: TinyObjectDetector,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    *,
    epoch: int,
    class_names: Sequence[str],
    width: int,
    config: Dict[str, Any],
    metrics: Dict[str, Any],
    best_metrics: Optional[Dict[str, Any]],
) -> None:
    """Save a training checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": int(epoch),
        "class_names": list(class_names),
        "model_config": {"width": int(width)},
        "training_config": config,
        "metrics": metrics,
        "best_metrics": best_metrics,
    }, path)


def _load_resume_checkpoint(
    checkpoint: str | Path,
    model: TinyObjectDetector,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
) -> tuple[int, Optional[Dict[str, Any]]]:
    """Load a resume checkpoint and return starting epoch and best metrics."""
    payload = _torch_load(checkpoint, map_location=device)
    if not isinstance(payload, dict):
        raise ValueError("Resume checkpoint must be a dictionary")
    state_dict = payload.get("state_dict", payload.get("model_state_dict"))
    if not isinstance(state_dict, dict):
        raise ValueError("Resume checkpoint missing state_dict")
    model.load_state_dict({
        str(key).removeprefix("module."): value
        for key, value in state_dict.items()
    }, strict=True)
    if isinstance(payload.get("optimizer_state_dict"), dict):
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if isinstance(payload.get("scheduler_state_dict"), dict):
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    return int(payload.get("epoch", 0)), payload.get("best_metrics")


def _torch_load(path: str | Path, *, map_location: Any) -> Any:
    """Load a torch file with compatibility across PyTorch versions."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _is_better(candidate: Dict[str, Any], current: Dict[str, Any]) -> bool:
    """Compare validation metrics for best-checkpoint selection."""
    candidate_key = (
        float(candidate.get("accuracy", 0.0)),
        -float(candidate.get("mae", 0.0)),
        -float(candidate.get("rmse", 0.0)),
    )
    current_key = (
        float(current.get("accuracy", 0.0)),
        -float(current.get("mae", 0.0)),
        -float(current.get("rmse", 0.0)),
    )
    return candidate_key > current_key

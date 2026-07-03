"""Training entry point for the change detection module."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence
import argparse
import json
import random
import sys

import numpy as np

from modules.change_detection.src.dataset import (
    prepare_detection_manifest,
    write_jsonl,
)
from modules.change_detection.src.model import TinyCDLite
from modules.change_detection.src.utils import load_rgb_image


def build_parser() -> argparse.ArgumentParser:
    """Build the change-detection training parser."""
    parser = argparse.ArgumentParser(description="Train TinyCD for change detection")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dataset", default="LEVIR-MCI")
    parser.add_argument("--data-root")
    parser.add_argument("--annotation-file")
    parser.add_argument("--train-jsonl")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--prepared-output", default="outputs/change_detection/train.jsonl")
    parser.add_argument("--output", default="modules/change_detection/weights/change_detector.pth")
    parser.add_argument("--best-output")
    parser.add_argument("--model", default="tinycd", choices=["tinycd", "mcinet", "changeformer_lite"])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--input-size", default="256,256")
    parser.add_argument("--val-jsonl")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="fp16")
    parser.add_argument(
        "--loss-type",
        default="ce",
        choices=["ce", "ce_dice", "focal", "focal_dice"],
    )
    parser.add_argument("--class-weights")
    parser.add_argument("--dice-weight", type=float, default=0.5)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--augment", default="")
    parser.add_argument("--distill", action="store_true")
    parser.add_argument("--teacher-logits-jsonl")
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--temperature", type=float, default=4.0)
    return parser


def print_json(payload: dict[str, Any]) -> None:
    """Print terminal-safe JSON for GBK Windows shells."""
    print(json.dumps(payload, ensure_ascii=True, indent=2))


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run or describe the TinyCD training job."""
    parser = build_parser()
    args = parser.parse_args(argv)

    plan = {
        "action": "train",
        "module": "change_detection",
        "dataset": args.dataset,
        "model": args.model,
        "training_method": "fp16 supervised" + (" + distillation" if args.distill else ""),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "precision": args.precision,
        "loss_type": args.loss_type,
        "output": args.output,
        "best_output": args.best_output,
        "prepared_output": args.prepared_output,
        "requires": [
            "LEVIR-MCI image pairs and masks",
            "optional MCI/MCINet teacher checkpoint for distillation",
        ],
    }
    if args.data_root:
        plan["data_root"] = args.data_root
    if args.distill:
        plan["teacher_logits_jsonl"] = args.teacher_logits_jsonl
        plan["alpha"] = args.alpha
        plan["temperature"] = args.temperature

    if args.dry_run:
        print_json(plan)
        return 0

    try:
        train_jsonl = prepare_training_file(args)
        if args.prepare_only:
            print_json({
                "action": "prepare",
                "module": "change_detection",
                "dataset": args.dataset,
                "prepared_samples": count_jsonl(train_jsonl),
                "output": str(train_jsonl),
            })
            return 0

        result = run_supervised_training(args, train_jsonl)
        print_json(result)
        return 0
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 2


def prepare_training_file(args: argparse.Namespace) -> Path:
    """Return an existing or newly prepared training JSONL path."""
    if args.train_jsonl:
        path = Path(args.train_jsonl).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"train jsonl not found: {path}")
        return path
    if not args.data_root:
        raise ValueError("--data-root is required unless --train-jsonl is provided")
    output = Path(args.prepared_output).expanduser().resolve()
    records = prepare_detection_manifest(args.data_root, args.annotation_file)
    write_jsonl(records, output)
    return output


def count_jsonl(path: Path) -> int:
    """Count non-empty JSONL rows."""
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty manifest rows."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"empty training jsonl: {path}")
    return rows


def load_teacher_logits_index(path_value: str) -> dict[str, Path]:
    """Load sample-id to teacher-logits path mapping from JSONL."""
    path = Path(path_value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"teacher logits jsonl not found: {path}")
    index: dict[str, Path] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        sample_id = str(row.get("id", "")).strip()
        logits_value = row.get("teacher_logits")
        if not sample_id or not logits_value:
            raise ValueError(
                f"teacher logits row {line_number} must include id and teacher_logits"
            )
        logits_path = Path(logits_value).expanduser()
        if not logits_path.is_absolute():
            logits_path = path.parent / logits_path
        logits_path = logits_path.resolve()
        if not logits_path.is_file():
            raise FileNotFoundError(f"teacher logits file not found: {logits_path}")
        index[sample_id] = logits_path
    if not index:
        raise ValueError(f"empty teacher logits jsonl: {path}")
    return index


def parse_input_size(value: str) -> tuple[int, int]:
    """Parse HEIGHT,WIDTH input size from CLI."""
    parts = [part.strip() for part in value.lower().replace("x", ",").split(",")]
    if len(parts) != 2:
        raise ValueError("--input-size must be HEIGHT,WIDTH")
    height, width = (int(parts[0]), int(parts[1]))
    if height <= 0 or width <= 0:
        raise ValueError("--input-size values must be positive")
    return height, width


def parse_float_list(value: str | None) -> list[float] | None:
    """Parse a comma-separated float list."""
    if value is None or not value.strip():
        return None
    weights = [float(part.strip()) for part in value.split(",") if part.strip()]
    if not weights:
        raise ValueError("--class-weights must contain at least one value")
    return weights


def parse_augmentations(value: str | None) -> list[str]:
    """Parse supported image/mask augmentation names."""
    if value is None or not value.strip():
        return []
    allowed = {"hflip", "vflip", "rot90"}
    augmentations = [part.strip() for part in value.split(",") if part.strip()]
    unknown = sorted(set(augmentations) - allowed)
    if unknown:
        raise ValueError(f"unsupported augmentations: {', '.join(unknown)}")
    return augmentations


class ChangeDetectionJsonlDataset:
    """Torch dataset for prepared change-detection manifest rows."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        size: tuple[int, int],
        teacher_logits_index: dict[str, Path] | None = None,
        augmentations: Sequence[str] | None = None,
    ):
        self.records = records
        self.size = size
        self.teacher_logits_index = teacher_logits_index
        self.augmentations = tuple(augmentations or ())

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        import torch

        record = self.records[index]
        image_t1 = load_rgb_image(record["image_t1"], "image_t1", self.size)
        image_t2 = load_rgb_image(record["image_t2"], "image_t2", self.size)
        mask = load_mask_array(record["mask"], self.size)
        teacher_logits = None
        if self.teacher_logits_index is not None:
            sample_id = str(record.get("id", "")).strip()
            if not sample_id:
                raise ValueError("distillation records must include id")
            teacher_path = self.teacher_logits_index.get(sample_id)
            if teacher_path is None:
                raise FileNotFoundError(f"teacher logits missing for sample id: {sample_id}")
            teacher_logits = np.load(teacher_path).astype(np.float32)
            if teacher_logits.ndim != 3:
                raise ValueError(
                    f"teacher logits for {sample_id} must have shape [C,H,W], "
                    f"got {teacher_logits.shape}"
                )
        image_t1, image_t2, mask, teacher_logits = apply_augmentations(
            image_t1,
            image_t2,
            mask,
            teacher_logits,
            self.augmentations,
        )
        item = {
            "image_t1": torch.from_numpy(np.ascontiguousarray(image_t1.transpose(2, 0, 1))),
            "image_t2": torch.from_numpy(np.ascontiguousarray(image_t2.transpose(2, 0, 1))),
            "mask": torch.from_numpy(np.ascontiguousarray(mask.astype(np.int64))),
        }
        if teacher_logits is not None:
            item["teacher_logits"] = torch.from_numpy(np.ascontiguousarray(teacher_logits))
        return item


def apply_augmentations(
    image_t1: np.ndarray,
    image_t2: np.ndarray,
    mask: np.ndarray,
    teacher_logits: np.ndarray | None,
    augmentations: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Apply identical random geometry to image pair and mask."""
    if "hflip" in augmentations and random.random() < 0.5:
        image_t1 = np.flip(image_t1, axis=1)
        image_t2 = np.flip(image_t2, axis=1)
        mask = np.flip(mask, axis=1)
        if teacher_logits is not None:
            teacher_logits = np.flip(teacher_logits, axis=2)
    if "vflip" in augmentations and random.random() < 0.5:
        image_t1 = np.flip(image_t1, axis=0)
        image_t2 = np.flip(image_t2, axis=0)
        mask = np.flip(mask, axis=0)
        if teacher_logits is not None:
            teacher_logits = np.flip(teacher_logits, axis=1)
    if "rot90" in augmentations:
        turns = random.randint(0, 3)
        if turns:
            image_t1 = np.rot90(image_t1, turns, axes=(0, 1))
            image_t2 = np.rot90(image_t2, turns, axes=(0, 1))
            mask = np.rot90(mask, turns, axes=(0, 1))
            if teacher_logits is not None:
                teacher_logits = np.rot90(teacher_logits, turns, axes=(1, 2))
    return image_t1, image_t2, mask, teacher_logits


def load_mask_array(path_value: str, size: tuple[int, int]) -> np.ndarray:
    """Load a class mask, preserving nearest-neighbour labels."""
    from PIL import Image

    path = Path(path_value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"mask file not found: {path}")
    with Image.open(path) as image:
        resampling = getattr(Image, "Resampling", Image).NEAREST
        mask = image.convert("L").resize((size[1], size[0]), resampling)
        array = np.asarray(mask, dtype=np.uint8)
    if array.max(initial=0) > 2:
        array = (array > 0).astype(np.uint8)
    return array


def run_supervised_training(
    args: argparse.Namespace,
    train_jsonl: Path,
) -> dict[str, Any]:
    """Run a supervised TinyCD-Lite training loop."""
    if args.model != "tinycd":
        raise ValueError("real local training currently supports --model tinycd")
    if args.distill and not args.teacher_logits_jsonl:
        raise ValueError("--teacher-logits-jsonl is required when --distill is set")
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("--alpha must be between 0 and 1")
    if args.temperature <= 0:
        raise ValueError("--temperature must be positive")
    if args.dice_weight < 0:
        raise ValueError("--dice-weight must be non-negative")
    if args.focal_gamma < 0:
        raise ValueError("--focal-gamma must be non-negative")

    import torch
    import torch.nn.functional as functional
    from torch.utils.data import DataLoader

    records = load_jsonl(train_jsonl)
    size = parse_input_size(args.input_size)
    device = resolve_device(args.device)
    teacher_logits_jsonl = (
        Path(args.teacher_logits_jsonl).expanduser().resolve()
        if args.teacher_logits_jsonl
        else None
    )
    teacher_logits_index = (
        load_teacher_logits_index(str(teacher_logits_jsonl))
        if args.distill and teacher_logits_jsonl
        else None
    )
    augmentations = parse_augmentations(args.augment)
    class_weights = parse_float_list(args.class_weights)
    dataset = ChangeDetectionJsonlDataset(
        records,
        size,
        teacher_logits_index,
        augmentations,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_jsonl = (
        Path(args.val_jsonl).expanduser().resolve()
        if args.val_jsonl
        else None
    )
    val_loader = None
    if val_jsonl:
        val_records = load_jsonl(val_jsonl)
        val_dataset = ChangeDetectionJsonlDataset(val_records, size)
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
    model = TinyCDLite(num_classes=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda" and args.precision == "fp16"
    )
    autocast_dtype = torch.float16 if args.precision == "fp16" else torch.bfloat16
    class_weight_tensor = None
    if class_weights is not None:
        if len(class_weights) != 3:
            raise ValueError("--class-weights must provide 3 values for TinyCDLite")
        class_weight_tensor = torch.tensor(class_weights, device=device, dtype=torch.float32)
    steps = 0
    last_loss = 0.0
    best_metrics: dict[str, Any] | None = None
    best_output = (
        Path(args.best_output).expanduser().resolve()
        if args.best_output
        else None
    )
    model.train()
    for epoch in range(args.epochs):
        for batch in loader:
            image_t1 = batch["image_t1"].to(device, dtype=torch.float32)
            image_t2 = batch["image_t2"].to(device, dtype=torch.float32)
            masks = batch["mask"].to(device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=device.type == "cuda" and args.precision in {"fp16", "bf16"},
            ):
                logits = model(image_t1, image_t2)
                if logits.shape[-2:] != masks.shape[-2:]:
                    logits = functional.interpolate(
                        logits,
                        size=masks.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                loss_hard = supervised_change_loss(
                    logits,
                    masks,
                    loss_type=args.loss_type,
                    class_weights=class_weight_tensor,
                    dice_weight=args.dice_weight,
                    focal_gamma=args.focal_gamma,
                    functional=functional,
                )
                if args.distill:
                    teacher_logits = batch["teacher_logits"].to(device, dtype=torch.float32)
                    if teacher_logits.shape[1] != logits.shape[1]:
                        raise ValueError(
                            "teacher logits class count must match student logits class count"
                        )
                    if teacher_logits.shape[-2:] != logits.shape[-2:]:
                        teacher_logits = functional.interpolate(
                            teacher_logits,
                            size=logits.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        )
                    temperature = float(args.temperature)
                    loss_soft = functional.kl_div(
                        functional.log_softmax(logits / temperature, dim=1),
                        functional.softmax(teacher_logits / temperature, dim=1),
                        reduction="batchmean",
                    ) * (temperature ** 2)
                    loss = args.alpha * loss_hard + (1 - args.alpha) * loss_soft
                else:
                    loss = loss_hard
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            last_loss = float(loss.detach().cpu().item())
            steps += 1
            if args.max_steps > 0 and steps >= args.max_steps:
                break
        if val_loader is not None:
            metrics = evaluate_model_masks(
                model,
                val_loader,
                device,
                args.precision,
                autocast_dtype,
                functional,
            )
            metrics["epoch"] = epoch + 1
            if best_metrics is None or metrics["miou"] > best_metrics["miou"]:
                best_metrics = metrics
                if best_output is not None:
                    save_training_checkpoint(
                        best_output,
                        model,
                        args,
                        size,
                        len(records),
                        steps,
                        teacher_logits_jsonl,
                        class_weights,
                        augmentations,
                        best_metrics,
                    )
            model.train()
        if args.max_steps > 0 and steps >= args.max_steps:
            break

    output = Path(args.output).expanduser().resolve()
    save_training_checkpoint(
        output,
        model,
        args,
        size,
        len(records),
        steps,
        teacher_logits_jsonl,
        class_weights,
        augmentations,
        best_metrics,
    )
    return {
        "action": "train",
        "module": "change_detection",
        "dataset": args.dataset,
        "training_method": (
            f"{args.precision} supervised"
            + (" + distillation" if args.distill else "")
        ),
        "trained_samples": len(records),
        "steps": steps,
        "last_loss": round(last_loss, 6),
        "checkpoint": str(output),
        "best_checkpoint": str(best_output) if best_output is not None and best_output.is_file() else None,
        "best_metrics": best_metrics or {},
        "train_jsonl": str(train_jsonl),
        "val_jsonl": str(val_jsonl) if val_jsonl else None,
        "loss": loss_config(args, class_weights),
        "augmentation": augmentations,
        "distillation": {
            "enabled": bool(args.distill),
            "teacher_logits_jsonl": (
                str(teacher_logits_jsonl) if args.distill and teacher_logits_jsonl else None
            ),
            "alpha": args.alpha,
            "temperature": args.temperature,
        },
    }


def loss_config(args: argparse.Namespace, class_weights: list[float] | None) -> dict[str, Any]:
    """Return JSON-serializable loss configuration."""
    return {
        "loss_type": args.loss_type,
        "class_weights": class_weights,
        "dice_weight": args.dice_weight,
        "focal_gamma": args.focal_gamma,
    }


def supervised_change_loss(
    logits,
    masks,
    *,
    loss_type: str,
    class_weights,
    dice_weight: float,
    focal_gamma: float,
    functional,
):
    """Compute CE/focal loss with optional Dice term for class imbalance."""
    if loss_type in {"focal", "focal_dice"}:
        ce_per_pixel = functional.cross_entropy(
            logits,
            masks,
            weight=class_weights,
            reduction="none",
        )
        pt = torch_exp_neg(ce_per_pixel)
        base_loss = ((1.0 - pt) ** focal_gamma * ce_per_pixel).mean()
    else:
        base_loss = functional.cross_entropy(
            logits,
            masks,
            weight=class_weights,
        )
    if loss_type in {"ce_dice", "focal_dice"}:
        base_loss = base_loss + float(dice_weight) * dice_loss(logits, masks, functional)
    return base_loss


def torch_exp_neg(value):
    """Call torch.exp without importing torch at module import time."""
    import torch

    return torch.exp(-value)


def dice_loss(logits, masks, functional):
    """Compute multiclass soft Dice loss."""
    import torch

    num_classes = logits.shape[1]
    probs = functional.softmax(logits, dim=1)
    one_hot = functional.one_hot(masks, num_classes=num_classes).permute(0, 3, 1, 2)
    one_hot = one_hot.to(dtype=probs.dtype)
    dims = (0, 2, 3)
    intersection = (probs * one_hot).sum(dim=dims)
    denominator = probs.sum(dim=dims) + one_hot.sum(dim=dims)
    dice = (2.0 * intersection + 1e-6) / (denominator + 1e-6)
    return 1.0 - torch.mean(dice)


def evaluate_model_masks(
    model,
    loader,
    device,
    precision: str,
    autocast_dtype,
    functional,
) -> dict[str, float]:
    """Evaluate binary change mIoU on a validation loader."""
    import torch

    model.eval()
    intersection = {"background": 0.0, "change": 0.0}
    union = {"background": 0.0, "change": 0.0}
    with torch.inference_mode():
        for batch in loader:
            image_t1 = batch["image_t1"].to(device, dtype=torch.float32)
            image_t2 = batch["image_t2"].to(device, dtype=torch.float32)
            masks = batch["mask"].to(device, dtype=torch.long)
            with torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=device.type == "cuda" and precision in {"fp16", "bf16"},
            ):
                logits = model(image_t1, image_t2)
                if logits.shape[-2:] != masks.shape[-2:]:
                    logits = functional.interpolate(
                        logits,
                        size=masks.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
            pred_change = logits.argmax(dim=1) > 0
            true_change = masks > 0
            pred_bg = ~pred_change
            true_bg = ~true_change
            intersection["change"] += float((pred_change & true_change).sum().item())
            union["change"] += float((pred_change | true_change).sum().item())
            intersection["background"] += float((pred_bg & true_bg).sum().item())
            union["background"] += float((pred_bg | true_bg).sum().item())
    iou_change = _safe_iou(intersection["change"], union["change"])
    iou_background = _safe_iou(intersection["background"], union["background"])
    return {
        "miou": round((iou_change + iou_background) / 2.0, 6),
        "iou_change": round(iou_change, 6),
        "iou_background": round(iou_background, 6),
    }


def _safe_iou(intersection: float, union: float) -> float:
    return 1.0 if union == 0 else intersection / union


def save_training_checkpoint(
    output: Path,
    model,
    args: argparse.Namespace,
    size: tuple[int, int],
    trained_samples: int,
    steps: int,
    teacher_logits_jsonl: Path | None,
    class_weights: list[float] | None,
    augmentations: Sequence[str],
    best_metrics: dict[str, Any] | None,
) -> None:
    """Save TinyCD-Lite checkpoint with training metadata."""
    import torch

    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "meta": {
            "module": "change_detection",
            "model": args.model,
            "dataset": args.dataset,
            "input_size": list(size),
            "trained_samples": trained_samples,
            "steps": steps,
            "loss": loss_config(args, class_weights),
            "augmentation": list(augmentations),
            "best_metrics": best_metrics or {},
            "distillation": {
                "enabled": bool(args.distill),
                "teacher_logits_jsonl": (
                    str(teacher_logits_jsonl) if args.distill and teacher_logits_jsonl else None
                ),
                "alpha": args.alpha,
                "temperature": args.temperature,
            },
        },
    }, output)


def resolve_device(value: str):
    """Return a torch device, falling back to CPU when CUDA is unavailable."""
    import torch

    if value.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(value)


if __name__ == "__main__":
    raise SystemExit(main())

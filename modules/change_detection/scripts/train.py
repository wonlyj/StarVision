"""Training entry point for the change detection module."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence
import argparse
import json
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
    parser.add_argument("--model", default="tinycd", choices=["tinycd", "mcinet", "changeformer_lite"])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--input-size", default="256,256")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="fp16")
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
        "output": args.output,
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


class ChangeDetectionJsonlDataset:
    """Torch dataset for prepared change-detection manifest rows."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        size: tuple[int, int],
        teacher_logits_index: dict[str, Path] | None = None,
    ):
        self.records = records
        self.size = size
        self.teacher_logits_index = teacher_logits_index

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        import torch

        record = self.records[index]
        image_t1 = load_rgb_image(record["image_t1"], "image_t1", self.size)
        image_t2 = load_rgb_image(record["image_t2"], "image_t2", self.size)
        mask = load_mask_array(record["mask"], self.size)
        item = {
            "image_t1": torch.from_numpy(image_t1.transpose(2, 0, 1)),
            "image_t2": torch.from_numpy(image_t2.transpose(2, 0, 1)),
            "mask": torch.from_numpy(mask.astype(np.int64)),
        }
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
            item["teacher_logits"] = torch.from_numpy(teacher_logits)
        return item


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
    dataset = ChangeDetectionJsonlDataset(records, size, teacher_logits_index)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    model = TinyCDLite(num_classes=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda" and args.precision == "fp16"
    )
    autocast_dtype = torch.float16 if args.precision == "fp16" else torch.bfloat16
    steps = 0
    last_loss = 0.0
    model.train()
    for _epoch in range(args.epochs):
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
                loss_hard = functional.cross_entropy(logits, masks)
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
        if args.max_steps > 0 and steps >= args.max_steps:
            break

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "meta": {
            "module": "change_detection",
            "model": args.model,
            "dataset": args.dataset,
            "input_size": list(size),
            "trained_samples": len(records),
            "steps": steps,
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
        "train_jsonl": str(train_jsonl),
        "distillation": {
            "enabled": bool(args.distill),
            "teacher_logits_jsonl": (
                str(teacher_logits_jsonl) if args.distill and teacher_logits_jsonl else None
            ),
            "alpha": args.alpha,
            "temperature": args.temperature,
        },
    }


def resolve_device(value: str):
    """Return a torch device, falling back to CPU when CUDA is unavailable."""
    import torch

    if value.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(value)


if __name__ == "__main__":
    raise SystemExit(main())

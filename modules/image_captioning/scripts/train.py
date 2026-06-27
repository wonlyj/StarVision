"""Skeleton QLoRA training entry point for image captioning."""

from __future__ import annotations

from typing import Any, Optional, Sequence
import argparse
import json
import sys


def build_parser() -> argparse.ArgumentParser:
    """Build the image-captioning training parser."""
    parser = argparse.ArgumentParser(description="Train image-captioning LoRA")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dataset", default="VRSBench")
    parser.add_argument("--data-root", default="datasets/VRSBench")
    parser.add_argument("--base-model", default="models/Qwen2-VL-2B-Instruct")
    parser.add_argument("--output", default="modules/image_captioning/weights/lora_adapter")
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--precision", default="8bit")
    return parser


def print_json(payload: dict[str, Any]) -> None:
    """Print terminal-safe JSON for Windows shells."""
    print(json.dumps(payload, ensure_ascii=True, indent=2))


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run or describe the image-captioning training job."""
    parser = build_parser()
    args = parser.parse_args(argv)
    plan = {
        "action": "train",
        "module": "image_captioning",
        "dataset": args.dataset,
        "training_method": "8-bit QLoRA",
        "base_model": args.base_model,
        "data_root": args.data_root,
        "adapter_output": args.output,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "precision": args.precision,
        "status": "skeleton",
    }
    if args.dry_run:
        print_json(plan)
        return 0

    print(
        "image_captioning training is not implemented in the skeleton phase; "
        "use --dry-run now and add the real QLoRA launcher in the training phase.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

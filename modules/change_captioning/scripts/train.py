"""QLoRA training entry point for change captioning."""

from __future__ import annotations

from typing import Optional, Sequence
import argparse
import json
import sys


def build_parser() -> argparse.ArgumentParser:
    """Build the change-captioning training parser."""
    parser = argparse.ArgumentParser(description="Train change-captioning LoRA")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dataset", default="LEVIR-MCI")
    parser.add_argument("--data-root")
    parser.add_argument("--base-model", default="Qwen/Qwen2-VL-2B-Instruct")
    parser.add_argument("--output", default="modules/change_captioning/weights/lora_adapter")
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--precision", default="8bit")
    parser.add_argument("--use-4bit", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run or describe the QLoRA training job."""
    parser = build_parser()
    args = parser.parse_args(argv)
    training_method = "4-bit QLoRA" if args.use_4bit else "8-bit QLoRA"
    plan = {
        "action": "train",
        "module": "change_captioning",
        "dataset": args.dataset,
        "training_method": training_method,
        "base_model": args.base_model,
        "adapter_output": args.output,
        "lora_r": args.lora_r,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "precision": args.precision,
        "requires": [
            "LEVIR-MCI image pairs with five reference captions per pair",
            "Qwen2-VL-2B base model available on the AutoDL instance",
        ],
    }
    if args.data_root:
        plan["data_root"] = args.data_root

    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    print(
        "not implemented: full QLoRA training is documented as a dry-run "
        "plan; run it on AutoDL after preparing LEVIR-MCI conversations.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

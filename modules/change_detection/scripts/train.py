"""Training entry point for the change detection module."""

from __future__ import annotations

from typing import Optional, Sequence
import argparse
import json
import sys


def build_parser() -> argparse.ArgumentParser:
    """Build the change-detection training parser."""
    parser = argparse.ArgumentParser(description="Train TinyCD for change detection")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dataset", default="LEVIR-MCI")
    parser.add_argument("--data-root")
    parser.add_argument("--output", default="modules/change_detection/weights/change_detector.pth")
    parser.add_argument("--model", default="tinycd", choices=["tinycd", "mcinet", "changeformer_lite"])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--precision", default="fp16")
    parser.add_argument("--distill", action="store_true")
    return parser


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
        "requires": [
            "LEVIR-MCI image pairs and masks",
            "optional MCI/MCINet teacher checkpoint for distillation",
        ],
    }
    if args.data_root:
        plan["data_root"] = args.data_root

    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    print(
        "not implemented: full TinyCD training is prepared as a dry-run plan; "
        "run it on AutoDL after adding the dataset loader and training loop.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

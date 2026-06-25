"""Evaluation entry point for the change detection module."""

from __future__ import annotations

from typing import Optional, Sequence
import argparse
import json
import sys


def build_parser() -> argparse.ArgumentParser:
    """Build the change-detection evaluation parser."""
    parser = argparse.ArgumentParser(description="Evaluate change detection")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dataset", default="LEVIR-MCI")
    parser.add_argument("--data-root")
    parser.add_argument("--checkpoint", default="modules/change_detection/weights/change_detector.pth")
    parser.add_argument("--batch-size", type=int, default=16)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run or describe the MIoU evaluation job."""
    parser = build_parser()
    args = parser.parse_args(argv)

    plan = {
        "action": "evaluate",
        "module": "change_detection",
        "dataset": args.dataset,
        "metrics": ["miou"],
        "checkpoint": args.checkpoint,
        "batch_size": args.batch_size,
    }
    if args.data_root:
        plan["data_root"] = args.data_root

    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    print(
        "not implemented: full change-detection evaluation requires the "
        "trained TinyCD checkpoint and LEVIR-MCI masks on AutoDL.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Skeleton evaluation entry point for image captioning."""

from __future__ import annotations

from typing import Any, Optional, Sequence
import argparse
import json
import sys


METRICS = ["bleu_4", "meteor", "rouge_l", "cider", "chair"]


def build_parser() -> argparse.ArgumentParser:
    """Build the image-captioning evaluation parser."""
    parser = argparse.ArgumentParser(description="Evaluate image captioning")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dataset", default="VRSBench")
    parser.add_argument("--data-root", default="datasets/VRSBench")
    parser.add_argument("--adapter-path", default="modules/image_captioning/weights/lora_adapter")
    parser.add_argument("--predictions")
    parser.add_argument("--references")
    parser.add_argument("--output")
    return parser


def print_json(payload: dict[str, Any]) -> None:
    """Print terminal-safe JSON for Windows shells."""
    print(json.dumps(payload, ensure_ascii=True, indent=2))


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run or describe the image-captioning evaluation job."""
    parser = build_parser()
    args = parser.parse_args(argv)
    plan = {
        "action": "evaluate",
        "module": "image_captioning",
        "dataset": args.dataset,
        "data_root": args.data_root,
        "adapter_path": args.adapter_path,
        "metrics": METRICS,
        "status": "skeleton",
    }
    if args.dry_run:
        print_json(plan)
        return 0

    print(
        "image_captioning evaluation is not implemented in the skeleton phase; "
        "use --dry-run now and add metric computation in the training phase.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

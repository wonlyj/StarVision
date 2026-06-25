"""Evaluation entry point for change captioning."""

from __future__ import annotations

from typing import Optional, Sequence
import argparse
import json
import sys


METRICS = ["bleu_4", "meteor", "rouge_l", "cider_d"]


def build_parser() -> argparse.ArgumentParser:
    """Build the change-captioning evaluation parser."""
    parser = argparse.ArgumentParser(description="Evaluate change captioning")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dataset", default="LEVIR-MCI")
    parser.add_argument("--data-root")
    parser.add_argument("--adapter-path", default="modules/change_captioning/weights/lora_adapter")
    parser.add_argument("--language", default="en", choices=["zh", "en"])
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run or describe the captioning metric evaluation job."""
    parser = build_parser()
    args = parser.parse_args(argv)
    plan = {
        "action": "evaluate",
        "module": "change_captioning",
        "dataset": args.dataset,
        "metrics": METRICS,
        "adapter_path": args.adapter_path,
        "language": args.language,
    }
    if args.data_root:
        plan["data_root"] = args.data_root

    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    print(
        "not implemented: full caption metric evaluation requires a trained "
        "LoRA adapter and LEVIR-MCI reference captions on AutoDL.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

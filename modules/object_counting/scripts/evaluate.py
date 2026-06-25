"""Evaluation entry point for the object-counting module."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence
import argparse
import json
import sys

import yaml


MODULE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = MODULE_ROOT / "configs" / "eval.yaml"


def build_parser() -> argparse.ArgumentParser:
    """Build the module evaluation parser."""
    parser = argparse.ArgumentParser(
        description="Evaluate StarVision object counting"
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--dataset", default="VRSBench")
    parser.add_argument("--split", default="val")
    parser.add_argument("--checkpoint")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _load_yaml(path_value: str) -> Dict[str, Any]:
    path = Path(path_value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation config not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("Evaluation config root must be an object")
    return data


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Validate the evaluation plan and support unified-entry dry runs."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = _load_yaml(args.config)
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"[object_counting evaluate] {error}", file=sys.stderr)
        return 2

    plan = {
        "module": "object_counting",
        "action": "evaluate",
        "config": str(Path(args.config).resolve()),
        "dataset": args.dataset,
        "split": args.split or config.get("split", "val"),
        "checkpoint": args.checkpoint,
        "metrics": config.get("metrics", ["accuracy", "mae", "rmse"]),
        "dry_run": bool(args.dry_run),
    }
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    print(
        "[object_counting evaluate] Evaluation is intentionally not enabled "
        "in the integration skeleton. Use --dry-run until a trained "
        "checkpoint is available.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

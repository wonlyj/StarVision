"""Training entry point for the object-counting detector."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence
import argparse
import json
import sys

import yaml


MODULE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = MODULE_ROOT / "configs" / "default.yaml"


def build_parser() -> argparse.ArgumentParser:
    """Build the module training parser."""
    parser = argparse.ArgumentParser(
        description="Train the StarVision object-counting detector"
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16"],
    )
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _load_yaml(path_value: str) -> Dict[str, Any]:
    path = Path(path_value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Training config not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("Training config root must be an object")
    return data


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Validate the training plan; full training is added after model selection."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = _load_yaml(args.config)
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"[object_counting train] {error}", file=sys.stderr)
        return 2

    plan = {
        "module": "object_counting",
        "action": "train",
        "config": str(Path(args.config).resolve()),
        "precision": args.precision or config.get("precision", "fp16"),
        "data_root": args.data_root,
        "output_dir": args.output_dir
        or config.get("training", {}).get(
            "output_dir",
            "modules/object_counting/outputs",
        ),
        "dry_run": bool(args.dry_run),
    }
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    print(
        "[object_counting train] Training is intentionally not enabled in "
        "the integration skeleton. Use --dry-run until the detector and "
        "dataset conversion pipeline are approved.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

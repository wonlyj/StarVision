"""Training entry point for the object-counting detector."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence
import argparse
import json
import logging
import sys

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.object_counting.src.training import train_detector


MODULE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = MODULE_ROOT / "configs" / "default.yaml"


def build_parser() -> argparse.ArgumentParser:
    """Build the module training parser."""
    parser = argparse.ArgumentParser(
        description="Train the StarVision object-counting detector"
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--resume")
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-val-samples", type=int)
    parser.add_argument("--rebuild-manifests", action="store_true")
    parser.add_argument("--teacher-pseudo-manifest")
    parser.add_argument("--distill-weight", type=float)
    parser.add_argument("--count-loss-weight", type=float)
    parser.add_argument("--hard-label-weight", type=float)
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16"],
    )
    parser.add_argument("--device")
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


def _apply_loss_overrides(config: Dict[str, Any], args: argparse.Namespace) -> None:
    training = config.setdefault("training", {})
    loss = training.setdefault("loss", {})
    if args.distill_weight is not None:
        loss["distill_weight"] = float(args.distill_weight)
    if args.count_loss_weight is not None:
        loss["count_loss_weight"] = float(args.count_loss_weight)
    if args.hard_label_weight is not None:
        loss["hard_label_weight"] = float(args.hard_label_weight)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run dry-run validation or launch real detector training."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = _load_yaml(args.config)
        _apply_loss_overrides(config, args)
        training_config = config.get("training", {})
        data_config = config.get("data", {})
        plan = {
            "module": "object_counting",
            "action": "train",
            "config": str(Path(args.config).resolve()),
            "precision": args.precision or config.get("precision", "fp16"),
            "device": args.device or config.get("device", "cuda:0"),
            "data_root": args.data_root
            or data_config.get("vrsbench_path", "datasets/VRSBench"),
            "output_dir": args.output_dir
            or training_config.get(
                "output_dir",
                "modules/object_counting/outputs",
            ),
            "epochs": args.epochs or training_config.get("epochs", 300),
            "batch_size": args.batch_size
            or training_config.get("batch_size", 32),
            "num_workers": (
                args.num_workers
                if args.num_workers is not None
                else training_config.get("num_workers", 4)
            ),
            "learning_rate": args.learning_rate
            or training_config.get("learning_rate", 1e-3),
            "resume": args.resume,
            "max_train_samples": args.max_train_samples,
            "max_val_samples": args.max_val_samples,
            "teacher_pseudo_manifest": args.teacher_pseudo_manifest,
            "rebuild_manifests": bool(args.rebuild_manifests),
            "dry_run": bool(args.dry_run),
        }
        if args.dry_run:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 0

        result = train_detector(
            config=config,
            data_root=plan["data_root"],
            output_dir=plan["output_dir"],
            epochs=int(plan["epochs"]),
            batch_size=int(plan["batch_size"]),
            num_workers=int(plan["num_workers"]),
            learning_rate=float(plan["learning_rate"]),
            precision=str(plan["precision"]),
            device=str(plan["device"]),
            max_train_samples=args.max_train_samples,
            max_val_samples=args.max_val_samples,
            teacher_pseudo_manifest=args.teacher_pseudo_manifest,
            resume=args.resume,
            rebuild_manifests=bool(args.rebuild_manifests),
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (
        OSError,
        ValueError,
        RuntimeError,
        yaml.YAMLError,
        ImportError,
    ) as error:
        print(f"[object_counting train] {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

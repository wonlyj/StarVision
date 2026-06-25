"""Train the visual-grounding head on human-annotated VRSBench data."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence
import argparse
import json
import logging
import sys

import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.loader import load_config, load_module_config
from modules.visual_grounding.src.data import (
    GroundingFeatureDataset,
    cache_visual_features,
    convert_vrsbench_split,
    grounding_collate_fn,
    load_manifest,
)
from modules.visual_grounding.src.model import GroundingHead
from modules.visual_grounding.src.training import train_grounding_head
from shared.mllm_runtime import clear_shared_mllm_runtimes
from shared.vision_encoder import SharedVisionEncoder


DEFAULT_MODULE_CONFIG = (
    PROJECT_ROOT / "modules" / "visual_grounding" / "configs" / "default.yaml"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train StarVision visual grounding on VRSBench"
    )
    parser.add_argument(
        "--global-config",
        default=str(PROJECT_ROOT / "configs" / "default.yaml"),
    )
    parser.add_argument("--config", default=str(DEFAULT_MODULE_CONFIG))
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16"],
    )
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--resume")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--rebuild-manifests", action="store_true")
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument("--skip-cache-build", action="store_true")
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-val-samples", type=int)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        global_config = load_config(args.global_config)
        module_config = load_module_config(
            "visual_grounding",
            global_config,
            args.config,
        )
        training = module_config.get("training", {})
        data_root = _resolve_path(
            args.data_root
            or module_config.get("data", {}).get(
                "dataset_path",
                global_config["datasets"]["vrsbench_path"],
            )
        )
        output_dir = _resolve_path(
            args.output_dir
            or training.get(
                "output_dir",
                "modules/visual_grounding/outputs/vrsbench_baseline",
            )
        )
        plan = {
            "module": "visual_grounding",
            "action": "train",
            "dataset": "VRSBench human annotations",
            "data_root": str(data_root),
            "output_dir": str(output_dir),
            "precision": args.precision
            or module_config.get("precision", "fp32"),
            "epochs": args.epochs or training.get("epochs", 50),
            "batch_size": args.batch_size
            or training.get("batch_size", 16),
            "num_workers": (
                args.num_workers
                if args.num_workers is not None
                else training.get("num_workers", 4)
            ),
            "learning_rate": args.learning_rate
            or training.get("learning_rate", 1e-4),
            "prepare_only": args.prepare_only,
            "skip_cache_build": args.skip_cache_build,
            "max_train_samples": args.max_train_samples,
            "max_val_samples": args.max_val_samples,
        }
        if args.dry_run:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 0

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest_dir = output_dir / "manifests"
        cache_dir = output_dir / "feature_cache"
        manifests = {
            split: manifest_dir / f"{split}.jsonl"
            for split in ("train", "val")
        }
        for split, manifest_path in manifests.items():
            if args.rebuild_manifests or not manifest_path.is_file():
                stats = convert_vrsbench_split(
                    data_root,
                    split,
                    manifest_path,
                )
                logging.info("Converted %s manifest: %s", split, stats)

        records = {
            "train": load_manifest(
                manifests["train"],
                max_samples=args.max_train_samples,
            ),
            "val": load_manifest(
                manifests["val"],
                max_samples=args.max_val_samples,
            ),
        }
        if not args.skip_cache_build:
            encoder = SharedVisionEncoder(
                module_config["vision_encoder"]
            )
            for split in ("train", "val"):
                stats = cache_visual_features(
                    records[split],
                    dataset_root=data_root,
                    cache_root=cache_dir,
                    encoder=encoder,
                    overwrite=args.overwrite_cache,
                )
                logging.info("Prepared %s feature cache: %s", split, stats)
            del encoder
            clear_shared_mllm_runtimes()
        if args.prepare_only:
            print(json.dumps({
                **plan,
                "train_samples": len(records["train"]),
                "val_samples": len(records["val"]),
                "cache_dir": str(cache_dir),
            }, ensure_ascii=False, indent=2))
            return 0

        model_config = _model_config(module_config)
        train_dataset = GroundingFeatureDataset(
            manifests["train"],
            cache_root=cache_dir,
            text_vocabulary_size=model_config["text_vocabulary_size"],
            max_text_tokens=model_config["max_text_tokens"],
            max_samples=args.max_train_samples,
        )
        val_dataset = GroundingFeatureDataset(
            manifests["val"],
            cache_root=cache_dir,
            text_vocabulary_size=model_config["text_vocabulary_size"],
            max_text_tokens=model_config["max_text_tokens"],
            max_samples=args.max_val_samples,
        )
        loader_kwargs = {
            "batch_size": int(plan["batch_size"]),
            "num_workers": int(plan["num_workers"]),
            "collate_fn": grounding_collate_fn,
            "pin_memory": str(module_config.get("device", "")).startswith(
                "cuda"
            ),
        }
        train_loader = DataLoader(
            train_dataset,
            shuffle=True,
            drop_last=False,
            **loader_kwargs,
        )
        val_loader = DataLoader(
            val_dataset,
            shuffle=False,
            drop_last=False,
            **loader_kwargs,
        )
        result = train_grounding_head(
            GroundingHead(**model_config),
            train_loader,
            val_loader,
            device=str(module_config.get("device", "cuda:0")),
            precision=str(plan["precision"]),
            epochs=int(plan["epochs"]),
            learning_rate=float(plan["learning_rate"]),
            weight_decay=float(training.get("weight_decay", 0.01)),
            output_dir=output_dir,
            loss_config=training.get("loss", {}),
            resume_path=args.resume,
            seed=int(training.get("seed", 42)),
            gradient_clip_norm=float(
                training.get("gradient_clip_norm", 1.0)
            ),
        )
        print(json.dumps({
            **plan,
            **result,
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset),
        }, ensure_ascii=False, indent=2))
        return 0
    except Exception as error:
        logging.exception("Visual grounding training failed")
        print(
            f"[visual_grounding train] "
            f"{type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 2


def _model_config(config: dict) -> dict:
    return {
        "visual_feature_dim": int(config.get("visual_feature_dim", 1024)),
        "hidden_dim": int(config.get("hidden_dim", 256)),
        "text_vocabulary_size": int(
            config.get("text_vocabulary_size", 4096)
        ),
        "max_text_tokens": int(config.get("max_text_tokens", 32)),
    }


def _resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


if __name__ == "__main__":
    raise SystemExit(main())

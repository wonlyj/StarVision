"""Evaluate a segmentation checkpoint on a fixed Potsdam manifest."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence
import argparse
import json
import sys

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.semantic_segmentation.src.data import load_manifest
from modules.semantic_segmentation.src.model import load_segmentation_head
from modules.semantic_segmentation.src.training import build_loader, run_segmentation_epoch
from shared.eo_encoder import get_shared_eo_encoder


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate StarVision semantic segmentation")
    parser.add_argument("--config")
    parser.add_argument("--dataset", default="ISPRS-Potsdam")
    parser.add_argument("--processed-root", default="datasets/potsdam")
    parser.add_argument("--prepared-root", default="datasets/potsdam_prepared_v1")
    parser.add_argument("--manifest", default="datasets/potsdam_prepared_v1/manifests/val.jsonl")
    parser.add_argument("--encoder-checkpoint", default="shared/weights/eo_encoder.pth")
    parser.add_argument("--checkpoint", default="modules/semantic_segmentation/weights/segmenter_head.pth")
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="bf16")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dataset not in {"all", "ISPRS-Potsdam", "Potsdam"}:
        print("[semantic_segmentation evaluate] dataset must be ISPRS-Potsdam, Potsdam, or all")
        return 2
    plan = vars(args).copy()
    plan.update({"module": "semantic_segmentation", "action": "evaluate"})
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    try:
        device = torch.device(args.device)
        dtype = torch.float32 if device.type == "cpu" or args.precision == "fp32" else (torch.float16 if args.precision == "fp16" else torch.bfloat16)
        encoder, _ = get_shared_eo_encoder(args.encoder_checkpoint, device=str(device), dtype=dtype)
        model, metadata = load_segmentation_head(args.checkpoint, encoder, args.encoder_checkpoint)
        model.to(device=device, dtype=dtype).eval()
        rows = load_manifest(args.manifest)
        loader = build_loader(rows, args.processed_root, args.prepared_root, crop_size=args.crop_size, batch_size=args.batch_size, num_workers=args.num_workers, augment=False, shuffle=False)
        metrics = run_segmentation_epoch(model, loader, device=device, precision=args.precision)
        result = {"module": "semantic_segmentation", "dataset": "ISPRS Potsdam", "manifest": str(Path(args.manifest).resolve()), "label_map_id": metadata.get("label_map_id"), "metrics": metrics}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"[semantic_segmentation evaluate] {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

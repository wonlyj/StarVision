"""Evaluation entry point for the change detection module."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence
import argparse
import json
import logging
import sys

import numpy as np

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the change-detection evaluation parser."""
    parser = argparse.ArgumentParser(description="Evaluate change detection")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dataset", default="LEVIR-MCI")
    parser.add_argument("--data-root")
    parser.add_argument("--checkpoint", default="modules/change_detection/weights/change_detector.pth")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--predictions")
    parser.add_argument("--references")
    parser.add_argument("--output")
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        metavar="NAME=CHECKPOINT",
        help="Compare named round-two checkpoints on the local full val set.",
    )
    parser.add_argument(
        "--report-dir",
        default="docs/second-round-evaluation/change_detection",
    )
    parser.add_argument(
        "--work-dir",
        default=".evaluation-artifacts/second-round/change_detection",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--input-size", default="256,256")
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--expected-samples", type=int, default=1333)
    parser.add_argument("--repetitions", type=int, default=2)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run or describe the MIoU evaluation job."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.candidate:
        return run_local_candidates(args)

    plan = {
        "action": "evaluate",
        "module": "change_detection",
        "dataset": args.dataset,
        "metrics": [
            "miou",
            "iou_background",
            "iou_change",
            "precision_change",
            "recall_change",
            "f1_change",
        ],
        "checkpoint": args.checkpoint,
        "batch_size": args.batch_size,
    }
    if args.data_root:
        plan["data_root"] = args.data_root

    if args.dry_run:
        print_json(plan)
        return 0

    if not args.predictions or not args.references:
        print(
            "--predictions and --references are required unless --dry-run is used",
            file=sys.stderr,
        )
        return 2

    try:
        result = evaluate_mask_files(Path(args.predictions), Path(args.references))
        if args.output:
            output = Path(args.output).expanduser().resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        print_json(result)
        return 0
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 2


def run_local_candidates(args: argparse.Namespace) -> int:
    """Run the second-round local comparison requested through the unified CLI."""
    from modules.change_detection.scripts.second_round_evaluation import (
        LocalEvaluationConfig,
        build_local_evaluation_plan,
        parse_candidate,
        run_local_candidate_evaluation,
    )
    from modules.change_detection.scripts.train import parse_input_size

    if not args.data_root:
        logger.error("--data-root is required with --candidate")
        return 2
    try:
        config = LocalEvaluationConfig(
            data_root=Path(args.data_root).expanduser().resolve(),
            report_dir=Path(args.report_dir).expanduser().resolve(),
            work_dir=Path(args.work_dir).expanduser().resolve(),
            device=args.device,
            input_size=parse_input_size(args.input_size),
            confidence_threshold=args.confidence_threshold,
            expected_samples=args.expected_samples,
            repetitions=args.repetitions,
        )
        candidates = [parse_candidate(value) for value in args.candidate]
        if args.dry_run:
            print_json(build_local_evaluation_plan(config, candidates))
            return 0
        print_json(run_local_candidate_evaluation(config, candidates))
        return 0
    except Exception as exc:
        logger.error("%s", exc)
        return 2


def print_json(payload: dict[str, Any]) -> None:
    """Print terminal-safe JSON for GBK Windows shells."""
    print(json.dumps(payload, ensure_ascii=True, indent=2))


def evaluate_mask_files(
    predictions_path: Path,
    references_path: Path,
) -> dict[str, Any]:
    """Evaluate predicted change masks against reference masks."""
    from modules.change_detection.scripts.second_round_evaluation import (
        binary_segmentation_metrics,
    )

    predictions = load_mask_records(predictions_path)
    references = load_mask_records(references_path)
    prediction_ids = set(predictions)
    reference_ids = set(references)
    missing = sorted(reference_ids - prediction_ids)
    unexpected = sorted(prediction_ids - reference_ids)
    if missing or unexpected:
        raise ValueError(
            "mask id mismatch: "
            f"missing={len(missing)} {missing[:5]}, "
            f"unexpected={len(unexpected)} {unexpected[:5]}"
        )

    ordered_ids = sorted(reference_ids)
    metrics = binary_segmentation_metrics(
        [predictions[sample_id] for sample_id in ordered_ids],
        [references[sample_id] for sample_id in ordered_ids],
    )
    valid_pixels = metrics.pop("valid_pixels")
    return {
        "action": "evaluate",
        "module": "change_detection",
        "expected_samples": len(references),
        "prediction_samples": len(predictions),
        "evaluated_samples": len(references),
        "valid_pixels": valid_pixels,
        "coverage": 1.0,
        "metrics": {name: round(value, 6) for name, value in metrics.items()},
    }


def load_mask_records(path: Path) -> dict[str, np.ndarray]:
    """Load JSONL rows with id and mask path."""
    rows = load_jsonl(path)
    records: dict[str, np.ndarray] = {}
    manifest = path.expanduser().resolve()
    for line_number, row in enumerate(rows, 1):
        sample_id = str(row.get("id", "")).strip()
        mask_path = row.get("mask") or row.get("mask_path") or row.get("change_mask")
        if not sample_id or not isinstance(mask_path, str) or not mask_path.strip():
            raise ValueError(f"mask row {line_number} must include id and mask path")
        if sample_id in records:
            raise ValueError(f"duplicate id in {manifest}: {sample_id}")
        resolved_mask = Path(mask_path).expanduser()
        if not resolved_mask.is_absolute():
            resolved_mask = manifest.parent / resolved_mask
        records[sample_id] = load_binary_mask(resolved_mask)
    if not records:
        raise ValueError(f"no mask records found in {path}")
    return records


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSONL records."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def load_binary_mask(path: Path) -> np.ndarray:
    """Load any non-zero mask label as changed."""
    from PIL import Image

    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"mask file not found: {path}")
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"), dtype=np.uint8)
    return (array > 0).astype(bool)


def mask_metrics(prediction: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """Compute binary change-detection metrics for one sample."""
    if prediction.shape != reference.shape:
        raise ValueError(
            f"mask shape mismatch: prediction {prediction.shape}, reference {reference.shape}"
        )
    pred_change = prediction.astype(bool)
    ref_change = reference.astype(bool)
    pred_background = ~pred_change
    ref_background = ~ref_change
    iou_background = iou(pred_background, ref_background)
    iou_change = iou(pred_change, ref_change)
    true_positive = float(np.count_nonzero(pred_change & ref_change))
    false_positive = float(np.count_nonzero(pred_change & ~ref_change))
    false_negative = float(np.count_nonzero(~pred_change & ref_change))
    precision = divide(true_positive, true_positive + false_positive)
    recall = divide(true_positive, true_positive + false_negative)
    f1 = divide(2 * precision * recall, precision + recall)
    return {
        "miou": (iou_background + iou_change) / 2.0,
        "iou_background": iou_background,
        "iou_change": iou_change,
        "precision_change": precision,
        "recall_change": recall,
        "f1_change": f1,
    }


def iou(left: np.ndarray, right: np.ndarray) -> float:
    """Return IoU, treating two empty sets as perfect overlap."""
    union = float(np.count_nonzero(left | right))
    if union == 0.0:
        return 1.0
    intersection = float(np.count_nonzero(left & right))
    return intersection / union


def divide(numerator: float, denominator: float) -> float:
    """Safely divide metric components."""
    if denominator == 0.0:
        return 0.0
    return numerator / denominator


def average(values: Any) -> float:
    """Average a finite iterable."""
    values = list(values)
    if not values:
        return 0.0
    return sum(values) / len(values)


if __name__ == "__main__":
    raise SystemExit(main())

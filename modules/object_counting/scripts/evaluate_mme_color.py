"""Evaluate color-conditioned MME-RealWorld counting without rewriting history."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Optional, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.object_counting import ObjectCountingModule
from modules.object_counting.scripts.evaluate_mme import parse_mme_count_sample
from modules.object_counting.src.metrics import CountingMetricAccumulator
from shared.attribute_filters import extract_color


ModuleCallable = Callable[[Dict[str, Any]], Dict[str, Any]]


def parse_mme_color_count_sample(
    sample: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Parse one supported MME count question with an explicit color condition."""
    parsed = parse_mme_count_sample(sample)
    if parsed is None:
        return None
    color = extract_color(str(sample.get("Text", "")))
    if color is None:
        return None
    parsed["attribute_filters"] = {"color": color}
    return parsed


def evaluate_color_conditioned_samples(
    raw_samples: Sequence[Dict[str, Any]],
    *,
    dataset_root: Path,
    module: ModuleCallable,
    max_samples: int | None = None,
) -> Dict[str, Any]:
    """Evaluate color-conditioned count questions through the module interface."""
    all_parsed = [
        item
        for item in (
            parse_mme_color_count_sample(sample) for sample in raw_samples
        )
        if item is not None
    ]
    selected = all_parsed[:max_samples] if max_samples is not None else all_parsed
    accumulator = CountingMetricAccumulator()
    multiple_choice_correct = 0
    evaluated = 0
    missing_images = 0
    for sample in selected:
        image = dataset_root / str(sample["image"])
        if not image.is_file():
            missing_images += 1
            continue
        inputs: Dict[str, Any] = {
            "image": str(image),
            "object_type": sample["object_type"],
            "attribute_filters": dict(sample["attribute_filters"]),
        }
        if sample["region"]:
            inputs.update({"region": sample["region"], "counting_mode": "regional"})
        result = module(inputs)
        if result.get("status") != "success":
            raise RuntimeError(f"MME color-conditioned inference failed: {result}")
        predicted = int(result["count"])
        accumulator.update(
            class_name=sample["object_type"],
            predicted_count=predicted,
            target_count=int(sample["target_count"]),
        )
        choices = sample["numeric_choices"]
        if choices:
            predicted_letter = min(
                choices,
                key=lambda letter: (abs(choices[letter] - predicted), letter),
            )
            multiple_choice_correct += int(
                predicted_letter == sample["ground_truth_letter"]
            )
        evaluated += 1
    return {
        "color_conditioned_questions_total": len(all_parsed),
        "selected_questions": len(selected),
        "evaluated": evaluated,
        "missing_images": missing_images,
        "multiple_choice_accuracy": (
            multiple_choice_correct / evaluated if evaluated else 0.0
        ),
        "count_metrics": accumulator.compute(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Color-conditioned MME-RealWorld count evaluation"
    )
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--annotation")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-json")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--precision", choices=["fp32", "fp16", "bf16"], default="bf16"
    )
    parser.add_argument("--min-confidence", type=float, default=0.3)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        root = Path(args.dataset_root).expanduser().resolve()
        annotation = (
            Path(args.annotation).expanduser().resolve()
            if args.annotation
            else root / "MME_RealWorld.json"
        )
        plan = {
            "module": "object_counting",
            "action": "mme_color_conditioned_evaluation",
            "dataset_root": str(root),
            "annotation": str(annotation),
            "checkpoint": str(Path(args.checkpoint).expanduser()),
            "max_samples": args.max_samples,
            "selection_use": "post_selection_color_stress_only",
            "dry_run": bool(args.dry_run),
        }
        if args.dry_run:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 0
        raw_samples = json.loads(annotation.read_text(encoding="utf-8"))
        module = ObjectCountingModule({
            "mock_mode": False,
            "checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
            "device": args.device,
            "precision": args.precision,
            "min_confidence": args.min_confidence,
        })
        metrics = evaluate_color_conditioned_samples(
            raw_samples,
            dataset_root=root,
            module=module,
            max_samples=args.max_samples,
        )
        result = {
            **plan,
            "dry_run": False,
            "raw_questions": len(raw_samples),
            **metrics,
            "limitations": [
                "Color filtering uses deterministic RGB evidence inside detected boxes",
                "Low resolution, shadows, and false-color imagery can reduce reliability",
                "Results are post-selection stress evidence only",
            ],
        }
        if args.output_json:
            output = Path(args.output_json).expanduser()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        print(f"[object_counting evaluate_mme_color] {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

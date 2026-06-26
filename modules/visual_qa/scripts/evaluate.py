"""Evaluation entry point for visual question answering."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence
import argparse
import json
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.visual_qa.src.utils import (
    classify_question_type,
    normalize_answer,
    should_refuse,
)


METRICS = ["accuracy", "accuracy_by_type", "refusal_accuracy"]


def build_parser() -> argparse.ArgumentParser:
    """Build the visual-QA evaluation parser."""
    parser = argparse.ArgumentParser(description="Evaluate visual QA")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dataset", default="VRSBench")
    parser.add_argument("--data-root")
    parser.add_argument("--adapter-path", default="modules/visual_qa/weights/lora_adapter")
    parser.add_argument("--predictions")
    parser.add_argument("--references")
    parser.add_argument("--output")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run or describe the visual-QA metric evaluation job."""
    parser = build_parser()
    args = parser.parse_args(argv)
    plan = {
        "action": "evaluate",
        "module": "visual_qa",
        "dataset": args.dataset,
        "metrics": METRICS,
        "adapter_path": args.adapter_path,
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
        result = evaluate_prediction_file(
            Path(args.predictions),
            Path(args.references),
            dataset=args.dataset,
        )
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


def print_json(payload: dict[str, Any]) -> None:
    """Print terminal-safe JSON for GBK Windows shells."""
    print(json.dumps(payload, ensure_ascii=True, indent=2))


def evaluate_prediction_file(
    predictions_path: Path,
    references_path: Path,
    *,
    dataset: str = "VRSBench",
) -> dict[str, Any]:
    """Evaluate answer predictions against reference JSONL records."""
    predictions = load_predictions(predictions_path)
    references = load_references(references_path)
    per_type: dict[str, list[bool]] = defaultdict(list)
    refusal_matches: list[bool] = []
    matched = 0
    correct = 0

    for sample_id, prediction in predictions.items():
        reference = references.get(sample_id)
        if reference is None:
            continue
        matched += 1
        expected_answer = normalize_answer(reference["answer"])
        predicted_answer = normalize_answer(prediction["answer"])
        is_correct = expected_answer == predicted_answer
        correct += int(is_correct)
        question_type = str(reference.get("question_type") or "scene")
        per_type[question_type].append(is_correct)
        expected_refusal = bool(reference.get("refusal", False))
        predicted_refusal = bool(
            prediction.get("refusal", should_refuse(str(prediction["answer"])))
        )
        refusal_matches.append(expected_refusal == predicted_refusal)

    if matched == 0:
        raise ValueError("no prediction ids matched reference ids")

    return {
        "action": "evaluate",
        "module": "visual_qa",
        "dataset": dataset,
        "evaluated_samples": matched,
        "metrics": {
            "accuracy": round(correct / matched, 6),
            "accuracy_by_type": {
                key: round(sum(values) / len(values), 6)
                for key, values in sorted(per_type.items())
            },
            "refusal_accuracy": round(
                sum(refusal_matches) / len(refusal_matches),
                6,
            ),
        },
    }


def load_predictions(path: Path) -> dict[str, dict[str, Any]]:
    """Load prediction answers keyed by sample id."""
    rows = load_jsonl(path)
    predictions: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample_id = str(row.get("id", ""))
        answer = row.get("answer") or row.get("prediction")
        if sample_id and answer is not None:
            predictions[sample_id] = {
                "answer": str(answer),
                "refusal": row.get("refusal"),
            }
    if not predictions:
        raise ValueError(f"no predictions found in {path}")
    return predictions


def load_references(path: Path) -> dict[str, dict[str, Any]]:
    """Load reference answers keyed by sample id."""
    rows = load_jsonl(path)
    references: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample_id = str(row.get("id", ""))
        answer = row.get("answer") or row.get("gt_answer") or row.get("label")
        if not sample_id or answer is None:
            continue
        question = str(row.get("question", ""))
        question_type = str(row.get("question_type") or classify_question_type(question))
        references[sample_id] = {
            "answer": str(answer),
            "question_type": question_type,
            "refusal": bool(row.get("refusal", False)),
        }
    if not references:
        raise ValueError(f"no references found in {path}")
    return references


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSONL records."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


if __name__ == "__main__":
    raise SystemExit(main())

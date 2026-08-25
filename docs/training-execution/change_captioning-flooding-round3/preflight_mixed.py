"""Validate the mixed JSONL contract before a flooding-mixed Round 3 run."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def resolve_image(path_value: str, image_root: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    resolved = (image_root / path).resolve()
    try:
        resolved.relative_to(image_root)
    except ValueError as exc:
        raise ValueError(f"relative path escapes image root: {path_value}") from exc
    return resolved


def validate_split(name: str, path: Path, expected_total: int, expected_each: int, flood_prompt: str, image_root: Path) -> list[str]:
    errors: list[str] = []
    records = rows(path)
    scenarios = Counter(str(row.get("scenario")) for row in records)
    if len(records) != expected_total:
        errors.append(f"{name}: expected {expected_total} records, got {len(records)}")
    if scenarios != Counter({"general_change": expected_each, "flooding": expected_each}):
        errors.append(f"{name}: scenario balance is {dict(scenarios)}")
    for line_number, row in enumerate(records, start=1):
        images = row.get("images")
        if images != [row.get("image_t1"), row.get("image_t2")] or not isinstance(images, list) or len(images) != 2:
            errors.append(f"{name}:{line_number}: malformed image fields")
            continue
        if not all(resolve_image(str(image), image_root).is_file() for image in images):
            errors.append(f"{name}:{line_number}: image path does not exist")
        prompt = row.get("messages", [{}])[0].get("content")
        if row.get("scenario") == "flooding" and prompt != flood_prompt:
            errors.append(f"{name}:{line_number}: flooding prompt mismatch")
        if row.get("scenario") == "general_change" and prompt == flood_prompt:
            errors.append(f"{name}:{line_number}: generic sample uses flooding prompt")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--train-jsonl", required=True, type=Path)
    parser.add_argument("--eval-jsonl", required=True, type=Path)
    parser.add_argument("--image-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    contract = json.loads(args.contract.read_text(encoding="utf-8"))
    data = contract["data"]
    errors = []
    image_root = args.image_root.resolve()
    if not image_root.is_dir():
        errors.append(f"image root is not a directory: {image_root}")
    errors.extend(validate_split("train", args.train_jsonl, data["train_records"], data["train_per_scenario"], data["flood_prompt"], image_root))
    errors.extend(validate_split("dev", args.eval_jsonl, data["dev_records"], data["dev_per_scenario"], data["flood_prompt"], image_root))
    output_root = args.output_root.resolve()
    if output_root.exists() and any(output_root.iterdir()):
        errors.append("output root must be fresh and empty before preflight")
    if errors:
        raise SystemExit("\n".join(errors[:100]))
    output_root.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "passed",
        "train_jsonl": str(args.train_jsonl),
        "eval_jsonl": str(args.eval_jsonl),
        "output_root": str(output_root),
        "training": contract["training"],
    }
    (output_root / "preflight.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

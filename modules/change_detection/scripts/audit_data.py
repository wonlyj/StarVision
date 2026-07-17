"""Audit change-detection split identity and LEVIR-MCI label integrity."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
import argparse
import hashlib
import json
import sys

import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit change_detection data splits")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--val-jsonl", required=True)
    parser.add_argument("--test-jsonl", required=True)
    parser.add_argument("--output")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = audit_splits({
            "train": Path(args.train_jsonl),
            "val": Path(args.val_jsonl),
            "test": Path(args.test_jsonl),
        })
        if args.output:
            write_json(Path(args.output).expanduser().resolve(), report)
        print(json.dumps(report, ensure_ascii=True, indent=2))
        return 0
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 2


def audit_splits(manifests: Mapping[str, Path]) -> dict[str, Any]:
    """Validate split rows, files, labels, IDs, and content leakage."""
    if not manifests:
        raise ValueError("at least one split manifest is required")
    split_reports = {}
    split_ids: dict[str, set[str]] = {}
    split_content: dict[str, dict[str, str]] = {}
    for split, path_value in manifests.items():
        path = path_value.expanduser().resolve()
        rows = load_manifest(path)
        label_counts: Counter[int] = Counter()
        content_ids = {}
        ids = set()
        changed_pixels = total_pixels = 0
        for row in rows:
            sample_id = row["id"]
            ids.add(sample_id)
            arrays = load_label_values(Path(row["mask"]), sample_id)
            values, counts = np.unique(arrays, return_counts=True)
            label_counts.update({int(value): int(count) for value, count in zip(values, counts)})
            changed_pixels += int(np.count_nonzero(arrays))
            total_pixels += int(arrays.size)
            pair_identity = combined_sha256(
                Path(row["image_t1"]),
                Path(row["image_t2"]),
                Path(row["mask"]),
            )
            content_ids[pair_identity] = sample_id
        split_ids[split] = ids
        split_content[split] = content_ids
        split_reports[split] = {
            "manifest": str(path),
            "manifest_sha256": file_sha256(path),
            "samples": len(rows),
            "raw_label_pixels": {
                str(value): label_counts.get(value, 0) for value in (0, 128, 255)
            },
            "binary_change_ratio": changed_pixels / total_pixels if total_pixels else 0.0,
        }
    names = list(manifests)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1:]:
            leaked_ids = sorted(split_ids[left] & split_ids[right])
            if leaked_ids:
                raise ValueError(
                    f"split ID leakage between {left} and {right}: {leaked_ids[:5]}"
                )
            leaked_content = sorted(set(split_content[left]) & set(split_content[right]))
            if leaked_content:
                example = split_content[left][leaked_content[0]]
                raise ValueError(
                    f"split content leakage between {left} and {right}: {example}"
                )
    return {"action": "audit_data", "module": "change_detection", "status": "pass", "splits": split_reports}


def load_manifest(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"split manifest not found: {path}")
    rows = []
    seen = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        raw = json.loads(line)
        sample_id = str(raw.get("id", "")).strip()
        if not sample_id:
            raise ValueError(f"{path} row {line_number} must include id")
        if sample_id in seen:
            raise ValueError(f"duplicate id in {path}: {sample_id}")
        seen.add(sample_id)
        row = {"id": sample_id}
        for field in ("image_t1", "image_t2", "mask"):
            value = raw.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{path} row {line_number} must include {field}")
            resolved = Path(value).expanduser()
            if not resolved.is_absolute():
                resolved = path.parent / resolved
            resolved = resolved.resolve()
            if not resolved.is_file():
                raise FileNotFoundError(f"{field} file not found: {resolved}")
            row[field] = str(resolved)
        rows.append(row)
    if not rows:
        raise ValueError(f"empty split manifest: {path}")
    return rows


def load_label_values(path: Path, sample_id: str) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as image:
        values = np.asarray(image.convert("L"), dtype=np.uint8)
    unknown = np.setdiff1d(np.unique(values), np.asarray([0, 128, 255], dtype=np.uint8))
    if unknown.size:
        raise ValueError(
            f"unsupported label values for {sample_id}: "
            + ", ".join(str(int(value)) for value in unknown)
        )
    return values


def combined_sha256(*paths: Path) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(bytes.fromhex(file_sha256(path)))
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())

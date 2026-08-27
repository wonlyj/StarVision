"""Discover EBD image pairs without modifying source data."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import argparse
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


EBD_EVENT_LABELS = {
    "EARTHQUAKE-TURKEY": "earthquake",
    "HURRICANE-DELTA": "storm", "HURRICANE-DORIAN": "storm",
    "HURRICANE-IAN": "storm", "HURRICANE-IDA": "storm",
    "HURRICANE-IRMA": "storm", "HURRICANE-LAURA": "storm",
    "MOUNT-SEMERU-ERUPTION": "volcanic_eruption",
    "PAKISTAN-FLOODING": "flood", "STVINCENT-VOLCANO": "volcanic_eruption",
    "TEXAS-TORNADOES": "storm", "TONGA-VOLCANO": "volcanic_eruption",
}


@dataclass(frozen=True)
class SafeReportTarget:
    accepted: bool
    reason: str | None
    text: str


def build_safe_report_target(
    hazard: str, damage_counts: Mapping[int, int], raw_caption: str,
) -> SafeReportTarget:
    """Return a deterministic report target and quarantine unsafe source text."""
    lower = raw_caption.lower()
    forbidden = {
        "disaster level": "forbidden_disaster_level_claim",
        "灾害等级": "forbidden_disaster_level_claim",
        "casualty": "forbidden_casualty_claim",
        "death": "forbidden_casualty_claim",
        "伤亡": "forbidden_casualty_claim",
        "死亡": "forbidden_casualty_claim",
        "economic loss": "forbidden_economic_claim",
        "经济损失": "forbidden_economic_claim",
        "rescue": "forbidden_rescue_claim",
        "救援": "forbidden_rescue_claim",
    }
    reason = next(
        (name for token, name in forbidden.items() if token in lower),
        None,
    )
    destroyed = int(damage_counts.get(4, 0))
    return SafeReportTarget(
        accepted=reason is None,
        reason=reason,
        text=(
            f"检测到与{hazard}相关的可见建筑损伤证据；"
            f"毁坏等级建筑像素计数为{destroyed}。"
            "该结果仅反映影像可见证据，需结合现场核验。"
        ),
    )


def _event_root(data_root: Path) -> Path:
    candidate = data_root / "EBD"
    return candidate / "EBD" if (candidate / "EBD").is_dir() else data_root


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def build_ebd_records(
    data_root: Path, captions: Mapping[str, str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Return valid EBD pairs and audit malformed post-damage masks."""
    root = Path(data_root).resolve()
    events = _event_root(root)
    records: list[dict[str, Any]] = []
    audit = {
        "invalid_post_masks": 0,
        "missing_pairs": 0,
        "source_captions_found": 0,
        "safe_report_targets": 0,
        "quarantined_captions": 0,
    }
    for event_dir in sorted(path for path in events.iterdir() if path.is_dir()):
        hazard = EBD_EVENT_LABELS.get(event_dir.name)
        if hazard is None:
            continue
        images, masks = event_dir / "images", event_dir / "masks"
        for before in sorted(images.glob("*_pre_disaster.png")):
            after = images / before.name.replace("_pre_disaster.png", "_post_disaster.png")
            damage = masks / after.name
            if not after.is_file() or not damage.is_file():
                audit["missing_pairs"] += 1
                continue
            values = np.asarray(Image.open(damage))
            if values.ndim != 2 or np.any((values < 0) | (values > 4)):
                audit["invalid_post_masks"] += 1
                continue
            stem = before.name.removesuffix("_pre_disaster.png")
            raw_caption = captions.get(stem, "")
            target = build_safe_report_target(
                hazard,
                {
                    class_id: int(np.count_nonzero(values == class_id))
                    for class_id in range(5)
                },
                raw_caption,
            )
            if raw_caption:
                audit["source_captions_found"] += 1
            if raw_caption and not target.accepted:
                audit["quarantined_captions"] += 1
            if raw_caption and target.accepted:
                audit["safe_report_targets"] += 1
            records.append({
                "sample_id": f"ebd:{event_dir.name}:{stem}",
                "event_id": event_dir.name.lower(), "location_id": stem,
                "split": "unassigned",
                "image_t1": _relative(before, root), "image_t2": _relative(after, root),
                "affected_mask": None, "damage_mask": _relative(damage, root),
                "hazard_labels": [hazard],
                "captions": [target.text] if raw_caption and target.accepted else [],
                "source_dataset": "EBD", "license_id": "ebd-pending-approval",
            })
    return records, audit


def load_rscc_captions(path: Path) -> dict[str, str]:
    """Load EBD caption candidates by post-image stem without retaining xBD rows."""
    captions: dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"RSCC caption line {line_number} is invalid JSON"
                ) from error
            if not isinstance(row, Mapping):
                raise ValueError(
                    f"RSCC caption line {line_number} must be an object"
                )
            post_image = str(row.get("post_image", ""))
            caption = str(row.get("change_caption", "")).strip()
            if "/EBD/" not in post_image or not caption:
                continue
            name = Path(post_image).name
            suffix = "_post_disaster.png"
            if name.endswith(suffix):
                captions[name.removesuffix(suffix)] = caption
    return captions


def convert_ebd_dataset(
    data_root: Path,
    output_dir: Path,
    rscc_jsonl: Path | None = None,
) -> Path:
    """Write one portable EBD-only manifest outside the source checkout."""
    root = Path(data_root).resolve()
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    captions = load_rscc_captions(rscc_jsonl) if rscc_jsonl else {}
    records, audit = build_ebd_records(root, captions=captions)
    manifest = output / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            identity = json.dumps(record, ensure_ascii=False, sort_keys=True)
            record["source_sha256"] = hashlib.sha256(identity.encode()).hexdigest()
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    (output / "audit.json").write_text(
        json.dumps(
            {
                **audit,
                "samples": len(records),
                "source": "EBD-only",
                "rscc_caption_file": (
                    str(Path(rscc_jsonl).resolve()) if rscc_jsonl else None
                ),
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create an EBD-only manifest")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--rscc-jsonl")
    args = parser.parse_args(argv)
    convert_ebd_dataset(
        Path(args.data_root),
        Path(args.output_dir),
        Path(args.rscc_jsonl) if args.rscc_jsonl else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

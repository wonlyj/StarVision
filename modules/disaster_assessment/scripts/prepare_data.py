"""Audit disaster data and create deterministic event-disjoint manifests."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence
import argparse
import hashlib
import json
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.disaster_assessment.src.data import (
    DAMAGE_LABEL_MAP_ID,
    HAZARD_TAXONOMY_ID,
    DisasterManifestRecord,
    deterministic_event_split,
    load_disaster_manifest,
    validate_event_disjoint_splits,
)
from modules.disaster_assessment.scripts.caption_quality import (
    build_caption_quality,
    render_quality_json,
)


def build_parser() -> argparse.ArgumentParser:
    """Return the R0 data-audit command parser."""
    parser = argparse.ArgumentParser(
        description="Audit and split disaster-assessment manifests"
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--dev-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument(
        "--require-affected-supervision",
        action="store_true",
    )
    parser.add_argument(
        "--require-damage-supervision",
        action="store_true",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _sha256(path: Path) -> str:
    """Return a streaming SHA256 identity for one source manifest."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _split_audit(
    records: Sequence[DisasterManifestRecord],
) -> dict[str, Any]:
    """Summarize attributable supervision and class coverage in one split."""
    hazards = Counter(
        label for record in records for label in record.hazard_labels
    )
    return {
        "samples": len(records),
        "events": len({record.event_id for record in records}),
        "locations": len({record.location_id for record in records}),
        "hazard_counts": dict(sorted(hazards.items())),
        "affected_mask_count": sum(
            record.has_affected_supervision for record in records
        ),
        "damage_mask_count": sum(
            record.has_damage_supervision for record in records
        ),
        "caption_count": sum(len(record.captions) for record in records),
        "license_ids": sorted({record.license_id for record in records}),
        "source_datasets": sorted(
            {record.source_dataset for record in records}
        ),
        "missing_file_count": 0,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write one JSON identity or audit document."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_jsonl(
    path: Path,
    records: Sequence[DisasterManifestRecord],
    *,
    data_root: Path,
) -> None:
    """Atomically write portable data-root-relative records."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(
                json.dumps(
                    record.to_mapping(root=data_root),
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
    temporary.replace(path)


def build_audit(
    records: Sequence[DisasterManifestRecord],
    *,
    seed: int,
    dev_fraction: float,
    test_fraction: float,
    require_affected_supervision: bool,
    require_damage_supervision: bool,
) -> dict[str, Any]:
    """Build the release-gated R0 audit payload."""
    by_split = {
        split: [record for record in records if record.split == split]
        for split in ("train", "dev", "test")
    }
    affected_count = sum(
        record.has_affected_supervision for record in records
    )
    damage_count = sum(record.has_damage_supervision for record in records)
    release_failures = []
    if require_affected_supervision and affected_count == 0:
        release_failures.append("affected_supervision_missing")
    if require_damage_supervision and damage_count == 0:
        release_failures.append("damage_supervision_missing")
    if any(not rows for rows in by_split.values()):
        release_failures.append("empty_required_split")
    return {
        "module": "disaster_assessment",
        "stage": "R0",
        "seed": int(seed),
        "dev_fraction": float(dev_fraction),
        "test_fraction": float(test_fraction),
        "taxonomy_id": HAZARD_TAXONOMY_ID,
        "label_map_id": DAMAGE_LABEL_MAP_ID,
        "requirements": {
            "affected_supervision": bool(require_affected_supervision),
            "damage_supervision": bool(require_damage_supervision),
        },
        "splits": {
            split: _split_audit(rows)
            for split, rows in by_split.items()
        },
        "total_samples": len(records),
        "total_events": len({record.event_id for record in records}),
        "affected_supervision_count": affected_count,
        "damage_supervision_count": damage_count,
        "release_failures": release_failures,
        "release_decision": not release_failures,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the R0 audit and optionally write frozen split identities."""
    args = build_parser().parse_args(argv)
    try:
        manifest_path = Path(args.input).expanduser().resolve()
        data_root = Path(args.data_root).expanduser().resolve()
        records = load_disaster_manifest(manifest_path, root=data_root)
        split_records = deterministic_event_split(
            records,
            seed=int(args.seed),
            dev_fraction=float(args.dev_fraction),
            test_fraction=float(args.test_fraction),
        )
        validate_event_disjoint_splits(split_records)
        audit = build_audit(
            split_records,
            seed=int(args.seed),
            dev_fraction=float(args.dev_fraction),
            test_fraction=float(args.test_fraction),
            require_affected_supervision=bool(
                args.require_affected_supervision
            ),
            require_damage_supervision=bool(
                args.require_damage_supervision
            ),
        )
        identity = {
            "module": "disaster_assessment",
            "source_manifest_sha256": _sha256(manifest_path),
            "taxonomy_id": HAZARD_TAXONOMY_ID,
            "label_map_id": DAMAGE_LABEL_MAP_ID,
            "seed": int(args.seed),
            "dev_fraction": float(args.dev_fraction),
            "test_fraction": float(args.test_fraction),
            "samples": len(split_records),
            "events": len({record.event_id for record in split_records}),
        }
        payload = {**audit, "data_identity": identity}
        if not args.dry_run:
            output_dir = Path(args.output_dir).expanduser().resolve()
            output_dir.mkdir(parents=True, exist_ok=True)
            for split in ("train", "dev", "test"):
                split_path = output_dir / f"{split}.jsonl"
                split_rows = [
                    record for record in split_records if record.split == split
                ]
                _write_jsonl(split_path, split_rows, data_root=data_root)
                if split == "train":
                    quality = build_caption_quality(
                        [record.to_mapping(root=data_root) for record in split_rows],
                        manifest_sha256=_sha256(split_path),
                    )
                    (output_dir / "train-caption-quality.json").write_text(
                        render_quality_json(quality), encoding="utf-8"
                    )
            _write_json(output_dir / "data_identity.json", identity)
            _write_json(output_dir / "audit.json", audit)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if audit["release_decision"] else 2
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(
            json.dumps(
                {
                    "module": "disaster_assessment",
                    "stage": "R0",
                    "release_decision": False,
                    "error": str(error),
                    "error_type": type(error).__name__,
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

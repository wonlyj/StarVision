"""Versioned labels and event-safe disaster manifest records."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence
import hashlib
import json
import re

HAZARD_TAXONOMY_ID = "starvision-disaster-hazards-v1"
DAMAGE_LABEL_MAP_ID = "xbd-building-damage-5class-v1"

HAZARD_LABELS = (
    "flood",
    "wildfire",
    "earthquake",
    "storm",
    "volcanic_eruption",
    "tsunami",
    "no_material_disaster_change",
    "other_or_unknown",
)

DAMAGE_LABELS = (
    "background",
    "no_visible_damage",
    "minor_damage",
    "major_damage",
    "destroyed",
)

VALID_SPLITS = {"unassigned", "train", "dev", "test"}


def _required_text(value: Any, name: str) -> str:
    """Return a non-empty string field or fail with its public name."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _resolve_data_path(
    value: Any,
    *,
    root: Path,
    name: str,
    required: bool,
) -> Path | None:
    """Resolve one manifest path below the declared data root."""
    if value is None and not required:
        return None
    rendered = _required_text(value, name)
    candidate = Path(rendered).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    candidate = candidate.resolve()
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise ValueError(f"{name} escapes data root: {rendered}") from error
    if not candidate.is_file():
        raise FileNotFoundError(f"{name} file not found: {candidate}")
    return candidate


@dataclass(frozen=True)
class DisasterManifestRecord:
    """One attributable dual-temporal disaster training sample."""

    sample_id: str
    event_id: str
    location_id: str
    split: str
    image_t1: Path
    image_t2: Path
    hazard_labels: tuple[str, ...]
    affected_mask: Path | None
    damage_mask: Path | None
    captions: tuple[str, ...]
    caption_language: str | None
    caption_source_sha256: str | None
    source_dataset: str
    license_id: str
    source_sha256: str

    @property
    def has_affected_supervision(self) -> bool:
        """Return whether an explicit affected-area mask exists."""
        return self.affected_mask is not None

    @property
    def has_damage_supervision(self) -> bool:
        """Return whether an explicit building-damage mask exists."""
        return self.damage_mask is not None

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any],
        *,
        root: str | Path,
    ) -> "DisasterManifestRecord":
        """Validate and resolve one JSON-compatible manifest object."""
        if not isinstance(value, Mapping):
            raise ValueError("manifest record must be an object")
        data_root = Path(root).expanduser().resolve()
        if not data_root.is_dir():
            raise FileNotFoundError(f"data root not found: {data_root}")
        split = str(value.get("split", "unassigned")).strip().lower()
        if split not in VALID_SPLITS:
            raise ValueError(
                f"split must be one of {sorted(VALID_SPLITS)}"
            )
        evaluation_only = value.get("evaluation_only", False)
        if not isinstance(evaluation_only, bool):
            raise ValueError("evaluation_only must be a boolean")
        if evaluation_only and split in {"train", "dev"}:
            raise ValueError("evaluation-only records cannot enter train/dev")

        raw_hazards = value.get("hazard_labels")
        if (
            not isinstance(raw_hazards, Sequence)
            or isinstance(raw_hazards, (str, bytes))
            or not raw_hazards
        ):
            raise ValueError("hazard_labels must be a non-empty array")
        hazards = tuple(_required_text(item, "hazard_labels") for item in raw_hazards)
        unknown_hazards = sorted(set(hazards) - set(HAZARD_LABELS))
        if unknown_hazards:
            raise ValueError(
                f"hazard_labels contain unknown labels: {unknown_hazards}"
            )
        if len(set(hazards)) != len(hazards):
            raise ValueError("hazard_labels contain duplicates")

        raw_captions = value.get("captions", [])
        if not isinstance(raw_captions, Sequence) or isinstance(
            raw_captions,
            (str, bytes),
        ):
            raise ValueError("captions must be an array")
        captions = tuple(
            _required_text(caption, "captions") for caption in raw_captions
        )
        caption_language = value.get("caption_language")
        caption_source_sha256 = value.get("caption_source_sha256")
        if captions:
            if caption_language != "en":
                raise ValueError("caption_language must be en when captions are present")
            if not isinstance(caption_source_sha256, str) or not re.fullmatch(
                r"[0-9a-f]{64}", caption_source_sha256.lower()
            ):
                raise ValueError("caption_source_sha256 must be a 64-character hex digest")
        elif caption_language is not None or caption_source_sha256 is not None:
            raise ValueError("caption metadata requires a non-empty caption")
        license_id = _required_text(value.get("license_id"), "license_id")
        if license_id.lower() == "unknown":
            raise ValueError("license_id must identify an audited license")
        source_sha256 = _required_text(
            value.get("source_sha256"),
            "source_sha256",
        ).lower()
        if not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
            raise ValueError("source_sha256 must be a 64-character hex digest")

        return cls(
            sample_id=_required_text(value.get("sample_id"), "sample_id"),
            event_id=_required_text(value.get("event_id"), "event_id"),
            location_id=_required_text(
                value.get("location_id"),
                "location_id",
            ),
            split=split,
            image_t1=_resolve_data_path(
                value.get("image_t1"),
                root=data_root,
                name="image_t1",
                required=True,
            ),
            image_t2=_resolve_data_path(
                value.get("image_t2"),
                root=data_root,
                name="image_t2",
                required=True,
            ),
            hazard_labels=hazards,
            affected_mask=_resolve_data_path(
                value.get("affected_mask"),
                root=data_root,
                name="affected_mask",
                required=False,
            ),
            damage_mask=_resolve_data_path(
                value.get("damage_mask"),
                root=data_root,
                name="damage_mask",
                required=False,
            ),
            captions=captions,
            caption_language=caption_language,
            caption_source_sha256=(
                caption_source_sha256.lower()
                if isinstance(caption_source_sha256, str)
                else None
            ),
            source_dataset=_required_text(
                value.get("source_dataset"),
                "source_dataset",
            ),
            license_id=license_id,
            source_sha256=source_sha256,
        )

    def to_mapping(self, *, root: str | Path) -> dict[str, Any]:
        """Return a portable JSON mapping with paths relative to data root."""
        data_root = Path(root).expanduser().resolve()
        result = asdict(self)
        for name in ("image_t1", "image_t2", "affected_mask", "damage_mask"):
            path = getattr(self, name)
            result[name] = (
                path.relative_to(data_root).as_posix() if path is not None else None
            )
        result["hazard_labels"] = list(self.hazard_labels)
        result["captions"] = list(self.captions)
        return result


def load_disaster_manifest(
    path: str | Path,
    *,
    root: str | Path,
) -> list[DisasterManifestRecord]:
    """Load a non-empty JSONL manifest with unique sample identities."""
    manifest_path = Path(path).expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"disaster manifest not found: {manifest_path}")
    records: list[DisasterManifestRecord] = []
    sample_ids: set[str] = set()
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"manifest line {line_number} is invalid JSON"
                ) from error
            record = DisasterManifestRecord.from_mapping(value, root=root)
            if record.sample_id in sample_ids:
                raise ValueError(
                    f"manifest contains duplicate sample_id '{record.sample_id}'"
                )
            sample_ids.add(record.sample_id)
            records.append(record)
    if not records:
        raise ValueError("disaster manifest is empty")
    return records


def validate_event_disjoint_splits(
    records: Sequence[DisasterManifestRecord],
) -> None:
    """Reject any event assigned to more than one concrete split."""
    event_splits: dict[str, set[str]] = {}
    for record in records:
        if record.split == "unassigned":
            continue
        event_splits.setdefault(record.event_id, set()).add(record.split)
    leaked = {
        event_id: sorted(splits)
        for event_id, splits in event_splits.items()
        if len(splits) > 1
    }
    if leaked:
        raise ValueError(f"event leakage across splits: {leaked}")


def deterministic_event_split(
    records: Sequence[DisasterManifestRecord],
    *,
    seed: int,
    dev_fraction: float,
    test_fraction: float,
) -> list[DisasterManifestRecord]:
    """Assign complete events using a deterministic hash ordering."""
    if not records:
        raise ValueError("cannot split an empty disaster manifest")
    for name, value in (
        ("dev_fraction", dev_fraction),
        ("test_fraction", test_fraction),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be numeric")
        if not 0.0 <= float(value) < 1.0:
            raise ValueError(f"{name} must be in [0, 1)")
    if float(dev_fraction) + float(test_fraction) >= 1.0:
        raise ValueError("dev_fraction + test_fraction must be below 1")

    events = sorted({record.event_id for record in records})
    if len(events) < 3 and dev_fraction > 0 and test_fraction > 0:
        raise ValueError("at least three events are required for three splits")
    ranked = sorted(
        events,
        key=lambda event_id: hashlib.sha256(
            f"{seed}|{event_id}".encode("utf-8")
        ).digest(),
    )
    test_count = int(round(len(events) * float(test_fraction)))
    dev_count = int(round(len(events) * float(dev_fraction)))
    if test_fraction > 0:
        test_count = max(1, test_count)
    if dev_fraction > 0:
        dev_count = max(1, dev_count)
    while test_count + dev_count >= len(events):
        if dev_count > test_count and dev_count > 0:
            dev_count -= 1
        elif test_count > 0:
            test_count -= 1
        else:
            break
    test_events = set(ranked[:test_count])
    dev_events = set(ranked[test_count:test_count + dev_count])
    assignments = {
        event_id: (
            "test"
            if event_id in test_events
            else "dev"
            if event_id in dev_events
            else "train"
        )
        for event_id in events
    }
    result = [
        replace(record, split=assignments[record.event_id])
        for record in records
    ]
    validate_event_disjoint_splits(result)
    return result

__all__ = [
    "DAMAGE_LABEL_MAP_ID",
    "DAMAGE_LABELS",
    "HAZARD_LABELS",
    "HAZARD_TAXONOMY_ID",
    "DisasterManifestRecord",
    "deterministic_event_split",
    "load_disaster_manifest",
    "validate_event_disjoint_splits",
]

"""Audit natural-language report supervision before any GPU LoRA work."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Mapping, Sequence


MIN_ACCEPTED_CAPTIONS = 10_000
MIN_UNIQUENESS_RATIO = 0.95
MAX_DUPLICATE_SHARE = 0.01

FORBIDDEN_PATTERNS: tuple[tuple[str, str], ...] = (
    ("forbidden_disaster_level_claim", r"disaster\s+level|灾害等级"),
    ("forbidden_casualty_claim", r"\bcasualt(?:y|ies)\b|\bdeaths?\b|伤亡|死亡"),
    ("forbidden_economic_claim", r"economic\s+loss|经济损失"),
    ("forbidden_rescue_priority_claim", r"rescue\s+priority|救援优先"),
    ("forbidden_magnitude_claim", r"\b(?:magnitude|intensity|wind\s+(?:force|speed))\b|震级|风级"),
    ("unsupported_causality_claim", r"\b(?:caused\s+by|caused|due\s+to|resulted\s+from)\b"),
)


@dataclass(frozen=True)
class CaptionAssessment:
    """One source caption after deterministic policy assessment."""

    accepted: bool
    reason: str | None
    text: str
    language: str | None
    source_sha256: str


def _normalized(value: str) -> str:
    return " ".join(str(value).split())


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_english(text: str) -> bool:
    return not re.search(r"[\u4e00-\u9fff]", text) and len(re.findall(r"[A-Za-z]", text)) >= 2


def assess_source_caption(raw_caption: str) -> CaptionAssessment:
    """Accept a safe natural English caption without rewriting it."""
    text = _normalized(raw_caption)
    source_sha256 = _sha256(text)
    if not text:
        return CaptionAssessment(False, "empty_caption", "", None, source_sha256)
    for reason, pattern in FORBIDDEN_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return CaptionAssessment(False, reason, "", None, source_sha256)
    if not _is_english(text):
        return CaptionAssessment(False, "non_english_caption", "", None, source_sha256)
    return CaptionAssessment(True, None, text, "en", source_sha256)


def build_caption_quality(
    records: Sequence[Mapping[str, Any]], *, manifest_sha256: str,
) -> dict[str, Any]:
    """Measure whether a manifest has usable, non-template LoRA targets."""
    accepted: list[tuple[str, str, str]] = []
    failures: list[str] = []
    invalid_caption_rows = 0
    for record in records:
        raw_captions = record.get("captions", [])
        if not isinstance(raw_captions, list) or not raw_captions:
            continue
        caption = str(raw_captions[0])
        assessment = assess_source_caption(caption)
        language = record.get("caption_language")
        source_sha256 = record.get("caption_source_sha256")
        if (
            not assessment.accepted
            or language != "en"
            or source_sha256 != assessment.source_sha256
        ):
            invalid_caption_rows += 1
            continue
        accepted.append((str(record.get("sample_id", "")), caption, assessment.source_sha256))
    counts = Counter(caption for _, caption, _ in accepted)
    accepted_count = len(accepted)
    unique_count = len(counts)
    uniqueness_ratio = unique_count / accepted_count if accepted_count else 0.0
    maximum_duplicate_share = max(counts.values(), default=0) / accepted_count if accepted_count else 0.0
    if accepted_count < MIN_ACCEPTED_CAPTIONS:
        failures.append("accepted_caption_count_below_minimum")
    if invalid_caption_rows:
        failures.append("caption_contract_invalid")
    if uniqueness_ratio < MIN_UNIQUENESS_RATIO:
        failures.append("uniqueness_ratio_below_minimum")
    if maximum_duplicate_share > MAX_DUPLICATE_SHARE:
        failures.append("maximum_duplicate_share_above_maximum")
    previews = [
        {"sample_id": sample_id, "caption": caption, "caption_source_sha256": source_sha256}
        for sample_id, caption, source_sha256 in sorted(accepted)[:5]
    ]
    return {
        "schema_version": 1,
        "caption_language": "en",
        "manifest_sha256": str(manifest_sha256).lower(),
        "accepted_caption_count": accepted_count,
        "invalid_caption_row_count": invalid_caption_rows,
        "language_counts": {"en": accepted_count},
        "unique_caption_count": unique_count,
        "uniqueness_ratio": round(uniqueness_ratio, 8),
        "maximum_duplicate_share": round(maximum_duplicate_share, 8),
        "thresholds": {
            "minimum_accepted_caption_count": MIN_ACCEPTED_CAPTIONS,
            "minimum_uniqueness_ratio": MIN_UNIQUENESS_RATIO,
            "maximum_duplicate_share": MAX_DUPLICATE_SHARE,
        },
        "previews": previews,
        "failures": failures,
        "passed": not failures,
    }


def require_caption_quality(report: Mapping[str, Any], *, manifest_sha256: str) -> None:
    """Reject a quality report that cannot authorize LoRA training."""
    if str(report.get("manifest_sha256", "")).lower() != str(manifest_sha256).lower():
        raise ValueError("caption quality manifest SHA256 mismatch")
    if report.get("passed") is not True:
        raise ValueError("caption quality gate did not pass")


def render_quality_json(report: Mapping[str, Any]) -> str:
    """Serialize quality evidence with a stable UTF-8 representation."""
    return json.dumps(report, ensure_ascii=False, indent=2) + "\n"

"""CPU-only quality gates for report-LoRA captions."""

import hashlib

from modules.disaster_assessment.scripts.caption_quality import (
    build_caption_quality,
    require_caption_quality,
)


def _record(sample_id: str, caption: str) -> dict[str, object]:
    return {
        "sample_id": sample_id,
        "captions": [caption],
        "caption_language": "en",
        "caption_source_sha256": hashlib.sha256(caption.encode("utf-8")).hexdigest(),
    }


def test_quality_gate_rejects_template_dominated_captions() -> None:
    records = [_record(f"sample-{index}", "Visible storm damage.") for index in range(10_000)]

    report = build_caption_quality(records, manifest_sha256="b" * 64)

    assert report["passed"] is False
    assert "uniqueness_ratio_below_minimum" in report["failures"]


def test_quality_gate_accepts_unique_english_caption_records() -> None:
    records = [
        _record(
            f"sample-{index}",
            f"Visible roof damage is present in building sector {index}.",
        )
        for index in range(10_000)
    ]

    report = build_caption_quality(records, manifest_sha256="b" * 64)

    require_caption_quality(report, manifest_sha256="b" * 64)
    assert report["passed"] is True

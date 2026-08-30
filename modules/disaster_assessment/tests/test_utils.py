"""Tests for pair inspection and disaster evidence serialization."""

import base64
import io

import pytest
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from modules.disaster_assessment.src.utils import (
    build_evidence_prompt,
    class_statistics,
    ensure_report_language,
    inspect_aligned_pair,
    probabilities_from_logits,
    render_disaster_masks,
    report_facts_are_consistent,
    select_hazards,
)


def test_pair_inspection_rejects_different_dimensions(tmp_path: Path) -> None:
    """Aligned-pair inspection never resamples different dimensions."""
    before = tmp_path / "before.png"
    after = tmp_path / "after.png"
    Image.new("RGB", (32, 32)).save(before)
    Image.new("RGB", (64, 32)).save(after)

    with pytest.raises(ValueError, match="same dimensions"):
        inspect_aligned_pair(str(before), str(after))


def test_pair_inspection_returns_copies_size_and_quality_score(
    tmp_path: Path,
) -> None:
    """Inspection returns closed-file-safe RGB copies and a bounded score."""
    before = tmp_path / "before.png"
    after = tmp_path / "after.png"
    Image.new("RGB", (8, 6), "black").save(before)
    Image.new("RGB", (8, 6), "white").save(after)

    image_t1, image_t2, size, score = inspect_aligned_pair(before, after)

    assert image_t1.mode == image_t2.mode == "RGB"
    assert size == (8, 6)
    assert score == pytest.approx(1.0)
    assert image_t1.getpixel((0, 0)) == (0, 0, 0)


def test_hazard_postprocessing_uses_sigmoid_and_unknown_threshold() -> None:
    """No class passing the request threshold becomes unknown."""
    probabilities = probabilities_from_logits(torch.tensor([[0.0, 1.0]]))

    primary, confidence, rows = select_hazards(
        ("flood", "wildfire"),
        probabilities,
        threshold=0.9,
    )

    assert probabilities[0] == pytest.approx(0.5)
    assert primary == "other_or_unknown"
    assert confidence == pytest.approx(probabilities[1], abs=1e-6)
    assert not any(row["detected"] for row in rows)


def test_class_statistics_cover_every_versioned_label() -> None:
    """Class statistics keep zero-count labels and sum to the mask size."""
    mask = np.asarray([[0, 1], [1, 2]], dtype=np.uint8)

    rows = class_statistics(mask, ("background", "minor", "destroyed"))

    assert [row["pixel_count"] for row in rows] == [1, 2, 1]
    assert sum(row["ratio"] for row in rows) == pytest.approx(1.0)


def test_rendered_masks_are_lossless_indices_and_rgb_overlay() -> None:
    """Machine masks retain indices while the preview remains RGB."""
    image_t2 = Image.new("RGB", (2, 2), "navy")
    affected = np.asarray([[0, 1], [1, 0]], dtype=np.uint8)
    damage = np.asarray([[0, 2], [4, 0]], dtype=np.uint8)

    products = render_disaster_masks(image_t2, affected, damage)

    decoded = {}
    for field, encoded in products.items():
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
            decoded[field] = image.copy()
    assert decoded["affected_mask_png_base64"].mode == "L"
    assert decoded["damage_mask_png_base64"].mode == "L"
    assert decoded["overlay_png_base64"].mode == "RGB"
    assert np.asarray(decoded["damage_mask_png_base64"]).reshape(-1).tolist() == [
        0,
        2,
        4,
        0,
    ]


def test_evidence_prompt_contains_only_head_facts_and_safety_limits() -> None:
    """Stable evidence JSON includes facts and explicit forbidden claims."""
    prompt = build_evidence_prompt(
        primary_hazard="flood",
        hazard_confidence=0.8,
        affected_ratio=0.25,
        damage_classes=[
            {"label": "destroyed", "pixel_count": 10, "ratio": 0.01}
        ],
        quality_warnings=["coarse_spatial_evidence"],
        detailed=True,
        language="en",
    )

    assert "flood" in prompt
    assert '"affected_ratio": 0.25' in prompt
    assert "Do not infer casualties" in prompt
    assert "economic loss" in prompt
    assert "event magnitude" in prompt
    assert "Respond only in English" in prompt


def test_evidence_prompt_omits_unavailable_affected_area() -> None:
    """EBD-only reports must not convert missing area evidence into zero impact."""
    prompt = build_evidence_prompt(
        primary_hazard="storm",
        hazard_confidence=0.8,
        affected_ratio=None,
        damage_classes=[],
        quality_warnings=["coarse_spatial_evidence"],
        detailed=False,
        language="en",
    )

    assert "affected_ratio" not in prompt


def test_report_language_uses_existing_handle_for_chinese_localization() -> None:
    """Chinese is the output-layer translation of the English primary report."""
    class FakeHandle:
        def translate_text(self, text: str, *, target_language: str) -> str:
            assert text == "Visible flood impact."
            assert target_language == "zh"
            return "可见洪涝影响。"

    assert ensure_report_language("Visible flood impact.", "zh", FakeHandle()) == "可见洪涝影响。"


def test_report_fact_guard_rejects_claims_and_wrong_primary_hazard() -> None:
    """Forbidden claims and a conflicting disaster label fail consistency."""
    assert report_facts_are_consistent(
        "Visible flood impact is present. Casualties cannot be inferred.",
        primary_hazard="flood",
    )
    assert not report_facts_are_consistent(
        "The flood caused ten casualties and major economic loss.",
        primary_hazard="flood",
    )
    assert not report_facts_are_consistent(
        "Visible wildfire impact affects the mapped area.",
        primary_hazard="flood",
    )


def test_report_fact_guard_accepts_storm_name_with_flood_effects() -> None:
    """A named hurricane may describe flooding without becoming a flood label."""
    assert report_facts_are_consistent(
        "Hurricane impact is visible, with flooding around damaged buildings.",
        primary_hazard="storm",
    )
    assert report_facts_are_consistent(
        "Cyclone winds and inundated roads are visible in the mapped area.",
        primary_hazard="storm",
    )
    assert not report_facts_are_consistent(
        "Flooding and submerged buildings are visible.",
        primary_hazard="storm",
    )


def test_report_fact_guard_accepts_observed_taxonomy_synonyms() -> None:
    assert report_facts_are_consistent(
        "Seismic damage and collapsed roofs are visible.",
        primary_hazard="earthquake",
    )
    assert report_facts_are_consistent(
        "The eruption left lava and ash around damaged buildings.",
        primary_hazard="volcanic_eruption",
    )
    assert report_facts_are_consistent(
        "Several buildings are submerged and roads are waterlogged.",
        primary_hazard="flood",
    )

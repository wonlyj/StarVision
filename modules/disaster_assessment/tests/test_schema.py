"""Schema contract tests for disaster assessment."""

import json
import re
from pathlib import Path

from jsonschema import Draft7Validator

from modules.disaster_assessment.src.module import DisasterAssessmentModule


def test_input_schema_requires_an_aligned_temporal_pair() -> None:
    """The public input contract requires exactly the temporal pair."""
    schema = DisasterAssessmentModule.input_schema

    assert schema["required"] == ["image_t1", "image_t2"]
    assert schema["additionalProperties"] is False
    Draft7Validator.check_schema(schema)


def test_success_schema_requires_classification_masks_and_report() -> None:
    """A successful result includes every frozen evidence group."""
    schema = DisasterAssessmentModule.output_schema

    Draft7Validator.check_schema(schema)
    required = set(schema["allOf"][0]["then"]["required"])
    assert {
        "primary_hazard",
        "hazard_confidence",
        "hazards",
        "affected_mask_png_base64",
        "damage_mask_png_base64",
        "overlay_png_base64",
        "report",
        "language",
        "taxonomy_id",
        "label_map_id",
        "model_identity",
    } <= required


def test_runtime_schemas_match_the_frozen_document() -> None:
    """Runtime schema dictionaries stay identical to the documentation."""
    document = Path("docs/schemas/disaster-assessment.md").read_text(
        encoding="utf-8"
    )
    blocks = re.findall(r"```json\s*(.*?)```", document, flags=re.DOTALL)

    assert len(blocks) == 2
    assert DisasterAssessmentModule.input_schema == json.loads(blocks[0])
    assert DisasterAssessmentModule.output_schema == json.loads(blocks[1])

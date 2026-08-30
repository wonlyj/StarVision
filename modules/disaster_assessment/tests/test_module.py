"""Public behavior tests for disaster assessment."""

from pathlib import Path

from jsonschema import Draft7Validator
from PIL import Image

from modules.disaster_assessment.src.module import DisasterAssessmentModule


def test_explicit_mock_is_deterministic(tmp_path: Path) -> None:
    """Explicit CPU mock mode returns stable contract values."""
    before = tmp_path / "before.png"
    after = tmp_path / "after.png"
    Image.new("RGB", (32, 32), "navy").save(before)
    Image.new("RGB", (32, 32), "blue").save(after)
    module = DisasterAssessmentModule({"mock_mode": True, "device": "cpu"})
    inputs = {
        "image_t1": str(before),
        "image_t2": str(after),
        "language": "zh",
    }

    first = module(inputs)
    second = module(inputs)

    for key in ("primary_hazard", "hazards", "affected_ratio", "report"):
        assert first[key] == second[key]
    assert first["status"] == "success"
    assert first["language"] == "zh"


def test_mock_success_validates_against_the_output_schema(tmp_path: Path) -> None:
    """Mock output is a complete instance of the frozen Draft-07 schema."""
    before = tmp_path / "before.png"
    after = tmp_path / "after.png"
    Image.new("RGB", (8, 8), "black").save(before)
    Image.new("RGB", (8, 8), "gray").save(after)
    module = DisasterAssessmentModule({"mock_mode": True, "device": "cpu"})

    result = module({"image_t1": str(before), "image_t2": str(after)})

    Draft7Validator(module.output_schema).validate(result)


def test_ebd_only_mock_omits_affected_artifacts(tmp_path: Path) -> None:
    """EBD-only serving exposes damage evidence without an affected-area claim."""
    before = tmp_path / "before.png"
    after = tmp_path / "after.png"
    Image.new("RGB", (8, 8), "black").save(before)
    Image.new("RGB", (8, 8), "gray").save(after)
    module = DisasterAssessmentModule(
        {"mock_mode": True, "device": "cpu", "ebd_only": True}
    )

    result = module({"image_t1": str(before), "image_t2": str(after)})

    assert result["status"] == "success"
    assert result["capabilities"] == {
        "affected_area": "unavailable",
        "building_damage": "available",
    }
    assert "affected_mask_png_base64" not in result
    assert "affected_ratio" not in result
    Draft7Validator(module.output_schema).validate(result)

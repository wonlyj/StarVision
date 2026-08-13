"""Color-conditioned MME count evaluation behavior."""

from pathlib import Path
from typing import Any, Dict

from PIL import Image

from modules.object_counting.scripts.evaluate_mme_color import (
    evaluate_color_conditioned_samples,
    parse_mme_color_count_sample,
)


def _red_car_question(image: str = "remote_sensing/a.png") -> Dict[str, Any]:
    return {
        "Question_id": "perception/remote_sensing/count/1",
        "Subtask": "remote_sensing",
        "Category": "count",
        "Image": image,
        "Text": "How many red cars are visible?",
        "Answer choices": ["(A) 1", "(B) 2", "(C) 3"],
        "Ground truth": "B",
    }


def test_parse_mme_color_count_sample_preserves_color_condition() -> None:
    parsed = parse_mme_color_count_sample(_red_car_question())

    assert parsed is not None
    assert parsed["object_type"] == "vehicle"
    assert parsed["attribute_filters"] == {"color": "red"}


def test_color_evaluation_passes_attribute_filter_to_module(tmp_path: Path) -> None:
    image = tmp_path / "remote_sensing" / "a.png"
    image.parent.mkdir()
    Image.new("RGB", (16, 16), color=(200, 0, 0)).save(image)
    received: list[Dict[str, Any]] = []

    def fake_module(inputs: Dict[str, Any]) -> Dict[str, Any]:
        received.append(inputs)
        return {"status": "success", "count": 2}

    result = evaluate_color_conditioned_samples(
        [_red_car_question()],
        dataset_root=tmp_path,
        module=fake_module,
    )

    assert received == [{
        "image": str(image),
        "object_type": "vehicle",
        "attribute_filters": {"color": "red"},
    }]
    assert result["evaluated"] == 1
    assert result["multiple_choice_accuracy"] == 1.0

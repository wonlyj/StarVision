"""Public object-counting postprocessing behavior."""

import json
import re
from pathlib import Path

from modules.object_counting.src.runtime_postprocessing import (
    suppress_nested_detections,
)


def test_runtime_filter_suppresses_nested_cross_scale_duplicate() -> None:
    detections = [
        {"bbox": [0.20, 0.20, 0.80, 0.80], "confidence": 0.92},
        {"bbox": [0.30, 0.30, 0.70, 0.70], "confidence": 0.84},
        {"bbox": [0.82, 0.20, 0.98, 0.42], "confidence": 0.81},
    ]

    kept = suppress_nested_detections(
        detections,
        containment_threshold=0.8,
    )

    assert kept == [detections[0], detections[2]]


def test_selected_seed17_sample_removes_nested_prediction_pairs() -> None:
    sample_path = (
        Path(__file__).resolve().parents[3]
        / "docs"
        / "second-round-evaluation"
        / "object_counting"
        / "samples-selected-seed17.md"
    )
    samples = [
        json.loads(block)
        for block in re.findall(
            r"```json\s*(.*?)\s*```",
            sample_path.read_text(encoding="utf-8"),
            flags=re.DOTALL,
        )
    ]
    sample = next(
        item
        for item in samples
        if item["id"] == "counting:06281_0000:tennis-court"
    )
    detections = [
        {"bbox": box, "confidence": 1.0 - index * 0.01}
        for index, box in enumerate(sample["prediction_boxes"])
    ]

    kept = suppress_nested_detections(detections)

    assert [item["bbox"] for item in kept] == sample["prediction_boxes"][:3]

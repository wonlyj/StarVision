"""Focused regression coverage for the first-round evaluation runner."""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

from configs.loader import build_module_configs, load_config
from scripts.first_round_evaluation import (
    box_iou,
    match_boxes,
    segmentation_metrics,
    select_records,
)


def test_real_weight_defaults_resolve_to_delivered_artifacts() -> None:
    config = build_module_configs(load_config())

    assert config["change_detection"]["checkpoint"].endswith(
        "change_detector_ca_best_distill.pth"
    )
    assert config["object_counting"]["checkpoint"].endswith(
        "object_detector_best.pth"
    )


def test_select_records_is_deterministic_and_bounded() -> None:
    records = [{"id": str(index), "question_type": "scene"} for index in range(20)]

    first = select_records(records, 5, 20260710, stratify=False)
    second = select_records(records, 5, 20260710, stratify=False)

    assert first == second
    assert len(first) == 5


def test_stratified_selection_handles_a_limit_smaller_than_type_count() -> None:
    records = [
        {"id": str(index), "question_type": f"type_{index}"}
        for index in range(4)
    ]

    selected = select_records(records, 1, 20260710, stratify=True)

    assert len(selected) == 1


def test_match_boxes_prevents_duplicate_target_matches() -> None:
    predicted = [[0.1, 0.1, 0.5, 0.5], [0.12, 0.12, 0.48, 0.48]]
    target = [[0.1, 0.1, 0.5, 0.5]]

    assert match_boxes(predicted, target) == (1, 1, 0)
    assert box_iou(predicted[0], target[0]) == 1.0


def test_segmentation_metrics_report_three_class_iou(tmp_path) -> None:
    predicted = np.array([[0, 1], [2, 0]], dtype=np.uint8)
    target = np.array([[0, 1], [2, 1]], dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(predicted).save(buffer, format="PNG")
    target_path = tmp_path / "target.png"
    Image.fromarray(target).save(target_path)

    metrics = segmentation_metrics([
        {
            "record": {"target_mask": str(target_path)},
            "result": {
                "change_mask_data": {
                    "mask_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
                }
            },
        }
    ])

    assert metrics["iou_background"] == 0.5
    assert metrics["iou_road"] == 0.5
    assert metrics["iou_building"] == 1.0
    assert metrics["miou"] == 0.666667

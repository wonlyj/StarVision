"""Metrics for object-counting detector training and evaluation."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, Sequence
import math

import torch

from modules.object_counting.src.utils import bbox_iou


def detection_precision_recall(
    predictions: Sequence[Dict[str, Any]],
    targets: Sequence[Sequence[float]],
    *,
    iou_threshold: float = 0.5,
) -> tuple[int, int, int]:
    """Return TP, FP, FN for one image/class using greedy IoU matching."""
    matched_targets: set[int] = set()
    true_positive = 0
    false_positive = 0
    ordered = sorted(
        predictions,
        key=lambda item: float(item.get("confidence", 0.0)),
        reverse=True,
    )
    for prediction in ordered:
        best_index = None
        best_iou = 0.0
        for target_index, target_box in enumerate(targets):
            if target_index in matched_targets:
                continue
            iou = bbox_iou(prediction["bbox"], target_box)
            if iou > best_iou:
                best_iou = iou
                best_index = target_index
        if best_index is not None and best_iou >= iou_threshold:
            matched_targets.add(best_index)
            true_positive += 1
        else:
            false_positive += 1
    false_negative = max(0, len(targets) - len(matched_targets))
    return true_positive, false_positive, false_negative


class CountingMetricAccumulator:
    """Accumulate exact count accuracy, MAE, RMSE, precision, and recall."""

    def __init__(self) -> None:
        self.samples = 0
        self.exact = 0
        self.absolute_error_sum = 0.0
        self.squared_error_sum = 0.0
        self.true_positive = 0
        self.false_positive = 0
        self.false_negative = 0
        self.per_class: dict[str, dict[str, float]] = defaultdict(
            lambda: {
                "samples": 0,
                "exact": 0,
                "absolute_error_sum": 0.0,
                "squared_error_sum": 0.0,
                "true_positive": 0,
                "false_positive": 0,
                "false_negative": 0,
            }
        )

    def update(
        self,
        *,
        class_name: str,
        predicted_count: int,
        target_count: int,
        true_positive: int = 0,
        false_positive: int = 0,
        false_negative: int = 0,
    ) -> None:
        """Add one image/class counting result."""
        error = float(predicted_count - target_count)
        exact = int(predicted_count == target_count)
        self.samples += 1
        self.exact += exact
        self.absolute_error_sum += abs(error)
        self.squared_error_sum += error * error
        self.true_positive += int(true_positive)
        self.false_positive += int(false_positive)
        self.false_negative += int(false_negative)

        item = self.per_class[class_name]
        item["samples"] += 1
        item["exact"] += exact
        item["absolute_error_sum"] += abs(error)
        item["squared_error_sum"] += error * error
        item["true_positive"] += int(true_positive)
        item["false_positive"] += int(false_positive)
        item["false_negative"] += int(false_negative)

    def compute(self) -> Dict[str, Any]:
        """Return aggregate metrics."""
        result = _summarize(
            self.samples,
            self.exact,
            self.absolute_error_sum,
            self.squared_error_sum,
            self.true_positive,
            self.false_positive,
            self.false_negative,
        )
        result["per_class"] = {
            class_name: _summarize(
                int(values["samples"]),
                int(values["exact"]),
                float(values["absolute_error_sum"]),
                float(values["squared_error_sum"]),
                int(values["true_positive"]),
                int(values["false_positive"]),
                int(values["false_negative"]),
            )
            for class_name, values in sorted(self.per_class.items())
        }
        return result


def _summarize(
    samples: int,
    exact: int,
    absolute_error_sum: float,
    squared_error_sum: float,
    true_positive: int,
    false_positive: int,
    false_negative: int,
) -> Dict[str, float | int]:
    """Compute scalar metric values from counters."""
    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    return {
        "samples": int(samples),
        "accuracy": float(exact / samples) if samples else 0.0,
        "mae": float(absolute_error_sum / samples) if samples else 0.0,
        "rmse": (
            float(math.sqrt(squared_error_sum / samples))
            if samples
            else 0.0
        ),
        "precision": (
            float(true_positive / precision_denominator)
            if precision_denominator
            else 0.0
        ),
        "recall": (
            float(true_positive / recall_denominator)
            if recall_denominator
            else 0.0
        ),
        "true_positive": int(true_positive),
        "false_positive": int(false_positive),
        "false_negative": int(false_negative),
    }


def targets_by_class(target: Dict[str, Any]) -> dict[int, list[list[float]]]:
    """Group one target dictionary's boxes by class label."""
    boxes = target.get("boxes")
    labels = target.get("labels")
    grouped: dict[int, list[list[float]]] = defaultdict(list)
    if not isinstance(boxes, torch.Tensor) or not isinstance(labels, torch.Tensor):
        return grouped
    for box, label in zip(boxes.cpu().tolist(), labels.cpu().tolist()):
        grouped[int(label)].append([float(value) for value in box])
    return grouped


def count_targets(targets: Iterable[Dict[str, Any]]) -> int:
    """Return the total number of labeled boxes in a target iterable."""
    total = 0
    for target in targets:
        boxes = target.get("boxes")
        if isinstance(boxes, torch.Tensor):
            total += int(boxes.shape[0])
    return total

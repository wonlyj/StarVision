"""Metric tests for object counting."""

from modules.object_counting.src.metrics import (
    CountingMetricAccumulator,
    detection_precision_recall,
)


def test_detection_precision_recall_matches_greedily() -> None:
    predictions = [
        {"bbox": [0.1, 0.1, 0.3, 0.3], "confidence": 0.9},
        {"bbox": [0.6, 0.6, 0.8, 0.8], "confidence": 0.8},
    ]
    targets = [[0.1, 0.1, 0.3, 0.3]]

    tp, fp, fn = detection_precision_recall(predictions, targets)

    assert (tp, fp, fn) == (1, 1, 0)


def test_counting_metric_accumulator() -> None:
    accumulator = CountingMetricAccumulator()
    accumulator.update(
        class_name="ship",
        predicted_count=3,
        target_count=2,
        true_positive=2,
        false_positive=1,
        false_negative=0,
    )
    accumulator.update(
        class_name="ship",
        predicted_count=1,
        target_count=1,
        true_positive=1,
        false_positive=0,
        false_negative=0,
    )

    metrics = accumulator.compute()

    assert metrics["samples"] == 2
    assert metrics["accuracy"] == 0.5
    assert metrics["mae"] == 0.5
    assert metrics["precision"] == 0.75
    assert metrics["recall"] == 1.0
    assert metrics["per_class"]["ship"]["samples"] == 2

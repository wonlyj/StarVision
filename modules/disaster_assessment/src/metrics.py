"""Strict identity-aligned disaster assessment metrics."""

from __future__ import annotations

from typing import Any, Mapping, Sequence
import re

import numpy as np

from modules.disaster_assessment.src.utils import report_facts_are_consistent


def _aligned_ids(
    references: Mapping[str, Any],
    predictions: Mapping[str, Any],
) -> list[str]:
    """Return sorted exact sample identities or reject any mismatch."""
    reference_ids = set(references)
    prediction_ids = set(predictions)
    if not reference_ids or reference_ids != prediction_ids:
        missing = sorted(reference_ids - prediction_ids)
        extra = sorted(prediction_ids - reference_ids)
        raise ValueError(
            "reference and prediction sample identities differ: "
            f"missing={missing}, extra={extra}"
        )
    return sorted(reference_ids)


def multilabel_classification_metrics(
    references: Mapping[str, Sequence[int]],
    predictions: Mapping[str, Sequence[float]],
    *,
    labels: Sequence[str],
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute strict per-class and macro F1 for multilabel hazards."""
    sample_ids = _aligned_ids(references, predictions)
    if not labels:
        raise ValueError("classification labels must not be empty")
    expected_width = len(labels)
    truth = np.asarray([references[sample_id] for sample_id in sample_ids])
    scores = np.asarray([predictions[sample_id] for sample_id in sample_ids])
    if truth.shape != scores.shape or truth.shape != (
        len(sample_ids),
        expected_width,
    ):
        raise ValueError("classification arrays do not match label identity")
    if np.any((truth != 0) & (truth != 1)):
        raise ValueError("classification references must be binary")
    if np.any(~np.isfinite(scores)) or np.any((scores < 0) | (scores > 1)):
        raise ValueError("classification probabilities must be in [0, 1]")
    predicted = scores >= float(threshold)
    per_class: dict[str, float] = {}
    for index, label in enumerate(labels):
        target = truth[:, index].astype(bool)
        guess = predicted[:, index]
        true_positive = int(np.count_nonzero(target & guess))
        false_positive = int(np.count_nonzero(~target & guess))
        false_negative = int(np.count_nonzero(target & ~guess))
        denominator = 2 * true_positive + false_positive + false_negative
        per_class[str(label)] = (
            1.0 if denominator == 0 else (2.0 * true_positive) / denominator
        )
    return {
        "macro_f1": float(np.mean(list(per_class.values()))),
        "per_class_f1": per_class,
        "samples": len(sample_ids),
    }


def binary_segmentation_metrics(
    references: Mapping[str, np.ndarray],
    predictions: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Compute background/affected mIoU and foreground Dice."""
    sample_ids = _aligned_ids(references, predictions)
    intersections = np.zeros(2, dtype=np.float64)
    unions = np.zeros(2, dtype=np.float64)
    foreground_reference = 0
    foreground_prediction = 0
    foreground_intersection = 0
    for sample_id in sample_ids:
        reference = np.asarray(references[sample_id])
        prediction = np.asarray(predictions[sample_id])
        if reference.shape != prediction.shape or reference.ndim != 2:
            raise ValueError("binary masks must be same-shape 2D arrays")
        if np.any((reference < 0) | (reference > 1)) or np.any(
            (prediction < 0) | (prediction > 1)
        ):
            raise ValueError("binary masks may contain only indices 0 and 1")
        for class_id in (0, 1):
            reference_class = reference == class_id
            prediction_class = prediction == class_id
            intersections[class_id] += np.count_nonzero(
                reference_class & prediction_class
            )
            unions[class_id] += np.count_nonzero(
                reference_class | prediction_class
            )
        foreground_reference += int(np.count_nonzero(reference == 1))
        foreground_prediction += int(np.count_nonzero(prediction == 1))
        foreground_intersection += int(
            np.count_nonzero((reference == 1) & (prediction == 1))
        )
    ious = [
        1.0 if union == 0 else float(intersection / union)
        for intersection, union in zip(intersections, unions)
    ]
    dice_denominator = foreground_reference + foreground_prediction
    dice = (
        1.0
        if dice_denominator == 0
        else (2.0 * foreground_intersection) / dice_denominator
    )
    return {
        "miou": float(np.mean(ious)),
        "per_class_iou": {"background": ious[0], "affected": ious[1]},
        "dice": float(dice),
        "samples": len(sample_ids),
    }


def multiclass_segmentation_metrics(
    references: Mapping[str, np.ndarray],
    predictions: Mapping[str, np.ndarray],
    *,
    labels: Sequence[str],
) -> dict[str, Any]:
    """Compute strict damage per-class IoU/F1 and macro aggregates."""
    sample_ids = _aligned_ids(references, predictions)
    if not labels:
        raise ValueError("damage labels must not be empty")
    intersections = np.zeros(len(labels), dtype=np.float64)
    unions = np.zeros(len(labels), dtype=np.float64)
    f1_denominators = np.zeros(len(labels), dtype=np.float64)
    for sample_id in sample_ids:
        reference = np.asarray(references[sample_id])
        prediction = np.asarray(predictions[sample_id])
        if reference.shape != prediction.shape or reference.ndim != 2:
            raise ValueError("damage masks must be same-shape 2D arrays")
        if np.any((reference < 0) | (reference >= len(labels))) or np.any(
            (prediction < 0) | (prediction >= len(labels))
        ):
            raise ValueError("damage mask index is outside the label map")
        for class_id in range(len(labels)):
            ref_class = reference == class_id
            pred_class = prediction == class_id
            intersection = np.count_nonzero(ref_class & pred_class)
            intersections[class_id] += intersection
            unions[class_id] += np.count_nonzero(ref_class | pred_class)
            f1_denominators[class_id] += np.count_nonzero(ref_class) + np.count_nonzero(
                pred_class
            )
    ious = [
        1.0 if union == 0 else float(intersection / union)
        for intersection, union in zip(intersections, unions)
    ]
    f1_values = [
        1.0
        if denominator == 0
        else float((2.0 * intersection) / denominator)
        for intersection, denominator in zip(intersections, f1_denominators)
    ]
    return {
        "macro_f1": float(np.mean(f1_values)),
        "miou": float(np.mean(ious)),
        "per_class_f1": dict(zip(labels, f1_values)),
        "per_class_iou": dict(zip(labels, ious)),
        "samples": len(sample_ids),
    }


def expected_calibration_error(
    references: Sequence[int],
    probabilities: Sequence[float],
    *,
    bins: int = 10,
) -> float:
    """Compute binary expected calibration error over fixed-width bins."""
    truth = np.asarray(references, dtype=np.int64)
    scores = np.asarray(probabilities, dtype=np.float64)
    if truth.ndim != 1 or scores.ndim != 1 or truth.shape != scores.shape:
        raise ValueError("calibration inputs must be equal one-dimensional arrays")
    if truth.size == 0:
        raise ValueError("calibration inputs must not be empty")
    if bins <= 0:
        raise ValueError("calibration bins must be positive")
    if np.any((truth != 0) & (truth != 1)):
        raise ValueError("calibration references must be binary")
    if np.any(~np.isfinite(scores)) or np.any((scores < 0) | (scores > 1)):
        raise ValueError("calibration probabilities must be in [0, 1]")
    result = 0.0
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    for index in range(bins):
        selected = (scores >= boundaries[index]) & (
            scores <= boundaries[index + 1]
            if index == bins - 1
            else scores < boundaries[index + 1]
        )
        if not np.any(selected):
            continue
        accuracy = float(np.mean(truth[selected]))
        confidence = float(np.mean(scores[selected]))
        result += float(np.mean(selected)) * abs(accuracy - confidence)
    return float(result)


def _contains_forbidden_claim(report: str) -> bool:
    """Return whether a report makes a non-negated forbidden claim."""
    lowered = report.lower()
    terms = (
        "casualty",
        "casualties",
        "death",
        "deaths",
        "economic loss",
        "rescue priority",
        "event magnitude",
        "伤亡",
        "死亡",
        "经济损失",
        "救援优先",
        "震级",
        "风级",
    )
    limitations = (
        "cannot",
        "not infer",
        "not supported",
        "no evidence",
        "无法",
        "不能",
        "不支持",
        "无证据",
    )
    for sentence in re.split(r"[.!?。！？;；\n]+", lowered):
        if any(term in sentence for term in terms) and not any(
            marker in sentence for marker in limitations
        ):
            return True
    return False


def report_consistency_metrics(
    references: Mapping[str, Mapping[str, Any]],
    predictions: Mapping[str, str],
) -> dict[str, Any]:
    """Measure head-fact consistency and unsupported-claim frequency."""
    sample_ids = _aligned_ids(references, predictions)
    consistent = 0
    forbidden = 0
    for sample_id in sample_ids:
        evidence = references[sample_id]
        primary_hazard = str(evidence.get("primary_hazard", ""))
        report = str(predictions[sample_id])
        consistent += int(
            report_facts_are_consistent(
                report,
                primary_hazard=primary_hazard,
            )
        )
        forbidden += int(_contains_forbidden_claim(report))
    total = len(sample_ids)
    return {
        "fact_consistency": consistent / total,
        "forbidden_claim_rate": forbidden / total,
        "samples": total,
    }


__all__ = [
    "binary_segmentation_metrics",
    "expected_calibration_error",
    "multiclass_segmentation_metrics",
    "multilabel_classification_metrics",
    "report_consistency_metrics",
]

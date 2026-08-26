"""Strict disaster metric tests."""

import numpy as np
import pytest

from modules.disaster_assessment.src.metrics import (
    binary_segmentation_metrics,
    expected_calibration_error,
    multilabel_classification_metrics,
    report_consistency_metrics,
)


def test_perfect_multilabel_predictions_have_macro_f1_one() -> None:
    """Classification metrics preserve sample and label identity."""
    metrics = multilabel_classification_metrics(
        {"a": [1, 0], "b": [0, 1]},
        {"a": [0.9, 0.1], "b": [0.2, 0.8]},
        labels=("flood", "storm"),
    )

    assert metrics["macro_f1"] == pytest.approx(1.0)
    assert metrics["per_class_f1"] == {"flood": 1.0, "storm": 1.0}


def test_metrics_reject_missing_sample_identity() -> None:
    """References and predictions are never silently intersected."""
    with pytest.raises(ValueError, match="sample identities"):
        multilabel_classification_metrics(
            {"a": [1, 0]},
            {"b": [0.9, 0.1]},
            labels=("flood", "storm"),
        )


def test_binary_segmentation_and_calibration_are_bounded() -> None:
    """Pixel and calibration metrics return their canonical ranges."""
    segmentation = binary_segmentation_metrics(
        {"a": np.asarray([[0, 1], [1, 0]])},
        {"a": np.asarray([[0, 1], [1, 0]])},
    )
    ece = expected_calibration_error([1, 0], [0.9, 0.1], bins=5)

    assert segmentation["miou"] == pytest.approx(1.0)
    assert segmentation["dice"] == pytest.approx(1.0)
    assert 0.0 <= ece <= 1.0


def test_report_metrics_count_forbidden_claims() -> None:
    """Fact consistency and forbidden-claim rates remain separate."""
    metrics = report_consistency_metrics(
        {"a": {"primary_hazard": "flood"}},
        {"a": "The flood caused ten casualties."},
    )

    assert metrics["fact_consistency"] == 0.0
    assert metrics["forbidden_claim_rate"] == 1.0

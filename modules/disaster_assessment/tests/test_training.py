"""Cached-token and masked multi-task training tests."""

from pathlib import Path

import pytest
import torch

from modules.disaster_assessment.src.training import (
    CachedPairDataset,
    DisasterTargets,
    LossWeights,
    enforce_incremental_parameter_budget,
    masked_multitask_loss,
)


def fake_outputs(batch: int = 2) -> dict[str, torch.Tensor]:
    """Return differentiable synthetic head outputs."""
    return {
        "hazard_logits": torch.randn(batch, 3, requires_grad=True),
        "affected_logits": torch.randn(
            batch,
            2,
            4,
            4,
            requires_grad=True,
        ),
        "damage_logits": torch.randn(
            batch,
            5,
            4,
            4,
            requires_grad=True,
        ),
    }


def fake_targets(
    *,
    hazard_valid: torch.Tensor,
    affected_valid: torch.Tensor,
    damage_valid: torch.Tensor,
) -> DisasterTargets:
    """Return synthetic targets with caller-controlled supervision masks."""
    batch = int(hazard_valid.shape[0])
    return DisasterTargets(
        hazards=torch.zeros(batch, 3),
        affected=torch.zeros(batch, 4, 4, dtype=torch.long),
        damage=torch.zeros(batch, 4, 4, dtype=torch.long),
        hazard_valid=hazard_valid,
        affected_valid=affected_valid,
        damage_valid=damage_valid,
    )


def test_missing_pixel_labels_contribute_no_pixel_loss() -> None:
    """Missing masks stay out of CE/Dice while autograd remains connected."""
    outputs = fake_outputs(batch=2)
    targets = fake_targets(
        hazard_valid=torch.tensor([True, True]),
        affected_valid=torch.tensor([False, False]),
        damage_valid=torch.tensor([False, False]),
    )

    losses = masked_multitask_loss(outputs, targets, LossWeights())

    assert losses["affected"].item() == 0.0
    assert losses["damage"].item() == 0.0
    losses["total"].backward()
    assert outputs["hazard_logits"].grad is not None


def test_parameter_budget_rejects_more_than_thirty_million_parameters() -> None:
    """The hard incremental parameter ceiling cannot be bypassed."""
    class FakeParameter:
        requires_grad = True

        @staticmethod
        def numel() -> int:
            return 30_000_001

    class FakeModel:
        @staticmethod
        def parameters():
            return iter([FakeParameter()])

    with pytest.raises(ValueError, match="30,000,000"):
        enforce_incremental_parameter_budget(FakeModel())


def test_cached_pair_dataset_rejects_base_identity_mismatch(
    tmp_path: Path,
) -> None:
    """Frozen tokens cannot be trained under a different base-model identity."""
    torch.save(
        {
            "sample_id": "sample-a",
            "features_t1": torch.zeros(4, 8),
            "features_t2": torch.ones(4, 8),
            "grid_size": (2, 2),
            "hazards": torch.tensor([1.0, 0.0]),
            "affected": torch.zeros(2, 2, dtype=torch.long),
            "damage": torch.zeros(2, 2, dtype=torch.long),
            "hazard_valid": True,
            "affected_valid": True,
            "damage_valid": False,
            "base_model_id": "base-a",
            "processor_id": "processor-a",
            "source_image_hashes": ["a" * 64, "b" * 64],
            "feature_dim": 8,
        },
        tmp_path / "sample.pt",
    )

    with pytest.raises(ValueError, match="base-model identity"):
        CachedPairDataset(
            tmp_path,
            expected_base_model_id="base-b",
            expected_processor_id="processor-a",
            expected_feature_dim=8,
        )


def test_cached_pair_dataset_loads_valid_supervision(tmp_path: Path) -> None:
    """A valid cache exposes tensors and explicit supervision flags."""
    torch.save(
        {
            "sample_id": "sample-a",
            "features_t1": torch.zeros(4, 8),
            "features_t2": torch.ones(4, 8),
            "grid_size": (2, 2),
            "hazards": torch.tensor([1.0, 0.0]),
            "affected": torch.zeros(2, 2, dtype=torch.long),
            "damage": torch.zeros(2, 2, dtype=torch.long),
            "hazard_valid": True,
            "affected_valid": True,
            "damage_valid": False,
            "base_model_id": "base-a",
            "processor_id": "processor-a",
            "source_image_hashes": ["a" * 64, "b" * 64],
            "feature_dim": 8,
        },
        tmp_path / "sample.pt",
    )

    dataset = CachedPairDataset(
        tmp_path,
        expected_base_model_id="base-a",
        expected_processor_id="processor-a",
        expected_feature_dim=8,
    )

    assert len(dataset) == 1
    assert dataset[0]["sample_id"] == "sample-a"
    assert dataset[0]["damage_valid"] is False

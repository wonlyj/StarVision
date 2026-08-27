"""Cached-token and masked multi-task training tests."""

from pathlib import Path

import pytest
import torch

from modules.disaster_assessment.src.training import (
    CachedPairDataset,
    DisasterTargets,
    LossWeights,
    enforce_incremental_parameter_budget,
    ebd_only_selection_metrics,
    masked_multitask_loss,
    train_heads_epoch,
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


def test_ebd_only_loss_does_not_require_affected_logits() -> None:
    """EBD-only heads train from hazard and damage evidence alone."""
    outputs = fake_outputs(batch=1)
    outputs.pop("affected_logits")
    targets = DisasterTargets(
        hazards=torch.zeros(1, 3),
        affected=torch.zeros(1, 4, 4, dtype=torch.long),
        damage=torch.zeros(1, 4, 4, dtype=torch.long),
        hazard_valid=torch.tensor([True]),
        affected_valid=torch.tensor([False]),
        damage_valid=torch.tensor([True]),
    )

    losses = masked_multitask_loss(
        outputs,
        targets,
        LossWeights(affected=0.0),
    )

    assert "affected" not in losses
    losses["total"].backward()
    assert outputs["damage_logits"].grad is not None


def test_ebd_only_training_epoch_omits_affected_metric() -> None:
    """The heads loop must not index an omitted affected loss."""
    class Adapter(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.0))

        def forward(
            self,
            features_t1: torch.Tensor,
            features_t2: torch.Tensor,
        ) -> dict[str, torch.Tensor]:
            spatial = (features_t1 + features_t2) * self.scale
            return {"spatial_tokens": spatial, "global_tokens": spatial.mean(1)}

    class Heads(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hazard = torch.nn.Linear(8, 3)
            self.damage = torch.nn.Conv2d(8, 5, kernel_size=1)

        def forward(
            self,
            *,
            spatial_tokens: torch.Tensor,
            global_tokens: torch.Tensor,
            grid_size: tuple[int, int],
            output_size: tuple[int, int],
        ) -> dict[str, torch.Tensor]:
            batch = spatial_tokens.shape[0]
            image = spatial_tokens.transpose(1, 2).reshape(
                batch, 8, *grid_size
            )
            return {
                "hazard_logits": self.hazard(global_tokens),
                "damage_logits": self.damage(image),
            }

    targets = DisasterTargets(
        hazards=torch.zeros(1, 3),
        affected=torch.zeros(1, 2, 2, dtype=torch.long),
        damage=torch.zeros(1, 2, 2, dtype=torch.long),
        hazard_valid=torch.tensor([True]),
        affected_valid=torch.tensor([False]),
        damage_valid=torch.tensor([True]),
    )
    loader = [{
        "features_t1": torch.zeros(1, 4, 8),
        "features_t2": torch.ones(1, 4, 8),
        "grid_size": (2, 2),
        "targets": targets,
    }]
    adapter = Adapter()
    heads = Heads()
    optimizer = torch.optim.AdamW([*adapter.parameters(), *heads.parameters()])

    metrics = train_heads_epoch(
        adapter,
        heads,
        loader,
        optimizer,
        device=torch.device("cpu"),
        weights=LossWeights(affected=0.0),
    )

    assert set(metrics) == {"hazard", "damage", "total"}


def test_ebd_only_selection_score_uses_hazard_and_damage_only() -> None:
    """Candidate ranking cannot regain an affected-area metric by accident."""
    result = ebd_only_selection_metrics(
        hazard_references={"a": [1, 0]},
        hazard_probabilities={"a": [0.9, 0.1]},
        damage_references={"a": torch.tensor([[0, 4]]).numpy()},
        damage_predictions={"a": torch.tensor([[0, 4]]).numpy()},
        hazard_labels=("flood", "storm"),
        damage_labels=(
            "background",
            "no_visible_damage",
            "minor_damage",
            "major_damage",
            "destroyed",
        ),
    )

    assert result["hazard_macro_f1"] == 1.0
    assert result["damage_macro_f1"] == 1.0
    assert result["validation_macro_score"] == 1.0
    assert "affected_miou" not in result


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

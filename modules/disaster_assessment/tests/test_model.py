"""Tensor and checkpoint tests for disaster evidence models."""

from pathlib import Path

import pytest
import torch

from modules.disaster_assessment.src.data import (
    DAMAGE_LABEL_MAP_ID,
    DAMAGE_LABELS,
    HAZARD_LABELS,
    HAZARD_TAXONOMY_ID,
)
from modules.disaster_assessment.src.model import (
    DisasterEvidenceHeads,
    TemporalDisasterAdapter,
    load_disaster_checkpoint,
    save_disaster_checkpoint,
)


def test_temporal_adapter_preserves_the_qwen_grid_and_pools_queries() -> None:
    """Adapter returns one spatial token per Qwen grid position."""
    adapter = TemporalDisasterAdapter(
        32,
        hidden_dim=16,
        num_heads=4,
        num_queries=3,
    )

    output = adapter(torch.randn(2, 20, 32), torch.randn(2, 20, 32))

    assert output["spatial_tokens"].shape == (2, 20, 16)
    assert output["global_tokens"].shape == (2, 3, 16)


def test_temporal_adapter_rejects_mismatched_pair_shapes() -> None:
    """Different token grids are never silently cropped or pooled."""
    adapter = TemporalDisasterAdapter(32, hidden_dim=16, num_heads=4)

    with pytest.raises(ValueError, match=r"share \[batch, tokens, dim\]"):
        adapter(torch.randn(1, 20, 32), torch.randn(1, 19, 32))


def test_temporal_adapter_requires_divisible_attention_width() -> None:
    """Attention dimensions fail early when head division is invalid."""
    with pytest.raises(ValueError, match="divisible"):
        TemporalDisasterAdapter(32, hidden_dim=15, num_heads=4)


def test_heads_return_multilabel_and_two_original_size_logits() -> None:
    """Heads preserve classification and both dense output contracts."""
    heads = DisasterEvidenceHeads(
        16,
        num_hazards=8,
        num_damage_classes=5,
    )

    output = heads(
        spatial_tokens=torch.randn(2, 20, 16),
        global_tokens=torch.randn(2, 3, 16),
        grid_size=(4, 5),
        output_size=(64, 80),
    )

    assert output["hazard_logits"].shape == (2, 8)
    assert output["affected_logits"].shape == (2, 2, 64, 80)
    assert output["damage_logits"].shape == (2, 5, 64, 80)


def test_ebd_only_heads_do_not_create_or_return_affected_logits() -> None:
    """No unsupervised affected branch is included in the Round 2 checkpoint."""
    heads = DisasterEvidenceHeads(
        16,
        num_hazards=8,
        num_damage_classes=5,
        affected_enabled=False,
    )

    output = heads(
        spatial_tokens=torch.randn(1, 20, 16),
        global_tokens=torch.randn(1, 3, 16),
        grid_size=(4, 5),
        output_size=(64, 80),
    )

    assert heads.affected_decoder is None
    assert "affected_logits" not in output


def test_heads_reject_a_grid_that_does_not_match_token_count() -> None:
    """Dense decoders cannot reinterpret an inconsistent token grid."""
    heads = DisasterEvidenceHeads(16, num_hazards=8, num_damage_classes=5)

    with pytest.raises(ValueError, match="grid_size"):
        heads(
            spatial_tokens=torch.randn(1, 20, 16),
            global_tokens=torch.randn(1, 3, 16),
            grid_size=(3, 5),
            output_size=(32, 32),
        )


def test_checkpoint_roundtrip_preserves_identity_and_outputs(
    tmp_path: Path,
) -> None:
    """One bundle reconstructs matching adapter, heads, and label identity."""
    torch.manual_seed(7)
    adapter = TemporalDisasterAdapter(
        32,
        hidden_dim=16,
        num_heads=4,
        num_queries=3,
    )
    heads = DisasterEvidenceHeads(
        16,
        num_hazards=len(HAZARD_LABELS),
        num_damage_classes=len(DAMAGE_LABELS),
    )
    checkpoint = tmp_path / "disaster_heads.pth"

    save_disaster_checkpoint(
        checkpoint,
        adapter,
        heads,
        hazard_labels=HAZARD_LABELS,
        damage_labels=DAMAGE_LABELS,
        taxonomy_id=HAZARD_TAXONOMY_ID,
        label_map_id=DAMAGE_LABEL_MAP_ID,
    )
    loaded_adapter, loaded_heads, metadata = load_disaster_checkpoint(checkpoint)

    assert metadata["architecture"] == "qwen_temporal_disaster_heads_v1"
    assert metadata["hazard_labels"] == list(HAZARD_LABELS)
    assert metadata["damage_labels"] == list(DAMAGE_LABELS)
    for key, value in adapter.state_dict().items():
        torch.testing.assert_close(loaded_adapter.state_dict()[key], value)
    for key, value in heads.state_dict().items():
        torch.testing.assert_close(loaded_heads.state_dict()[key], value)


def test_checkpoint_rejects_wrong_architecture_and_duplicate_labels(
    tmp_path: Path,
) -> None:
    """Checkpoint metadata cannot silently change model or label identity."""
    path = tmp_path / "invalid.pth"
    torch.save({"architecture": "wrong"}, path)
    with pytest.raises(ValueError, match="architecture"):
        load_disaster_checkpoint(path)

    adapter = TemporalDisasterAdapter(32, hidden_dim=16, num_heads=4)
    heads = DisasterEvidenceHeads(16, num_hazards=2, num_damage_classes=2)
    save_disaster_checkpoint(
        path,
        adapter,
        heads,
        hazard_labels=("flood", "flood"),
        damage_labels=("background", "destroyed"),
        taxonomy_id=HAZARD_TAXONOMY_ID,
        label_map_id=DAMAGE_LABEL_MAP_ID,
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_disaster_checkpoint(path)


def test_checkpoint_rejects_inconsistent_state_dict(tmp_path: Path) -> None:
    """Incomplete tensor state is rejected instead of partially loaded."""
    adapter = TemporalDisasterAdapter(32, hidden_dim=16, num_heads=4)
    heads = DisasterEvidenceHeads(16, num_hazards=2, num_damage_classes=2)
    path = tmp_path / "broken.pth"
    save_disaster_checkpoint(
        path,
        adapter,
        heads,
        hazard_labels=("flood", "other_or_unknown"),
        damage_labels=("background", "destroyed"),
        taxonomy_id=HAZARD_TAXONOMY_ID,
        label_map_id=DAMAGE_LABEL_MAP_ID,
    )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["adapter_state_dict"].pop(next(iter(payload["adapter_state_dict"])))
    torch.save(payload, path)

    with pytest.raises(ValueError, match="state dictionary"):
        load_disaster_checkpoint(path)

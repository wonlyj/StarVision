"""Cached-token datasets and masked multi-task head training primitives."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
import re

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset


@dataclass(frozen=True)
class LossWeights:
    """Scalar weights for the three supervised disaster objectives."""

    hazard: float = 1.0
    affected: float = 1.0
    damage: float = 1.0


@dataclass(frozen=True)
class DisasterTargets:
    """Batch targets plus explicit supervision validity masks."""

    hazards: torch.Tensor
    affected: torch.Tensor
    damage: torch.Tensor
    hazard_valid: torch.Tensor
    affected_valid: torch.Tensor
    damage_valid: torch.Tensor


class CachedPairDataset(Dataset):
    """Load identity-bound frozen Qwen token-pair records from ``.pt`` files."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        expected_base_model_id: str,
        expected_processor_id: str,
        expected_feature_dim: int,
    ) -> None:
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        if not self.cache_dir.is_dir():
            raise FileNotFoundError(
                f"disaster token cache directory not found: {self.cache_dir}"
            )
        self.expected_base_model_id = str(expected_base_model_id)
        self.expected_processor_id = str(expected_processor_id)
        self.expected_feature_dim = int(expected_feature_dim)
        if self.expected_feature_dim <= 0:
            raise ValueError("expected_feature_dim must be positive")
        self.paths = sorted(self.cache_dir.glob("*.pt"))
        if not self.paths:
            raise ValueError(f"no .pt cache records found in {self.cache_dir}")
        self._sample_ids: set[str] = set()
        for path in self.paths:
            payload = self._load_and_validate(path)
            sample_id = str(payload["sample_id"])
            if sample_id in self._sample_ids:
                raise ValueError(f"duplicate cached sample_id '{sample_id}'")
            self._sample_ids.add(sample_id)

    def __len__(self) -> int:
        """Return the number of validated cache records."""
        return len(self.paths)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Load one normalized tensor record."""
        payload = self._load_and_validate(self.paths[index])
        return {
            "sample_id": str(payload["sample_id"]),
            "features_t1": payload["features_t1"].float(),
            "features_t2": payload["features_t2"].float(),
            "grid_size": tuple(int(value) for value in payload["grid_size"]),
            "hazards": payload["hazards"].float(),
            "affected": payload["affected"].long(),
            "damage": payload["damage"].long(),
            "hazard_valid": bool(payload["hazard_valid"]),
            "affected_valid": bool(payload["affected_valid"]),
            "damage_valid": bool(payload["damage_valid"]),
        }

    def _load_and_validate(self, path: Path) -> Mapping[str, Any]:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, Mapping):
            raise ValueError(f"cache record must be an object: {path}")
        required = {
            "sample_id",
            "features_t1",
            "features_t2",
            "grid_size",
            "hazards",
            "affected",
            "damage",
            "hazard_valid",
            "affected_valid",
            "damage_valid",
            "base_model_id",
            "processor_id",
            "source_image_hashes",
            "feature_dim",
        }
        missing = sorted(required - set(payload))
        if missing:
            raise ValueError(f"cache record is missing fields {missing}: {path}")
        if payload["base_model_id"] != self.expected_base_model_id:
            raise ValueError("cached base-model identity does not match training")
        if payload["processor_id"] != self.expected_processor_id:
            raise ValueError("cached processor identity does not match training")
        if int(payload["feature_dim"]) != self.expected_feature_dim:
            raise ValueError("cached feature dimension does not match training")
        features_t1 = payload["features_t1"]
        features_t2 = payload["features_t2"]
        if (
            not isinstance(features_t1, torch.Tensor)
            or not isinstance(features_t2, torch.Tensor)
            or features_t1.ndim != 2
            or features_t1.shape != features_t2.shape
            or features_t1.shape[-1] != self.expected_feature_dim
        ):
            raise ValueError("cached temporal features must share [tokens, dim]")
        grid_size = payload["grid_size"]
        if (
            not isinstance(grid_size, (tuple, list))
            or len(grid_size) != 2
            or int(grid_size[0]) * int(grid_size[1]) != features_t1.shape[0]
        ):
            raise ValueError("cached grid_size does not match temporal tokens")
        hashes = payload["source_image_hashes"]
        if (
            not isinstance(hashes, (tuple, list))
            or len(hashes) != 2
            or any(
                not isinstance(value, str)
                or not re.fullmatch(r"[0-9a-fA-F]{64}", value)
                for value in hashes
            )
        ):
            raise ValueError("cache source_image_hashes must contain two SHA256 values")
        for name in ("hazards", "affected", "damage"):
            if not isinstance(payload[name], torch.Tensor):
                raise ValueError(f"cached {name} must be a tensor")
        for name in ("hazard_valid", "affected_valid", "damage_valid"):
            if not isinstance(payload[name], bool):
                raise ValueError(f"cached {name} must be boolean")
        return payload


def collate_cached_pairs(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Stack same-grid cached samples into a head-training batch."""
    if not samples:
        raise ValueError("cannot collate an empty disaster batch")
    grid_size = tuple(samples[0]["grid_size"])
    feature_shape = tuple(samples[0]["features_t1"].shape)
    affected_shape = tuple(samples[0]["affected"].shape)
    damage_shape = tuple(samples[0]["damage"].shape)
    for sample in samples:
        if tuple(sample["grid_size"]) != grid_size:
            raise ValueError("cached grid sizes differ within one batch")
        if tuple(sample["features_t1"].shape) != feature_shape:
            raise ValueError("cached feature shapes differ within one batch")
        if tuple(sample["affected"].shape) != affected_shape:
            raise ValueError("affected target shapes differ within one batch")
        if tuple(sample["damage"].shape) != damage_shape:
            raise ValueError("damage target shapes differ within one batch")
    return {
        "sample_ids": [str(sample["sample_id"]) for sample in samples],
        "features_t1": torch.stack(
            [sample["features_t1"] for sample in samples]
        ),
        "features_t2": torch.stack(
            [sample["features_t2"] for sample in samples]
        ),
        "grid_size": grid_size,
        "targets": DisasterTargets(
            hazards=torch.stack([sample["hazards"] for sample in samples]),
            affected=torch.stack([sample["affected"] for sample in samples]),
            damage=torch.stack([sample["damage"] for sample in samples]),
            hazard_valid=torch.tensor(
                [sample["hazard_valid"] for sample in samples],
                dtype=torch.bool,
            ),
            affected_valid=torch.tensor(
                [sample["affected_valid"] for sample in samples],
                dtype=torch.bool,
            ),
            damage_valid=torch.tensor(
                [sample["damage_valid"] for sample in samples],
                dtype=torch.bool,
            ),
        ),
    }


def masked_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Compute multilabel BCE over valid samples only."""
    valid = valid.to(device=logits.device, dtype=torch.bool)
    if not torch.any(valid):
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(
        logits[valid],
        targets.to(device=logits.device, dtype=logits.dtype)[valid],
    )


def masked_ce_dice(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Compute cross-entropy plus soft Dice over valid dense targets."""
    valid = valid.to(device=logits.device, dtype=torch.bool)
    if not torch.any(valid):
        return logits.sum() * 0.0
    selected_logits = logits[valid]
    selected_targets = targets.to(device=logits.device, dtype=torch.long)[valid]
    cross_entropy = F.cross_entropy(selected_logits, selected_targets)
    probabilities = torch.softmax(selected_logits, dim=1)
    one_hot = F.one_hot(
        selected_targets,
        num_classes=selected_logits.shape[1],
    ).permute(0, 3, 1, 2).to(dtype=probabilities.dtype)
    dimensions = (0, 2, 3)
    intersection = (probabilities * one_hot).sum(dim=dimensions)
    denominator = probabilities.sum(dim=dimensions) + one_hot.sum(
        dim=dimensions
    )
    dice = ((2.0 * intersection + 1e-6) / (denominator + 1e-6)).mean()
    return cross_entropy + (1.0 - dice)


def masked_multitask_loss(
    outputs: Mapping[str, torch.Tensor],
    targets: DisasterTargets,
    weights: LossWeights,
) -> dict[str, torch.Tensor]:
    """Return connected per-task losses and the weighted total."""
    hazard = masked_bce_with_logits(
        outputs["hazard_logits"],
        targets.hazards,
        targets.hazard_valid,
    )
    affected = (
        masked_ce_dice(
            outputs["affected_logits"],
            targets.affected,
            targets.affected_valid,
        )
        if float(weights.affected)
        else None
    )
    damage = masked_ce_dice(
        outputs["damage_logits"],
        targets.damage,
        targets.damage_valid,
    )
    total = (
        float(weights.hazard) * hazard
        + (float(weights.affected) * affected if affected is not None else 0.0)
        + float(weights.damage) * damage
    )
    losses = {
        "hazard": hazard,
        "damage": damage,
        "total": total,
    }
    if affected is not None:
        losses["affected"] = affected
    return losses


def ebd_only_selection_metrics(
    *,
    hazard_references: Mapping[str, Sequence[int]],
    hazard_probabilities: Mapping[str, Sequence[float]],
    damage_references: Mapping[str, Any],
    damage_predictions: Mapping[str, Any],
    hazard_labels: Sequence[str],
    damage_labels: Sequence[str],
) -> dict[str, float]:
    """Score one EBD-only dev candidate without affected-area evidence."""
    from modules.disaster_assessment.src.metrics import (
        multiclass_segmentation_metrics,
        multilabel_classification_metrics,
    )

    hazard = multilabel_classification_metrics(
        hazard_references,
        hazard_probabilities,
        labels=hazard_labels,
    )
    damage = multiclass_segmentation_metrics(
        damage_references,
        damage_predictions,
        labels=damage_labels,
    )
    hazard_macro_f1 = float(hazard["macro_f1"])
    damage_macro_f1 = float(damage["macro_f1"])
    return {
        "hazard_macro_f1": hazard_macro_f1,
        "damage_macro_f1": damage_macro_f1,
        "validation_macro_score": (hazard_macro_f1 + damage_macro_f1) / 2.0,
    }


def enforce_incremental_parameter_budget(
    model: nn.Module,
    *,
    target: int = 20_000_000,
    hard_limit: int = 30_000_000,
) -> dict[str, Any]:
    """Return parameter counts and reject the project hard ceiling."""
    parameters = list(model.parameters())
    total = sum(int(parameter.numel()) for parameter in parameters)
    trainable = sum(
        int(parameter.numel())
        for parameter in parameters
        if bool(parameter.requires_grad)
    )
    if trainable > hard_limit:
        raise ValueError(
            "incremental trainable parameters exceed hard limit "
            f"30,000,000: {trainable:,}"
        )
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "target_parameters": int(target),
        "hard_limit_parameters": int(hard_limit),
        "target_met": trainable <= target,
    }


def train_heads_epoch(
    adapter: nn.Module,
    heads: nn.Module,
    loader: Any,
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device,
    weights: LossWeights,
) -> dict[str, float]:
    """Train adapter and evidence heads for one cached-token epoch."""
    adapter.train()
    heads.train()
    loss_names = ["hazard", "damage", "total"]
    if float(weights.affected):
        loss_names.insert(1, "affected")
    totals = {name: 0.0 for name in loss_names}
    batches = 0
    for batch in loader:
        features_t1 = batch["features_t1"].to(device)
        features_t2 = batch["features_t2"].to(device)
        raw_targets = batch["targets"]
        targets = DisasterTargets(
            hazards=raw_targets.hazards.to(device),
            affected=raw_targets.affected.to(device),
            damage=raw_targets.damage.to(device),
            hazard_valid=raw_targets.hazard_valid.to(device),
            affected_valid=raw_targets.affected_valid.to(device),
            damage_valid=raw_targets.damage_valid.to(device),
        )
        optimizer.zero_grad(set_to_none=True)
        adapted = adapter(features_t1, features_t2)
        outputs = heads(
            spatial_tokens=adapted["spatial_tokens"],
            global_tokens=adapted["global_tokens"],
            grid_size=batch["grid_size"],
            output_size=tuple(targets.affected.shape[-2:]),
        )
        losses = masked_multitask_loss(outputs, targets, weights)
        losses["total"].backward()
        optimizer.step()
        for name in totals:
            totals[name] += float(losses[name].detach().cpu().item())
        batches += 1
    if batches == 0:
        raise ValueError("head training loader produced no batches")
    return {name: value / batches for name, value in totals.items()}


__all__ = [
    "CachedPairDataset",
    "DisasterTargets",
    "LossWeights",
    "collate_cached_pairs",
    "enforce_incremental_parameter_budget",
    "ebd_only_selection_metrics",
    "masked_bce_with_logits",
    "masked_ce_dice",
    "masked_multitask_loss",
    "train_heads_epoch",
]

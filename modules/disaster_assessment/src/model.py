"""Temporal adapter, evidence heads, and checkpoint identity handling."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F


CHECKPOINT_ARCHITECTURE = "qwen_temporal_disaster_heads_v1"
CHECKPOINT_FORMAT_VERSION = 1


def _positive_int(value: Any, name: str) -> int:
    """Parse a strict positive integer checkpoint or constructor value."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


class TemporalDisasterAdapter(nn.Module):
    """Fuse aligned Qwen tokens into spatial and pooled disaster features."""

    def __init__(
        self,
        feature_dim: int,
        *,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_queries: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.feature_dim = _positive_int(feature_dim, "feature_dim")
        self.hidden_dim = _positive_int(hidden_dim, "hidden_dim")
        self.num_heads = _positive_int(num_heads, "num_heads")
        self.num_queries = _positive_int(num_queries, "num_queries")
        if self.hidden_dim % self.num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.dropout = float(dropout)

        self.input_norm = nn.LayerNorm(self.feature_dim)
        self.input_projection = nn.Linear(self.feature_dim, self.hidden_dim)
        self.cross_attention = nn.MultiheadAttention(
            self.hidden_dim,
            self.num_heads,
            dropout=self.dropout,
            batch_first=True,
        )
        self.fusion = nn.Sequential(
            nn.Linear(self.hidden_dim * 6, self.hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
        )
        self.output_norm = nn.LayerNorm(self.hidden_dim)
        self.queries = nn.Parameter(
            torch.empty(self.num_queries, self.hidden_dim)
        )
        nn.init.normal_(self.queries, mean=0.0, std=0.02)
        self.query_attention = nn.MultiheadAttention(
            self.hidden_dim,
            self.num_heads,
            dropout=self.dropout,
            batch_first=True,
        )

    def forward(
        self,
        features_t1: torch.Tensor,
        features_t2: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return aligned spatial tokens and learned global query tokens."""
        if features_t1.shape != features_t2.shape or features_t1.ndim != 3:
            raise ValueError(
                "temporal features must share [batch, tokens, dim]"
            )
        if features_t1.shape[-1] != self.feature_dim:
            raise ValueError(
                "temporal feature dimension does not match adapter feature_dim"
            )
        h1 = self.input_projection(self.input_norm(features_t1))
        h2 = self.input_projection(self.input_norm(features_t2))
        read_after, _ = self.cross_attention(
            h1,
            h2,
            h2,
            need_weights=False,
        )
        read_before, _ = self.cross_attention(
            h2,
            h1,
            h1,
            need_weights=False,
        )
        fused = torch.cat(
            (
                h1,
                h2,
                h2 - h1,
                torch.abs(h2 - h1),
                read_after,
                read_before,
            ),
            dim=-1,
        )
        spatial = self.output_norm(self.fusion(fused))
        queries = self.queries.unsqueeze(0).expand(
            spatial.shape[0],
            -1,
            -1,
        )
        global_tokens, _ = self.query_attention(
            queries,
            spatial,
            spatial,
            need_weights=False,
        )
        return {
            "spatial_tokens": spatial,
            "global_tokens": global_tokens,
        }


class DisasterEvidenceHeads(nn.Module):
    """Predict multi-label hazards and configurable dense evidence maps."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        num_hazards: int,
        num_damage_classes: int,
        affected_enabled: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = _positive_int(hidden_dim, "hidden_dim")
        self.num_hazards = _positive_int(num_hazards, "num_hazards")
        self.num_damage_classes = _positive_int(
            num_damage_classes,
            "num_damage_classes",
        )
        if not isinstance(affected_enabled, bool):
            raise ValueError("affected_enabled must be boolean")
        self.affected_enabled = affected_enabled
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.hazard_classifier = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.num_hazards),
        )
        self.affected_decoder = (
            nn.Conv2d(self.hidden_dim, 2, kernel_size=1)
            if self.affected_enabled
            else None
        )
        self.damage_decoder = nn.Conv2d(
            self.hidden_dim,
            self.num_damage_classes,
            kernel_size=1,
        )

    def forward(
        self,
        *,
        spatial_tokens: torch.Tensor,
        global_tokens: torch.Tensor,
        grid_size: tuple[int, int],
        output_size: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        """Return raw hazard and original-resolution evidence logits."""
        if spatial_tokens.ndim != 3 or global_tokens.ndim != 3:
            raise ValueError("evidence tokens must be three-dimensional")
        if spatial_tokens.shape[0] != global_tokens.shape[0]:
            raise ValueError("spatial and global tokens must share a batch")
        if (
            spatial_tokens.shape[-1] != self.hidden_dim
            or global_tokens.shape[-1] != self.hidden_dim
        ):
            raise ValueError("evidence token dimensions must match hidden_dim")
        if len(grid_size) != 2 or min(grid_size) <= 0:
            raise ValueError("grid_size must contain two positive integers")
        if len(output_size) != 2 or min(output_size) <= 0:
            raise ValueError("output_size must contain two positive integers")
        grid_height, grid_width = int(grid_size[0]), int(grid_size[1])
        if grid_height * grid_width != spatial_tokens.shape[1]:
            raise ValueError("grid_size does not match the spatial token count")

        batch = spatial_tokens.shape[0]
        spatial_map = spatial_tokens.transpose(1, 2).reshape(
            batch,
            self.hidden_dim,
            grid_height,
            grid_width,
        )
        hazard_logits = self.hazard_classifier(global_tokens.mean(dim=1))
        damage_logits = F.interpolate(
            self.damage_decoder(spatial_map),
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )
        outputs = {
            "hazard_logits": hazard_logits,
            "damage_logits": damage_logits,
        }
        if self.affected_decoder is not None:
            outputs["affected_logits"] = F.interpolate(
                self.affected_decoder(spatial_map),
                size=output_size,
                mode="bilinear",
                align_corners=False,
            )
        return outputs


def save_disaster_checkpoint(
    path: str | Path,
    adapter: TemporalDisasterAdapter,
    heads: DisasterEvidenceHeads,
    *,
    hazard_labels: Sequence[str],
    damage_labels: Sequence[str],
    taxonomy_id: str,
    label_map_id: str,
) -> Path:
    """Save one identity-bearing temporal adapter and evidence-head bundle."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "architecture": CHECKPOINT_ARCHITECTURE,
            "feature_dim": adapter.feature_dim,
            "hidden_dim": adapter.hidden_dim,
            "num_heads": adapter.num_heads,
            "num_queries": adapter.num_queries,
            "hazard_labels": list(hazard_labels),
            "damage_labels": list(damage_labels),
            "taxonomy_id": taxonomy_id,
            "label_map_id": label_map_id,
            "affected_enabled": heads.affected_enabled,
            "adapter_state_dict": adapter.state_dict(),
            "heads_state_dict": heads.state_dict(),
        },
        target,
    )
    return target


def _validated_labels(payload: Mapping[str, Any], name: str) -> list[str]:
    """Return a non-empty, unique checkpoint label list."""
    value = payload.get(name)
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(item, str) or not item for item in value)
    ):
        raise ValueError(f"checkpoint {name} must be a non-empty label list")
    if len(set(value)) != len(value):
        raise ValueError(f"checkpoint {name} contains duplicate labels")
    return list(value)


def load_disaster_checkpoint(
    path: str | Path,
) -> tuple[TemporalDisasterAdapter, DisasterEvidenceHeads, dict[str, Any]]:
    """Load a checkpoint after strict architecture and label validation."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Disaster head checkpoint not found: {checkpoint_path}"
        )
    payload = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    if not isinstance(payload, Mapping):
        raise ValueError("disaster checkpoint must contain a mapping")
    if payload.get("architecture") != CHECKPOINT_ARCHITECTURE:
        raise ValueError("Unsupported disaster checkpoint architecture")
    if payload.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError("Unsupported disaster checkpoint format version")

    hazard_labels = _validated_labels(payload, "hazard_labels")
    damage_labels = _validated_labels(payload, "damage_labels")
    for identity in ("taxonomy_id", "label_map_id"):
        if not isinstance(payload.get(identity), str) or not payload[identity]:
            raise ValueError(f"checkpoint {identity} must be non-empty")

    adapter = TemporalDisasterAdapter(
        _positive_int(payload.get("feature_dim"), "feature_dim"),
        hidden_dim=_positive_int(payload.get("hidden_dim"), "hidden_dim"),
        num_heads=_positive_int(payload.get("num_heads"), "num_heads"),
        num_queries=_positive_int(
            payload.get("num_queries"),
            "num_queries",
        ),
    )
    affected_enabled = payload.get("affected_enabled", True)
    if not isinstance(affected_enabled, bool):
        raise ValueError("checkpoint affected_enabled must be boolean")
    heads = DisasterEvidenceHeads(
        adapter.hidden_dim,
        num_hazards=len(hazard_labels),
        num_damage_classes=len(damage_labels),
        affected_enabled=affected_enabled,
    )
    adapter_state = payload.get("adapter_state_dict")
    heads_state = payload.get("heads_state_dict")
    if not isinstance(adapter_state, Mapping) or not isinstance(
        heads_state,
        Mapping,
    ):
        raise ValueError("checkpoint state dictionary is missing")
    try:
        adapter.load_state_dict(adapter_state, strict=True)
        heads.load_state_dict(heads_state, strict=True)
    except (KeyError, RuntimeError, TypeError, ValueError) as error:
        raise ValueError(
            "checkpoint state dictionary is inconsistent"
        ) from error

    metadata = {
        key: value
        for key, value in payload.items()
        if key not in {"adapter_state_dict", "heads_state_dict"}
    }
    return adapter, heads, metadata


__all__ = [
    "CHECKPOINT_ARCHITECTURE",
    "DisasterEvidenceHeads",
    "TemporalDisasterAdapter",
    "load_disaster_checkpoint",
    "save_disaster_checkpoint",
]

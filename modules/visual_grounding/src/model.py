"""Grounding-head models for referring-expression localization."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence
import hashlib
import math
import re

import torch
from torch import nn


def encode_text_tokens(
    text: str,
    *,
    vocabulary_size: int,
    max_tokens: int,
) -> torch.Tensor:
    """Encode text into stable hashed token IDs without external tokenizers."""
    if vocabulary_size < 2:
        raise ValueError("vocabulary_size must be at least 2")
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")

    words = re.findall(
        r"[a-z0-9]+(?:-[a-z0-9]+)*|[\u4e00-\u9fff]",
        text.strip().lower(),
    )
    if not words:
        words = [text.strip().lower()]
    token_ids = []
    for word in words[:max_tokens]:
        digest = hashlib.blake2b(
            word.encode("utf-8"),
            digest_size=8,
        ).digest()
        token_ids.append(
            int.from_bytes(digest, "little") % (vocabulary_size - 1) + 1
        )
    token_ids.extend([0] * (max_tokens - len(token_ids)))
    return torch.tensor([token_ids], dtype=torch.long)


class GroundingHead(nn.Module):
    """Lightweight cross-modal fusion head for normalized box regression."""

    def __init__(
        self,
        *,
        visual_feature_dim: int = 1024,
        hidden_dim: int = 256,
        text_vocabulary_size: int = 4096,
        max_text_tokens: int = 32,
    ) -> None:
        super().__init__()
        for name, value in {
            "visual_feature_dim": visual_feature_dim,
            "hidden_dim": hidden_dim,
            "text_vocabulary_size": text_vocabulary_size,
            "max_text_tokens": max_text_tokens,
        }.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")

        self.visual_feature_dim = int(visual_feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.text_vocabulary_size = int(text_vocabulary_size)
        self.max_text_tokens = int(max_text_tokens)

        self.visual_projection = nn.Sequential(
            nn.Linear(self.visual_feature_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
        )
        self.position_projection = nn.Sequential(
            nn.Linear(4, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
        )
        self.text_embedding = nn.Embedding(
            self.text_vocabulary_size,
            self.hidden_dim,
            padding_idx=0,
        )
        self.text_projection = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(self.hidden_dim * 5, self.hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.GELU(),
        )
        self.bbox_head = nn.Linear(self.hidden_dim, 4)
        self.iou_head = nn.Linear(self.hidden_dim, 1)
        self.uniqueness_head = nn.Linear(self.hidden_dim, 1)
        self.angle_head = nn.Linear(self.hidden_dim, 1)

    def forward(
        self,
        visual_features: torch.Tensor,
        text_token_ids: torch.Tensor,
        visual_mask: Optional[torch.Tensor] = None,
        grid_sizes: Optional[Sequence[Sequence[int]]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Return raw bbox, confidence, uniqueness, and angle predictions."""
        tokens = self._normalize_visual_features(visual_features)
        tokens = tokens.to(
            device=self.visual_projection[0].weight.device,
            dtype=self.visual_projection[0].weight.dtype,
        )
        if tokens.shape[-1] != self.visual_feature_dim:
            raise ValueError(
                "Shared encoder feature dimension mismatch: expected "
                f"{self.visual_feature_dim}, got {tokens.shape[-1]}"
            )

        batch_size, token_count, _ = tokens.shape
        mask = self._normalize_mask(
            visual_mask,
            batch_size,
            token_count,
            tokens.device,
        )
        positions = self._build_positions(
            mask,
            grid_sizes,
            dtype=tokens.dtype,
        )
        visual = (
            self.visual_projection(tokens)
            + self.position_projection(positions)
        )
        token_ids = text_token_ids.to(
            device=visual.device,
            dtype=torch.long,
        )
        if token_ids.ndim == 1:
            token_ids = token_ids.unsqueeze(0)
        if token_ids.shape[0] != batch_size:
            raise ValueError(
                "text_token_ids batch size must match visual_features"
            )
        embedded = self.text_embedding(token_ids)
        valid = token_ids.ne(0).unsqueeze(-1)
        denominator = valid.sum(dim=1).clamp_min(1)
        text = (embedded * valid).sum(dim=1) / denominator
        text = self.text_projection(text)

        attention_logits = (
            visual * text.unsqueeze(1)
        ).sum(dim=-1) / math.sqrt(self.hidden_dim)
        attention_logits = attention_logits.masked_fill(~mask, -1e4)
        attention = attention_logits.softmax(dim=1)
        attended_visual = (
            visual * attention.unsqueeze(-1)
        ).sum(dim=1)
        mask_values = mask.unsqueeze(-1).to(visual.dtype)
        global_visual = (
            visual * mask_values
        ).sum(dim=1) / mask_values.sum(dim=1).clamp_min(1.0)

        fused = self.fusion(torch.cat([
            attended_visual,
            global_visual,
            text,
            attended_visual * text,
            torch.abs(attended_visual - text),
        ], dim=-1))
        return {
            "bbox_raw": self.bbox_head(fused),
            "iou_logit": self.iou_head(fused).squeeze(-1),
            "uniqueness_logit": self.uniqueness_head(fused).squeeze(-1),
            "angle_logit": self.angle_head(fused).squeeze(-1),
        }

    @staticmethod
    def _normalize_visual_features(
        features: torch.Tensor,
    ) -> torch.Tensor:
        if not isinstance(features, torch.Tensor):
            features = torch.as_tensor(features)
        if not torch.is_floating_point(features):
            features = features.float()
        if features.ndim == 1:
            return features.unsqueeze(0).unsqueeze(0)
        if features.ndim == 2:
            return features.unsqueeze(0)
        if features.ndim == 3:
            return features
        if features.ndim == 4:
            return features.flatten(2).transpose(1, 2)
        raise ValueError(
            "Shared encoder features must have 1 to 4 dimensions"
        )

    @staticmethod
    def _normalize_mask(
        mask: Optional[torch.Tensor],
        batch_size: int,
        token_count: int,
        device: torch.device,
    ) -> torch.Tensor:
        if mask is None:
            return torch.ones(
                (batch_size, token_count),
                dtype=torch.bool,
                device=device,
            )
        normalized = torch.as_tensor(
            mask,
            dtype=torch.bool,
            device=device,
        )
        if normalized.shape != (batch_size, token_count):
            raise ValueError(
                "visual_mask must have shape "
                f"[{batch_size}, {token_count}]"
            )
        if not normalized.any(dim=1).all():
            raise ValueError(
                "Every sample must contain at least one visual token"
            )
        return normalized

    @staticmethod
    def _build_positions(
        mask: torch.Tensor,
        grid_sizes: Optional[Sequence[Sequence[int]]],
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        batch_size, token_count = mask.shape
        if grid_sizes is None:
            inferred = []
            for sample_index in range(batch_size):
                valid_count = int(mask[sample_index].sum().item())
                height = max(1, int(math.sqrt(valid_count)))
                while valid_count % height:
                    height -= 1
                inferred.append((height, valid_count // height))
            grid_sizes = inferred
        if len(grid_sizes) != batch_size:
            raise ValueError(
                "grid_sizes length must match batch size"
            )

        positions = torch.zeros(
            (batch_size, token_count, 4),
            dtype=dtype,
            device=mask.device,
        )
        for sample_index, raw_size in enumerate(grid_sizes):
            if len(raw_size) != 2:
                raise ValueError("Each grid size must be [height, width]")
            height, width = int(raw_size[0]), int(raw_size[1])
            valid_count = int(mask[sample_index].sum().item())
            if height <= 0 or width <= 0 or height * width != valid_count:
                raise ValueError(
                    "grid_size must match the number of valid visual tokens"
                )
            ys = (
                torch.arange(height, device=mask.device, dtype=dtype)
                + 0.5
            ) / height
            xs = (
                torch.arange(width, device=mask.device, dtype=dtype)
                + 0.5
            ) / width
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
            coordinates = torch.stack([
                grid_x.flatten(),
                grid_y.flatten(),
                grid_x.flatten().square(),
                grid_y.flatten().square(),
            ], dim=-1)
            positions[sample_index, :valid_count] = coordinates
        return positions


class DeterministicMockGrounder:
    """Deterministic CPU-only replacement for integration smoke tests."""

    is_mock = True

    def predict(self, processed_inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Return a fixed, schema-compatible localization result."""
        expression = processed_inputs["referring_expression"]
        digest = hashlib.blake2b(
            expression.encode("utf-8"),
            digest_size=2,
        ).digest()
        offset = int.from_bytes(digest, "little") % 5 / 100.0
        return {
            "bbox": [
                round(0.16 + offset, 4),
                0.22,
                round(0.48 + offset, 4),
                0.62,
            ],
            "iou_confidence": 0.88,
            "is_unique_target": True,
            "angle": 0.0,
        }


def decode_grounding_output(
    raw_outputs: Dict[str, torch.Tensor],
) -> Dict[str, Any]:
    """Convert raw model outputs into normalized geometric predictions."""
    bbox = bbox_from_raw(raw_outputs["bbox_raw"])[0].tolist()
    confidence = float(raw_outputs["iou_logit"][0].sigmoid().item())
    uniqueness = bool(
        raw_outputs["uniqueness_logit"][0].sigmoid().item() >= 0.5
    )
    angle = float(raw_outputs["angle_logit"][0].tanh().item() * 90.0)
    return {
        "bbox": [float(value) for value in bbox],
        "iou_confidence": confidence,
        "is_unique_target": uniqueness,
        "angle": angle,
    }


def bbox_from_raw(raw_bbox: torch.Tensor) -> torch.Tensor:
    """Differentiably convert raw ``cx, cy, w, h`` logits to clipped xyxy."""
    values = raw_bbox.sigmoid()
    center_x, center_y, width, height = values.unbind(dim=-1)
    x1 = (center_x - width / 2.0).clamp(0.0, 1.0)
    y1 = (center_y - height / 2.0).clamp(0.0, 1.0)
    x2 = (center_x + width / 2.0).clamp(0.0, 1.0)
    y2 = (center_y + height / 2.0).clamp(0.0, 1.0)
    epsilon = torch.finfo(values.dtype).eps
    x2 = torch.maximum(x2, (x1 + epsilon).clamp(max=1.0))
    y2 = torch.maximum(y2, (y1 + epsilon).clamp(max=1.0))
    return torch.stack([x1, y1, x2, y2], dim=-1)


def load_grounding_checkpoint(
    checkpoint_path: str,
    *,
    default_config: Dict[str, int],
) -> tuple[GroundingHead, Dict[str, Any]]:
    """Load a Grounding Head state-dict checkpoint and optional metadata."""
    try:
        payload = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        payload = torch.load(checkpoint_path, map_location="cpu")

    metadata: Dict[str, Any] = {}
    if isinstance(payload, dict) and (
        "state_dict" in payload or "model_state_dict" in payload
    ):
        state_dict = payload.get("state_dict", payload.get("model_state_dict"))
        metadata = {
            key: value
            for key, value in payload.items()
            if key not in {"state_dict", "model_state_dict"}
        }
    elif isinstance(payload, dict) and all(
        isinstance(value, torch.Tensor) for value in payload.values()
    ):
        state_dict = payload
    else:
        raise ValueError(
            "Unsupported grounding checkpoint format; expected a state dict"
        )

    model_config = dict(default_config)
    saved_config = metadata.get("model_config", {})
    if saved_config:
        if not isinstance(saved_config, dict):
            raise ValueError("checkpoint model_config must be an object")
        model_config.update(saved_config)
    model = GroundingHead(**model_config)
    normalized_state = {
        key.removeprefix("module."): value
        for key, value in state_dict.items()
    }
    model.load_state_dict(normalized_state, strict=True)
    return model, metadata

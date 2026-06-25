"""Lightweight detector definitions for the object-counting module."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Sequence

import torch
from torch import nn


DEFAULT_CLASS_NAMES = (
    "vehicle",
    "ship",
    "airplane",
    "building",
    "tennis-court",
    "harbor",
    "bridge",
    "storage-tank",
    "baseball-diamond",
    "windmill",
    "ground-track-field",
    "overpass",
    "basketball-court",
    "swimming-pool",
    "stadium",
    "expressway-service-area",
    "trainstation",
    "roundabout",
    "airport",
    "expressway-toll-station",
    "chimney",
    "soccer-ball-field",
    "dam",
    "golffield",
    "helicopter",
    "container-crane",
    "helipad",
)


class ConvBlock(nn.Sequential):
    """Convolution, batch normalization, and SiLU activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        stride: int = 1,
    ) -> None:
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )


class TinyObjectDetector(nn.Module):
    """
    Compact YOLO-style detector used by the production inference skeleton.

    A checkpoint must be supplied before this model is used in production.
    Randomly initialized weights are never used as a silent fallback.
    """

    def __init__(
        self,
        class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
        *,
        width: int = 24,
    ) -> None:
        super().__init__()
        if not class_names:
            raise ValueError("class_names must not be empty")
        if width <= 0:
            raise ValueError("width must be positive")

        self.class_names = tuple(str(name) for name in class_names)
        channels = (width, width * 2, width * 4, width * 6)
        self.backbone = nn.Sequential(
            ConvBlock(3, channels[0], stride=2),
            ConvBlock(channels[0], channels[0]),
            ConvBlock(channels[0], channels[1], stride=2),
            ConvBlock(channels[1], channels[1]),
            ConvBlock(channels[1], channels[2], stride=2),
            ConvBlock(channels[2], channels[2]),
            ConvBlock(channels[2], channels[3], stride=2),
            ConvBlock(channels[3], channels[3]),
        )
        self.prediction_head = nn.Conv2d(
            channels[3],
            5 + len(self.class_names),
            kernel_size=1,
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return raw box, objectness, and class logits."""
        return self.prediction_head(self.backbone(images))


class DeterministicMockDetector:
    """CPU-only deterministic detector used for interface smoke tests."""

    is_mock = True

    _DETECTIONS = (
        {"bbox": [0.08, 0.12, 0.22, 0.28], "confidence": 0.93},
        {"bbox": [0.38, 0.18, 0.56, 0.38], "confidence": 0.87},
        {"bbox": [0.68, 0.58, 0.86, 0.82], "confidence": 0.79},
    )

    def predict(self, processed_inputs: Dict[str, Any]) -> list[Dict[str, Any]]:
        """Return fresh copies so callers cannot mutate shared mock state."""
        del processed_inputs
        return [
            {
                "bbox": list(detection["bbox"]),
                "confidence": float(detection["confidence"]),
            }
            for detection in self._DETECTIONS
        ]


def load_detector_checkpoint(
    checkpoint_path: str,
    *,
    class_names: Iterable[str] = DEFAULT_CLASS_NAMES,
    width: int = 24,
) -> tuple[TinyObjectDetector, Dict[str, Any]]:
    """
    Load a safe state-dict checkpoint and construct its detector.

    Supported checkpoint formats are a plain state dict or a dictionary with
    ``state_dict``/``model_state_dict`` plus optional ``class_names`` and
    ``model_config`` metadata.
    """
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
            "Unsupported detector checkpoint format; expected a state dict"
        )

    configured_names = metadata.get("class_names", tuple(class_names))
    model_config = metadata.get("model_config", {})
    configured_width = int(model_config.get("width", width))
    model = TinyObjectDetector(
        configured_names,
        width=configured_width,
    )
    normalized_state = {
        key.removeprefix("module."): value
        for key, value in state_dict.items()
    }
    model.load_state_dict(normalized_state, strict=True)
    return model, metadata

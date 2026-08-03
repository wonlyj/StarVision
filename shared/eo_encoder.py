"""Shared lightweight Earth-observation encoder and checkpoint runtime."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping, Sequence
import weakref

import torch
from torch import nn


class DepthwiseSeparableBlock(nn.Module):
    """Low-cost spatial block used by the EO feature pyramid."""

    def __init__(self, in_channels: int, out_channels: int, *, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.GELU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.block(inputs)


class LightweightEOEncoder(nn.Module):
    """Small four-scale encoder shared by classification and segmentation heads."""

    architecture = "lightweight_eo_v1"

    def __init__(self, *, width: int = 24) -> None:
        super().__init__()
        if width <= 0:
            raise ValueError("width must be positive")
        self.width = int(width)
        self.output_channels = (
            self.width,
            self.width * 2,
            self.width * 4,
            self.width * 8,
        )
        self.stem = nn.Sequential(
            nn.Conv2d(3, self.width, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(self.width),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            DepthwiseSeparableBlock(self.width, self.output_channels[0], stride=2),
            DepthwiseSeparableBlock(self.output_channels[0], self.output_channels[0]),
        )
        self.stage2 = nn.Sequential(
            DepthwiseSeparableBlock(self.output_channels[0], self.output_channels[1], stride=2),
            DepthwiseSeparableBlock(self.output_channels[1], self.output_channels[1]),
        )
        self.stage3 = nn.Sequential(
            DepthwiseSeparableBlock(self.output_channels[1], self.output_channels[2], stride=2),
            DepthwiseSeparableBlock(self.output_channels[2], self.output_channels[2]),
        )
        self.stage4 = nn.Sequential(
            DepthwiseSeparableBlock(self.output_channels[2], self.output_channels[3], stride=2),
            DepthwiseSeparableBlock(self.output_channels[3], self.output_channels[3]),
        )

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("EO encoder expects [batch, 3, height, width]")
        stem = self.stem(images)
        f1 = self.stage1(stem)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        return f1, f2, f3, f4


def file_sha256(path: str | Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_encoder_checkpoint(
    path: str | Path,
    encoder: LightweightEOEncoder,
    *,
    preprocessing_id: str,
    training_metadata: Mapping[str, Any] | None = None,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format_version": 1,
        "architecture": encoder.architecture,
        "model_config": {"width": encoder.width},
        "preprocessing_id": str(preprocessing_id),
        "state_dict": encoder.state_dict(),
        "training_metadata": dict(training_metadata or {}),
    }, target)
    return target


def load_encoder_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[LightweightEOEncoder, dict[str, Any]]:
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Shared EO encoder checkpoint not found: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError("EO encoder checkpoint must contain an object")
    if payload.get("architecture") != LightweightEOEncoder.architecture:
        raise ValueError(f"Unsupported EO encoder architecture: {payload.get('architecture')}")
    config = payload.get("model_config", {})
    encoder = LightweightEOEncoder(width=int(config.get("width", 24)))
    encoder.load_state_dict(payload["state_dict"], strict=True)
    encoder.to(map_location)
    return encoder, dict(payload)


_ENCODER_CACHE: weakref.WeakValueDictionary[str, LightweightEOEncoder] = (
    weakref.WeakValueDictionary()
)


def get_shared_eo_encoder(
    checkpoint: str | Path,
    *,
    device: str,
    dtype: torch.dtype,
) -> tuple[LightweightEOEncoder, dict[str, Any]]:
    """Return one process-shared encoder instance for an exact deployment identity."""
    path = Path(checkpoint).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Shared EO encoder checkpoint not found: {path}")
    identity = f"{path}|{file_sha256(path)}|{device}|{dtype}"
    cached = _ENCODER_CACHE.get(identity)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if cached is not None:
        return cached, dict(payload)
    encoder, metadata = load_encoder_checkpoint(path)
    encoder.to(device=device, dtype=dtype)
    encoder.eval()
    _ENCODER_CACHE[identity] = encoder
    return encoder, metadata


def parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


__all__: Sequence[str] = (
    "LightweightEOEncoder",
    "DepthwiseSeparableBlock",
    "file_sha256",
    "get_shared_eo_encoder",
    "load_encoder_checkpoint",
    "parameter_count",
    "save_encoder_checkpoint",
)

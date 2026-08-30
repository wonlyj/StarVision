"""Pair validation and deterministic disaster evidence utilities."""

from __future__ import annotations

import base64
import io
import json
import math
import re
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
from PIL import Image, ImageOps

from shared.text_localization import localize_generated_text


def _load_rgb_copy(path_value: str | Path, field_name: str) -> Image.Image:
    """Read one image as an EXIF-normalized RGB copy."""
    path = Path(path_value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{field_name} image not found: {path}")
    try:
        with Image.open(path) as source:
            return ImageOps.exif_transpose(source).convert("RGB").copy()
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot decode {field_name} image '{path}': {error}") from error


def inspect_aligned_pair(
    image_t1: str | Path,
    image_t2: str | Path,
) -> tuple[Image.Image, Image.Image, tuple[int, int], float]:
    """Validate an aligned temporal pair without resizing either image.

    Returns copied RGB images, their ``(width, height)``, and the normalized
    mean absolute pixel difference. The score is a quality warning signal;
    it is never interpreted as a disaster prediction.
    """
    before = _load_rgb_copy(image_t1, "image_t1")
    after = _load_rgb_copy(image_t2, "image_t2")
    if before.size != after.size:
        raise ValueError("temporal images must have the same dimensions")
    width, height = before.size
    if width <= 0 or height <= 0:
        raise ValueError("temporal images must have positive dimensions")
    before_array = np.asarray(before, dtype=np.float32)
    after_array = np.asarray(after, dtype=np.float32)
    mean_absolute_difference = float(
        np.mean(np.abs(after_array - before_array)) / 255.0
    )
    return before, after, (width, height), mean_absolute_difference


def probabilities_from_logits(logits: torch.Tensor) -> list[float]:
    """Convert one sample of raw hazard logits into sigmoid probabilities."""
    if not isinstance(logits, torch.Tensor):
        raise TypeError("hazard logits must be a tensor")
    if logits.ndim == 2 and logits.shape[0] != 1:
        raise ValueError("hazard logits must contain exactly one sample")
    if logits.ndim not in {1, 2}:
        raise ValueError("hazard logits must have shape [classes] or [1, classes]")
    values = torch.sigmoid(logits.detach().float()).squeeze(0).cpu().tolist()
    if not isinstance(values, list) or not values:
        raise ValueError("hazard logits must contain at least one class")
    return [float(value) for value in values]


def select_hazards(
    labels: Sequence[str],
    probabilities: Sequence[float],
    threshold: float,
) -> tuple[str, float, list[dict[str, Any]]]:
    """Return the primary label and complete thresholded probability rows."""
    if len(labels) != len(probabilities) or not labels:
        raise ValueError("hazard labels and probabilities must align")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("hazard threshold must be a number")
    threshold = float(threshold)
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("hazard threshold must be between 0 and 1")
    scores = [float(value) for value in probabilities]
    if any(not math.isfinite(score) or not 0.0 <= score <= 1.0 for score in scores):
        raise ValueError("hazard probabilities must be finite values in [0, 1]")
    rows = [
        {
            "label": str(label),
            "confidence": round(score, 6),
            "detected": score >= threshold,
        }
        for label, score in zip(labels, scores)
    ]
    best_index = max(
        range(len(rows)),
        key=lambda index: rows[index]["confidence"],
    )
    best = rows[best_index]
    primary = (
        str(best["label"])
        if float(best["confidence"]) >= threshold
        else "other_or_unknown"
    )
    return primary, float(best["confidence"]), rows


def class_statistics(
    mask: np.ndarray,
    labels: Sequence[str],
) -> list[dict[str, Any]]:
    """Count every versioned class in a non-empty index mask."""
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.size == 0:
        raise ValueError("class mask must be a non-empty 2D array")
    if not labels:
        raise ValueError("class labels must not be empty")
    total = int(mask.size)
    rows = []
    for class_id, label in enumerate(labels):
        count = int(np.count_nonzero(mask == class_id))
        rows.append(
            {
                "class_id": class_id,
                "label": str(label),
                "pixel_count": count,
                "ratio": round(float(count) / total, 8),
            }
        )
    return rows


def _png_base64(image: Image.Image) -> str:
    """Encode one PIL image as a lossless PNG Base64 payload."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def render_disaster_masks(
    image_t2: Image.Image,
    affected: np.ndarray,
    damage: np.ndarray,
) -> dict[str, str]:
    """Render lossless index masks plus a post-event RGB evidence overlay."""
    if not isinstance(affected, np.ndarray) or not isinstance(damage, np.ndarray):
        raise TypeError("evidence masks must be NumPy arrays")
    if affected.ndim != 2 or damage.ndim != 2:
        raise ValueError("evidence masks must be two-dimensional")
    expected_shape = (image_t2.height, image_t2.width)
    if affected.shape != damage.shape or affected.shape != expected_shape:
        raise ValueError("evidence masks must match the post-event image")
    affected_image = Image.fromarray(affected.astype(np.uint8, copy=False))
    damage_image = Image.fromarray(damage.astype(np.uint8, copy=False))
    palette = np.asarray(
        [
            [0, 0, 0],
            [70, 180, 255],
            [70, 220, 120],
            [255, 220, 70],
            [255, 140, 40],
            [220, 45, 45],
        ],
        dtype=np.uint8,
    )
    preview = Image.fromarray(
        palette[np.clip(damage, 0, len(palette) - 1)]
    )
    overlay = Image.blend(image_t2.convert("RGB"), preview, 0.45)
    return {
        "affected_mask_png_base64": _png_base64(affected_image),
        "damage_mask_png_base64": _png_base64(damage_image),
        "overlay_png_base64": _png_base64(overlay),
    }


def build_evidence_prompt(
    *,
    primary_hazard: str,
    hazard_confidence: float,
    affected_ratio: Optional[float],
    damage_classes: list[dict[str, Any]],
    quality_warnings: list[str],
    detailed: bool,
    language: str,
) -> str:
    """Serialize model-head facts and immutable report safety limits."""
    evidence: dict[str, Any] = {
        "primary_hazard": primary_hazard,
        "hazard_confidence": round(float(hazard_confidence), 6),
        "damage_classes": damage_classes,
        "quality_warnings": quality_warnings,
    }
    if affected_ratio is not None:
        evidence["affected_ratio"] = round(float(affected_ratio), 6)
    report_instruction = (
        "Write a detailed report." if detailed else "Write a concise report."
    )
    language_instruction = (
        "Respond only in English."
        if language == "en"
        else "仅使用简体中文作答。"
        if language == "zh"
        else None
    )
    if language_instruction is None:
        raise ValueError("language must be zh or en")
    return (
        "Use only the following model-head evidence:\n"
        + json.dumps(evidence, ensure_ascii=False, sort_keys=True)
        + "\n"
        + report_instruction
        + " "
        + language_instruction
        + " Do not infer casualties, economic loss, event magnitude, or a "
        + "certain external cause."
    )


def ensure_report_language(report: str, language: str, handle: Any) -> str:
    """Localize through the existing shared-Qwen mechanism when necessary."""
    text = str(report).strip()
    if not text:
        raise ValueError("disaster report must not be empty")
    if language not in {"zh", "en"}:
        raise ValueError("language must be zh or en")
    return localize_generated_text(text, language, handle)


def report_facts_are_consistent(
    report: str,
    *,
    primary_hazard: str,
) -> bool:
    """Conservatively reject unsupported claims or a conflicting hazard."""
    text = " ".join(str(report).split())
    if not text:
        return False
    normalized = text.lower().replace("_", " ")
    hazard_aliases = {
        "flood": ("flood", "flooding", "inundat", "submerg", "waterlog"),
        "wildfire": ("wildfire", "wild fire"),
        "earthquake": ("earthquake", "seismic", "quake", "tremor"),
        "storm": ("storm", "hurricane", "typhoon", "cyclone", "tornado"),
        "volcanic_eruption": (
            "volcanic eruption",
            "volcano",
            "volcanic",
            "eruption",
        ),
        "tsunami": ("tsunami",),
    }
    compatible_secondary_hazards = {
        "storm": {"flood"},
    }
    primary_aliases = hazard_aliases.get(primary_hazard)
    if primary_aliases is not None:
        if not any(alias in normalized for alias in primary_aliases):
            return False
        for label, aliases in hazard_aliases.items():
            if (
                label != primary_hazard
                and label not in compatible_secondary_hazards.get(primary_hazard, set())
                and any(alias in normalized for alias in aliases)
            ):
                return False

    forbidden_patterns = (
        r"\bcasualt(?:y|ies)\b",
        r"\bdeaths?\b",
        r"\bkilled\b",
        r"\beconomic loss\b",
        r"\bmonetary loss\b",
        r"\brescue priorit(?:y|ies)\b",
        r"\bevent magnitude\b",
        r"\bdefinitely caused by\b",
        r"\bcertainly caused by\b",
        r"伤亡",
        r"死亡",
        r"经济损失",
        r"救援优先",
        r"震级",
        r"风级",
        r"唯一成因",
        r"确定由",
    )
    limitation_markers = (
        "cannot",
        "can't",
        "could not",
        "do not",
        "does not",
        "not supported",
        "no evidence",
        "not infer",
        "unknown",
        "无法",
        "不能",
        "不可",
        "不支持",
        "无证据",
        "未知",
        "未提供",
        "不应",
        "不得",
    )
    sentences = re.split(r"[.!?。！？;；\n]+", normalized)
    for sentence in sentences:
        if any(re.search(pattern, sentence) for pattern in forbidden_patterns):
            if not any(marker in sentence for marker in limitation_markers):
                return False
    return True


__all__ = [
    "build_evidence_prompt",
    "class_statistics",
    "ensure_report_language",
    "inspect_aligned_pair",
    "probabilities_from_logits",
    "render_disaster_masks",
    "report_facts_are_consistent",
    "select_hazards",
]

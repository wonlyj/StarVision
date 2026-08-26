"""Dual-temporal disaster assessment task module."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Dict, Mapping

from PIL import Image, ImageOps

from modules.base_module import BaseModule
from modules.disaster_assessment.src.data import (
    DAMAGE_LABEL_MAP_ID,
    DAMAGE_LABELS,
    HAZARD_LABELS,
    HAZARD_TAXONOMY_ID,
)


def _png_base64(image: Image.Image) -> str:
    """Encode an in-memory image as a lossless PNG payload."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class _DeterministicMockDisasterModel:
    """CPU-only deterministic model used for contract smoke tests."""

    is_mock = True

    def predict(
        self,
        width: int,
        height: int,
        language: str,
        threshold: float,
    ) -> Dict[str, Any]:
        """Create deterministic index masks and evidence rows."""
        affected = Image.new("L", (width, height), 0)
        damage = Image.new("L", (width, height), 0)
        affected_pixels = affected.load()
        damage_pixels = damage.load()
        damage_counts = [0 for _ in DAMAGE_LABELS]
        affected_count = 0

        for y in range(height):
            for x in range(width):
                inside = x >= width // 2 and y >= height // 4
                affected_value = 1 if inside else 0
                damage_value = 0
                if inside:
                    affected_count += 1
                    damage_value = 2 + ((x + y) % 3)
                affected_pixels[x, y] = affected_value
                damage_pixels[x, y] = damage_value
                damage_counts[damage_value] += 1

        total = width * height
        hazards = []
        for index, label in enumerate(HAZARD_LABELS):
            confidence = 0.9 if index == 0 else round(0.08 / (index + 1), 6)
            hazards.append(
                {
                    "label": label,
                    "confidence": confidence,
                    "detected": confidence >= threshold,
                }
            )
        primary_hazard = "flood" if 0.9 >= threshold else "other_or_unknown"

        damage_classes = [
            {
                "class_id": class_id,
                "label": label,
                "pixel_count": count,
                "ratio": round(count / total, 8),
            }
            for class_id, (label, count) in enumerate(
                zip(DAMAGE_LABELS, damage_counts)
            )
        ]
        preview_palette = (
            (0, 0, 0),
            (70, 180, 255),
            (70, 220, 120),
            (255, 220, 70),
            (220, 45, 45),
        )
        overlay = Image.new("RGB", (width, height))
        overlay_pixels = overlay.load()
        for y in range(height):
            for x in range(width):
                overlay_pixels[x, y] = preview_palette[damage_pixels[x, y]]

        if language == "zh":
            report = (
                "主要判断：检测到洪涝影响模式。可见影响集中在部分区域；"
                "空间证据为粗粒度结果，不能用于推断人员伤亡或经济损失。"
            )
        else:
            report = (
                "Primary assessment: visible evidence is consistent with a flood "
                "impact pattern. The spatial evidence is coarse and does not "
                "support casualty or economic-loss conclusions."
            )

        warnings = ["coarse_spatial_evidence"]
        if primary_hazard == "other_or_unknown":
            warnings.extend(["low_hazard_confidence", "out_of_taxonomy"])

        return {
            "primary_hazard": primary_hazard,
            "hazard_confidence": 0.9,
            "hazards": hazards,
            "taxonomy_id": HAZARD_TAXONOMY_ID,
            "affected_mask_png_base64": _png_base64(affected),
            "damage_mask_png_base64": _png_base64(damage),
            "overlay_png_base64": _png_base64(overlay),
            "mask_width": width,
            "mask_height": height,
            "affected_ratio": round(affected_count / total, 8),
            "damage_classes": damage_classes,
            "label_map_id": DAMAGE_LABEL_MAP_ID,
            "report": report,
            "language": language,
            "quality_warnings": warnings,
            "evidence_consistency": True,
            "model_identity": {
                "base_model_id": "mock-shared-qwen",
                "head_checkpoint_id": "mock-disaster-heads-v1",
                "lora_adapter_id": "mock-disaster-lora-v1",
            },
        }


class DisasterAssessmentModule(BaseModule):
    """Classify disaster impact and return spatial evidence and a report."""

    module_name = "disaster_assessment"
    description = "识别双时相灾害影响，输出灾种、空间证据和证据约束报告"
    version = "0.1.0"
    input_schema = {
        "type": "object",
        "required": ["image_t1", "image_t2"],
        "properties": {
            "image_t1": {
                "type": "string",
                "minLength": 1,
                "description": "灾害发生前或较早时相的遥感影像路径",
            },
            "image_t2": {
                "type": "string",
                "minLength": 1,
                "description": "灾害发生后或较晚时相的遥感影像路径",
            },
            "language": {
                "type": "string",
                "enum": ["zh", "en"],
                "default": "zh",
                "description": "评估报告的实际输出语言",
            },
            "detailed": {
                "type": "boolean",
                "default": True,
                "description": "是否生成包含主要判断、空间证据和局限性的详细报告",
            },
            "confidence_threshold": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "default": 0.5,
                "description": "灾害标签判定阈值；低于阈值时输出 other_or_unknown",
            },
        },
        "additionalProperties": False,
    }
    output_schema = {
        "type": "object",
        "required": [
            "status",
            "module",
            "module_version",
            "inference_time_ms",
        ],
        "properties": {
            "status": {"type": "string", "enum": ["success", "error"]},
            "module": {"type": "string"},
            "module_version": {"type": "string"},
            "inference_time_ms": {"type": "number", "minimum": 0.0},
            "primary_hazard": {
                "type": "string",
                "minLength": 1,
                "description": (
                    "最高置信度灾害标签；低置信度或能力范围外时为 "
                    "other_or_unknown"
                ),
            },
            "hazard_confidence": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
            },
            "hazards": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": ["label", "confidence", "detected"],
                    "properties": {
                        "label": {"type": "string", "minLength": 1},
                        "confidence": {
                            "type": "number",
                            "minimum": 0.0,
                            "maximum": 1.0,
                        },
                        "detected": {"type": "boolean"},
                    },
                    "additionalProperties": False,
                },
            },
            "taxonomy_id": {
                "type": "string",
                "minLength": 1,
                "description": (
                    "灾害标签表身份，例如 starvision-disaster-hazards-v1"
                ),
            },
            "affected_mask_png_base64": {
                "type": "string",
                "minLength": 1,
                "description": "无损 8-bit PNG 类别索引掩膜；0=背景，1=受影响区域",
            },
            "damage_mask_png_base64": {
                "type": "string",
                "minLength": 1,
                "description": "无损 8-bit PNG 建筑损伤等级索引掩膜",
            },
            "overlay_png_base64": {
                "type": "string",
                "minLength": 1,
                "description": "后时相影像与灾害证据颜色图的展示叠加 PNG",
            },
            "mask_width": {"type": "integer", "minimum": 1},
            "mask_height": {"type": "integer", "minimum": 1},
            "affected_ratio": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "description": "受影响像素占整幅输出掩膜的比例",
            },
            "damage_classes": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": ["class_id", "label", "pixel_count", "ratio"],
                    "properties": {
                        "class_id": {"type": "integer", "minimum": 0},
                        "label": {"type": "string", "minLength": 1},
                        "pixel_count": {"type": "integer", "minimum": 0},
                        "ratio": {
                            "type": "number",
                            "minimum": 0.0,
                            "maximum": 1.0,
                        },
                    },
                    "additionalProperties": False,
                },
            },
            "label_map_id": {
                "type": "string",
                "minLength": 1,
                "description": (
                    "建筑损伤类别表身份，例如 xbd-building-damage-5class-v1"
                ),
            },
            "report": {
                "type": "string",
                "minLength": 1,
                "description": "由分类/分割结构化证据约束的灾害评估报告",
            },
            "language": {"type": "string", "enum": ["zh", "en"]},
            "quality_warnings": {
                "type": "array",
                "uniqueItems": True,
                "items": {
                    "type": "string",
                    "enum": [
                        "low_hazard_confidence",
                        "suspected_pair_misalignment",
                        "coarse_spatial_evidence",
                        "out_of_taxonomy",
                    ],
                },
            },
            "evidence_consistency": {
                "type": "boolean",
                "description": "报告中的结构化关键事实是否与证据头输出一致",
            },
            "model_identity": {
                "type": "object",
                "required": [
                    "base_model_id",
                    "head_checkpoint_id",
                    "lora_adapter_id",
                ],
                "properties": {
                    "base_model_id": {"type": "string", "minLength": 1},
                    "head_checkpoint_id": {"type": "string", "minLength": 1},
                    "lora_adapter_id": {"type": "string", "minLength": 1},
                },
                "additionalProperties": False,
            },
            "error": {"type": "string"},
            "error_type": {"type": "string"},
        },
        "allOf": [
            {
                "if": {
                    "properties": {"status": {"const": "success"}},
                    "required": ["status"],
                },
                "then": {
                    "required": [
                        "primary_hazard",
                        "hazard_confidence",
                        "hazards",
                        "taxonomy_id",
                        "affected_mask_png_base64",
                        "damage_mask_png_base64",
                        "overlay_png_base64",
                        "mask_width",
                        "mask_height",
                        "affected_ratio",
                        "damage_classes",
                        "label_map_id",
                        "report",
                        "language",
                        "quality_warnings",
                        "evidence_consistency",
                        "model_identity",
                    ]
                },
                "else": {"required": ["error", "error_type"]},
            }
        ],
    }
    supported_datasets = ["RSCC", "xBD"]
    weight_files = {
        "heads": "weights/disaster_heads.pth",
        "adapter": "weights/lora_adapter",
    }

    def _load_model(self) -> _DeterministicMockDisasterModel:
        """Load the explicit mock or reject unavailable production mode."""
        self.mock_mode = bool(self.config.get("mock_mode", False))
        if not self.mock_mode:
            raise RuntimeError(
                "disaster_assessment production artifacts are not loaded"
            )
        return _DeterministicMockDisasterModel()

    def preprocess(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Validate the aligned pair and normalize public options."""
        unknown = sorted(set(inputs) - set(self.input_schema["properties"]))
        if unknown:
            raise ValueError(f"Unknown disaster assessment inputs: {unknown}")

        language = inputs.get("language", self.config.get("language", "zh"))
        if language not in {"zh", "en"}:
            raise ValueError("language must be zh or en")
        detailed = inputs.get("detailed", self.config.get("detailed", True))
        if not isinstance(detailed, bool):
            raise ValueError("detailed must be a boolean")
        threshold = inputs.get(
            "confidence_threshold",
            self.config.get("confidence_threshold", 0.5),
        )
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError("confidence_threshold must be a number")
        threshold = float(threshold)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")

        image_t1 = self._load_rgb(inputs["image_t1"])
        image_t2 = self._load_rgb(inputs["image_t2"])
        if image_t1.size != image_t2.size:
            raise ValueError("temporal images must have the same dimensions")
        width, height = image_t1.size
        if width <= 0 or height <= 0:
            raise ValueError("temporal images must have positive dimensions")
        return {
            "width": width,
            "height": height,
            "language": str(language),
            "detailed": detailed,
            "confidence_threshold": threshold,
        }

    def infer(self, processed_inputs: Mapping[str, Any]) -> Dict[str, Any]:
        """Run deterministic mock inference for the contract stage."""
        return self.model.predict(
            int(processed_inputs["width"]),
            int(processed_inputs["height"]),
            str(processed_inputs["language"]),
            float(processed_inputs["confidence_threshold"]),
        )

    def postprocess(
        self,
        raw_outputs: Any,
        inputs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Return the already canonical deterministic evidence payload."""
        if not isinstance(raw_outputs, Mapping):
            raise TypeError("disaster model output must be a mapping")
        return dict(raw_outputs)

    @staticmethod
    def _load_rgb(value: Any) -> Image.Image:
        """Read and EXIF-normalize a public image path."""
        if not isinstance(value, str) or not value:
            raise ValueError("temporal image paths must be non-empty strings")
        path = Path(value).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        try:
            with Image.open(path) as source:
                return ImageOps.exif_transpose(source).convert("RGB").copy()
        except (OSError, ValueError) as error:
            raise ValueError(f"Cannot decode image '{path}': {error}") from error


__all__ = ["DisasterAssessmentModule"]

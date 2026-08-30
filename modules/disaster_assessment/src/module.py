"""Dual-temporal disaster assessment task module."""

from __future__ import annotations

import base64
from copy import deepcopy
import hashlib
import io
from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np
import torch
from PIL import Image

from modules.base_module import BaseModule
from modules.disaster_assessment.src.data import (
    DAMAGE_LABEL_MAP_ID,
    DAMAGE_LABELS,
    HAZARD_LABELS,
    HAZARD_TAXONOMY_ID,
)
from modules.disaster_assessment.src.model import load_disaster_checkpoint
from modules.disaster_assessment.src.utils import (
    build_evidence_prompt,
    class_statistics,
    ensure_report_language,
    inspect_aligned_pair,
    probabilities_from_logits,
    render_disaster_masks,
    report_facts_are_consistent,
    select_hazards,
)
from shared.generation import generate_with_model
from shared.mllm_runtime import get_shared_mllm_handle
from shared.vision_encoder import SharedVisionEncoder


MODULE_ROOT = Path(__file__).resolve().parents[1]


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

        result = {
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
        return result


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

    def __init__(self, config: Dict[str, Any] | None = None) -> None:
        """Create an instance-specific output contract for EBD-only serving."""
        self.output_schema = deepcopy(type(self).output_schema)
        if bool((config or {}).get("ebd_only", False)):
            self._apply_ebd_only_output_contract()
        super().__init__(config)

    def _apply_ebd_only_output_contract(self) -> None:
        """Remove unsupported affected-area artifacts from this instance schema."""
        properties = self.output_schema["properties"]
        properties.pop("affected_mask_png_base64", None)
        properties.pop("affected_ratio", None)
        properties["capabilities"] = {
            "type": "object",
            "required": ["affected_area", "building_damage"],
            "properties": {
                "affected_area": {"const": "unavailable"},
                "building_damage": {"const": "available"},
            },
            "additionalProperties": False,
        }
        success_required = self.output_schema["allOf"][0]["then"]["required"]
        for field in ("affected_mask_png_base64", "affected_ratio"):
            success_required.remove(field)
        success_required.append("capabilities")

    def _load_model(self) -> Any:
        """Load explicit mock or task-owned heads plus shared Qwen handles."""
        self.mock_mode = bool(self.config.get("mock_mode", False))
        self.hazard_labels = tuple(HAZARD_LABELS)
        self.damage_labels = tuple(DAMAGE_LABELS)
        if self.mock_mode:
            self.vision_encoder = None
            self.report_handle = None
            return _DeterministicMockDisasterModel()

        checkpoint = self._resolve_path(
            self.config.get("checkpoint", self.weight_files["heads"])
        )
        adapter_path = self._resolve_path(
            self.config.get("adapter_path", self.weight_files["adapter"])
        )
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Disaster head checkpoint not found: {checkpoint}"
            )
        if not adapter_path.is_dir():
            raise FileNotFoundError(
                f"Disaster LoRA adapter not found: {adapter_path}"
            )

        adapter, heads, metadata = load_disaster_checkpoint(checkpoint)
        expected_affected_enabled = not bool(self.config.get("ebd_only", False))
        if bool(metadata.get("affected_enabled", True)) != expected_affected_enabled:
            raise ValueError(
                "Disaster checkpoint affected capability is incompatible"
            )
        if metadata.get("taxonomy_id") != HAZARD_TAXONOMY_ID:
            raise ValueError("Disaster checkpoint taxonomy_id is incompatible")
        if metadata.get("label_map_id") != DAMAGE_LABEL_MAP_ID:
            raise ValueError("Disaster checkpoint label_map_id is incompatible")
        self.hazard_labels = tuple(metadata["hazard_labels"])
        self.damage_labels = tuple(metadata["damage_labels"])
        if self.hazard_labels != HAZARD_LABELS:
            raise ValueError("Disaster checkpoint hazard label order is incompatible")
        if self.damage_labels != DAMAGE_LABELS:
            raise ValueError("Disaster checkpoint damage label order is incompatible")

        self.checkpoint_metadata = metadata
        self.checkpoint_path = checkpoint
        self.adapter_path = adapter_path
        self.vision_encoder = SharedVisionEncoder(self._vision_encoder_config())
        self.report_handle = get_shared_mllm_handle(
            self.config,
            adapter_name=str(
                self.config.get("adapter_name", self.module_name)
            ),
            adapter_path=str(adapter_path),
        )
        bundle = torch.nn.ModuleDict(
            {"temporal_adapter": adapter, "heads": heads}
        )
        bundle.to(
            device=torch.device(self.device),
            dtype=self._runtime_dtype(),
        )
        return bundle.eval()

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

        image_t1, image_t2, size, pair_difference = inspect_aligned_pair(
            inputs["image_t1"],
            inputs["image_t2"],
        )
        width, height = size
        result = {
            "image_t1_path": str(inputs["image_t1"]),
            "image_t2_path": str(inputs["image_t2"]),
            "image_t1": image_t1,
            "image_t2": image_t2,
            "width": width,
            "height": height,
            "pair_difference": pair_difference,
            "language": str(language),
            "detailed": detailed,
            "confidence_threshold": threshold,
        }
        return result

    def infer(self, processed_inputs: Mapping[str, Any]) -> Dict[str, Any]:
        """Run mock inference or shared-vision evidence plus LoRA report."""
        return self._infer_impl(processed_inputs, include_report=True)

    def infer_evidence(self, processed_inputs: Mapping[str, Any]) -> Dict[str, Any]:
        """Run the frozen visual evidence path without language generation."""
        return self._infer_impl(processed_inputs, include_report=False)

    def _infer_impl(
        self,
        processed_inputs: Mapping[str, Any],
        *,
        include_report: bool,
    ) -> Dict[str, Any]:
        """Run the shared evidence path and optionally attach a report."""
        if self.mock_mode:
            result = self.model.predict(
                int(processed_inputs["width"]),
                int(processed_inputs["height"]),
                str(processed_inputs["language"]),
                float(processed_inputs["confidence_threshold"]),
            )
            if not include_report:
                for field in ("report", "language", "evidence_consistency"):
                    result.pop(field, None)
            return result

        encoded = self.vision_encoder.encode_pair(
            str(processed_inputs["image_t1_path"]),
            str(processed_inputs["image_t2_path"]),
        )
        expected_size = (
            int(processed_inputs["width"]),
            int(processed_inputs["height"]),
        )
        if encoded.get("original_size_t1") != expected_size or encoded.get(
            "original_size_t2"
        ) != expected_size:
            raise ValueError(
                "shared visual encoder changed the temporal image dimensions"
            )
        features_t1 = encoded.get("features_t1")
        features_t2 = encoded.get("features_t2")
        if not isinstance(features_t1, torch.Tensor) or not isinstance(
            features_t2,
            torch.Tensor,
        ):
            raise TypeError("shared visual encoder returned no temporal tensors")
        parameter = next(self.model.parameters())
        features_t1 = features_t1.to(
            device=parameter.device,
            dtype=parameter.dtype,
        ).unsqueeze(0)
        features_t2 = features_t2.to(
            device=parameter.device,
            dtype=parameter.dtype,
        ).unsqueeze(0)
        grid_size = tuple(encoded.get("grid_size", ()))
        if len(grid_size) != 2:
            raise ValueError("shared visual encoder returned no token grid")

        with torch.inference_mode():
            adapted = self.model["temporal_adapter"](
                features_t1,
                features_t2,
            )
            head_outputs = self.model["heads"](
                spatial_tokens=adapted["spatial_tokens"],
                global_tokens=adapted["global_tokens"],
                grid_size=(int(grid_size[0]), int(grid_size[1])),
                output_size=(
                    int(processed_inputs["height"]),
                    int(processed_inputs["width"]),
                ),
            )

        probabilities = probabilities_from_logits(
            head_outputs["hazard_logits"]
        )
        primary_hazard, hazard_confidence, hazards = select_hazards(
            self.hazard_labels,
            probabilities,
            float(processed_inputs["confidence_threshold"]),
        )
        damage = (
            head_outputs["damage_logits"]
            .argmax(dim=1)
            .squeeze(0)
            .detach()
            .cpu()
            .numpy()
            .astype(np.uint8, copy=False)
        )
        affected_enabled = not bool(self.config.get("ebd_only", False))
        affected: np.ndarray | None = None
        affected_ratio: float | None = None
        if affected_enabled:
            affected = (
                head_outputs["affected_logits"]
                .argmax(dim=1)
                .squeeze(0)
                .detach()
                .cpu()
                .numpy()
                .astype(np.uint8, copy=False)
            )
            affected_ratio = round(
                float(np.count_nonzero(affected == 1)) / float(affected.size),
                8,
            )
        damage_classes = class_statistics(damage, self.damage_labels)
        warnings = self._quality_warnings(
            primary_hazard=primary_hazard,
            pair_difference=float(processed_inputs["pair_difference"]),
        )
        image_products = render_disaster_masks(
            processed_inputs["image_t2"],
            (
                affected
                if affected is not None
                else np.zeros_like(damage, dtype=np.uint8)
            ),
            damage,
        )
        shared_mllm = self.config.get("shared_mllm", {})
        base_model_id = (
            str(shared_mllm.get("model_path", "shared-qwen"))
            if isinstance(shared_mllm, Mapping)
            else "shared-qwen"
        )
        result = {
            "primary_hazard": primary_hazard,
            "hazard_confidence": hazard_confidence,
            "hazards": hazards,
            "taxonomy_id": str(self.checkpoint_metadata["taxonomy_id"]),
            **image_products,
            "mask_width": int(processed_inputs["width"]),
            "mask_height": int(processed_inputs["height"]),
            "affected_ratio": affected_ratio,
            "damage_classes": damage_classes,
            "label_map_id": str(self.checkpoint_metadata["label_map_id"]),
            "quality_warnings": warnings,
            "model_identity": {
                "base_model_id": base_model_id,
                "head_checkpoint_id": self._file_identity(
                    self.checkpoint_path
                ),
                "lora_adapter_id": self._directory_identity(
                    self.adapter_path
                ),
            },
        }
        if include_report:
            evidence_prompt = build_evidence_prompt(
                primary_hazard=primary_hazard,
                hazard_confidence=hazard_confidence,
                affected_ratio=affected_ratio,
                damage_classes=damage_classes,
                quality_warnings=warnings,
                detailed=bool(processed_inputs["detailed"]),
                language=str(processed_inputs["language"]),
            )
            report = self._generate_consistent_report(
                processed_inputs,
                evidence_prompt,
                primary_hazard=primary_hazard,
            )
            report = ensure_report_language(
                report,
                str(processed_inputs["language"]),
                self.report_handle,
            )
            result.update(
                {
                    "report": report,
                    "language": str(processed_inputs["language"]),
                    "evidence_consistency": True,
                }
            )
        if not affected_enabled:
            result.pop("affected_mask_png_base64", None)
            result.pop("affected_ratio", None)
            result["capabilities"] = {"affected_area": "unavailable", "building_damage": "available"}
        return result

    def postprocess(
        self,
        raw_outputs: Any,
        inputs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Return the already canonical deterministic evidence payload."""
        if not isinstance(raw_outputs, Mapping):
            raise TypeError("disaster model output must be a mapping")
        result = dict(raw_outputs)
        if bool(self.config.get("ebd_only", False)):
            result.pop("affected_mask_png_base64", None)
            result.pop("affected_ratio", None)
            result["capabilities"] = {
                "affected_area": "unavailable",
                "building_damage": "available",
            }
        return result

    def _generate_report(
        self,
        processed_inputs: Mapping[str, Any],
        evidence_prompt: str,
    ) -> str:
        """Render the two-image Qwen chat and decode only new report tokens."""
        section_instruction = (
            "Write the report with these ordered sections:\n"
            "1. Primary assessment\n"
            "2. Visible impact evidence\n"
            "3. Spatial evidence and damage distribution\n"
            "4. Uncertainty and limitations\n"
        )
        prompt = section_instruction + evidence_prompt
        images = [
            processed_inputs["image_t1"],
            processed_inputs["image_t2"],
        ]
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": images[0]},
                    {"type": "image", "image": images[1]},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        processor = self.report_handle.processor
        template = getattr(processor, "apply_chat_template", None)
        chat_text = (
            str(
                template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
            if callable(template)
            else "<image>\n<image>\n" + prompt
        )
        model_inputs = dict(
            processor(
                text=[chat_text],
                images=images,
                return_tensors="pt",
            )
        )
        input_ids = model_inputs.get("input_ids")
        input_shape = getattr(input_ids, "shape", None)
        input_token_count = (
            int(input_shape[-1])
            if input_shape is not None and len(input_shape) >= 2
            else 0
        )
        model_inputs.update(
            {
                "max_new_tokens": int(
                    self.config.get("max_report_tokens", 256)
                ),
                "do_sample": False,
            }
        )
        outputs = generate_with_model(
            self.report_handle,
            model_inputs,
            fallback_device=self.device,
        )
        return self._decode_report(
            outputs,
            processor,
            input_token_count=input_token_count,
        )

    def _generate_consistent_report(
        self,
        processed_inputs: Mapping[str, Any],
        evidence_prompt: str,
        *,
        primary_hazard: str,
    ) -> str:
        """Generate once, retry one inconsistent report, then fail closed."""
        report = self._generate_report(processed_inputs, evidence_prompt)
        if report_facts_are_consistent(
            report,
            primary_hazard=primary_hazard,
        ):
            return report
        retry_prompt = (
            evidence_prompt
            + "\nThe previous draft failed fact consistency. Restate only the "
            + "provided primary hazard and visible evidence, with no unsupported "
            + "impact claims."
        )
        report = self._generate_report(processed_inputs, retry_prompt)
        if not report_facts_are_consistent(
            report,
            primary_hazard=primary_hazard,
        ):
            raise ValueError(
                "disaster report failed fact consistency after one retry"
            )
        return report

    @staticmethod
    def _decode_report(
        outputs: Any,
        processor: Any,
        *,
        input_token_count: int,
    ) -> str:
        """Decode a string or one generated token sequence."""
        if isinstance(outputs, str):
            text = outputs
        elif isinstance(outputs, (list, tuple)) and outputs and isinstance(
            outputs[0],
            str,
        ):
            text = outputs[0]
        else:
            sequence = outputs[0]
            if input_token_count:
                sequence = sequence[input_token_count:]
            detach = getattr(sequence, "detach", None)
            if callable(detach):
                sequence = detach().cpu()
            text = processor.decode(sequence, skip_special_tokens=True)
        normalized = " ".join(str(text).split())
        if not normalized:
            raise ValueError("disaster report must not be empty")
        return normalized

    def _vision_encoder_config(self) -> Dict[str, Any]:
        """Copy task vision settings and inject normalized shared MLLM config."""
        source = self.config.get("vision_encoder", {})
        shared_mllm = self.config.get("shared_mllm")
        if not isinstance(source, Mapping):
            raise ValueError("vision_encoder configuration must be an object")
        if not isinstance(shared_mllm, Mapping):
            raise ValueError("shared_mllm configuration must be an object")
        result = dict(source)
        result["shared_mllm"] = dict(shared_mllm)
        return result

    def _runtime_dtype(self) -> torch.dtype:
        """Select a supported task-head dtype without quantizing head tensors."""
        precision = str(self.precision).lower()
        supported = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }
        if precision not in supported:
            raise ValueError(
                "disaster head precision must be fp32, fp16, or bf16"
            )
        if str(self.device).startswith("cpu"):
            return torch.float32
        if not str(self.device).startswith("cuda"):
            raise ValueError("disaster head device must be cpu or cuda")
        return supported[precision]

    def _quality_warnings(
        self,
        *,
        primary_hazard: str,
        pair_difference: float,
    ) -> list[str]:
        """Build stable warnings from confidence and pair-quality signals."""
        warnings = ["coarse_spatial_evidence"]
        if primary_hazard == "other_or_unknown":
            warnings.extend(["low_hazard_confidence", "out_of_taxonomy"])
        warning_threshold = float(
            self.config.get("pair_difference_warning_threshold", 0.85)
        )
        if pair_difference >= warning_threshold:
            warnings.append("suspected_pair_misalignment")
        return list(dict.fromkeys(warnings))

    @staticmethod
    def _resolve_path(value: Any) -> Path:
        """Resolve module-owned or project-relative artifact paths."""
        path = Path(str(value)).expanduser()
        if path.is_absolute():
            return path.resolve()
        project_candidate = (Path.cwd() / path).resolve()
        if str(path).replace("\\", "/").startswith("modules/"):
            return project_candidate
        module_candidate = (MODULE_ROOT / path).resolve()
        return project_candidate if project_candidate.exists() else module_candidate

    @staticmethod
    def _file_identity(path: Path) -> str:
        """Return a content identity without exposing a server path."""
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return f"sha256:{digest}"

    @staticmethod
    def _directory_identity(path: Path) -> str:
        """Hash sorted adapter files into one stable directory identity."""
        digest = hashlib.sha256()
        for item in sorted(candidate for candidate in path.rglob("*") if candidate.is_file()):
            digest.update(item.relative_to(path).as_posix().encode("utf-8"))
            digest.update(item.read_bytes())
        return f"sha256:{digest.hexdigest()}"


__all__ = ["DisasterAssessmentModule"]

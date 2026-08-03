"""StarVision scene-classification module."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from jsonschema import Draft7Validator
from PIL import Image, ImageOps

from modules.base_module import BaseModule
from modules.scene_classification.src.data import image_to_tensor
from modules.scene_classification.src.model import load_scene_head
from shared.eo_encoder import get_shared_eo_encoder


MODULE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
MOCK_CLASSES = ("airport", "forest", "harbor", "residential_area", "river")


class SceneClassificationModule(BaseModule):
    module_name = "scene_classification"
    description = "识别单幅遥感图像的整体场景类别，并返回可复现的 Top-K 置信度"
    version = "0.1.0"
    input_schema = {
        "type": "object",
        "required": ["image"],
        "properties": {
            "image": {"type": "string", "minLength": 1, "description": "遥感图像路径"},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
        },
        "additionalProperties": False,
    }
    output_schema = {
        "type": "object",
        "required": ["status", "module", "module_version", "inference_time_ms", "label", "label_index", "confidence", "top_k", "label_map_id"],
        "properties": {
            "status": {"type": "string", "enum": ["success", "error"]},
            "module": {"type": "string"},
            "module_version": {"type": "string"},
            "inference_time_ms": {"type": "number"},
            "label": {"type": "string"},
            "label_index": {"type": "integer", "minimum": 0},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "top_k": {"type": "array", "minItems": 1, "items": {"type": "object", "required": ["label", "label_index", "confidence"], "properties": {"label": {"type": "string"}, "label_index": {"type": "integer"}, "confidence": {"type": "number"}}}},
            "label_map_id": {"type": "string"},
            "error": {"type": "string"},
            "error_type": {"type": "string"},
        },
    }
    supported_datasets = ["NWPU-RESISC45"]
    weight_files = {"encoder": "shared/weights/eo_encoder.pth", "head": "weights/scene_classifier.pth"}

    def _load_model(self) -> Any:
        self.mock_mode = bool(self.config.get("mock_mode", False))
        if self.mock_mode:
            self.class_names = list(MOCK_CLASSES)
            self.label_map_id = "scene-mock-v1"
            return object()
        encoder_path = self._resolve_path(self.config.get("encoder_checkpoint", self.weight_files["encoder"]))
        head_path = self._resolve_path(self.config.get("checkpoint", self.weight_files["head"]))
        dtype = self._runtime_dtype()
        encoder, _ = get_shared_eo_encoder(encoder_path, device=self.device, dtype=dtype)
        model, metadata = load_scene_head(head_path, encoder, encoder_path)
        self.class_names = list(metadata["class_names"])
        self.label_map_id = str(metadata.get("label_map_id", "nwpu-resisc45-v1"))
        model.to(device=self.device, dtype=dtype).eval()
        return model

    def preprocess(self, inputs: dict[str, Any]) -> dict[str, Any]:
        Draft7Validator(self.input_schema).validate(inputs)
        path = Path(inputs["image"]).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        size = self.config.get("input_size", [256, 256])
        if not isinstance(size, (list, tuple)) or len(size) != 2:
            raise ValueError("input_size must contain height and width")
        tensor = image_to_tensor(image, (int(size[0]), int(size[1]))).unsqueeze(0)
        return {"image": tensor, "top_k": min(int(inputs.get("top_k", 5)), len(self.class_names))}

    def infer(self, processed_inputs: dict[str, Any]) -> torch.Tensor:
        if self.mock_mode:
            values = torch.arange(len(self.class_names), 0, -1, dtype=torch.float32)
            return values.unsqueeze(0)
        image = processed_inputs["image"].to(device=self.device, dtype=self._runtime_dtype())
        with torch.inference_mode():
            return self.model(image).float().cpu()

    def postprocess(self, raw_outputs: torch.Tensor, inputs: dict[str, Any]) -> dict[str, Any]:
        probabilities = torch.softmax(raw_outputs[0], dim=0)
        requested = min(int(inputs.get("top_k", 5)), len(self.class_names))
        scores, indices = probabilities.topk(requested)
        top_k = [
            {"label": self.class_names[int(index)], "label_index": int(index), "confidence": round(float(score), 8)}
            for score, index in zip(scores, indices)
        ]
        return {
            "label": top_k[0]["label"],
            "label_index": top_k[0]["label_index"],
            "confidence": top_k[0]["confidence"],
            "top_k": top_k,
            "label_map_id": self.label_map_id,
        }

    def _resolve_path(self, value: Any) -> Path:
        path = Path(str(value)).expanduser()
        if path.is_absolute():
            return path.resolve()
        return (PROJECT_ROOT / path).resolve()

    def _runtime_dtype(self) -> torch.dtype:
        precision = str(self.precision).lower()
        if precision == "fp32" or not self.device.startswith("cuda"):
            return torch.float32
        if precision == "fp16":
            return torch.float16
        if precision == "bf16":
            return torch.bfloat16
        raise ValueError("scene_classification supports fp32, fp16, or bf16")

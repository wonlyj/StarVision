from pathlib import Path

import torch
from PIL import Image

from modules.base_module import BaseModule
from modules.scene_classification.src.model import (
    SceneClassificationModel,
    save_scene_checkpoint,
)
from modules.scene_classification.src.module import SceneClassificationModule
from shared.eo_encoder import LightweightEOEncoder, save_encoder_checkpoint


def test_scene_module_mock_contract(tmp_path: Path) -> None:
    image = tmp_path / "scene.png"
    Image.new("RGB", (32, 24), color=(20, 40, 80)).save(image)
    module = SceneClassificationModule({"mock_mode": True, "device": "cpu"})

    result = module({"image": str(image), "top_k": 3})

    assert isinstance(module, BaseModule)
    assert "__call__" not in SceneClassificationModule.__dict__
    assert result["status"] == "success"
    assert result["module"] == "scene_classification"
    assert result["label"] == result["top_k"][0]["label"]
    assert len(result["top_k"]) == 3
    assert sum(item["confidence"] for item in result["top_k"]) <= 1.000001


def test_scene_production_checkpoint_uses_shared_encoder(tmp_path: Path) -> None:
    encoder = LightweightEOEncoder(width=4)
    encoder_path = tmp_path / "eo_encoder.pth"
    save_encoder_checkpoint(encoder_path, encoder, preprocessing_id="test-v1")
    model = SceneClassificationModel(encoder, num_classes=2)
    head_path = tmp_path / "scene_head.pth"
    save_scene_checkpoint(head_path, model, ["airport", "forest"], encoder_path)
    image = tmp_path / "scene.png"
    Image.new("RGB", (32, 32), color=(80, 40, 20)).save(image)

    module = SceneClassificationModule({
        "mock_mode": False,
        "device": "cpu",
        "precision": "fp32",
        "encoder_checkpoint": str(encoder_path),
        "checkpoint": str(head_path),
        "input_size": [32, 32],
    })
    result = module({"image": str(image), "top_k": 2})

    assert result["status"] == "success"
    assert {item["label"] for item in result["top_k"]} == {"airport", "forest"}
    assert torch.isfinite(torch.tensor(result["confidence"]))

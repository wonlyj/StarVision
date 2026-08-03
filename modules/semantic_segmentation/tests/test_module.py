from pathlib import Path

import base64
import io

from PIL import Image

from modules.base_module import BaseModule
from modules.semantic_segmentation.src.model import (
    SemanticSegmentationModel,
    save_segmentation_checkpoint,
)
from modules.semantic_segmentation.src.module import SemanticSegmentationModule
from shared.eo_encoder import LightweightEOEncoder, save_encoder_checkpoint


def test_segmentation_mock_returns_lossless_original_size_mask(tmp_path: Path) -> None:
    image = tmp_path / "scene.png"
    Image.new("RGB", (37, 29), color=(20, 40, 80)).save(image)
    module = SemanticSegmentationModule({"mock_mode": True, "device": "cpu"})

    result = module({"image": str(image)})

    assert isinstance(module, BaseModule)
    assert "__call__" not in SemanticSegmentationModule.__dict__
    assert result["status"] == "success"
    assert result["mask_width"] == 37
    assert result["mask_height"] == 29
    mask = Image.open(io.BytesIO(base64.b64decode(result["mask_png_base64"])))
    assert mask.size == (37, 29)
    assert mask.mode == "L"
    assert sum(item["pixel_count"] for item in result["classes"]) == 37 * 29


def test_segmentation_production_checkpoint_runs_tiled_inference(tmp_path: Path) -> None:
    encoder = LightweightEOEncoder(width=4)
    encoder_path = tmp_path / "eo_encoder.pth"
    save_encoder_checkpoint(encoder_path, encoder, preprocessing_id="test-v1")
    model = SemanticSegmentationModel(encoder, num_classes=6, decoder_channels=8)
    head_path = tmp_path / "segmenter_head.pth"
    save_segmentation_checkpoint(head_path, model, encoder_path)
    image = tmp_path / "scene.png"
    Image.new("RGB", (45, 35), color=(80, 40, 20)).save(image)

    module = SemanticSegmentationModule({
        "mock_mode": False,
        "device": "cpu",
        "precision": "fp32",
        "encoder_checkpoint": str(encoder_path),
        "checkpoint": str(head_path),
        "tile_size": 24,
        "tile_stride": 16,
    })
    result = module({"image": str(image)})

    assert result["status"] == "success"
    assert (result["mask_width"], result["mask_height"]) == (45, 35)
    assert len(result["classes"]) == 6

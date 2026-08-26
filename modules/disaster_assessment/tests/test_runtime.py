"""Shared-Qwen production path tests using deterministic fakes."""

from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image

import modules.disaster_assessment.src.module as module_source
from modules.disaster_assessment.src.data import (
    DAMAGE_LABEL_MAP_ID,
    DAMAGE_LABELS,
    HAZARD_LABELS,
    HAZARD_TAXONOMY_ID,
)
from modules.disaster_assessment.src.model import (
    DisasterEvidenceHeads,
    TemporalDisasterAdapter,
    save_disaster_checkpoint,
)
from modules.disaster_assessment.src.module import DisasterAssessmentModule


class FakeDualImageProcessor:
    """Record Qwen chat messages and return tensor-like processor output."""

    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] | None = None

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> str:
        assert tokenize is False
        assert add_generation_prompt is True
        self.messages = messages
        text = messages[0]["content"][-1]["text"]
        assert text.index("1. Primary assessment") < text.index(
            "2. Visible impact evidence"
        )
        assert text.index("2. Visible impact evidence") < text.index(
            "3. Spatial evidence and damage distribution"
        )
        assert text.index(
            "3. Spatial evidence and damage distribution"
        ) < text.index("4. Uncertainty and limitations")
        assert '"primary_hazard"' in text
        return "<rendered-disaster-chat>"

    def __call__(
        self,
        *,
        text: list[str],
        images: list[Image.Image],
        return_tensors: str,
    ) -> dict[str, Any]:
        assert text == ["<rendered-disaster-chat>"]
        assert len(images) == 2
        assert return_tensors == "pt"
        return {
            "input_ids": torch.tensor([[10, 11, 12]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }

    def decode(self, token_ids: Any, *, skip_special_tokens: bool) -> str:
        assert skip_special_tokens is True
        return "Visible flooding affects part of the mapped area."


@pytest.fixture
def head_checkpoint(tmp_path: Path) -> Path:
    """Create a tiny valid production head bundle."""
    adapter = TemporalDisasterAdapter(
        32,
        hidden_dim=16,
        num_heads=4,
        num_queries=3,
    )
    heads = DisasterEvidenceHeads(
        16,
        num_hazards=len(HAZARD_LABELS),
        num_damage_classes=len(DAMAGE_LABELS),
    )
    with torch.no_grad():
        for parameter in heads.parameters():
            parameter.zero_()
        heads.hazard_classifier[-1].bias[0] = 4.0
        heads.affected_decoder.bias[1] = 1.0
    return save_disaster_checkpoint(
        tmp_path / "disaster_heads.pth",
        adapter,
        heads,
        hazard_labels=HAZARD_LABELS,
        damage_labels=DAMAGE_LABELS,
        taxonomy_id=HAZARD_TAXONOMY_ID,
        label_map_id=DAMAGE_LABEL_MAP_ID,
    )


@pytest.fixture
def image_pair(tmp_path: Path) -> dict[str, str]:
    """Create a same-size temporal pair."""
    before = tmp_path / "before.png"
    after = tmp_path / "after.png"
    Image.new("RGB", (80, 64), "navy").save(before)
    Image.new("RGB", (80, 64), "blue").save(after)
    return {"image_t1": str(before), "image_t2": str(after)}


def production_config(checkpoint: Path, adapter_path: Path) -> dict[str, Any]:
    """Return a CPU production config with shared-runtime identity."""
    return {
        "mock_mode": False,
        "checkpoint": str(checkpoint),
        "adapter_path": str(adapter_path),
        "adapter_name": "disaster_assessment",
        "device": "cpu",
        "precision": "fp32",
        "max_report_tokens": 64,
        "shared_mllm": {
            "model_path": "fake-qwen",
            "device": "cpu",
            "precision": "fp32",
        },
        "vision_encoder": {
            "type": "shared_mllm",
            "feature_dim": 32,
            "projection": "adaptive_avg_pool",
        },
    }


def test_production_uses_shared_encoder_and_named_lora(
    monkeypatch: pytest.MonkeyPatch,
    head_checkpoint: Path,
    image_pair: dict[str, str],
    tmp_path: Path,
) -> None:
    """Production inference owns heads only and reuses both shared sessions."""
    adapter_path = tmp_path / "lora_adapter"
    adapter_path.mkdir()
    calls: dict[str, Any] = {"pairs": 0, "adapter": None, "generated": 0}
    processor = FakeDualImageProcessor()

    class FakeEncoder:
        def __init__(self, config: dict[str, Any]) -> None:
            assert "shared_mllm" in config

        def encode_pair(self, image_t1: str, image_t2: str) -> dict[str, Any]:
            assert image_t1 == image_pair["image_t1"]
            assert image_t2 == image_pair["image_t2"]
            calls["pairs"] += 1
            return {
                "features_t1": torch.zeros(20, 32),
                "features_t2": torch.ones(20, 32),
                "diff_features": torch.ones(20, 32),
                "grid_size": (4, 5),
                "original_size_t1": (80, 64),
                "original_size_t2": (80, 64),
                "feature_dim": 32,
            }

    class FakeHandle:
        def __init__(self) -> None:
            self.processor = processor

        def generate(self, **kwargs: Any) -> str:
            assert "prompt" not in kwargs
            assert "language" not in kwargs
            calls["generated"] += 1
            return "Visible flooding affects the mapped area."

    def fake_handle(
        config: dict[str, Any],
        *,
        adapter_name: str,
        adapter_path: str,
    ) -> FakeHandle:
        assert config["shared_mllm"]["model_path"] == "fake-qwen"
        assert Path(adapter_path).is_dir()
        calls["adapter"] = adapter_name
        return FakeHandle()

    monkeypatch.setattr(module_source, "SharedVisionEncoder", FakeEncoder)
    monkeypatch.setattr(module_source, "get_shared_mllm_handle", fake_handle)

    module = DisasterAssessmentModule(
        production_config(head_checkpoint, adapter_path)
    )
    result = module({**image_pair, "language": "en"})

    assert result["status"] == "success"
    assert calls == {
        "pairs": 1,
        "adapter": "disaster_assessment",
        "generated": 1,
    }
    assert result["mask_width"] == 80
    assert result["mask_height"] == 64
    assert result["language"] == "en"
    assert result["report"].startswith("Visible flooding")
    assert processor.messages is not None
    assert [item["type"] for item in processor.messages[0]["content"][:2]] == [
        "image",
        "image",
    ]


@pytest.mark.parametrize("missing", ["checkpoint", "adapter_path"])
def test_production_missing_artifact_never_falls_back_to_mock(
    missing: str,
    head_checkpoint: Path,
    tmp_path: Path,
) -> None:
    """Missing deployment artifacts stop production initialization."""
    adapter_path = tmp_path / "lora_adapter"
    adapter_path.mkdir()
    config = production_config(head_checkpoint, adapter_path)
    if missing == "checkpoint":
        config["checkpoint"] = str(tmp_path / "missing.pth")
    else:
        config["adapter_path"] = str(tmp_path / "missing-adapter")

    with pytest.raises(FileNotFoundError, match="not found"):
        DisasterAssessmentModule(config)


def test_report_consistency_retries_once_then_fails() -> None:
    """One unsafe report is retried, while two unsafe reports fail."""
    module = object.__new__(DisasterAssessmentModule)
    reports = iter(
        [
            "The flood caused ten casualties.",
            "Visible flood impact affects the mapped area.",
        ]
    )
    calls = {"count": 0}

    def generate(processed_inputs: dict[str, Any], prompt: str) -> str:
        calls["count"] += 1
        return next(reports)

    module._generate_report = generate  # type: ignore[method-assign]
    report = module._generate_consistent_report(
        {},
        "evidence",
        primary_hazard="flood",
    )
    assert report == "Visible flood impact affects the mapped area."
    assert calls["count"] == 2

    module._generate_report = (  # type: ignore[method-assign]
        lambda processed_inputs, prompt: "The flood caused ten casualties."
    )
    with pytest.raises(ValueError, match="fact consistency"):
        module._generate_consistent_report(
            {},
            "evidence",
            primary_hazard="flood",
        )

from pathlib import Path

from modules.change_captioning.src import module as module_file
from modules.change_captioning.src.module import ChangeCaptioningModule
from modules.change_captioning.src.utils import (
    build_prompt,
    count_words,
    extract_caption,
)


class FakeSharedHandle:
    def __init__(self):
        self.processor = object()

    def generate(self, **processed_inputs):
        assert processed_inputs["prompt"]
        return ["A new building appears beside the road."]


class FakeTokenProcessor:
    def __call__(self, *, text, images, return_tensors="pt"):
        return {
            "prompt": text[0],
            "input_ids": [[10, 11, 12]],
            "image_count": len(images),
            "return_tensors": return_tensors,
        }

    def decode(self, token_ids, skip_special_tokens=True):
        assert list(token_ids) == [21, 22]
        return "new caption tokens"


class FakeTokenHandle:
    def __init__(self):
        self.processor = FakeTokenProcessor()

    def generate(self, **processed_inputs):
        assert processed_inputs["prompt"].count("<image>") == 2
        assert processed_inputs["image_count"] == 2
        return [[10, 11, 12, 21, 22]]


FIXTURES = Path(__file__).parent / "fixtures"


def changed_pair() -> tuple[str, str]:
    return str(FIXTURES / "before.ppm"), str(FIXTURES / "after.ppm")


def build_mock_module() -> ChangeCaptioningModule:
    return ChangeCaptioningModule({
        "mock_mode": True,
        "device": "cpu",
        "precision": "fp32",
        "language": "zh",
        "detailed": True,
    })


def test_mock_captioning_outputs_deterministic_caption():
    image_t1, image_t2 = changed_pair()
    module = build_mock_module()

    first = module({"image_t1": image_t1, "image_t2": image_t2})
    second = module({"image_t1": image_t1, "image_t2": image_t2})

    assert first["status"] == "success"
    assert first["module"] == "change_captioning"
    assert first["language"] == "zh"
    assert first["caption"] == second["caption"]
    assert first["word_count"] == second["word_count"]
    assert first["word_count"] > 0


def test_english_mock_caption_respects_language():
    image_t1, image_t2 = changed_pair()
    module = ChangeCaptioningModule({
        "mock_mode": True,
        "device": "cpu",
        "precision": "fp32",
        "language": "en",
    })

    result = module({"image_t1": image_t1, "image_t2": image_t2})

    assert result["status"] == "success"
    assert result["language"] == "en"
    assert "changed" in result["caption"].lower()


def test_schema_extra_fields_are_rejected():
    image_t1, image_t2 = changed_pair()
    module = build_mock_module()

    result = module({
        "image_t1": image_t1,
        "image_t2": image_t2,
        "_change_detection_result": {},
    })

    assert result["status"] == "error"
    assert result["error_type"] == "ValueError"
    assert "Unexpected input field" in result["error"]


def test_production_mode_uses_shared_mllm_handle(monkeypatch):
    calls = []

    def fake_get_shared_mllm_handle(config, *, adapter_name, adapter_path):
        calls.append({
            "config": config,
            "adapter_name": adapter_name,
            "adapter_path": adapter_path,
        })
        return FakeSharedHandle()

    monkeypatch.setattr(
        module_file,
        "get_shared_mllm_handle",
        fake_get_shared_mllm_handle,
    )
    image_t1, image_t2 = changed_pair()
    adapter_path = FIXTURES / "lora_adapter"
    module = ChangeCaptioningModule({
        "mock_mode": False,
        "device": "cpu",
        "precision": "fp32",
        "adapter_name": "change_captioning",
        "adapter_path": str(adapter_path),
        "shared_mllm": {
            "model_path": "fake-base",
            "device": "cpu",
            "precision": "fp32",
        },
    })

    result = module({"image_t1": image_t1, "image_t2": image_t2})

    assert calls == [{
        "config": module.config,
        "adapter_name": "change_captioning",
        "adapter_path": str(adapter_path),
    }]
    assert result["status"] == "success"
    assert result["caption"] == "A new building appears beside the road."


def test_dual_image_prompt_contains_two_image_tokens():
    assert build_prompt("en", True).count("<image>") == 2
    assert build_prompt("zh", False).count("<image>") == 2


def test_extract_caption_decodes_only_new_tokens():
    processor = FakeTokenProcessor()

    caption = extract_caption(
        [[10, 11, 12, 21, 22]],
        processor,
        input_token_count=3,
    )

    assert caption == "new caption tokens"


def test_chinese_word_count_counts_characters_not_whole_sentence():
    assert count_words("道路旁新增两栋建筑。", "zh") == 10


def test_production_generation_decodes_only_new_tokens(monkeypatch):
    def fake_get_shared_mllm_handle(config, *, adapter_name, adapter_path):
        return FakeTokenHandle()

    monkeypatch.setattr(
        module_file,
        "get_shared_mllm_handle",
        fake_get_shared_mllm_handle,
    )
    image_t1, image_t2 = changed_pair()
    module = ChangeCaptioningModule({
        "mock_mode": False,
        "device": "cpu",
        "precision": "fp32",
        "adapter_path": str(FIXTURES / "lora_adapter"),
        "shared_mllm": {
            "model_path": "fake-base",
            "device": "cpu",
            "precision": "fp32",
        },
    })

    result = module({"image_t1": image_t1, "image_t2": image_t2})

    assert result["status"] == "success"
    assert result["caption"] == "new caption tokens"

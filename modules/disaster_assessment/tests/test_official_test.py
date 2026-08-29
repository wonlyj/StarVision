"""Tests for official-test artifact construction without real Qwen weights."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

from PIL import Image
import pytest

from modules.disaster_assessment.scripts.official_test import (
    build_prediction_document,
    build_reference_document,
    build_resource_report,
    main,
)
from modules.disaster_assessment.src.data import HAZARD_LABELS, load_disaster_manifest


def _png_base64(values: list[list[int]]) -> str:
    image = Image.frombytes("L", (len(values[0]), len(values)), bytes(sum(values, [])))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _records(tmp_path: Path):
    data_root = tmp_path / "data"
    event = data_root / "EBD" / "EVENT"
    images = event / "images"
    masks = event / "masks"
    images.mkdir(parents=True)
    masks.mkdir()
    for name in ("pair_pre_disaster.png", "pair_post_disaster.png"):
        Image.new("RGB", (4, 3), "navy").save(images / name)
    Image.frombytes("L", (4, 3), bytes([0, 1, 2, 3] * 3)).save(
        masks / "pair_post_disaster.png"
    )
    manifest = tmp_path / "test.jsonl"
    manifest.write_text(
        '{"sample_id":"ebd:EVENT:pair","event_id":"EVENT","location_id":"EVENT",'
        '"split":"test","image_t1":"EBD/EVENT/images/pair_pre_disaster.png",'
        '"image_t2":"EBD/EVENT/images/pair_post_disaster.png",'
        '"hazard_labels":["flood"],"affected_mask":null,'
        '"damage_mask":"EBD/EVENT/masks/pair_post_disaster.png","captions":[],'
        '"source_dataset":"EBD","license_id":"ebd-approved",'
        '"source_sha256":"' + "a" * 64 + '"}\n',
        encoding="utf-8",
    )
    return manifest, load_disaster_manifest(manifest, root=data_root)


def test_official_documents_preserve_ebd_only_identity(tmp_path: Path) -> None:
    manifest, records = _records(tmp_path)
    references = build_reference_document(records, manifest_path=manifest)

    assert references["dataset_identity"]["split"] == "test"
    assert len(references["dataset_identity"]["split_sha256"]) == 64
    assert references["samples"][0]["hazard_targets"][0] == 1
    assert "affected_mask" not in references["samples"][0]

    class FakeModule:
        def __call__(self, inputs):
            assert inputs["language"] == "en"
            return {
                "status": "success",
                "hazards": [
                    {
                        "label": label,
                        "confidence": 0.9 if label == "flood" else 0.01,
                        "detected": label == "flood",
                    }
                    for label in HAZARD_LABELS
                ],
                "damage_mask_png_base64": _png_base64([[0, 1], [2, 4]]),
                "report": "Flood evidence is visible. Limits: field confirmation is required.",
                "model_identity": {
                    "base_model_id": "local-qwen",
                    "head_checkpoint_id": "head-sha256",
                    "lora_adapter_id": "lora-sha256",
                },
                "capabilities": {"affected_area": "unavailable", "building_damage": "available"},
            }

    predictions = build_prediction_document(
        records,
        module=FakeModule(),
        output_dir=tmp_path / "official-test",
        dataset_identity=references["dataset_identity"],
    )
    row = predictions["samples"][0]
    assert row["hazard_probabilities"][0] == 0.9
    assert (tmp_path / "official-test" / row["damage_mask"]).is_file()
    assert "affected_mask" not in row
    assert predictions["model_identity"]["head_checkpoint_id"] == "head-sha256"

    resources = build_resource_report(
        predictions=predictions,
        total_seconds=1.5,
        cuda_peak_allocated_bytes=1024,
        cuda_peak_reserved_bytes=2048,
        device="cuda:0",
        precision="bf16",
    )
    assert resources["samples"] == 1
    assert resources["peak_cuda_allocated_bytes"] == 1024
    assert resources["model_identity"] == predictions["model_identity"]


def test_official_test_dry_run_declares_all_artifact_paths(
    tmp_path: Path,
    capsys,
) -> None:
    output = tmp_path / "official-test"
    assert main([
        "--test-manifest", "test.jsonl",
        "--data-root", "data",
        "--base-model", "base-model",
        "--checkpoint", "heads.pth",
        "--adapter-file", "adapter_model.safetensors",
        "--output-dir", str(output),
        "--dry-run",
    ]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ebd_only"] is True
    assert payload["outputs"]["references"].endswith("references.json")
    assert payload["outputs"]["predictions"].endswith("predictions.json")
    assert payload["outputs"]["resource_report"].endswith("resource-report.json")


def test_prediction_builder_rejects_affected_area_output(tmp_path: Path) -> None:
    manifest, records = _records(tmp_path)
    references = build_reference_document(records, manifest_path=manifest)

    class InvalidEbdOnlyModule:
        def __call__(self, inputs):
            return {
                "status": "success",
                "hazards": [
                    {"label": label, "confidence": 0.0, "detected": False}
                    for label in HAZARD_LABELS
                ],
                "damage_mask_png_base64": _png_base64([[0, 1], [2, 4]]),
                "affected_ratio": 0.5,
                "report": "Invalid EBD-only output.",
                "model_identity": {
                    "base_model_id": "local-qwen",
                    "head_checkpoint_id": "head-sha256",
                    "lora_adapter_id": "lora-sha256",
                },
                "capabilities": {"affected_area": "unavailable", "building_damage": "available"},
            }

    with pytest.raises(ValueError, match="affected-area contract"):
        build_prediction_document(
            records,
            module=InvalidEbdOnlyModule(),
            output_dir=tmp_path / "official-test",
            dataset_identity=references["dataset_identity"],
        )

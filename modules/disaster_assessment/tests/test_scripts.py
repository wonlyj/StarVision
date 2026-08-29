"""Training and evaluation CLI contract tests."""

import json

import pytest

from modules.disaster_assessment.scripts.evaluate import main as evaluate_main
from modules.disaster_assessment.scripts.train import main as train_main


@pytest.mark.parametrize("stage", ["heads", "lora"])
def test_training_dry_run_declares_stage_without_loading_models(
    stage: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Both training stages expose a dependency-free execution plan."""
    argv = [
        "--stage",
        stage,
        "--manifest",
        "sample.jsonl",
        "--cache-dir",
        "cache",
        "--base-model",
        "Qwen/Qwen2-VL-2B-Instruct",
        "--output",
        f"outputs/{stage}",
        "--dry-run",
    ]
    if stage == "lora":
        argv.append("--use-4bit")

    result = train_main(argv)
    payload = json.loads(capsys.readouterr().out)

    assert result == 0
    assert payload["module"] == "disaster_assessment"
    assert payload["stage"] == stage
    assert payload["use_4bit"] is (stage == "lora")


def test_default_training_dry_run_needs_no_local_artifacts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The common acceptance runner can call bare --dry-run."""
    assert train_main(["--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["stage"] == "heads"


def test_ebd_only_heads_dry_run_excludes_affected_supervision(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert train_main(["--stage", "heads", "--ebd-only", "--dry-run"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ebd_only"] is True
    assert payload["required_supervision"] == ["hazard_labels", "damage_mask"]


def test_lora_real_run_requires_caption_quality_report_before_model_loading(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert train_main([
        "--stage", "lora",
        "--manifest", "train.jsonl",
        "--cache-dir", "cache",
        "--base-model", "base-model",
        "--output", "output",
    ]) == 2

    assert "caption-quality-report" in capsys.readouterr().err


def test_heads_dry_run_declares_a_separate_dev_selection_contract(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Search candidates must bind dev caches without exposing official test."""
    assert train_main([
        "--stage", "heads",
        "--ebd-only",
        "--manifest", "train.jsonl",
        "--cache-dir", "train-cache",
        "--validation-manifest", "dev.jsonl",
        "--validation-cache-dir", "dev-cache",
        "--dry-run",
    ]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["validation_manifest"].endswith("dev.jsonl")
    assert payload["validation_cache_dir"].endswith("dev-cache")
    assert payload["selection_metric"] == "validation_macro_score"
    assert "official_test" not in payload


def test_evaluation_dry_run_needs_no_local_artifacts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The common acceptance runner can inspect evaluation without data."""
    assert evaluate_main(["--dry-run"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["module"] == "disaster_assessment"
    assert payload["action"] == "evaluate"
    assert payload["dry_run"] is True
    assert payload["required_identities"] == [
        "dataset_identity",
        "taxonomy_id",
        "label_map_id",
        "model_identity",
    ]
    assert "affected_miou" not in payload["metrics"]


def test_evaluation_rejects_dataset_identity_mismatch(
    tmp_path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Real evaluation cannot compare predictions from another split."""
    references = tmp_path / "references.json"
    predictions = tmp_path / "predictions.json"
    output = tmp_path / "metrics.json"
    references.write_text(
        json.dumps({"dataset_identity": {"split_sha256": "a"}}),
        encoding="utf-8",
    )
    predictions.write_text(
        json.dumps({"dataset_identity": {"split_sha256": "b"}}),
        encoding="utf-8",
    )

    assert evaluate_main([
        "--references",
        str(references),
        "--predictions",
        str(predictions),
        "--output",
        str(output),
    ]) == 2
    assert "dataset identity" in capsys.readouterr().err.lower()
    assert not output.exists()


def test_evaluation_writes_one_release_gated_document(
    tmp_path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Perfect fully supervised evidence passes the frozen fixture thresholds."""
    identity = {
        "dataset_id": "disaster-assessment-event-split-v1",
        "split": "dev",
        "split_sha256": "a" * 64,
        "taxonomy_id": "starvision-disaster-hazards-v1",
        "label_map_id": "xbd-building-damage-5class-v1",
    }
    references = tmp_path / "references.json"
    predictions = tmp_path / "predictions.json"
    resources = tmp_path / "resources.json"
    output = tmp_path / "metrics.json"
    references.write_text(
        json.dumps({
            "dataset_identity": identity,
            "samples": [{
                "sample_id": "sample-a",
                "event_id": "event-a",
                "hazard_targets": [1, 0, 0, 0, 0, 0, 0, 0],
                "affected_mask": [[0, 1], [0, 1]],
                "damage_mask": [[0, 1], [0, 4]],
                "primary_hazard": "flood",
            }],
        }),
        encoding="utf-8",
    )
    predictions.write_text(
        json.dumps({
            "dataset_identity": identity,
            "model_identity": {
                "base_model_id": "base-sha256",
                "head_checkpoint_id": "head-sha256",
                "lora_adapter_id": "lora-sha256",
            },
            "samples": [{
                "sample_id": "sample-a",
                "event_id": "event-a",
                "hazard_probabilities": [0.99, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
                "affected_mask": [[0, 1], [0, 1]],
                "damage_mask": [[0, 1], [0, 4]],
                "report": "Flood evidence is visible. Limits: field confirmation is required.",
            }],
        }),
        encoding="utf-8",
    )
    resources.write_text(
        json.dumps({"base_model_instances": 1, "peak_vram_gb": 5.5}),
        encoding="utf-8",
    )

    assert evaluate_main([
        "--references",
        str(references),
        "--predictions",
        str(predictions),
        "--resource-report",
        str(resources),
        "--output",
        str(output),
    ]) == 0
    result = json.loads(output.read_text(encoding="utf-8"))
    terminal_result = json.loads(capsys.readouterr().out)

    assert result == terminal_result
    assert result["release_decision"] is True
    assert result["classification"]["full_image"]["macro_f1"] == 1.0
    assert result["affected_area"]["full_image"]["miou"] == 1.0
    assert result["building_damage"]["full_image"]["macro_f1"] == 1.0


def test_ebd_only_evaluation_does_not_require_affected_masks(
    tmp_path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The EBD gate evaluates damage evidence without fabricating area masks."""
    identity = {
        "dataset_id": "disaster-assessment-event-split-v1",
        "split": "dev",
        "split_sha256": "a" * 64,
        "taxonomy_id": "starvision-disaster-hazards-v1",
        "label_map_id": "xbd-building-damage-5class-v1",
    }
    references = tmp_path / "references.json"
    predictions = tmp_path / "predictions.json"
    resources = tmp_path / "resources.json"
    output = tmp_path / "metrics.json"
    references.write_text(
        json.dumps({
            "dataset_identity": identity,
            "samples": [{
                "sample_id": "sample-a",
                "event_id": "event-a",
                "hazard_targets": [1, 0, 0, 0, 0, 0, 0, 0],
                "damage_mask": [[0, 1], [0, 4]],
                "primary_hazard": "flood",
            }],
        }),
        encoding="utf-8",
    )
    predictions.write_text(
        json.dumps({
            "dataset_identity": identity,
            "model_identity": {
                "base_model_id": "base-sha256",
                "head_checkpoint_id": "head-sha256",
                "lora_adapter_id": "lora-sha256",
            },
            "samples": [{
                "sample_id": "sample-a",
                "event_id": "event-a",
                "hazard_probabilities": [0.99, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
                "damage_mask": [[0, 1], [0, 4]],
                "report": "Flood evidence is visible. Limits: field confirmation is required.",
            }],
        }),
        encoding="utf-8",
    )
    resources.write_text(
        json.dumps({"base_model_instances": 1, "peak_vram_gb": 5.5}),
        encoding="utf-8",
    )

    assert evaluate_main([
        "--references", str(references),
        "--predictions", str(predictions),
        "--resource-report", str(resources),
        "--output", str(output),
    ]) == 0
    result = json.loads(output.read_text(encoding="utf-8"))

    assert result["release_decision"] is True
    assert result["affected_area"] == {"available": False, "samples": 0}
    assert "required_affected_masks_absent" not in result["warnings"]

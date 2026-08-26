"""Training and evaluation CLI contract tests."""

import json

import pytest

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

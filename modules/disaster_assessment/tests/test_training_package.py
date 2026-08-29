"""Integrity and gate tests for the immutable EBD-only Round 2 package."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "docs" / "training-execution" / "disaster-assessment-round2"
CONTROLLED_FILES = {
    "README.md",
    "agent-prompt.md",
    "machine-constraints.md",
    "preflight.py",
    "round2.yaml",
    "run_round2.sh",
    "search-space.yaml",
}


def test_round2_package_declares_ebd_only_gate() -> None:
    readme = (PACKAGE / "README.md").read_text(encoding="utf-8")

    assert all(stage in readme for stage in ("r0-prepare", "capacity-screen", "official-test"))
    assert "train-caption-quality.json" in readme
    assert "自动" in readme
    assert "affected" in readme.lower()


def test_round2_configuration_disables_affected_supervision() -> None:
    config = yaml.safe_load((PACKAGE / "round2.yaml").read_text(encoding="utf-8"))

    assert config["round"] == 2
    assert config["supervision"]["affected_enabled"] is False
    assert "affected_miou" not in config["release_thresholds"]
    assert config["selection"]["primary_metric"] == "validation_macro_score"
    assert config["selection"]["official_test_for_selection"] is False
    assert config["search"]["capacity_hidden_dims"] == [128, 192, 256]
    assert config["search"]["learning_rates"] == [0.00005, 0.0001, 0.0002]
    assert config["search"]["final_model_seeds"] == [17, 42, 73]
    assert config["model"]["incremental_parameter_hard_limit"] == 30_000_000
    assert config["lora"]["rank"] == 32
    assert config["lora"]["alpha"] == 64


def test_round2_runner_is_offline_and_gated() -> None:
    script = (PACKAGE / "run_round2.sh").read_text(encoding="utf-8")

    for required in (
        "DATA_ROOT",
        "RSCC_JSONL",
        "BASE_MODEL",
        "RUN_OUTPUT_DIR",
    ):
        assert f': "${{{required}:?set {required}' in script
    for stage in (
        "preflight",
        "r0-prepare",
        "capacity-screen",
        "learning-rate-screen",
        "three-seed-final-training",
        "lora-final-training",
        "official-test",
    ):
        assert stage in script
    assert "selection/capacity.json" in script
    assert "selection/learning-rate.json" in script
    assert "selection/deployment.json" in script
    assert "round2_controls" in script
    assert "--verify-checksums" in script
    assert "--stage lora" in script
    for removed in ("APPROVAL_ROOT", "LICENSE_APPROVAL_FILE", "H1", "H2", "H3"):
        assert removed not in script
    assert "--ebd-only" in script
    assert "modules.disaster_assessment.scripts.official_test" in script
    assert "modules.disaster_assessment.scripts.select_candidate" in script
    assert "train-caption-quality.json" in script
    assert '"${RUN_OUTPUT_DIR}/r0/splits/test.jsonl"' in script
    assert "checkpoint_path" in script
    assert "lora_adapter_path" in script
    for obsolete in ("EVAL_REFERENCES", "EVAL_PREDICTIONS", "RESOURCE_REPORT"):
        assert obsolete not in script
    assert "modules/disaster_assessment/weights" not in script
    for forbidden in ("git push", "pip install", "conda install", "curl ", "wget "):
        assert forbidden not in script


def test_round2_package_identity_matches_frozen_files() -> None:
    manifest = json.loads(
        (PACKAGE / "immutable-manifest.json").read_text(encoding="utf-8")
    )
    checksum_lines = (PACKAGE / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    checksums = dict(line.split("  ", 1)[::-1] for line in checksum_lines)

    assert manifest["module"] == "disaster_assessment"
    assert manifest["round"] == 2
    assert manifest["execution_readiness"]["ready"] is False
    assert manifest["execution_readiness"]["blocking_gate"] == "R0"
    assert set(manifest["files"]) == CONTROLLED_FILES
    assert set(checksums) == CONTROLLED_FILES
    for relative in sorted(CONTROLLED_FILES):
        content = (PACKAGE / relative).read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        assert checksums[relative] == digest
        assert manifest["files"][relative] == {
            "size_bytes": len(content),
            "sha256": digest,
        }


def test_round2_package_is_lf_stable() -> None:
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "docs/training-execution/disaster-assessment-round2/** text eol=lf" in attributes
    for path in PACKAGE.iterdir():
        if path.is_file():
            assert b"\r\n" not in path.read_bytes(), path.name


def test_preflight_rejects_output_inside_repository(tmp_path: Path) -> None:
    """R0 cannot put data-derived artifacts under the source checkout."""
    specification = importlib.util.spec_from_file_location(
        "disaster_round2_preflight",
        PACKAGE / "preflight.py",
    )
    assert specification is not None and specification.loader is not None
    preflight = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(preflight)
    data_root = tmp_path / "data"
    base_model = tmp_path / "base-model"
    data_root.mkdir()
    base_model.mkdir()
    result = preflight.run_preflight(
        repository_root=tmp_path,
        data_root=data_root,
        base_model=base_model,
        output_dir=tmp_path / "outputs",
        cuda_available=True,
        bf16_supported=True,
    )

    assert result["ready"] is False
    assert "output_inside_repository" in result["failures"]


def test_preflight_cli_emits_json_when_host_is_ready(
    tmp_path: Path, capsys: object, monkeypatch: object
) -> None:
    """The actual CLI path must serialize the preflight result without NameError."""
    specification = importlib.util.spec_from_file_location(
        "disaster_round2_preflight_cli",
        PACKAGE / "preflight.py",
    )
    assert specification is not None and specification.loader is not None
    preflight = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(preflight)
    repository = tmp_path / "repository"
    data_root = tmp_path / "data"
    base_model = tmp_path / "base-model"
    output_dir = tmp_path / "output"
    repository.mkdir()
    data_root.mkdir()
    base_model.mkdir()
    monkeypatch.setattr(preflight, "_runtime_capabilities", lambda: (True, True))

    result = preflight.main(
        [
            "--data-root",
            str(data_root),
            "--base-model",
            str(base_model),
            "--output-dir",
            str(output_dir),
            "--repository-root",
            str(repository),
        ]
    )

    output = json.loads(capsys.readouterr().out)
    assert result == 0
    assert output["ready"] is True

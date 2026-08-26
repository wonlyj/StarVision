"""Integrity and gate tests for the immutable disaster round-one package."""

from __future__ import annotations

from pathlib import Path
import hashlib
import json

import yaml


ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "docs" / "training-execution" / "disaster-assessment-round1"


def test_round1_package_declares_separate_r0_r1_r2_gates() -> None:
    readme = (PACKAGE / "README.md").read_text(encoding="utf-8")

    assert all(stage in readme for stage in ("R0", "R1", "R2"))
    assert "license" in readme.lower()
    assert "event" in readme.lower()
    assert "真实训练" in readme


def test_round1_configuration_freezes_architecture_and_release_thresholds() -> None:
    config = yaml.safe_load((PACKAGE / "round1.yaml").read_text(encoding="utf-8"))

    assert config["identity"]["taxonomy_id"] == "starvision-disaster-hazards-v1"
    assert config["identity"]["label_map_id"] == "xbd-building-damage-5class-v1"
    assert config["seeds"] == {"split": 20260826, "training": 17}
    assert config["model"]["hidden_dim"] == 256
    assert config["model"]["num_heads"] == 4
    assert config["model"]["num_queries"] == 4
    assert config["lora"]["rank"] == 32
    assert config["lora"]["alpha"] == 64
    assert config["selection"]["primary_metric"] == "validation_macro_score"
    assert config["release_thresholds"]["forbidden_claim_rate"] == 0.0


def test_round1_runner_never_writes_weights_into_git_paths() -> None:
    script = (PACKAGE / "run_round1.sh").read_text(encoding="utf-8")

    assert '--output "${RUN_OUTPUT_DIR}"' in script
    assert "modules/disaster_assessment/weights" not in script
    for required in ("DATA_MANIFEST", "DATA_ROOT", "BASE_MODEL", "RUN_OUTPUT_DIR"):
        assert f': "${{{required}:?set {required}' in script
    assert script.index("prepare_data") < script.index("--stage heads")
    assert script.index("--stage heads") < script.index("--stage lora")
    assert script.index("scripts.evaluate") > script.index("--stage lora")
    for forbidden in ("git push", "pip install", "conda install", "curl ", "wget "):
        assert forbidden not in script


def test_round1_package_identity_matches_frozen_files() -> None:
    manifest = json.loads(
        (PACKAGE / "immutable-manifest.json").read_text(encoding="utf-8")
    )
    checksum_lines = (
        PACKAGE / "SHA256SUMS"
    ).read_text(encoding="utf-8").splitlines()
    checksums = dict(line.split("  ", 1)[::-1] for line in checksum_lines)
    expected = {
        "README.md",
        "agent-prompt.md",
        "machine-constraints.md",
        "round1.yaml",
        "run_round1.sh",
    }

    assert manifest["module"] == "disaster_assessment"
    assert manifest["round"] == 1
    assert manifest["execution_readiness"]["ready"] is False
    assert manifest["execution_readiness"]["blocking_gate"] == "R0"
    assert set(manifest["files"]) == expected
    assert set(checksums) == expected
    for relative in sorted(expected):
        content = (PACKAGE / relative).read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        assert checksums[relative] == digest
        assert manifest["files"][relative] == {
            "size_bytes": len(content),
            "sha256": digest,
        }


def test_round1_package_is_lf_stable() -> None:
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "docs/training-execution/disaster-assessment-round1/** text eol=lf" in attributes
    for path in PACKAGE.iterdir():
        if path.is_file():
            assert b"\r\n" not in path.read_bytes(), path.name

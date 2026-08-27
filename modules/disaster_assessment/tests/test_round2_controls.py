"""Tests for immutable Round 2 candidate and human-approval controls."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
import subprocess
import sys

import pytest

from modules.disaster_assessment.scripts.round2_controls import (
    verify_checksums,
    validate_selection,
)


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _approval(
    manifest_sha256: str,
    evidence: Path,
    **selected: object,
) -> dict[str, object]:
    return {
        "template_only": False,
        "selection_type": "capacity-selection",
        "immutable_manifest_sha256": manifest_sha256,
        "decision": "approved",
        "approved_by": "reviewer",
        "approved_at_utc": "2026-08-27T08:00:00Z",
        "evidence_paths": [str(evidence)],
        "hidden_dim": 192,
        **selected,
    }


def test_capacity_selection_rejects_value_outside_immutable_matrix(
    tmp_path: Path,
) -> None:
    """A human cannot approve a capacity not present in the frozen matrix."""
    manifest = tmp_path / "immutable-manifest.json"
    search_space = tmp_path / "search-space.yaml"
    output_root = tmp_path / "output"
    approval = tmp_path / "capacity-selection.json"
    evidence = output_root / "runs" / "capacity" / "hidden-192"
    evidence.mkdir(parents=True)
    manifest.write_text('{"module":"disaster_assessment"}', encoding="utf-8")
    search_space.write_text(
        "capacity_candidates:\n  - id: hidden-128\n    hidden_dim: 128\n"
        "  - id: hidden-192\n    hidden_dim: 192\n",
        encoding="utf-8",
    )
    _write_json(
        approval,
        _approval(
            hashlib.sha256(manifest.read_bytes()).hexdigest(),
            evidence,
            hidden_dim=320,
        ),
    )

    with pytest.raises(ValueError, match="outside immutable capacity matrix"):
        validate_selection(
            approval_path=approval,
            expected_type="capacity-selection",
            manifest_path=manifest,
            search_space_path=search_space,
            output_root=output_root,
        )


def test_checkpoint_selection_rejects_declared_hash_that_does_not_match(
    tmp_path: Path,
) -> None:
    """H3 cannot point at a real checkpoint while lying about its bytes."""
    manifest = tmp_path / "immutable-manifest.json"
    search_space = tmp_path / "search-space.yaml"
    output_root = tmp_path / "output"
    approval = tmp_path / "checkpoint-selection.json"
    evidence = output_root / "runs" / "final" / "seed-17" / "training_summary.json"
    checkpoint = evidence.parent / "disaster_heads.pth"
    evidence.parent.mkdir(parents=True)
    evidence.write_text("summary", encoding="utf-8")
    checkpoint.write_bytes(b"actual checkpoint bytes")
    manifest.write_text('{"module":"disaster_assessment"}', encoding="utf-8")
    search_space.write_text("final_model_seeds: [17, 42, 73]\n", encoding="utf-8")
    _write_json(
        approval,
        {
            "template_only": False,
            "selection_type": "checkpoint-selection",
            "immutable_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "decision": "approved",
            "approved_by": "reviewer",
            "approved_at_utc": "2026-08-27T08:00:00Z",
            "evidence_paths": [str(evidence)],
            "no_deployment_candidate": False,
            "model_seed": 17,
            "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": "0" * 64,
        },
    )

    with pytest.raises(ValueError, match="does not match checkpoint bytes"):
        validate_selection(
            approval_path=approval,
            expected_type="checkpoint-selection",
            manifest_path=manifest,
            search_space_path=search_space,
            output_root=output_root,
        )


def test_checksum_verifier_rejects_mutated_control_file(tmp_path: Path) -> None:
    """A package verifier fails closed when a controlled file changes."""
    controlled = tmp_path / "controlled.txt"
    sums = tmp_path / "SHA256SUMS"
    controlled.write_text("original", encoding="utf-8")
    sums.write_text(
        f"{hashlib.sha256(controlled.read_bytes()).hexdigest()}  controlled.txt\n",
        encoding="utf-8",
    )
    controlled.write_text("mutated", encoding="utf-8")

    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_checksums(sums)


def test_checksum_cli_does_not_import_ml_dependencies(tmp_path: Path) -> None:
    """The preflight integrity command must work before ML packages are loaded."""
    controlled = tmp_path / "controlled.txt"
    sums = tmp_path / "SHA256SUMS"
    controlled.write_text("original", encoding="utf-8")
    sums.write_text(
        f"{hashlib.sha256(controlled.read_bytes()).hexdigest()}  controlled.txt\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-m",
            "modules.disaster_assessment.scripts.round2_controls",
            "--verify-checksums",
            str(sums),
        ],
        cwd=Path(__file__).resolve().parents[3],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr

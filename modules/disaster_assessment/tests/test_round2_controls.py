"""Checksum-only controls for the autonomous Round 2 package."""

import hashlib
from pathlib import Path
import subprocess
import sys

import pytest

from modules.disaster_assessment.scripts.round2_controls import verify_checksums


def test_checksum_verifier_rejects_mutated_control_file(tmp_path: Path) -> None:
    controlled = tmp_path / "controlled.txt"
    sums = tmp_path / "SHA256SUMS"
    controlled.write_text("original", encoding="utf-8")
    sums.write_text(f"{hashlib.sha256(controlled.read_bytes()).hexdigest()}  controlled.txt\n", encoding="utf-8")
    controlled.write_text("mutated", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_checksums(sums)


def test_checksum_cli_does_not_import_ml_dependencies(tmp_path: Path) -> None:
    controlled = tmp_path / "controlled.txt"
    sums = tmp_path / "SHA256SUMS"
    controlled.write_text("original", encoding="utf-8")
    sums.write_text(f"{hashlib.sha256(controlled.read_bytes()).hexdigest()}  controlled.txt\n", encoding="utf-8")
    result = subprocess.run([sys.executable, "-S", "-m", "modules.disaster_assessment.scripts.round2_controls", "--verify-checksums", str(sums)], cwd=Path(__file__).resolve().parents[3], text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr

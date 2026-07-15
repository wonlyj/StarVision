"""Regression tests for the controlled visual-grounding round-two package."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "docs" / "training-execution" / "visual-grounding-round2"


def test_wrapper_blob_locks_match_manifest() -> None:
    manifest = json.loads(
        (PACKAGE / "immutable-manifest.json").read_text(encoding="utf-8")
    )
    wrapper = (PACKAGE / "run_round2.sh").read_text(encoding="utf-8")
    wrapper_blobs = dict(
        re.findall(
            r'^\s*assert_blob\s+"?([^" ]+)"?\s+"([0-9a-f]{40})"$',
            wrapper,
            flags=re.MULTILINE,
        )
    )

    assert "locked_trees" not in manifest["source"]
    assert wrapper_blobs == manifest["source"]["locked_blobs"]
    assert "modules/visual_grounding/README.md" not in wrapper_blobs
    for relative_path, expected in wrapper_blobs.items():
        payload = (ROOT / relative_path).read_bytes().replace(b"\r\n", b"\n")
        git_blob = b"blob " + str(len(payload)).encode("ascii") + b"\0" + payload
        assert hashlib.sha1(git_blob).hexdigest() == expected, relative_path


def test_wrapper_enforces_readonly_approval_and_controlled_resume() -> None:
    wrapper = (PACKAGE / "run_round2.sh").read_text(encoding="utf-8")

    assert 'APPROVAL_ROOT="${APPROVAL_ROOT:-}"' in wrapper
    assert '[[ ! -w "$APPROVAL_ROOT" ]]' in wrapper
    assert '$APPROVAL_ROOT/final_selection.json' in wrapper
    assert "--resume" in wrapper
    assert "resume checkpoint is outside controlled run directory" in wrapper
    assert 'next_attempt_dir "$run_dir" attempts' in wrapper
    assert "run_identity.json" in wrapper


def test_sha256s_match_git_lf_package_bytes() -> None:
    for raw_line in (PACKAGE / "SHA256SUMS").read_text(
        encoding="utf-8"
    ).splitlines():
        expected, relative_path = raw_line.split(maxsplit=1)
        relative_path = relative_path.lstrip("*")
        payload = (PACKAGE / relative_path).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(payload).hexdigest() == expected, relative_path

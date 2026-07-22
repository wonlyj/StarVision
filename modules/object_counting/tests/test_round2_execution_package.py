"""Regression tests for the controlled object-counting round-two package."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "docs" / "training-execution" / "object-counting-round2"


def test_wrapper_blob_locks_match_manifest_and_worktree() -> None:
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
    assert "modules/object_counting/README.md" not in wrapper_blobs
    for relative_path, expected in wrapper_blobs.items():
        payload = (ROOT / relative_path).read_bytes().replace(b"\r\n", b"\n")
        git_blob = b"blob " + str(len(payload)).encode("ascii") + b"\0" + payload
        assert hashlib.sha1(git_blob).hexdigest() == expected, relative_path


def test_wrapper_exposes_identity_bound_resume_attempts() -> None:
    wrapper = (PACKAGE / "run_round2.sh").read_text(encoding="utf-8")

    assert "--resume" in wrapper
    assert "resume checkpoint is outside controlled run directory" in wrapper
    assert "run_identity.json" in wrapper
    assert 'next_attempt_dir "$run_dir" attempts' in wrapper
    assert '[[ ! -w "$APPROVAL_ROOT" ]]' in wrapper


def test_wrapper_reuses_prepare_manifests_for_every_training_run() -> None:
    wrapper = (PACKAGE / "run_round2.sh").read_text(encoding="utf-8")

    assert 'PREPARED_TRAIN_MANIFEST="$OUTPUT_ROOT/prepared/manifests/' in wrapper
    assert 'PREPARED_VAL_MANIFEST="$OUTPUT_ROOT/prepared/manifests/' in wrapper
    assert '--train-manifest "$PREPARED_TRAIN_MANIFEST"' in wrapper
    assert '--val-manifest "$PREPARED_VAL_MANIFEST"' in wrapper
    assert "prepared manifests are missing" in wrapper
    run_train_body = wrapper.split("run_train() {", maxsplit=1)[1].split(
        "prepare() {", maxsplit=1
    )[0]
    assert "require_prepared" in run_train_body
    assert "prepared manifests changed after prepare" in wrapper
    assert '--integrity-manifest "$MANIFEST"' in wrapper
    assert '--audit-output "$run_dir/manifest_audit.json"' in wrapper


def test_sha256s_match_git_lf_package_bytes() -> None:
    for raw_line in (PACKAGE / "SHA256SUMS").read_text(
        encoding="utf-8"
    ).splitlines():
        expected, relative_path = raw_line.split(maxsplit=1)
        relative_path = relative_path.lstrip("*")
        payload = (PACKAGE / relative_path).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(payload).hexdigest() == expected, relative_path
